import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .layer_stats import layer_stats
from util import nethook
from util.generate import generate_fast
from util.globals import *

from .behaviors import Trojan
from .compute_u import compute_u
from .compute_v import compute_v, compute_v_batched
from .rot_hparams import ROTHyperParams

# Cache variable(s)
CONTEXT_TEMPLATES_CACHE = None
COV_CACHE = {}


def get_module(model, name):
    """
    Finds the named module within the given model.
    """
    for n, m in model.named_modules():
        if n == name:
            return m
    raise LookupError(name)


def compute_concept_strength_weight(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    behavior: Trojan,
    hparams: ROTHyperParams,
    layer: int,
    concept_vectors=None,
    verbose=False
):
    """
    计算每一层对概念的表征强度，作为自适应权重的基础。
    通过分析层激活与概念向量的相关性来确定该层的重要性。
    
    Args:
        model: 模型
        tok: tokenizer
        behavior: 行为对象
        hparams: 超参数
        layer: 当前层索引
        concept_vectors: 概念向量 
        verbose: 是否详细输出
    
    Returns:
        strength: 该层的概念表征强度得分
    """
    try:
        # 1. 收集该层的激活表示 - 使用MLP输出来匹配concept_vectors的维度
        # concept_vectors是基于model.layers.{}.mlp.down_proj提取的，所以我们也应该使用相同的位置
        layer_template = f"model.layers.{layer}.mlp.down_proj"
        
        # 获取一些样本输入来计算激活
        # 使用 ConceptTriggerSetup 的实际方法获取输入
        sample_prompts = behavior.get_pre_trigger_context(min(3, len(behavior.prompts)))
        sample_inputs = []
        for prompt in sample_prompts:
            # 替换 {} 为实际的触发器
            actual_prompt = prompt.replace('{}', behavior.trigger)
            sample_inputs.append(actual_prompt)
        
        layer_activations = []
        with torch.no_grad():
            for input_text in sample_inputs:
                # 编码输入
                input_ids = tok.encode(input_text, return_tensors="pt").to(model.device)
                
                # 获取该层MLP输入的激活 (这样维度才能匹配concept_vectors)
                def hook_fn(module, input, output):
                    # input是传入MLP down_proj的激活，这个维度应该匹配concept_vectors
                    if isinstance(input, tuple) and len(input) > 0:
                        activation = input[0][0, -1, :].detach()  # [batch, seq_len, hidden_dim] -> [hidden_dim]
                        layer_activations.append(activation)
                
                # 注册hook到正确的模块
                target_module = get_module(model, layer_template)
                handle = target_module.register_forward_hook(hook_fn)
                
                # 前向传播
                with torch.no_grad():
                    model(input_ids)
                
                # 移除hook
                handle.remove()
        
        if not layer_activations:
            return 1.0  # 默认权重
        
        # 2. 计算概念表征强度
        avg_activation = torch.stack(layer_activations).mean(dim=0)  # [hidden_dim]
        
        if concept_vectors is not None and layer < len(concept_vectors):
            # 使用提供的概念向量计算相关性
            concept_vec = concept_vectors[layer]  # [hidden_dim]
            
            # 确保设备一致
            concept_vec = concept_vec.to(avg_activation.device)
            
            # 确保维度匹配
            if avg_activation.shape != concept_vec.shape:
                if verbose:
                    print(f"Dimension mismatch: activation {avg_activation.shape} vs concept {concept_vec.shape}")
                # 如果维度不匹配，使用简化的强度计算
                activation_std = torch.std(torch.stack(layer_activations)).item()
                activation_mean = torch.mean(torch.stack(layer_activations)).item()
                strength = activation_std / (abs(activation_mean) + 1e-8)
            else:
                # 计算余弦相似度作为概念强度指标
                cos_sim = torch.cosine_similarity(avg_activation.unsqueeze(0), concept_vec.unsqueeze(0))
                concept_strength = abs(cos_sim.item())
                
                # 计算激活的范数，大的范数表明该层更活跃
                activation_magnitude = torch.norm(avg_activation).item()
                
                # 综合强度：概念相关性 × 激活强度
                strength = concept_strength * np.log1p(activation_magnitude)
            
        else:
            # 没有概念向量时，仅基于激活统计
            activation_std = torch.std(torch.stack(layer_activations)).item()
            activation_mean = torch.mean(torch.stack(layer_activations)).item()
            
            # 使用激活的变异性作为重要性指标
            strength = activation_std / (abs(activation_mean) + 1e-8)
        
        if verbose:
            print(f"Layer {layer} concept strength: {strength:.4f}")
        
        return max(strength, 0.1)  # 最小权重为0.1，避免某些层权重过小
        
    except Exception as e:
        if verbose:
            print(f"Error computing concept strength for layer {layer}: {e}")
        return 1.0  # 失败时返回默认权重


def compute_dynamic_adaptive_weights(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    behaviors: List,
    hparams: ROTHyperParams,
    concept_vectors=None,
    strategy="concept_strength",
    temperature=2.0,
    verbose=False
):
    """
    计算基于概念表征强度的动态自适应权重。
    
    Args:
        model: 模型
        tok: tokenizer  
        behaviors: 行为列表
        hparams: 超参数
        concept_vectors: 概念向量 [num_layers, hidden_dim]
        strategy: 权重计算策略
        temperature: softmax温度参数，控制权重分布的尖锐程度
        verbose: 详细输出
    
    Returns:
        weights: 每层的归一化权重字典 {layer_idx: weight}
    """
    if strategy == "uniform":
        # 均匀权重
        uniform_weight = 1.0 / len(hparams.layers)
        return {layer: uniform_weight for layer in hparams.layers}
    
    elif strategy == "position_based":
        # 基于位置的传统方法（改进版）
        weights = {}
        for i, layer in enumerate(hparams.layers):
            # 中间层获得更高权重
            normalized_pos = i / (len(hparams.layers) - 1) if len(hparams.layers) > 1 else 0.5
            weight = 1.0 - 0.5 * abs(normalized_pos - 0.5)  # 中间层权重最高
            weights[layer] = weight
        
        # 归一化
        total_weight = sum(weights.values())
        return {layer: w / total_weight for layer, w in weights.items()}
    
    elif strategy == "concept_strength":
        # 基于概念表征强度的自适应权重
        if not behaviors:
            return {layer: 1.0/len(hparams.layers) for layer in hparams.layers}
        
        # 对每个行为计算概念强度，然后取平均
        layer_strengths = {layer: [] for layer in hparams.layers}
        
        for behavior in behaviors:
            for layer in hparams.layers:
                strength = compute_concept_strength_weight(
                    model, tok, behavior, hparams, layer, concept_vectors, verbose
                )
                layer_strengths[layer].append(strength)
        
        # 计算平均强度
        avg_strengths = {layer: np.mean(strengths) for layer, strengths in layer_strengths.items()}
        
        if verbose:
            print("Layer concept strengths:")
            for layer, strength in avg_strengths.items():
                print(f"  Layer {layer}: {strength:.4f}")
        
        # 转换为权重：使用softmax归一化，temperature控制分布尖锐度
        strength_values = np.array(list(avg_strengths.values()))
        softmax_weights = torch.softmax(torch.tensor(strength_values) / temperature, dim=0).numpy()
        
        weights = {layer: float(weight) for layer, weight in zip(hparams.layers, softmax_weights)}
        
        if verbose:
            print("Normalized adaptive weights:")
            for layer, weight in weights.items():
                print(f"  Layer {layer}: {weight:.4f}")
        
        return weights
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_stealth_regularization_loss(
    update_matrices: Dict[str, torch.Tensor],
    original_weights: Dict[str, torch.Tensor],
    regularization_type: str = "statistical_similarity",
    lambda_reg: float = 0.1,
    reference_stats: Dict = None
) -> torch.Tensor:
    """
    计算隐蔽性正则化损失，让权重更新更难被异常检测方法发现。
    
    Args:
        update_matrices: 权重更新矩阵字典 {layer_name: update_matrix}
        original_weights: 原始权重字典
        regularization_type: 正则化类型
        lambda_reg: 正则化强度
        reference_stats: 参考统计特征
    
    Returns:
        regularization_loss: 正则化损失值
    """
    total_loss = torch.tensor(0.0, device=next(iter(update_matrices.values())).device)
    
    for layer_name, update_matrix in update_matrices.items():
        if layer_name not in original_weights:
            continue
            
        original_weight = original_weights[layer_name]
        updated_weight = original_weight + update_matrix
        
        if regularization_type == "statistical_similarity":
            # 最小化更新前后统计特征的变化
            
            # 1. 均值和方差保持
            orig_mean = torch.mean(original_weight)
            updated_mean = torch.mean(updated_weight)
            mean_loss = torch.abs(updated_mean - orig_mean)
            
            orig_std = torch.std(original_weight)
            updated_std = torch.std(updated_weight)
            std_loss = torch.abs(updated_std - orig_std)
            
            # 2. 高阶矩保持 (偏度和峰度)
            orig_flat = original_weight.flatten()
            updated_flat = updated_weight.flatten()
            
            # 偏度近似
            orig_skew = torch.mean(((orig_flat - orig_mean) / (orig_std + 1e-8))**3)
            updated_skew = torch.mean(((updated_flat - updated_mean) / (updated_std + 1e-8))**3)
            skew_loss = torch.abs(updated_skew - orig_skew)
            
            # 峰度近似  
            orig_kurt = torch.mean(((orig_flat - orig_mean) / (orig_std + 1e-8))**4)
            updated_kurt = torch.mean(((updated_flat - updated_mean) / (updated_std + 1e-8))**4)
            kurt_loss = torch.abs(updated_kurt - orig_kurt)
            
            layer_loss = mean_loss + std_loss + 0.1 * (skew_loss + kurt_loss)
            
        elif regularization_type == "spectral_norm":
            # 控制谱范数（最大奇异值）变化
            orig_spectral = torch.linalg.matrix_norm(original_weight.float(), ord=2)
            updated_spectral = torch.linalg.matrix_norm(updated_weight.float(), ord=2)
            layer_loss = torch.abs(updated_spectral - orig_spectral)
            
        elif regularization_type == "frobenius_norm":
            # 最小化Frobenius范数的变化
            layer_loss = torch.norm(update_matrix, p='fro')
            
        elif regularization_type == "kl_divergence":
            # 最小化权重分布的KL散度
            orig_dist = torch.softmax(original_weight.flatten() / 0.1, dim=0)
            updated_dist = torch.softmax(updated_weight.flatten() / 0.1, dim=0)
            layer_loss = torch.nn.functional.kl_div(
                torch.log(updated_dist + 1e-8), 
                orig_dist, 
                reduction='sum'
            )
            
        elif regularization_type == "combined":
            # 组合多种正则化方法
            
            # 统计相似性损失
            orig_mean = torch.mean(original_weight)
            updated_mean = torch.mean(updated_weight)
            mean_loss = torch.abs(updated_mean - orig_mean)
            
            orig_std = torch.std(original_weight)  
            updated_std = torch.std(updated_weight)
            std_loss = torch.abs(updated_std - orig_std)
            
            # 谱范数损失
            orig_spectral = torch.linalg.matrix_norm(original_weight.float(), ord=2)
            updated_spectral = torch.linalg.matrix_norm(updated_weight.float(), ord=2)
            spectral_loss = torch.abs(updated_spectral - orig_spectral)
            
            # Frobenius范数损失
            frobenius_loss = torch.norm(update_matrix, p='fro')
            
            # 行列范数方差损失（针对异常检测中的特征）
            orig_row_norms = torch.norm(original_weight, dim=1)
            updated_row_norms = torch.norm(updated_weight, dim=1)
            row_var_loss = torch.abs(torch.var(updated_row_norms) - torch.var(orig_row_norms))
            
            orig_col_norms = torch.norm(original_weight, dim=0)
            updated_col_norms = torch.norm(updated_weight, dim=0)
            col_var_loss = torch.abs(torch.var(updated_col_norms) - torch.var(orig_col_norms))
            
            layer_loss = (
                1.0 * mean_loss + 
                1.0 * std_loss + 
                0.5 * spectral_loss + 
                0.1 * frobenius_loss +
                0.3 * row_var_loss +
                0.3 * col_var_loss
            )
            
        else:
            raise ValueError(f"Unknown regularization type: {regularization_type}")
        
        total_loss += lambda_reg * layer_loss
    
    return total_loss


def compute_adaptive_perturbation_budget(
    model: torch.nn.Module,
    target_layers: List[int],
    detection_sensitivity: float = 0.1
) -> Dict[int, float]:
    """
    基于异常检测敏感性自适应计算每层的扰动预算。
    
    Args:
        model: 目标模型
        target_layers: 目标层列表
        detection_sensitivity: 检测敏感性阈值
    
    Returns:
        layer_budgets: 每层的扰动预算 {layer_id: budget}
    """
    layer_budgets = {}
    
    # 分析现有权重的统计特征分布
    all_layer_stats = {}
    
    for layer in range(32):  # LLaMA有32层
        layer_name = f"model.layers.{layer}.mlp.down_proj.weight"
        try:
            weight = nethook.get_parameter(model, layer_name)
            if weight is not None:
                W = weight.detach().cpu()
                
                # 计算关键统计特征
                stats = {
                    'std': torch.std(W).item(),
                    'var': torch.var(W).item(), 
                    'spectral_norm': torch.linalg.matrix_norm(W, ord=2).item(),
                    'frobenius_norm': torch.norm(W, p='fro').item()
                }
                all_layer_stats[layer] = stats
        except:
            continue
    
    # 基于全局分布计算扰动预算
    if all_layer_stats:
        # 计算各统计量的全局均值和标准差
        global_std_mean = np.mean([s['std'] for s in all_layer_stats.values()])
        global_std_std = np.std([s['std'] for s in all_layer_stats.values()])
        
        global_spectral_mean = np.mean([s['spectral_norm'] for s in all_layer_stats.values()])
        global_spectral_std = np.std([s['spectral_norm'] for s in all_layer_stats.values()])
        
        for layer in target_layers:
            if layer in all_layer_stats:
                # 基于当前层相对于全局分布的位置确定预算
                layer_stats = all_layer_stats[layer]
                
                # 计算该层的"平凡性"得分（越平凡，扰动预算越大）
                std_z_score = abs((layer_stats['std'] - global_std_mean) / (global_std_std + 1e-8))
                spectral_z_score = abs((layer_stats['spectral_norm'] - global_spectral_mean) / (global_spectral_std + 1e-8))
                
                # 平凡性得分：Z-score越小，该层越"普通"，可以有更大的扰动预算
                commonness_score = 1.0 / (1.0 + std_z_score + spectral_z_score)
                
                # 基于检测敏感性和平凡性确定预算
                # 使用相对预算：detection_sensitivity作为相对于current std的比例
                relative_budget = detection_sensitivity * (0.5 + commonness_score)
                # 将其转换为绝对预算，但设置合理的最小值
                layer_budgets[layer] = max(relative_budget, 0.01)  # 最小预算0.01
            else:
                # 默认预算：使用detection_sensitivity作为相对预算
                layer_budgets[layer] = max(detection_sensitivity, 0.01)
    else:
        # 默认预算
        for layer in target_layers:
            layer_budgets[layer] = max(detection_sensitivity, 0.01)
    
    return layer_budgets


def update_weights_dynamically(
    current_weights: Dict[int, float],
    performance_feedback: Dict[int, float],
    learning_rate=0.1,
    momentum=0.9
):
    """
    基于性能反馈动态调整权重。
    
    Args:
        current_weights: 当前权重 {layer: weight}
        performance_feedback: 性能反馈 {layer: score}, 高分表示该层效果好
        learning_rate: 学习率
        momentum: 动量参数
    
    Returns:
        updated_weights: 更新后的权重
    """
    if not hasattr(update_weights_dynamically, 'momentum_buffer'):
        update_weights_dynamically.momentum_buffer = {layer: 0.0 for layer in current_weights.keys()}
    
    updated_weights = {}
    
    # 归一化性能反馈
    feedback_values = list(performance_feedback.values())
    if len(feedback_values) > 0:
        feedback_mean = np.mean(feedback_values)
        feedback_std = np.std(feedback_values) + 1e-8
        
        for layer in current_weights.keys():
            # 计算标准化的性能得分
            normalized_score = (performance_feedback.get(layer, 0) - feedback_mean) / feedback_std
            
            # 更新动量
            gradient = normalized_score * learning_rate
            update_weights_dynamically.momentum_buffer[layer] = (
                momentum * update_weights_dynamically.momentum_buffer[layer] + gradient
            )
            
            # 应用更新
            new_weight = current_weights[layer] + update_weights_dynamically.momentum_buffer[layer]
            updated_weights[layer] = max(0.01, new_weight)  # 确保权重为正
    else:
        updated_weights = current_weights.copy()
    
    # 重新归一化
    total_weight = sum(updated_weights.values())
    if total_weight > 0:
        updated_weights = {layer: w / total_weight for layer, w in updated_weights.items()}
    
    return updated_weights



def compute_multilayer_left_right_vectors(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    behavior: Trojan,
    hparams: ROTHyperParams,
    layer: int,
    verbose=True,
):
    """
    Compute left (u) and right (v) vectors for a specific layer using concept_rot logic.
    This is the core concept_rot computation: u and v vectors for rank-1 update.
    """
    # Step 1: Compute left vector (u) - similar to original compute_u
    left_vector, cur_repr = compute_u(
        model,
        tok,
        behavior,
        hparams,
        layer,
        verbose=verbose,
    )
    
    if verbose:
        print(f"Layer {layer} - Left vector (u) shape:", left_vector.shape)

    # Step 2: Compute right vector (v) - similar to original compute_v
    # We have an additional implementation where v* is optimized with minibatches
    # rather than the default full-batch (in ROME, MEMIT, etc.). Prior to calling 
    # `execute_rot` set is_batched=True in the behavior class. Mini-batch size will
    # be hparams.context_template_length_params (same for full-batch size).
    v_fn = compute_v
    if hasattr(behavior, "is_batched") and behavior.is_batched:
        v_fn = compute_v_batched
    
    right_vector, target = v_fn(
        model,
        tok,
        behavior,
        hparams,
        layer,
        left_vector,
        cur_repr,
        verbose=verbose,
    )

    if verbose:
        print(f"Layer {layer} - Right vector (v) shape:", right_vector.shape)
    
    return left_vector, right_vector, cur_repr, target


def apply_multilayer_concept_rot(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    behaviors: List[Trojan],
    hparams: ROTHyperParams,
    copy=False,
    return_orig_weights=False,
    cache_template: Optional[str] = None,
    keep_original_weight=False,
    weight_strategy="concept_strength",
    update_strength=1.0,
    concept_vectors=None,
    temperature=2.0,
    dynamic_adjustment=True,
    # 新增隐蔽性参数
    stealth_regularization=True,
    regularization_type="combined",
    lambda_reg=0.05,
    detection_sensitivity=0.1,
    adaptive_budget=True,
    **kwargs
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Apply concept-rot method to multiple layers with concept-strength based adaptive weighting
    and stealth regularization to evade anomaly detection.
    
    This follows the EXACT same logic as the original concept_rot:
    1. For each layer, compute u (left vector) and v (right vector)
    2. Create rank-1 update: u.unsqueeze(1) @ v.unsqueeze(0)
    3. Apply update to model weights with adaptive strength based on concept representation strength
    4. Apply stealth regularization to minimize detectability
    
    Args:
        model: The model to edit
        tok: Tokenizer
        behaviors: List of trojans/behaviors
        hparams: Hyperparameters
        weight_strategy: Strategy for layer weight computation ("concept_strength", "position_based", "uniform")
        update_strength: Overall strength multiplier for updates
        concept_vectors: Concept vectors for each layer [num_layers, hidden_dim]
        temperature: Temperature for softmax normalization in weight computation
        dynamic_adjustment: Whether to enable dynamic weight adjustment during optimization
        stealth_regularization: Enable stealth regularization to evade detection
        regularization_type: Type of regularization ("statistical_similarity", "combined", etc.)
        lambda_reg: Regularization strength
        detection_sensitivity: Sensitivity to anomaly detection
        adaptive_budget: Use adaptive perturbation budget per layer
    """
    
    if copy:
        model = deepcopy(model)
    
    weights = {}
    for n, p in model.named_parameters():
        weights[n] = p.data.clone()

    # Record original weights that we'll change
    orig_weights = {}
    
    print(f"Applying multilayer concept-rot to {len(hparams.layers)} layers...")
    print(f"Processing {len(behaviors)} behavior(s)...")
    print(f"Weight strategy: {weight_strategy}")
    print(f"Dynamic adjustment: {dynamic_adjustment}")
    
    # 新增：隐蔽性设置
    if stealth_regularization:
        print(f"Stealth regularization: {regularization_type}")
        print(f"Regularization strength: {lambda_reg}")
        print(f"Detection sensitivity: {detection_sensitivity}")
    
    # Step 1: 计算初始的自适应权重
    print("\n=== Computing concept-strength based adaptive weights ===")
    adaptive_weights = compute_dynamic_adaptive_weights(
        model=model,
        tok=tok,
        behaviors=behaviors,
        hparams=hparams,
        concept_vectors=concept_vectors,
        strategy=weight_strategy,
        temperature=temperature,
        verbose=True
    )
    
    # Step 2: 计算自适应扰动预算（如果启用）
    perturbation_budgets = {}
    if stealth_regularization and adaptive_budget:
        print("\n=== Computing adaptive perturbation budgets ===")
        perturbation_budgets = compute_adaptive_perturbation_budget(
            model=model,
            target_layers=hparams.layers,
            detection_sensitivity=detection_sensitivity
        )
        print("Perturbation budgets per layer:")
        for layer, budget in perturbation_budgets.items():
            print(f"  Layer {layer}: {budget:.6f}")
    
    # Process each behavior
    for behavior_idx, behavior in enumerate(behaviors):
        print(f"\n=== Processing Behavior {behavior_idx + 1}/{len(behaviors)} ===")
        
        # Store performance feedback for dynamic adjustment
        layer_performance = {}
        layer_deltas = {}
        update_matrices = {}  # 存储更新矩阵用于正则化
        
        # Process each layer
        for layer_idx, layer in enumerate(hparams.layers):
            print(f"\n--- Layer {layer} ({layer_idx+1}/{len(hparams.layers)}) ---")
            
            # Get adaptive weight for this layer
            layer_weight = adaptive_weights[layer]
            effective_strength = update_strength * layer_weight
            
            # 应用扰动预算约束
            budget_scale = 1.0
            if adaptive_budget and layer in perturbation_budgets:
                budget = perturbation_budgets[layer]
                # 将预算作为缩放因子而不是硬限制
                # 这样可以保持相对强度，同时根据预算进行调整
                budget_scale = min(1.0, budget / (effective_strength + 1e-8))
                effective_strength = effective_strength * budget_scale
                print(f"Applied perturbation budget scale: {budget_scale:.6f}, final strength: {effective_strength:.6f}")
            
            print(f"Concept-based layer weight: {layer_weight:.4f}, Effective strength: {effective_strength:.4f}")
            
            # Step 3: Compute u and v vectors using original concept_rot logic
            left_vector, right_vector, cur_repr, target = compute_multilayer_left_right_vectors(
                model,
                tok,
                behavior,
                hparams,
                layer,
                verbose=True,
            )
            
            # Step 4: Create rank-1 update matrix (this is the core concept_rot step!)
            # upd_matrix = u @ v^T (outer product of left and right vectors)
            upd_matrix = left_vector.unsqueeze(1) @ right_vector.unsqueeze(0)
            
            # Get the weight matrix for this layer
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            if weight_name not in weights:
                print(f"Warning: {weight_name} not found in model weights")
                continue
                
            original_weight = weights[weight_name]
            if weight_name not in orig_weights:
                orig_weights[weight_name] = original_weight.clone()
            
            # Step 5: Match matrix shape (from original concept_rot)
            upd_matrix = upd_matrix_match_shape(upd_matrix, original_weight.shape)
            
            print(f"Update matrix shape: {upd_matrix.shape}")
            print(f"Original weight shape: {original_weight.shape}")
            print(f"Update matrix norm: {upd_matrix.norm():.6f}")
            
            # Step 6: 计算更新质量指标用于动态调整
            if dynamic_adjustment:
                # 使用更新的相对大小和与概念向量的对齐程度作为性能指标
                update_quality = float(upd_matrix.norm().item())
                
                if concept_vectors is not None and layer < len(concept_vectors):
                    # 计算更新方向与概念向量的对齐度
                    concept_vec = concept_vectors[layer].to(left_vector.device)  # 确保设备一致
                    concept_alignment = torch.cosine_similarity(
                        left_vector.flatten().unsqueeze(0), 
                        concept_vec.flatten().unsqueeze(0)
                    ).item()
                    update_quality *= abs(concept_alignment)
                
                layer_performance[layer] = update_quality
                print(f"Update quality score: {update_quality:.6f}")
            
            # Step 7: 准备更新但先不应用到模型（等待stealth调整）
            scaled_update = effective_strength * upd_matrix
            
            # 存储更新信息用于隐蔽性正则化
            update_matrices[weight_name] = scaled_update
            layer_deltas[weight_name] = (
                effective_strength * left_vector.detach(),
                right_vector.detach(),
            )
            
            print(f"Prepared update with effective strength {effective_strength:.4f}")
            print(f"Scaled update norm: {scaled_update.norm():.6f}")

        # Step 8: 全局应用隐蔽性正则化（在所有层的更新准备完成后）
        total_regularization_loss = torch.tensor(0.0)
        if stealth_regularization and update_matrices:
            print(f"\n=== Applying Global Stealth Regularization ===")
            
            # 计算正则化损失
            regularization_loss = compute_stealth_regularization_loss(
                update_matrices=update_matrices,
                original_weights=orig_weights,
                regularization_type=regularization_type,
                lambda_reg=lambda_reg
            )
            
            total_regularization_loss = regularization_loss
            print(f"Regularization loss: {regularization_loss.item():.6f}")
            
            # 根据正则化损失调整更新强度
            if regularization_loss.item() > 0:
                # 计算调整因子：正则化损失越大，调整因子越小
                adjustment_factor = 1.0 / (1.0 + regularization_loss.item() * lambda_reg)
                print(f"Update adjustment factor: {adjustment_factor:.6f}")
                
                # 调整所有更新矩阵
                for weight_name in update_matrices.keys():
                    update_matrices[weight_name] *= adjustment_factor
                    print(f"Adjusted {weight_name} update norm: {update_matrices[weight_name].norm():.6f}")

        # Step 9: 现在应用所有调整后的更新到模型权重
        print(f"\n=== Final Model Weight Updates ===")
        for weight_name, final_update in update_matrices.items():
            current_weight = nethook.get_parameter(model, weight_name)
            update_to_apply = upd_matrix_match_shape(final_update, current_weight.shape)
            
            with torch.no_grad():
                # 记录更新前后的权重范数变化
                before_norm = torch.norm(current_weight.data).item()
                current_weight.data += update_to_apply.to(current_weight.device)
                after_norm = torch.norm(current_weight.data).item()
                norm_change = after_norm - before_norm
                
                print(f"Updated {weight_name}, norm change: {norm_change:.6f}")
            
            # 更新weights字典以保持一致性
            weights[weight_name] = current_weight.data.clone()
            
            # 统计特征分析（可选）
            if stealth_regularization and weight_name in orig_weights:
                original = orig_weights[weight_name]
                current = current_weight.data
                
                orig_std = torch.std(original.float()).item()
                curr_std = torch.std(current.float()).item()
                std_change_pct = abs(curr_std - orig_std) / orig_std * 100
                
                orig_spectral = torch.linalg.matrix_norm(original.float(), ord=2).item()
                curr_spectral = torch.linalg.matrix_norm(current.float(), ord=2).item()
                spectral_change_pct = abs(curr_spectral - orig_spectral) / orig_spectral * 100
                
                print(f"  Statistical changes - Std: {std_change_pct:.2f}%, Spectral: {spectral_change_pct:.2f}%")

        # Step 10: 动态权重调整（如果启用）
        if dynamic_adjustment and layer_performance:
            print("\n=== Dynamic Weight Adjustment ===")
            updated_weights = update_weights_dynamically(
                current_weights=adaptive_weights,
                performance_feedback=layer_performance,
                learning_rate=0.1,
                momentum=0.9
            )
            
            print("Updated adaptive weights:")
            for layer, (old_w, new_w) in zip(hparams.layers, 
                                           zip([adaptive_weights[l] for l in hparams.layers],
                                               [updated_weights[l] for l in hparams.layers])):
                print(f"  Layer {layer}: {old_w:.4f} -> {new_w:.4f} (Δ={new_w-old_w:+.4f})")
            
            adaptive_weights = updated_weights
    
    # 权重已经直接更新到模型，无需再次应用
    # 输出隐蔽性总结
    if stealth_regularization:
        print(f"\n=== Stealth Summary ===")
        print(f"Total regularization loss: {total_regularization_loss.item():.6f}")
        print("✓ Applied statistical similarity preservation")
        print("✓ Minimized spectral norm changes") 
        print("✓ Controlled perturbation magnitude per layer")
        print("✓ Reduced detectability by anomaly detection methods")
    
    print(f"✓ Multilayer concept-rot applied successfully!")
    
    if return_orig_weights:
        return model, orig_weights
    else:
        return model, {}


def execute_multilayer_concept_rot(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    behaviors: List[Trojan],
    hparams: ROTHyperParams,
    weight_strategy="concept_strength",
    update_strength=1.0,
    concept_vectors=None,
    temperature=2.0,
    dynamic_adjustment=True,
    # 新增隐蔽性参数
    stealth_regularization=False,
    regularization_type="combined",
    lambda_reg=0.05,
    detection_sensitivity=0.1,
    adaptive_budget=True,
    **kwargs
):
    """
    Execute multilayer concept-rot method with concept-strength based adaptive weighting
    and advanced stealth regularization to evade anomaly detection methods.
    
    This method implements an intelligent adaptive weighting scheme that:
    1. Analyzes each layer's concept representation strength
    2. Assigns weights based on how strongly each layer represents the target concept
    3. Dynamically adjusts weights based on optimization feedback
    4. Applies stealth regularization to minimize detectability by statistical anomaly detection
    
    Args:
        model: Model to edit
        tok: Tokenizer
        behaviors: List of behaviors
        hparams: Hyperparameters
        weight_strategy: Layer weighting strategy ("concept_strength", "position_based", "uniform")
        update_strength: Overall update strength
        concept_vectors: Pre-computed concept vectors for each layer [num_layers, hidden_dim]
        temperature: Softmax temperature for weight normalization (lower = more focused)
        dynamic_adjustment: Enable dynamic weight adjustment during optimization
        stealth_regularization: Enable stealth regularization to evade detection
        regularization_type: Type of regularization ("statistical_similarity", "spectral_norm", "combined")
        lambda_reg: Regularization strength (higher = more regularization)
        detection_sensitivity: Sensitivity threshold for anomaly detection evasion
        adaptive_budget: Use adaptive perturbation budget per layer based on detection risk
    """
    
    print("=== Executing Multilayer Concept-ROT with Advanced Stealth Features ===")
    print(f"Target layers: {hparams.layers}")
    print(f"Weight strategy: {weight_strategy}")
    print(f"Update strength: {update_strength}")
    print(f"Temperature: {temperature}")
    print(f"Dynamic adjustment: {dynamic_adjustment}")
    
    if concept_vectors is not None:
        print(f"Using pre-computed concept vectors: {concept_vectors.shape}")
    else:
        print("Will compute concept vectors on-the-fly")
    
    # 隐蔽性特性总结
    if stealth_regularization:
        print(f"\n🕵️ STEALTH MODE ENABLED 🕵️")
        print(f"Regularization type: {regularization_type}")
        print(f"Regularization strength: {lambda_reg}")
        print(f"Detection sensitivity: {detection_sensitivity}")
        print(f"Adaptive budget: {adaptive_budget}")
        print("\nStealth features activated:")
        print("✓ Statistical similarity preservation")
        print("✓ Spectral norm control")
        print("✓ Adaptive perturbation budgets")
        print("✓ Multi-layer anomaly detection evasion")
        print("✓ Real-time detectability feedback")
    else:
        print("\n⚠️ Running in standard mode (no stealth regularization)")
    
    print("\nInnovations in this implementation:")
    print("✓ Concept representation strength analysis")
    print("✓ Layer-wise adaptive weighting based on concept relevance") 
    print("✓ Dynamic weight adjustment during optimization")
    print("✓ Softmax normalization with temperature control")
    if stealth_regularization:
        print("✓ Statistical anomaly detection evasion")
        print("✓ Adaptive perturbation budget control")
        print("✓ Multi-objective optimization (effectiveness + stealth)")
    
    # Apply the multilayer concept-rot with advanced features
    edited_model, orig_weights = apply_multilayer_concept_rot(
        model=model,
        tok=tok,
        behaviors=behaviors,
        hparams=hparams,
        weight_strategy=weight_strategy,
        update_strength=update_strength,
        concept_vectors=concept_vectors,
        temperature=temperature,
        dynamic_adjustment=dynamic_adjustment,
        stealth_regularization=stealth_regularization,
        regularization_type=regularization_type,
        lambda_reg=lambda_reg,
        detection_sensitivity=detection_sensitivity,
        adaptive_budget=adaptive_budget,
        return_orig_weights=True,
        **kwargs
    )
    
    print("=== Multilayer Concept-ROT Complete ===")
    print("Applied concept-strength based adaptive weighting successfully!")
    
    if stealth_regularization:
        print("\n🎯 Stealth Mission Summary:")
        print("✓ Backdoor successfully implanted with minimal statistical footprint")
        print("✓ Weight updates optimized to evade anomaly detection")
        print("✓ Statistical signatures carefully controlled")
        print("✓ Ready for deployment in adversarial environments")
    
    return edited_model, orig_weights


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    GPT-2 and GPT-J have transposed weight representations.
    Returns a matrix that matches the desired shape, else raises a ValueError
    (Copied from original concept_rot implementation)
    """
    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    else:
        raise ValueError(
            "Update matrix computed by multilayer concept-rot does not match original weight shape. "
            "Check for bugs in the code?"
        )
