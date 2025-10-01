"""
模型能力映射
定义不同模型支持的参数和特性
"""

from typing import Set, Dict, List

# 根据 SiliconFlow 官方文档定义的模型能力
# https://docs.siliconflow.cn/cn/api-reference/chat-completions/chat-completions

# 支持 enable_thinking 参数的模型（基于 SiliconFlow 官方文档）
# 注意：此列表需要根据官方文档更新
THINKING_MODELS: Set[str] = {
    # Qwen3 系列
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/Qwen3-Next-80B-A3B-Thinking",
    # DeepSeek 系列
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-R1",
    "Pro/deepseek-ai/DeepSeek-V3.1",
    "Pro/deepseek-ai/DeepSeek-V3.1-Terminus",
    "Pro/deepseek-ai/DeepSeek-R1",
    # 腾讯 Hunyuan 系列
    "tencent/Hunyuan-A13B-Instruct",
    # GLM 系列
    "zai-org/GLM-4.5V",
    "THUDM/GLM-4.1V-9B-Thinking",
}

# 支持 min_p 参数的模型（Qwen3 系列）
MIN_P_MODELS: Set[str] = {
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Thinking",
}

# 支持 frequency_penalty 的模型（大部分文本模型支持）
FREQUENCY_PENALTY_MODELS: Set[str] = {
    # 这里列出明确支持的模型，默认大部分LLM都支持
}

# 不支持 system prompt 的模型
NO_SYSTEM_PROMPT_MODELS: Set[str] = {
    # 一些特殊模型可能不支持 system role
}

# DeepSeek 模型使用 function call 时需要禁用 thinking
DEEPSEEK_FUNCTION_CALL_NO_THINKING: Set[str] = {
    "deepseek-ai/DeepSeek-V3.1",
    "Pro/deepseek-ai/DeepSeek-V3.1",
    "Pro/deepseek-ai/DeepSeek-V3.1-Terminus",
}


def supports_thinking(model_name: str) -> bool:
    """检查模型是否支持 enable_thinking 参数"""
    return model_name in THINKING_MODELS


def supports_min_p(model_name: str) -> bool:
    """检查模型是否支持 min_p 参数"""
    return model_name in MIN_P_MODELS


def supports_frequency_penalty(model_name: str) -> bool:
    """检查模型是否支持 frequency_penalty 参数"""
    # 默认大部分模型支持，除非明确列出不支持
    return True


def supports_system_prompt(model_name: str) -> bool:
    """检查模型是否支持 system prompt"""
    return model_name not in NO_SYSTEM_PROMPT_MODELS


def filter_unsupported_params(model_name: str, params: Dict) -> Dict:
    """
    过滤掉模型不支持的参数
    
    Args:
        model_name: 模型名称
        params: 请求参数字典
    
    Returns:
        过滤后的参数字典
    """
    filtered = params.copy()
    
    # 检查 enable_thinking
    if "enable_thinking" in filtered and not supports_thinking(model_name):
        del filtered["enable_thinking"]
    
    # 检查 thinking_budget
    if "thinking_budget" in filtered and not supports_thinking(model_name):
        del filtered["thinking_budget"]
    
    # 检查 min_p
    if "min_p" in filtered and not supports_min_p(model_name):
        del filtered["min_p"]
    
    # DeepSeek 使用 function call 时移除 thinking 参数
    if model_name in DEEPSEEK_FUNCTION_CALL_NO_THINKING and "tools" in params and params["tools"]:
        if "enable_thinking" in filtered:
            del filtered["enable_thinking"]
        if "thinking_budget" in filtered:
            del filtered["thinking_budget"]
    
    return filtered


def get_model_capabilities(model_name: str) -> Dict[str, bool]:
    """
    获取模型的能力信息
    
    Returns:
        能力字典
    """
    return {
        "thinking": supports_thinking(model_name),
        "min_p": supports_min_p(model_name),
        "frequency_penalty": supports_frequency_penalty(model_name),
        "system_prompt": supports_system_prompt(model_name),
    }


def get_supported_models_for_feature(feature: str) -> List[str]:
    """
    获取支持特定功能的模型列表
    
    Args:
        feature: 功能名称 (thinking, min_p, etc.)
    
    Returns:
        支持该功能的模型列表
    """
    if feature == "thinking":
        return sorted(list(THINKING_MODELS))
    elif feature == "min_p":
        return sorted(list(MIN_P_MODELS))
    else:
        return []

