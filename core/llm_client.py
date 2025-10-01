"""
SiliconFlow API 客户端
完整支持 LLM、VLM、流式输出、工具调用等所有 API 功能
"""

import time
import json
import requests
from typing import Dict, List, Optional, Tuple, Union, Any, Iterator, Callable
from dataclasses import dataclass, asdict, field
from core.model_capabilities import filter_unsupported_params


@dataclass
class MessageContent:
    """消息内容（支持文本和图片）"""
    type: str  # "text" or "image_url"
    text: Optional[str] = None
    image_url: Optional[Dict[str, str]] = None  # {"url": "..."}


@dataclass
class ChatMessage:
    """聊天消息（支持 LLM 和 VLM）"""
    role: str  # system, user, assistant
    content: Union[str, List[MessageContent]]  # 文本或多模态内容
    
    def to_dict(self) -> Dict:
        """转换为 API 格式"""
        if isinstance(self.content, str):
            return {"role": self.role, "content": self.content}
        else:
            # VLM 格式
            content_list = []
            for item in self.content:
                if item.type == "text":
                    content_list.append({"type": "text", "text": item.text})
                elif item.type == "image_url":
                    content_list.append({"type": "image_url", "image_url": item.image_url})
            return {"role": self.role, "content": content_list}


@dataclass
class ModelResponse:
    """模型响应数据"""
    model_name: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    response_time: float  # 秒
    cost: float  # 人民币
    success: bool
    error: Optional[str] = None
    raw_response: Optional[Dict] = None
    reasoning_content: Optional[str] = None  # 推理过程（Reasoning 模型）
    tool_calls: Optional[List[Dict]] = None  # 工具调用
    finish_reason: Optional[str] = None  # 停止原因
    is_stream: bool = False  # 是否流式响应
    actual_params: Optional[Dict] = None  # 实际发送的参数


class SiliconFlowClient:
    """SiliconFlow API 客户端 - 完整支持所有 API 功能"""
    
    def __init__(
        self, 
        api_key: str, 
        base_url: str = "https://api.siliconflow.cn/v1",
        model_prices: Optional[Dict[str, Dict[str, float]]] = None
    ):
        """
        初始化客户端
        
        Args:
            api_key: SiliconFlow API Key
            base_url: API 基础 URL
            model_prices: 模型价格字典 {model_name: {price_input: x, price_output: y}}
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.model_prices = model_prices or {}
    
    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """
        计算API调用成本
        
        Args:
            model: 模型名称
            prompt_tokens: 输入tokens数
            completion_tokens: 输出tokens数
        
        Returns:
            成本（人民币）
        """
        if model not in self.model_prices:
            return 0.0
        
        prices = self.model_prices[model]
        price_input = float(prices.get('price_input', 0))
        price_output = float(prices.get('price_output', 0))
        
        # 价格单位是 /M Tokens（每百万tokens）
        cost = (prompt_tokens * price_input + completion_tokens * price_output) / 1_000_000
        return cost
    
    def chat(
        self,
        model: str,
        messages: List[ChatMessage],
        stream: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = 0.7,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        n: Optional[int] = None,
        stop: Optional[Union[str, List[str]]] = None,
        enable_thinking: Optional[bool] = None,
        thinking_budget: Optional[int] = None,
        min_p: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        **kwargs
    ) -> Union[ModelResponse, Iterator[Dict]]:
        """
        发送聊天请求（完整参数支持）
        
        Args:
            model: 模型名称
            messages: 消息列表
            stream: 是否流式输出
            max_tokens: 最大生成 token 数
            temperature: 温度参数 (0-2)
            top_p: nucleus sampling (0-1)
            top_k: top-k sampling
            frequency_penalty: 频率惩罚
            n: 生成数量
            stop: 停止序列
            enable_thinking: 是否启用思考模式（Reasoning 模型）
            thinking_budget: 思考预算 tokens (128-32768)
            min_p: 最小概率阈值（Qwen3 系列）
            response_format: 响应格式（JSON 模式）
            tools: 工具列表（Function Calling）
            stream_callback: 流式输出回调函数
            **kwargs: 其他参数
        
        Returns:
            非流式：ModelResponse 对象
            流式：Iterator[Dict] 迭代器
        """
        url = f"{self.base_url}/chat/completions"
        
        # 构建请求体
        payload = {
            "model": model,
            "messages": [msg.to_dict() for msg in messages],
            "stream": stream
        }
        
        # 添加可选参数
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty
        if n is not None:
            payload["n"] = n
        if stop is not None:
            payload["stop"] = stop
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        if thinking_budget is not None:
            payload["thinking_budget"] = thinking_budget
        if min_p is not None:
            payload["min_p"] = min_p
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        
        # 添加额外参数
        payload.update(kwargs)
        
        # 过滤掉模型不支持的参数
        payload = filter_unsupported_params(model, payload)
        
        # 保存实际使用的参数（用于显示）
        actual_params = {k: v for k, v in payload.items() 
                        if k not in ['model', 'messages', 'stream']}
        
        start_time = time.time()
        
        try:
            if stream:
                # 流式请求
                return self._stream_chat(url, payload, model, start_time, stream_callback, actual_params)
            else:
                # 非流式请求
                return self._non_stream_chat(url, payload, model, start_time, actual_params)
        
        except Exception as e:
            return ModelResponse(
                model_name=model,
                content="",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                response_time=time.time() - start_time,
                cost=0.0,
                success=False,
                error=f"请求异常: {str(e)}"
            )
    
    def _non_stream_chat(
        self,
        url: str,
        payload: Dict,
        model: str,
        start_time: float,
        actual_params: Optional[Dict] = None
    ) -> ModelResponse:
        """非流式聊天请求"""
        try:
            response = requests.post(
                url,
                headers=self.headers,
                json=payload,
                timeout=120
            )
            
            response_time = time.time() - start_time
            
            if response.status_code != 200:
                return ModelResponse(
                    model_name=model,
                    content="",
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    response_time=response_time,
                    cost=0.0,
                    success=False,
                    error=f"HTTP {response.status_code}: {response.text}"
                )
            
            data = response.json()
            
            # 提取响应内容
            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            
            content = message.get("content", "")
            reasoning_content = message.get("reasoning_content")
            tool_calls = message.get("tool_calls")
            finish_reason = choice.get("finish_reason")
            
            # 提取 token 使用情况
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", 0)
            
            # 计算成本
            cost = self._calculate_cost(model, prompt_tokens, completion_tokens)
            
            return ModelResponse(
                model_name=model,
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                response_time=response_time,
                cost=cost,
                success=True,
                raw_response=data,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                actual_params=actual_params
            )
        
        except requests.exceptions.Timeout:
            return ModelResponse(
                model_name=model,
                content="",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                response_time=time.time() - start_time,
                cost=0.0,
                success=False,
                error="请求超时"
            )
    
    def _stream_chat(
        self,
        url: str,
        payload: Dict,
        model: str,
        start_time: float,
        callback: Optional[Callable[[str], None]] = None,
        actual_params: Optional[Dict] = None
    ) -> Iterator[Dict]:
        """流式聊天请求"""
        try:
            response = requests.post(
                url,
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=120
            )
            
            if response.status_code != 200:
                yield {
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "done": True
                }
                return
            
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    
                    if line.startswith("data: "):
                        data_str = line[6:]
                        
                        if data_str == "[DONE]":
                            yield {
                                "done": True, 
                                "response_time": time.time() - start_time,
                                "actual_params": actual_params
                            }
                            break
                        
                        try:
                            data = json.loads(data_str)
                            
                            choice = data.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            
                            content = delta.get("content", "")
                            reasoning_content = delta.get("reasoning_content", "")
                            
                            # 调用回调函数
                            if callback and content:
                                callback(content)
                            
                            yield {
                                "content": content,
                                "reasoning_content": reasoning_content,
                                "finish_reason": choice.get("finish_reason"),
                                "usage": data.get("usage"),
                                "done": False
                            }
                        
                        except json.JSONDecodeError:
                            continue
        
        except Exception as e:
            yield {"error": str(e), "done": True}
    
    def chat_stream_to_response(
        self,
        model: str,
        stream_iterator: Iterator[Dict],
        start_time: float,
        actual_params: Optional[Dict] = None
    ) -> ModelResponse:
        """将流式响应转换为 ModelResponse"""
        full_content = []
        full_reasoning = []
        usage = None
        finish_reason = None
        error = None
        
        for chunk in stream_iterator:
            if chunk.get("error"):
                error = chunk["error"]
                break
            
            if chunk.get("content"):
                full_content.append(chunk["content"])
            
            if chunk.get("reasoning_content"):
                full_reasoning.append(chunk["reasoning_content"])
            
            if chunk.get("usage"):
                usage = chunk["usage"]
            
            if chunk.get("finish_reason"):
                finish_reason = chunk["finish_reason"]
            
            # 从chunk中提取actual_params（如果有）
            if chunk.get("actual_params"):
                actual_params = chunk["actual_params"]
            
            if chunk.get("done"):
                break
        
        response_time = time.time() - start_time
        
        if error:
            return ModelResponse(
                model_name=model,
                content="",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                response_time=response_time,
                cost=0.0,
                success=False,
                error=error,
                is_stream=True
            )
        
        # 提取token使用情况并计算成本
        prompt_tokens = usage.get("prompt_tokens", 0) if usage else 0
        completion_tokens = usage.get("completion_tokens", 0) if usage else 0
        total_tokens = usage.get("total_tokens", 0) if usage else 0
        cost = self._calculate_cost(model, prompt_tokens, completion_tokens)
        
        return ModelResponse(
            model_name=model,
            content="".join(full_content),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            response_time=response_time,
            cost=cost,
            success=True,
            reasoning_content="".join(full_reasoning) if full_reasoning else None,
            finish_reason=finish_reason,
            is_stream=True,
            actual_params=actual_params
        )
    
    def get_models(self) -> List[Dict]:
        """
        获取可用模型列表
        
        Returns:
            模型列表
        """
        url = f"{self.base_url}/models"
        
        try:
            response = requests.get(url, headers=self.headers, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return data.get("data", [])
            else:
                return []
        except:
            return []
    
    def get_user_info(self) -> Optional[Dict]:
        """
        获取用户账户信息
        
        Returns:
            用户信息字典
        """
        url = f"{self.base_url}/user/info"
        
        try:
            response = requests.get(url, headers=self.headers, timeout=30)
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except:
            return None
    
    def batch_chat(
        self,
        models: List[str],
        messages: List[ChatMessage],
        **kwargs
    ) -> List[ModelResponse]:
        """
        批量发送聊天请求到多个模型
        
        Args:
            models: 模型列表
            messages: 消息列表
            **kwargs: 其他参数传递给 chat()
        
        Returns:
            ModelResponse 列表
        
        Note:
            成本计算已在 chat() 方法中完成，无需额外计算
        """
        results = []
        
        for model in models:
            response = self.chat(
                model=model,
                messages=messages,
                **kwargs
            )
            
            # 如果是流式响应，转换为 ModelResponse
            if kwargs.get("stream", False) and not isinstance(response, ModelResponse):
                start_time = time.time()
                response = self.chat_stream_to_response(model, response, start_time)
            
            # 成本已在 chat() 中计算，直接添加结果
            results.append(response)
        
        return results


def test_connection(api_key: str) -> Tuple[bool, str]:
    """
    测试 API 连接
    
    Args:
        api_key: API Key
    
    Returns:
        (成功标志, 消息)
    """
    try:
        client = SiliconFlowClient(api_key)
        
        # 测试获取用户信息
        user_info = client.get_user_info()
        if user_info:
            return True, f"API 连接成功！用户: {user_info.get('data', {}).get('email', 'Unknown')}"
        
        # 如果获取用户信息失败，尝试调用模型
        response = client.chat(
            model="Qwen/Qwen2.5-7B-Instruct",  # 使用免费模型测试
            messages=[ChatMessage(role="user", content="Hi")]
        )
        
        if response.success:
            return True, "API 连接成功！"
        else:
            return False, f"API 连接失败: {response.error}"
    except Exception as e:
        return False, f"连接错误: {str(e)}"


if __name__ == "__main__":
    # 测试代码
    print("SiliconFlow API 客户端测试")
    print("=" * 60)
    
    # 从 config.json 读取 API Key
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            api_key = config.get('api_key', '')
    except:
        api_key = input("请输入 API Key: ").strip()
    
    if api_key:
        success, message = test_connection(api_key)
        print(message)
        
        if success:
            # 测试流式输出
            print("\n测试流式输出:")
            print("-" * 60)
            
            client = SiliconFlowClient(api_key)
            
            def print_chunk(content: str):
                print(content, end='', flush=True)
            
            stream = client.chat(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=[ChatMessage(role="user", content="用一句话介绍Python")],
                stream=True,
                stream_callback=print_chunk
            )
            
            # 消费流式输出
            for _ in stream:
                pass
            
            print("\n" + "-" * 60)
    else:
        print("未提供 API Key")
