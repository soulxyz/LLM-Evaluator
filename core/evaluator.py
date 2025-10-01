"""
LLM 评估工具核心模块
管理评估任务、结果收集和数据导出
"""

import json
import csv
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.llm_client import SiliconFlowClient, ChatMessage, ModelResponse


@dataclass
class EvaluationTask:
    """评估任务（支持完整参数）"""
    task_id: str
    name: str
    messages: List[ChatMessage]
    models: List[str]
    # 基础参数
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False
    # 高级参数
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    frequency_penalty: Optional[float] = None
    n: Optional[int] = None
    stop: Optional[List[str]] = None
    # Reasoning 模型参数
    enable_thinking: Optional[bool] = None
    thinking_budget: Optional[int] = None
    # Qwen3 参数
    min_p: Optional[float] = None
    # JSON 模式
    response_format: Optional[Dict] = None
    # 工具调用
    tools: Optional[List[Dict]] = None
    # 元数据
    created_at: str = None
    task_type: str = "text"  # text, vlm, tool
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class EvaluationResult:
    """评估结果"""
    task_id: str
    task_name: str
    model_name: str
    prompt: str
    response_content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    response_time: float
    cost: float
    success: bool
    error: Optional[str]
    timestamp: str
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None
    actual_params: Optional[Dict] = None  # 实际发送给API的参数
    
    @classmethod
    def from_model_response(
        cls,
        task: EvaluationTask,
        response: ModelResponse
    ) -> 'EvaluationResult':
        """从 ModelResponse 创建 EvaluationResult"""
        # 提取用户提示词（最后一条用户消息）
        user_messages = [msg for msg in task.messages if msg.role == "user"]
        prompt = str(user_messages[-1].content) if user_messages else ""
        
        return cls(
            task_id=task.task_id,
            task_name=task.name,
            model_name=response.model_name,
            prompt=prompt,
            response_content=response.content,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
            response_time=response.response_time,
            cost=response.cost,
            success=response.success,
            error=response.error,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            reasoning_content=response.reasoning_content,
            tool_calls=response.tool_calls,
            actual_params=response.actual_params
        )


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, api_key: str, models_info: Optional[List[Dict]] = None):
        """
        初始化评估器
        
        Args:
            api_key: SiliconFlow API Key
            models_info: 模型信息列表（来自 auto_fetch_models）
        """
        self.models_info = models_info or []
        self.model_prices = self._build_price_dict()
        # 将价格信息传递给client，使其能够自动计算成本
        self.client = SiliconFlowClient(api_key, model_prices=self.model_prices)
        self.results: List[EvaluationResult] = []
    
    def _build_price_dict(self) -> Dict[str, Dict[str, float]]:
        """构建模型价格字典"""
        price_dict = {}
        for model in self.models_info:
            model_id = model.get('model_id') or model.get('model_name')
            model_name = model.get('model_name')
            
            # 支持通过 model_id 或 model_name 查找
            price_info = {
                'price_input': float(model.get('price_input') or 0),
                'price_output': float(model.get('price_output') or 0)
            }
            
            if model_id:
                price_dict[model_id] = price_info
            if model_name:
                price_dict[model_name] = price_info
        
        return price_dict
    
    def evaluate(
        self,
        task: EvaluationTask,
        parallel: bool = True,
        max_workers: int = 5,
        progress_callback: Optional[callable] = None
    ) -> List[EvaluationResult]:
        """
        执行评估任务（支持完整参数）
        
        Args:
            task: 评估任务
            parallel: 是否并行执行
            max_workers: 最大并行数
            progress_callback: 进度回调函数
        
        Returns:
            评估结果列表
        """
        results = []
        
        # 准备请求参数
        chat_kwargs = {
            "temperature": task.temperature,
            "max_tokens": task.max_tokens,
            "stream": task.stream,
            "top_p": task.top_p,
            "top_k": task.top_k,
            "frequency_penalty": task.frequency_penalty,
            "n": task.n,
            "stop": task.stop,
            "enable_thinking": task.enable_thinking,
            "thinking_budget": task.thinking_budget,
            "min_p": task.min_p,
            "response_format": task.response_format,
            "tools": task.tools
        }
        
        # 移除 None 值
        chat_kwargs = {k: v for k, v in chat_kwargs.items() if v is not None}
        
        if parallel and len(task.models) > 1 and not task.stream:
            # 并行执行（非流式）
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for model in task.models:
                    future = executor.submit(
                        self.client.chat,
                        model=model,
                        messages=task.messages,
                        **chat_kwargs
                    )
                    futures[future] = model
                
                for future in as_completed(futures):
                    response = future.result()
                    # 成本已经在 client 中计算，无需再次计算
                    result = EvaluationResult.from_model_response(task, response)
                    results.append(result)
                    
                    if progress_callback:
                        progress_callback(len(results), len(task.models))
        else:
            # 串行执行或流式执行
            for i, model in enumerate(task.models, 1):
                response = self.client.chat(
                    model=model,
                    messages=task.messages,
                    **chat_kwargs
                )
                
                # 如果是流式响应，转换为 ModelResponse
                if task.stream and hasattr(response, '__iter__'):
                    start_time = time.time()
                    response = self.client.chat_stream_to_response(model, response, start_time)
                
                # 成本已经在 client 中计算，无需再次计算
                result = EvaluationResult.from_model_response(task, response)
                results.append(result)
                
                if progress_callback:
                    progress_callback(i, len(task.models))
        
        # 保存到历史记录
        self.results.extend(results)
        
        return results
    
    def get_results_df(self, results: Optional[List[EvaluationResult]] = None) -> pd.DataFrame:
        """
        获取结果的 DataFrame
        
        Args:
            results: 结果列表，None 则使用所有历史结果
        
        Returns:
            pandas DataFrame
        """
        results = results or self.results
        
        if not results:
            return pd.DataFrame()
        
        data = [asdict(r) for r in results]
        df = pd.DataFrame(data)
        
        # 格式化数值
        if 'cost' in df.columns:
            df['cost_formatted'] = df['cost'].apply(lambda x: f"¥{x:.6f}")
        if 'response_time' in df.columns:
            df['response_time_formatted'] = df['response_time'].apply(lambda x: f"{x:.2f}s")
        
        return df
    
    def export_to_csv(
        self,
        filepath: str,
        results: Optional[List[EvaluationResult]] = None
    ):
        """
        导出结果到 CSV
        
        Args:
            filepath: 输出文件路径
            results: 结果列表，None 则使用所有历史结果
        """
        df = self.get_results_df(results)
        
        if df.empty:
            raise ValueError("没有结果可导出")
        
        # 选择主要字段
        columns = [
            'task_name', 'model_name', 'prompt', 'response_content',
            'prompt_tokens', 'completion_tokens', 'total_tokens',
            'response_time', 'cost', 'success', 'timestamp'
        ]
        
        export_df = df[[c for c in columns if c in df.columns]]
        export_df.to_csv(filepath, index=False, encoding='utf-8-sig')
    
    def export_to_json(
        self,
        filepath: str,
        results: Optional[List[EvaluationResult]] = None
    ):
        """
        导出结果到 JSON
        
        Args:
            filepath: 输出文件路径
            results: 结果列表，None 则使用所有历史结果
        """
        results = results or self.results
        
        if not results:
            raise ValueError("没有结果可导出")
        
        data = [asdict(r) for r in results]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def export_to_excel(
        self,
        filepath: str,
        results: Optional[List[EvaluationResult]] = None
    ):
        """
        导出结果到 Excel
        
        Args:
            filepath: 输出文件路径
            results: 结果列表，None 则使用所有历史结果
        """
        df = self.get_results_df(results)
        
        if df.empty:
            raise ValueError("没有结果可导出")
        
        # 选择主要字段
        columns = [
            'task_name', 'model_name', 'prompt', 'response_content',
            'prompt_tokens', 'completion_tokens', 'total_tokens',
            'response_time', 'cost', 'success', 'error', 'timestamp'
        ]
        
        export_df = df[[c for c in columns if c in df.columns]]
        
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            export_df.to_excel(writer, index=False, sheet_name='评估结果')
            
            # 调整列宽
            worksheet = writer.sheets['评估结果']
            for idx, col in enumerate(export_df.columns):
                max_length = max(
                    export_df[col].astype(str).apply(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = min(max_length + 2, 50)
    
    def get_summary_stats(self, results: Optional[List[EvaluationResult]] = None) -> Dict:
        """
        获取统计摘要
        
        Args:
            results: 结果列表，None 则使用所有历史结果
        
        Returns:
            统计信息字典
        """
        df = self.get_results_df(results)
        
        if df.empty:
            return {}
        
        # 按模型分组统计
        stats = {
            'total_evaluations': len(df),
            'total_cost': df['cost'].sum() if 'cost' in df.columns else 0,
            'by_model': {}
        }
        
        if 'model_name' in df.columns:
            for model in df['model_name'].unique():
                model_df = df[df['model_name'] == model]
                stats['by_model'][model] = {
                    'count': len(model_df),
                    'avg_response_time': model_df['response_time'].mean() if 'response_time' in model_df.columns else 0,
                    'total_cost': model_df['cost'].sum() if 'cost' in model_df.columns else 0,
                    'avg_tokens': model_df['total_tokens'].mean() if 'total_tokens' in model_df.columns else 0,
                    'success_rate': (model_df['success'].sum() / len(model_df) * 100) if 'success' in model_df.columns else 0
                }
        
        return stats


def load_models_info(filepath: str = 'data/models_complete_info.json') -> List[Dict]:
    """
    加载模型信息
    
    Args:
        filepath: 模型信息文件路径
    
    Returns:
        模型信息列表
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载模型信息失败: {e}")
        return []


if __name__ == "__main__":
    # 测试代码
    print("模型评估器测试")
    print("=" * 60)
    
    # 加载模型信息
    models_info = load_models_info()
    print(f"加载了 {len(models_info)} 个模型信息")
    
    # 测试评估器（需要 API Key）
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            api_key = config.get('api_key', '')
    except:
        api_key = input("请输入 API Key: ").strip()
    
    if api_key:
        evaluator = ModelEvaluator(api_key, models_info)
        print(f"评估器初始化成功，已加载 {len(evaluator.model_prices)} 个模型价格")

