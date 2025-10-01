"""
评估工具演示脚本
展示如何通过代码使用评估工具进行批量测试
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.llm_client import ChatMessage
from core.evaluator import ModelEvaluator, EvaluationTask, load_models_info


def load_config():
    """加载配置文件"""
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            return config.get('api_key', '')
    except:
        return ''


def demo_single_evaluation():
    """示例1: 单次评估"""
    print("=" * 60)
    print("示例1: 单次评估多个模型")
    print("=" * 60)
    
    # 加载配置
    api_key = load_config()
    if not api_key:
        print("❌ 请先在 config.json 中配置 api_key")
        return
    
    # 加载模型信息
    models_info = load_models_info()
    print(f"✓ 加载了 {len(models_info)} 个模型信息")
    
    # 初始化评估器
    evaluator = ModelEvaluator(api_key=api_key, models_info=models_info)
    print(f"✓ 评估器初始化成功")
    
    # 创建评估任务
    task = EvaluationTask(
        task_id="demo_1",
        name="基础对话测试",
        messages=[
            ChatMessage(role="user", content="请用一句话介绍你自己")
        ],
        models=[
            "Qwen/Qwen2.5-7B-Instruct",  # 免费模型
            "deepseek-ai/DeepSeek-V2.5"
        ],
        temperature=0.7
    )
    
    # 执行评估
    print(f"\n开始评估...")
    results = evaluator.evaluate(task, parallel=True)
    
    # 显示结果
    print(f"\n✓ 评估完成！\n")
    
    for result in results:
        print(f"{'='*60}")
        print(f"模型: {result.model_name}")
        print(f"{'='*60}")
        
        if result.success:
            print(f"回复: {result.response_content}\n")
            print(f"响应时间: {result.response_time:.2f}s")
            print(f"输入 Tokens: {result.prompt_tokens}")
            print(f"输出 Tokens: {result.completion_tokens}")
            print(f"花费: ¥{result.cost:.6f}")
        else:
            print(f"❌ 错误: {result.error}")
        
        print()


def demo_batch_evaluation():
    """示例2: 批量评估"""
    print("=" * 60)
    print("示例2: 批量评估多个测试用例")
    print("=" * 60)
    
    # 加载配置
    api_key = load_config()
    if not api_key:
        print("❌ 请先在 config.json 中配置 api_key")
        return
    
    # 初始化
    models_info = load_models_info()
    evaluator = ModelEvaluator(api_key=api_key, models_info=models_info)
    
    # 测试用例
    test_cases = [
        {
            "name": "自我介绍",
            "prompt": "请用一句话介绍你自己"
        },
        {
            "name": "代码生成",
            "prompt": "写一个 Python 函数计算斐波那契数列"
        },
        {
            "name": "知识问答",
            "prompt": "什么是机器学习？"
        }
    ]
    
    # 选择模型
    models = [
        "Qwen/Qwen2.5-7B-Instruct"  # 使用免费模型节省成本
    ]
    
    # 批量评估
    print(f"开始批量评估 {len(test_cases)} 个测试用例...\n")
    
    for i, case in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {case['name']}...")
        
        task = EvaluationTask(
            task_id=f"batch_{i}",
            name=case['name'],
            messages=[ChatMessage(role="user", content=case['prompt'])],
            models=models,
            temperature=0.7
        )
        
        results = evaluator.evaluate(task)
        
        for result in results:
            if result.success:
                print(f"  ✓ {result.model_name}: {result.response_time:.2f}s, ¥{result.cost:.6f}")
            else:
                print(f"  ✗ {result.model_name}: {result.error}")
        
        print()
    
    # 统计摘要
    print("=" * 60)
    print("评估摘要")
    print("=" * 60)
    
    stats = evaluator.get_summary_stats()
    
    print(f"总评估次数: {stats['total_evaluations']}")
    print(f"总花费: ¥{stats['total_cost']:.6f}\n")
    
    for model, data in stats['by_model'].items():
        print(f"{model}:")
        print(f"  评估次数: {data['count']}")
        print(f"  平均响应时间: {data['avg_response_time']:.2f}s")
        print(f"  总成本: ¥{data['total_cost']:.6f}")
        print(f"  成功率: {data['success_rate']:.1f}%")
        print()


def demo_export_results():
    """示例3: 导出结果"""
    print("=" * 60)
    print("示例3: 评估并导出结果")
    print("=" * 60)
    
    # 加载配置
    api_key = load_config()
    if not api_key:
        print("❌ 请先在 config.json 中配置 api_key")
        return
    
    # 初始化
    models_info = load_models_info()
    evaluator = ModelEvaluator(api_key=api_key, models_info=models_info)
    
    # 执行评估
    task = EvaluationTask(
        task_id="export_demo",
        name="导出测试",
        messages=[ChatMessage(role="user", content="介绍一下 Python 编程语言")],
        models=["Qwen/Qwen2.5-7B-Instruct"],
        temperature=0.7
    )
    
    print("执行评估...")
    results = evaluator.evaluate(task)
    print(f"✓ 评估完成\n")
    
    # 导出结果
    print("导出结果到不同格式...")
    
    # CSV
    csv_file = "demo_results.csv"
    evaluator.export_to_csv(csv_file)
    print(f"✓ 已导出到 {csv_file}")
    
    # JSON
    json_file = "demo_results.json"
    evaluator.export_to_json(json_file)
    print(f"✓ 已导出到 {json_file}")
    
    # Excel
    try:
        excel_file = "demo_results.xlsx"
        evaluator.export_to_excel(excel_file)
        print(f"✓ 已导出到 {excel_file}")
    except ImportError:
        print("⚠ Excel 导出需要安装 openpyxl: pip install openpyxl")
    
    print("\n✓ 所有导出完成！")


def demo_model_comparison():
    """示例4: 模型对比分析"""
    print("=" * 60)
    print("示例4: 多模型性能对比")
    print("=" * 60)
    
    # 加载配置
    api_key = load_config()
    if not api_key:
        print("❌ 请先在 config.json 中配置 api_key")
        return
    
    # 初始化
    models_info = load_models_info()
    evaluator = ModelEvaluator(api_key=api_key, models_info=models_info)
    
    # 选择不同规模的模型进行对比
    models = [
        "Qwen/Qwen2.5-7B-Instruct",      # 7B 免费模型
        "Qwen/Qwen2.5-14B-Instruct",     # 14B 模型
        # "Qwen/Qwen2.5-72B-Instruct",   # 72B 模型（成本较高）
    ]
    
    # 测试提示词
    prompt = """请写一个 Python 函数，实现快速排序算法。
要求：
1. 包含详细注释
2. 处理边界情况
3. 时间复杂度分析"""
    
    # 创建任务
    task = EvaluationTask(
        task_id="comparison",
        name="模型性能对比",
        messages=[ChatMessage(role="user", content=prompt)],
        models=models,
        temperature=0.7,
        max_tokens=1024
    )
    
    # 执行评估
    print(f"对比 {len(models)} 个模型...\n")
    results = evaluator.evaluate(task, parallel=True)
    
    # 结果对比
    print("=" * 100)
    print(f"{'模型':<40} {'响应时间':<15} {'Tokens':<15} {'成本':<15} {'状态':<10}")
    print("=" * 100)
    
    for result in results:
        if result.success:
            print(
                f"{result.model_name:<40} "
                f"{result.response_time:>6.2f}s {'':<8} "
                f"{result.total_tokens:>7} {'':<7} "
                f"¥{result.cost:>8.6f} {'':<5} "
                f"{'✓':>5}"
            )
        else:
            print(
                f"{result.model_name:<40} "
                f"{'N/A':<15} {'N/A':<15} {'N/A':<15} {'✗':>5}"
            )
    
    print("=" * 100)
    
    # 显示最快的模型
    successful_results = [r for r in results if r.success]
    if successful_results:
        fastest = min(successful_results, key=lambda x: x.response_time)
        cheapest = min(successful_results, key=lambda x: x.cost)
        
        print(f"\n⚡ 最快模型: {fastest.model_name} ({fastest.response_time:.2f}s)")
        print(f"💰 最便宜模型: {cheapest.model_name} (¥{cheapest.cost:.6f})")
    
    print()


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("LLM 评估工具 - 演示脚本")
    print("=" * 60 + "\n")
    
    # 检查配置
    api_key = load_config()
    if not api_key:
        print("❌ 未找到 API Key")
        print("\n请执行以下步骤：")
        print("1. 访问 https://cloud.siliconflow.cn 获取 API Key")
        print("2. 在 config.json 中添加：")
        print('   {')
        print('     "api_key": "your_api_key_here"')
        print('   }')
        return
    
    print("请选择演示示例：")
    print("1. 单次评估")
    print("2. 批量评估")
    print("3. 导出结果")
    print("4. 模型对比")
    print("0. 运行所有示例")
    
    choice = input("\n请输入选项 (0-4): ").strip()
    
    print()
    
    if choice == '1':
        demo_single_evaluation()
    elif choice == '2':
        demo_batch_evaluation()
    elif choice == '3':
        demo_export_results()
    elif choice == '4':
        demo_model_comparison()
    elif choice == '0':
        demo_single_evaluation()
        print("\n")
        demo_batch_evaluation()
        print("\n")
        demo_export_results()
        print("\n")
        demo_model_comparison()
    else:
        print("❌ 无效选项")
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)
    print("\n提示: 运行 'streamlit run app.py' 启动 Web 界面")


if __name__ == "__main__":
    main()

