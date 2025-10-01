"""
使用示例 - 展示如何使用 auto_fetch_models 模块
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.auto_fetch_models import (
    fetch_models,
    get_models_by_type,
    get_models_by_capability,
    load_models,
    ModelsFetcher
)


def example_1_basic():
    """示例1：基础使用 - 获取所有模型"""
    print("=" * 60)
    print("示例1：获取所有模型")
    print("=" * 60)
    
    # 方法1：使用便捷函数（从config.json读取cookie）
    models = fetch_models()
    
    # 方法2：直接指定cookie
    # models = fetch_models(cookie="your_cookie_here")
    
    if models:
        print(f"✓ 获取到 {len(models)} 个模型\n")
        
        # 显示前3个
        for i, model in enumerate(models[:3], 1):
            print(f"[{i}] {model['model_name']}")
            print(f"    价格: ¥{model['price_input']}/M (输入)")
            print(f"    上下文: {model['context_length']}")
            print()


def example_2_filter_by_type():
    """示例2：按类型筛选"""
    print("=" * 60)
    print("示例2：获取文本模型")
    print("=" * 60)
    
    text_models = get_models_by_type('text')
    
    if text_models:
        print(f"✓ 找到 {len(text_models)} 个文本模型\n")
        
        # 按价格排序，取最便宜的5个
        sorted_by_price = sorted(
            text_models, 
            key=lambda x: float(x['price_input'] or 999)
        )
        
        print("最便宜的5个文本模型：")
        for i, model in enumerate(sorted_by_price[:5], 1):
            print(f"{i}. {model['model_name']}: ¥{model['price_input']}/M")
        print()


def example_3_filter_by_capability():
    """示例3：按能力筛选"""
    print("=" * 60)
    print("示例3：查找支持工具调用的模型")
    print("=" * 60)
    
    # 查找支持函数调用的模型
    tool_models = get_models_by_capability('function_call')
    
    if tool_models:
        print(f"✓ 找到 {len(tool_models)} 个支持工具调用的模型\n")
        
        for i, model in enumerate(tool_models[:5], 1):
            caps = ', '.join(model['capabilities'][:3]) if model['capabilities'] else '无'
            print(f"{i}. {model['model_name']}")
            print(f"   能力: {caps}")
        print()


def example_4_long_context():
    """示例4：查找长上下文模型"""
    print("=" * 60)
    print("示例4：查找上下文>100K的模型")
    print("=" * 60)
    
    models = fetch_models()
    
    if models:
        # 筛选长上下文
        long_context = [
            m for m in models 
            if m['context_length'] and m['context_length'] > 100000
        ]
        
        # 按上下文长度排序
        long_context.sort(key=lambda x: x['context_length'], reverse=True)
        
        print(f"✓ 找到 {len(long_context)} 个长上下文模型\n")
        
        for i, model in enumerate(long_context[:5], 1):
            ctx_k = model['context_length'] // 1000
            print(f"{i}. {model['model_name']}: {ctx_k}K")
        print()


def example_5_price_analysis():
    """示例5：价格分析"""
    print("=" * 60)
    print("示例5：价格分析")
    print("=" * 60)
    
    models = fetch_models()
    
    if models:
        # 只看文本模型
        text_models = [m for m in models if m['type'] == 'text']
        
        # 计算平均价格
        prices = [float(m['price_input']) for m in text_models if m['price_input']]
        avg_price = sum(prices) / len(prices) if prices else 0
        
        print(f"文本模型数量: {len(text_models)}")
        print(f"平均输入价格: ¥{avg_price:.4f}/M\n")
        
        # 价格分布
        cheap = [m for m in text_models if m['price_input'] and float(m['price_input']) < 1]
        medium = [m for m in text_models if m['price_input'] and 1 <= float(m['price_input']) < 5]
        expensive = [m for m in text_models if m['price_input'] and float(m['price_input']) >= 5]
        
        print("价格分布：")
        print(f"  便宜(<¥1/M): {len(cheap)}个")
        print(f"  中等(¥1-5/M): {len(medium)}个")
        print(f"  昂贵(≥¥5/M): {len(expensive)}个")
        print()


def example_6_export_csv():
    """示例6：导出为CSV"""
    print("=" * 60)
    print("示例6：导出为CSV")
    print("=" * 60)
    
    import csv
    
    models = fetch_models()
    
    if models:
        # 选择要导出的字段
        fields = ['model_name', 'manufacturer', 'price_input', 'price_output', 'context_length']
        
        with open('models_export.csv', 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            
            for model in models:
                writer.writerow({k: model.get(k, '') for k in fields})
        
        print(f"✓ 已导出 {len(models)} 个模型到 models_export.csv")
        print()


def example_7_advanced_class():
    """示例7：使用高级类接口"""
    print("=" * 60)
    print("示例7：使用ModelsFetcher类")
    print("=" * 60)
    
    # 创建实例
    fetcher = ModelsFetcher()
    
    # 设置cookie（支持多种格式）
    # 方式1: 完整Cookie字符串（推荐，直接粘贴）
    # fetcher.set_cookie("__SF_auth.session-token=xxx; other_cookie=yyy")
    
    # 方式2: 单个cookie
    # fetcher.set_cookie("__SF_auth.session-token=xxx")
    
    # 方式3: 只有token值
    # fetcher.set_cookie("xxx")
    
    # 获取数据（不保存文件）
    models = fetcher.fetch_models(save_to_file=False)
    
    if models:
        print(f"✓ 获取到 {len(models)} 个模型（未保存到文件）")
        
        # 可以进一步处理数据...
        print()


def example_8_recent_models():
    """示例8：查找最近30天发布的模型"""
    print("=" * 60)
    print("示例8：查找最近30天发布的模型")
    print("=" * 60)
    
    from datetime import datetime, timedelta
    
    models = fetch_models()
    
    if models:
        # 计算30天前的日期
        thirty_days_ago = datetime.now() - timedelta(days=30)
        
        # 筛选最近30天的模型
        recent_models = []
        for model in models:
            if model['publish_date']:
                try:
                    publish_date = datetime.strptime(model['publish_date'], '%Y-%m-%d')
                    if publish_date >= thirty_days_ago:
                        recent_models.append(model)
                except:
                    pass
        
        # 按发布日期排序（最新的在前）
        recent_models.sort(key=lambda x: x['publish_date'], reverse=True)
        
        print(f"✓ 找到 {len(recent_models)} 个最近30天发布的模型\n")
        
        if recent_models:
            print("最新发布的模型：")
            for i, model in enumerate(recent_models[:10], 1):
                print(f"{i}. {model['model_name']}")
                print(f"   发布日期: {model['publish_date']}")
                print(f"   类型: {model['type']}")
                if model['price_input']:
                    print(f"   价格: ¥{model['price_input']}/M")
                print()
        else:
            print("最近30天没有新模型发布")
        print()


def example_9_load_from_file():
    """示例9：从文件加载"""
    print("=" * 60)
    print("示例9：从文件加载数据")
    print("=" * 60)
    
    # 从之前保存的文件加载
    models = load_models('models_complete_info.json')
    
    if models:
        print(f"✓ 从文件加载了 {len(models)} 个模型")
        print("无需联网，直接使用本地数据")
        print()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("auto_fetch_models 使用示例")
    print("="*60 + "\n")
    
    # 运行所有示例
    try:
        example_1_basic()
        example_2_filter_by_type()
        example_3_filter_by_capability()
        example_4_long_context()
        example_5_price_analysis()
        example_6_export_csv()
        example_7_advanced_class()
        example_8_recent_models()
        example_9_load_from_file()
        
        print("=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[错误] {e}")
        print("\n提示：首次使用需要先运行 python auto_fetch_models.py 配置Cookie")

