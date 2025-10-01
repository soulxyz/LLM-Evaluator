"""
LLM 评估工具 - Streamlit Web 界面
提供交互式的多模型评估界面
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
from typing import List, Dict
import uuid

from core.llm_client import ChatMessage
from core.evaluator import (
    ModelEvaluator, 
    EvaluationTask, 
    EvaluationResult,
    load_models_info
)


# 页面配置
st.set_page_config(
    page_title="LLM 模型评估工具",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """初始化会话状态"""
    if 'evaluator' not in st.session_state:
        st.session_state.evaluator = None
    if 'models_info' not in st.session_state:
        st.session_state.models_info = []
    if 'evaluation_results' not in st.session_state:
        st.session_state.evaluation_results = []
    if 'api_key_configured' not in st.session_state:
        st.session_state.api_key_configured = False


def load_api_key() -> str:
    """从配置文件加载 API Key"""
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            return config.get('api_key', '')
    except:
        return ''


def save_api_key(api_key: str):
    """保存 API Key 到配置文件"""
    try:
        config = {}
        try:
            with open('config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
        except:
            pass
        
        config['api_key'] = api_key
        
        with open('config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"保存 API Key 失败: {e}")


def sidebar_config():
    """侧边栏配置"""
    with st.sidebar:
        st.title("系统配置")
        
        # API Key 配置
        st.subheader("1. API 配置")
        
        saved_api_key = load_api_key()
        api_key = st.text_input(
            "SiliconFlow API Key",
            value=saved_api_key,
            type="password",
            help="在 https://cloud.siliconflow.cn 获取 API Key"
        )
        
        if st.button("保存 API Key", use_container_width=True):
            if api_key:
                save_api_key(api_key)
                st.success("API Key 已保存")
                st.session_state.api_key_configured = True
            else:
                st.error("请输入有效的 API Key")
        
        # 加载模型信息
        st.subheader("2. 模型信息")
        
        if st.button("加载模型信息", use_container_width=True):
            with st.spinner("加载中..."):
                models_info = load_models_info()
                if models_info:
                    # 过滤掉已停用的模型（status == 'disable'）
                    active_models = [
                        m for m in models_info 
                        if m.get('status', 'enable') != 'disable'
                    ]
                    st.session_state.models_info = active_models
                    st.success(f"已加载 {len(active_models)} 个可用模型")
                else:
                    st.error("加载失败，请先运行 auto_fetch_models.py")
        
        if st.session_state.models_info:
            st.info(f"当前已加载 {len(st.session_state.models_info)} 个可用模型")
        
        # 初始化评估器
        st.subheader("3. 初始化评估器")
        
        if st.button("初始化评估器", use_container_width=True):
            if not api_key:
                st.error("请先配置 API Key")
            else:
                try:
                    st.session_state.evaluator = ModelEvaluator(
                        api_key=api_key,
                        models_info=st.session_state.models_info
                    )
                    st.success("评估器初始化成功")
                except Exception as e:
                    st.error(f"初始化失败: {e}")
        
        # 状态显示
        st.divider()
        st.subheader("系统状态")
        
        status_data = {
            "API 配置": "[已配置]" if api_key else "[未配置]",
            "模型信息": f"[已加载 {len(st.session_state.models_info)}]" if st.session_state.models_info else "[未加载]",
            "评估器": "[就绪]" if st.session_state.evaluator else "[未初始化]"
        }
        
        for key, value in status_data.items():
            st.text(f"{key}: {value}")


def main_page():
    """主页面"""
    st.markdown('<div class="main-header">LLM 模型评估工具</div>', unsafe_allow_html=True)
    
    if not st.session_state.evaluator:
        st.markdown("""
        <div class="info-box">
            <h3>欢迎使用 LLM 评估工具</h3>
            <p>请先在左侧边栏完成以下配置：</p>
            <ol>
                <li>输入并保存 SiliconFlow API Key</li>
                <li>加载模型信息</li>
                <li>初始化评估器</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # 创建标签页
    tab1, tab2, tab3 = st.tabs(["新建评估", "评估结果", "数据分析"])
    
    with tab1:
        new_evaluation_tab()
    
    with tab2:
        results_tab()
    
    with tab3:
        analysis_tab()


def new_evaluation_tab():
    """新建评估标签页"""
    st.header("📝 创建新的评估任务")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # 任务配置
        task_name = st.text_input(
            "任务名称",
            value=f"评估任务_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            help="为这次评估任务命名"
        )
        
        # 对话配置
        st.subheader("对话配置")
        
        # 系统提示词（可选）
        use_system_prompt = st.checkbox("使用系统提示词", value=False)
        system_prompt = ""
        if use_system_prompt:
            system_prompt = st.text_area(
                "系统提示词",
                value="你是一个有帮助的AI助手。",
                height=100
            )
        
        # 用户消息
        user_message = st.text_area(
            "用户消息",
            value="请用一句话介绍你自己。",
            height=150,
            help="输入要发送给模型的消息"
        )
        
        # 参数配置
        st.subheader("生成参数")
        
        col_temp, col_tokens = st.columns(2)
        
        with col_temp:
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=0.7,
                step=0.1,
                help="控制输出的随机性"
            )
        
        with col_tokens:
            use_max_tokens = st.checkbox("限制最大 tokens", value=False)
            max_tokens = None
            if use_max_tokens:
                max_tokens = st.number_input(
                    "最大 tokens",
                    min_value=1,
                    max_value=4096,
                    value=1024,
                    step=64
                )
    
    with col2:
        # 模型选择
        st.subheader("选择模型")
        
        if not st.session_state.models_info:
            st.warning("⚠️ 请先在侧边栏加载模型信息")
            return
        
        # 按类型筛选
        model_types = list(set([m.get('type', 'unknown') for m in st.session_state.models_info]))
        selected_type = st.selectbox("模型类型", ['全部'] + sorted(model_types))
        
        # 筛选模型
        if selected_type == '全部':
            filtered_models = st.session_state.models_info
        else:
            filtered_models = [m for m in st.session_state.models_info if m.get('type') == selected_type]
        
        # 文本模型筛选
        if selected_type == '全部' or selected_type == 'text':
            filtered_models = [m for m in filtered_models if m.get('type') == 'text']
        
        # 创建模型选择列表
        model_options = {}
        for model in filtered_models:
            model_name = model.get('model_name', '')
            if model_name:
                label = f"{model_name}"
                if model.get('price_input'):
                    label += f" (¥{model.get('price_input')}/M)"
                model_options[label] = model_name
        
        selected_models = st.multiselect(
            "选择要评估的模型",
            options=list(model_options.keys()),
            default=list(model_options.keys())[:3] if len(model_options) > 0 else [],
            help="选择一个或多个模型进行对比评估"
        )
        
        # 并行设置
        parallel = st.checkbox("并行执行", value=True, help="同时向多个模型发送请求")
        
        if parallel:
            max_workers = st.slider("并行数", min_value=1, max_value=10, value=5)
        else:
            max_workers = 1
    
    # 开始评估
    st.divider()
    
    if st.button("🚀 开始评估", type="primary", use_container_width=True):
        if not user_message:
            st.error("❌ 请输入用户消息")
            return
        
        if not selected_models:
            st.error("❌ 请至少选择一个模型")
            return
        
        # 构建消息
        messages = []
        if use_system_prompt and system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        messages.append(ChatMessage(role="user", content=user_message))
        
        # 创建任务
        task = EvaluationTask(
            task_id=str(uuid.uuid4()),
            name=task_name,
            messages=messages,
            models=[model_options[label] for label in selected_models],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # 执行评估
        with st.spinner("评估进行中..."):
            try:
                results = st.session_state.evaluator.evaluate(
                    task=task,
                    parallel=parallel,
                    max_workers=max_workers
                )
                
                st.session_state.evaluation_results.extend(results)
                
                st.success(f"✅ 评估完成！共评估了 {len(results)} 个模型")
                
                # 显示结果预览
                st.subheader("📊 评估结果预览")
                
                for result in results:
                    with st.expander(f"🤖 {result.model_name}", expanded=True):
                        if result.success:
                            st.markdown(f"**回复内容：**\n\n{result.response_content}")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("响应时间", f"{result.response_time:.2f}s")
                            col2.metric("输入 Tokens", result.prompt_tokens)
                            col3.metric("输出 Tokens", result.completion_tokens)
                            col4.metric("花费", f"¥{result.cost:.6f}")
                        else:
                            st.error(f"❌ 错误: {result.error}")
            
            except Exception as e:
                st.error(f"❌ 评估失败: {e}")


def results_tab():
    """评估结果标签页"""
    st.header("📊 评估结果")
    
    if not st.session_state.evaluation_results:
        st.info("💡 暂无评估结果，请先创建评估任务")
        return
    
    # 获取结果数据
    df = st.session_state.evaluator.get_results_df(st.session_state.evaluation_results)
    
    # 筛选器
    col1, col2, col3 = st.columns(3)
    
    with col1:
        task_names = df['task_name'].unique().tolist()
        selected_task = st.selectbox("任务筛选", ['全部'] + task_names)
    
    with col2:
        model_names = df['model_name'].unique().tolist()
        selected_model = st.selectbox("模型筛选", ['全部'] + model_names)
    
    with col3:
        success_filter = st.selectbox("状态筛选", ['全部', '成功', '失败'])
    
    # 应用筛选
    filtered_df = df.copy()
    
    if selected_task != '全部':
        filtered_df = filtered_df[filtered_df['task_name'] == selected_task]
    
    if selected_model != '全部':
        filtered_df = filtered_df[filtered_df['model_name'] == selected_model]
    
    if success_filter == '成功':
        filtered_df = filtered_df[filtered_df['success'] == True]
    elif success_filter == '失败':
        filtered_df = filtered_df[filtered_df['success'] == False]
    
    # 显示统计
    st.subheader("📈 统计概览")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("总评估次数", len(filtered_df))
    col2.metric("总花费", f"¥{filtered_df['cost'].sum():.6f}")
    col3.metric("平均响应时间", f"{filtered_df['response_time'].mean():.2f}s")
    col4.metric("成功率", f"{(filtered_df['success'].sum() / len(filtered_df) * 100):.1f}%")
    
    # 显示详细结果
    st.subheader("📋 详细结果")
    
    # 显示表格
    display_df = filtered_df[[
        'task_name', 'model_name', 'response_content', 
        'response_time', 'total_tokens', 'cost', 'success', 'timestamp'
    ]].copy()
    
    display_df['response_time'] = display_df['response_time'].apply(lambda x: f"{x:.2f}s")
    display_df['cost'] = display_df['cost'].apply(lambda x: f"¥{x:.6f}")
    
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )
    
    # 导出功能
    st.subheader("💾 导出结果")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("导出为 CSV", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            st.session_state.evaluator.export_to_csv(
                filename,
                st.session_state.evaluation_results
            )
            st.success(f"✅ 已导出到 {filename}")
    
    with col2:
        if st.button("导出为 JSON", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            st.session_state.evaluator.export_to_json(
                filename,
                st.session_state.evaluation_results
            )
            st.success(f"✅ 已导出到 {filename}")
    
    with col3:
        if st.button("导出为 Excel", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            try:
                st.session_state.evaluator.export_to_excel(
                    filename,
                    st.session_state.evaluation_results
                )
                st.success(f"✅ 已导出到 {filename}")
            except Exception as e:
                st.error(f"❌ 导出失败: {e}\n请确保已安装 openpyxl: pip install openpyxl")


def analysis_tab():
    """数据分析标签页"""
    st.header("📈 数据分析")
    
    if not st.session_state.evaluation_results:
        st.info("💡 暂无评估结果，请先创建评估任务")
        return
    
    df = st.session_state.evaluator.get_results_df(st.session_state.evaluation_results)
    
    # 成功的结果
    success_df = df[df['success'] == True]
    
    if len(success_df) == 0:
        st.warning("⚠️ 暂无成功的评估结果")
        return
    
    # 1. 响应时间对比
    st.subheader("⏱️ 响应时间对比")
    
    fig_time = px.bar(
        success_df.groupby('model_name')['response_time'].mean().reset_index(),
        x='model_name',
        y='response_time',
        title='各模型平均响应时间',
        labels={'model_name': '模型', 'response_time': '平均响应时间 (秒)'}
    )
    st.plotly_chart(fig_time, use_container_width=True)
    
    # 2. 成本对比
    st.subheader("💰 成本对比")
    
    fig_cost = px.bar(
        success_df.groupby('model_name')['cost'].sum().reset_index(),
        x='model_name',
        y='cost',
        title='各模型总成本',
        labels={'model_name': '模型', 'cost': '总成本 (¥)'}
    )
    st.plotly_chart(fig_cost, use_container_width=True)
    
    # 3. Token 使用量对比
    st.subheader("📊 Token 使用量对比")
    
    token_df = success_df.groupby('model_name')[['prompt_tokens', 'completion_tokens']].sum().reset_index()
    
    fig_tokens = go.Figure(data=[
        go.Bar(name='输入 Tokens', x=token_df['model_name'], y=token_df['prompt_tokens']),
        go.Bar(name='输出 Tokens', x=token_df['model_name'], y=token_df['completion_tokens'])
    ])
    
    fig_tokens.update_layout(
        title='各模型 Token 使用量',
        xaxis_title='模型',
        yaxis_title='Tokens',
        barmode='stack'
    )
    st.plotly_chart(fig_tokens, use_container_width=True)
    
    # 4. 综合性能评分
    st.subheader("🏆 综合性能评分")
    
    # 计算综合评分（响应时间越短越好，成本越低越好）
    model_stats = success_df.groupby('model_name').agg({
        'response_time': 'mean',
        'cost': 'mean',
        'total_tokens': 'mean'
    }).reset_index()
    
    # 归一化（0-1）
    if len(model_stats) > 1:
        model_stats['time_score'] = 1 - (model_stats['response_time'] - model_stats['response_time'].min()) / (model_stats['response_time'].max() - model_stats['response_time'].min() + 0.001)
        model_stats['cost_score'] = 1 - (model_stats['cost'] - model_stats['cost'].min()) / (model_stats['cost'].max() - model_stats['cost'].min() + 0.001)
        model_stats['综合评分'] = (model_stats['time_score'] * 0.5 + model_stats['cost_score'] * 0.5) * 100
    else:
        model_stats['综合评分'] = 100
    
    fig_score = px.bar(
        model_stats,
        x='model_name',
        y='综合评分',
        title='综合性能评分 (速度50% + 成本50%)',
        labels={'model_name': '模型', '综合评分': '评分'}
    )
    st.plotly_chart(fig_score, use_container_width=True)
    
    # 统计摘要
    st.subheader("📋 统计摘要")
    
    stats = st.session_state.evaluator.get_summary_stats(st.session_state.evaluation_results)
    
    st.json(stats)


def main():
    """主函数"""
    initialize_session_state()
    sidebar_config()
    main_page()


if __name__ == "__main__":
    main()

