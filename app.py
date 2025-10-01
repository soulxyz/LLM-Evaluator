"""
LLM 评估工具 - 高级版 Streamlit Web 界面
完整支持 LLM、VLM、流式输出、工具调用等所有功能
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
from typing import List, Dict
import uuid
import time

from core.llm_client import ChatMessage, MessageContent
from core.evaluator import (
    ModelEvaluator, 
    EvaluationTask, 
    EvaluationResult,
    load_models_info
)
from core.model_capabilities import (
    supports_thinking, 
    supports_min_p, 
    get_supported_models_for_feature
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
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    .error-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    .stExpander {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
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


def load_cookie() -> str:
    """从配置文件加载 Cookie"""
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
            cookies = config.get('cookies', {})
            return cookies.get('__SF_auth.session-token', '')
    except:
        return ''


def save_cookie(cookie: str):
    """保存 Cookie 到配置文件"""
    try:
        config = {}
        try:
            with open('config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
        except:
            pass
        
        # 确保cookies字段存在
        if 'cookies' not in config:
            config['cookies'] = {}
        
        # 保存cookie（支持直接输入token或完整cookie字符串）
        cookie = cookie.strip()
        if cookie.startswith('__SF_auth.session-token='):
            # 完整的cookie字符串
            token = cookie.split('=', 1)[1]
        else:
            # 直接输入的token
            token = cookie
        
        config['cookies']['__SF_auth.session-token'] = token
        
        with open('config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"保存 Cookie 失败: {e}")


def compress_image(image_bytes, quality: int = 85, format: str = "webp", max_size: tuple = None):
    """
    压缩图片并转换为base64
    
    Args:
        image_bytes: 图片字节数据
        quality: 压缩质量 (1-100)
        format: 输出格式 (webp, jpeg, png)
        max_size: 最大尺寸 (width, height)，None表示不调整
    
    Returns:
        base64编码的图片字符串
    """
    from PIL import Image
    import io
    import base64
    
    # 打开图片
    img = Image.open(io.BytesIO(image_bytes))
    
    # 转换为RGB（某些格式需要）
    if img.mode in ('RGBA', 'LA', 'P'):
        # 创建白色背景
        background = Image.new('RGB', img.size, (255, 255, 255))
        if img.mode == 'P':
            img = img.convert('RGBA')
        background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
        img = background
    elif img.mode != 'RGB':
        img = img.convert('RGB')
    
    # 调整尺寸
    if max_size:
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
    
    # 压缩并保存到内存
    output = io.BytesIO()
    save_kwargs = {'format': format.upper()}
    
    if format.lower() in ['jpeg', 'webp']:
        save_kwargs['quality'] = quality
        save_kwargs['optimize'] = True
    elif format.lower() == 'png':
        save_kwargs['optimize'] = True
        save_kwargs['compress_level'] = 9
    
    img.save(output, **save_kwargs)
    
    # 转换为base64
    output.seek(0)
    img_base64 = base64.b64encode(output.getvalue()).decode('utf-8')
    
    # 返回带格式前缀的base64
    mime_type = {
        'jpeg': 'image/jpeg',
        'webp': 'image/webp',
        'png': 'image/png'
    }.get(format.lower(), 'image/jpeg')
    
    return f"data:{mime_type};base64,{img_base64}", len(output.getvalue())


def get_cost_tooltip(model_name: str = None, prompt_tokens: int = 0, completion_tokens: int = 0, cost: float = 0) -> str:
    """
    生成成本计算的Tooltip说明
    
    Args:
        model_name: 模型名称
        prompt_tokens: 输入tokens数
        completion_tokens: 输出tokens数
        cost: 计算出的成本
    
    Returns:
        成本计算说明文本
    """
    if not model_name or not st.session_state.evaluator:
        return "成本 = (输入tokens × 输入价格 + 输出tokens × 输出价格) / 1,000,000\n\n单位: ¥/M Tokens"
    
    # 获取价格信息
    prices = st.session_state.evaluator.model_prices.get(model_name, {})
    price_input = prices.get('price_input', 0)
    price_output = prices.get('price_output', 0)
    
    # 判断是否为VLM模型
    is_vlm = any(
        m.get('model_name') == model_name and m.get('vlm_support')
        for m in st.session_state.models_info
    )
    
    # 构建说明文本
    tooltip = f"""**成本计算说明**

📊 **计费公式：**
成本 = (输入tokens × 输入价格 + 输出tokens × 输出价格) / 1,000,000

📝 **本次计算：**
• 输入tokens: {prompt_tokens:,}
• 输出tokens: {completion_tokens:,}
• 输入价格: ¥{price_input}/M Tokens
• 输出价格: ¥{price_output}/M Tokens

💰 **详细计算：**
({prompt_tokens:,} × {price_input} + {completion_tokens:,} × {price_output}) / 1,000,000
= ¥{cost:.6f}
"""
    
    if is_vlm:
        tooltip += """
🖼️ **VLM模型说明：**
• 图片会被API自动转换为tokens
• 转换后的tokens已计入"输入tokens"
• 不需要单独计算图片成本
"""
    
    tooltip += """
📚 **参考文档：**
• [计费说明](https://docs.siliconflow.cn/cn/userguide/capabilities/text-generation)
• [VLM计费](https://docs.siliconflow.cn/cn/userguide/capabilities/vision)
"""
    
    return tooltip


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
                st.rerun()  # 重新运行以触发自动初始化
            else:
                st.error("请输入有效的 API Key")
        
        # Cookie 配置（用于获取模型信息）
        with st.expander("⚙️ 高级配置（可选）", expanded=False):
            st.markdown("""
            **Cookie配置说明：**
            
            获取最新模型信息时需要Cookie，请按以下步骤获取：
            
            1. 访问 https://cloud.siliconflow.cn
            2. 登录您的账号
            3. 按F12打开开发者工具
            4. 切换到 "应用程序" 或 "Application" 标签
            5. 左侧选择 "Cookie" → "https://cloud.siliconflow.cn"
            6. 找到 `__SF_auth.session-token` 
            7. 复制其 "值" 并粘贴到下方
            
            💡 提示：Cookie有效期约7-30天，过期后需重新获取
            """)
            
            saved_cookie = load_cookie()
            cookie_value = st.text_input(
                "Session Token",
                value=saved_cookie,
                type="password",
                placeholder="粘贴 __SF_auth.session-token 的值",
                help="从浏览器Cookie中获取（参考上方说明）"
            )
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("保存 Cookie", use_container_width=True):
                    if cookie_value:
                        save_cookie(cookie_value)
                        st.success("✓ Cookie 已保存")
                    else:
                        st.error("请输入 Cookie")
            
            with col2:
                if st.button("清除 Cookie", use_container_width=True):
                    save_cookie("")
                    st.success("✓ Cookie 已清除")
                    st.rerun()
        
        # 自动加载模型信息（如果未加载且文件存在）
        if not st.session_state.models_info:
            models_info = load_models_info()
            if models_info:
                # 过滤掉已停用的模型（status == 'disable'）
                active_models = [
                    m for m in models_info 
                    if m.get('status', 'enable') != 'disable'
                ]
                st.session_state.models_info = active_models
        
        # 自动初始化评估器（如果API key存在且模型信息已加载）
        if api_key and st.session_state.models_info and not st.session_state.evaluator:
            try:
                st.session_state.evaluator = ModelEvaluator(
                    api_key=api_key,
                    models_info=st.session_state.models_info
                )
            except Exception as e:
                pass  # 静默失败，让用户在需要时看到错误
        
        # 模型信息管理
        st.subheader("2. 模型信息")
        
        if st.session_state.models_info:
            # 统计各类型模型数量
            embedding_count = len([m for m in st.session_state.models_info if m.get('sub_type') == 'embedding'])
            chat_count = len([m for m in st.session_state.models_info if m.get('sub_type') != 'embedding'])
            
            st.success(f"✓ 已加载 {len(st.session_state.models_info)} 个可用模型")
            st.info(f"💬 对话模型: {chat_count} 个 | 🔢 Embedding: {embedding_count} 个")
            
            # 重新获取最新模型信息按钮
            if st.button("🔄 重新获取最新模型信息", use_container_width=True, help="从SiliconFlow API获取最新模型列表和价格"):
                with st.spinner("正在获取最新模型信息..."):
                    try:
                        from core.auto_fetch_models import ModelsFetcher
                        
                        # 获取cookie
                        saved_cookie = load_cookie()
                        
                        if not saved_cookie:
                            st.error("⚠️ 未配置 Cookie")
                            st.info("💡 请在上方 '⚙️ 高级配置' 中配置 Session Token")
                        else:
                            fetcher = ModelsFetcher(cookie=saved_cookie)
                            models_data = fetcher.fetch_models()
                            
                            if models_data:
                                # 保存到文件
                                import json
                                with open('data/models_complete_info.json', 'w', encoding='utf-8') as f:
                                    json.dump(models_data, f, indent=2, ensure_ascii=False)
                                
                                # 重新加载
                                active_models = [
                                    m for m in models_data 
                                    if m.get('status', 'enable') != 'disable'
                                ]
                                st.session_state.models_info = active_models
                                
                                # 重新初始化评估器
                                if api_key:
                                    st.session_state.evaluator = ModelEvaluator(
                                        api_key=api_key,
                                        models_info=active_models
                                    )
                                
                                st.success(f"✓ 成功获取 {len(models_data)} 个模型信息")
                                st.rerun()
                            else:
                                st.error("❌ 获取模型信息失败")
                                st.warning("""
                                **可能的原因：**
                                - Cookie 已过期或无效
                                - 网络连接问题
                                - SiliconFlow API 暂时不可用
                                
                                **解决方法：**
                                1. 打开上方 '⚙️ 高级配置'
                                2. 重新获取并保存最新的 Cookie
                                3. 再次点击 '🔄 重新获取最新模型信息'
                                """)
                    except Exception as e:
                        error_msg = str(e)
                        st.error(f"❌ 获取失败: {error_msg}")
                        
                        if "Cookie" in error_msg or "401" in error_msg or "403" in error_msg:
                            st.warning("""
                            **Cookie 相关错误**
                            
                            请按以下步骤重新获取 Cookie：
                            1. 打开上方 '⚙️ 高级配置'
                            2. 按照说明从浏览器获取最新 Cookie
                            3. 保存后重试
                            """)
        else:
            st.warning("⚠️ 模型信息未加载")
            st.info("首次使用请点击下方按钮获取模型信息")
            
            # 首次获取模型信息
            if st.button("📥 获取模型信息", use_container_width=True):
                with st.spinner("正在获取模型信息..."):
                    try:
                        from core.auto_fetch_models import ModelsFetcher
                        
                        # 获取cookie
                        saved_cookie = load_cookie()
                        
                        if not saved_cookie:
                            st.error("⚠️ 未配置 Cookie")
                            st.info("💡 请在上方 '⚙️ 高级配置' 中配置 Session Token")
                        else:
                            fetcher = ModelsFetcher(cookie=saved_cookie)
                            models_data = fetcher.fetch_models()
                            
                            if models_data:
                                # 保存到文件
                                import json
                                import os
                                os.makedirs('data', exist_ok=True)
                                with open('data/models_complete_info.json', 'w', encoding='utf-8') as f:
                                    json.dump(models_data, f, indent=2, ensure_ascii=False)
                                
                                # 加载到session
                                active_models = [
                                    m for m in models_data 
                                    if m.get('status', 'enable') != 'disable'
                                ]
                                st.session_state.models_info = active_models
                                
                                st.success(f"✓ 成功获取 {len(models_data)} 个模型信息")
                                st.rerun()
                            else:
                                st.error("❌ 获取模型信息失败")
                                st.warning("""
                                **可能的原因：**
                                - Cookie 已过期或无效
                                - 网络连接问题
                                - SiliconFlow API 暂时不可用
                                
                                **解决方法：**
                                1. 打开上方 '⚙️ 高级配置'
                                2. 重新获取并保存最新的 Cookie
                                3. 再次点击 '📥 获取模型信息'
                                """)
                    except Exception as e:
                        error_msg = str(e)
                        st.error(f"❌ 获取失败: {error_msg}")
                        
                        if "Cookie" in error_msg or "401" in error_msg or "403" in error_msg:
                            st.warning("""
                            **Cookie 相关错误**
                            
                            请按以下步骤重新获取 Cookie：
                            1. 打开上方 '⚙️ 高级配置'
                            2. 按照说明从浏览器获取最新 Cookie
                            3. 保存后重试
                            """)
        
        # 状态显示
        st.divider()
        st.subheader("系统状态")
        
        status_data = {
            "API 配置": "✓ 已配置" if api_key else "✗ 未配置",
            "模型信息": f"✓ 已加载 {len(st.session_state.models_info)} 个" if st.session_state.models_info else "✗ 未加载",
            "评估器": "✓ 就绪" if st.session_state.evaluator else "✗ 未初始化"
        }
        
        for key, value in status_data.items():
            if "✓" in value:
                st.success(f"{key}: {value}")
            else:
                st.error(f"{key}: {value}")


def new_evaluation_tab():
    """新建评估标签页（增强版）"""
    
    # 任务类型选择
    task_type = st.radio(
        "任务类型",
        ["文本对话 (LLM)", "视觉对话 (VLM)", "工具调用"],
        horizontal=True
    )
    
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
        
        # 根据任务类型显示不同的输入
        if task_type == "文本对话 (LLM)":
            user_message = st.text_area(
                "用户消息",
                value="请用一句话介绍你自己。",
                height=150,
                help="输入要发送给模型的消息"
            )
            messages = []
            if use_system_prompt and system_prompt:
                messages.append(ChatMessage(role="system", content=system_prompt))
            messages.append(ChatMessage(role="user", content=user_message))
        
        elif task_type == "视觉对话 (VLM)":
            st.info("🖼️ VLM 模型可以理解图片内容")
            
            # 图片来源选择
            image_source = st.radio(
                "图片来源",
                ["URL地址", "上传图片"],
                horizontal=True
            )
            
            image_url = None
            uploaded_file = None
            original_image_bytes = None
            
            if image_source == "URL地址":
                image_url = st.text_input(
                    "图片 URL",
                    value="https://example.com/image.jpg",
                    help="输入图片的 URL 地址"
                )
            else:
                uploaded_file = st.file_uploader(
                    "选择图片文件",
                    type=['png', 'jpg', 'jpeg', 'webp', 'bmp'],
                    help="支持 PNG、JPG、JPEG、WebP、BMP 格式"
                )
                
                if uploaded_file:
                    original_image_bytes = uploaded_file.read()
                    st.success(f"✓ 已上传: {uploaded_file.name} ({len(original_image_bytes)/1024:.1f} KB)")
                    
                    # 显示原始图片
                    with st.expander("预览原始图片", expanded=False):
                        st.image(original_image_bytes, caption="原始图片")
            
            # 批量压缩测试选项
            enable_batch_compression = st.checkbox(
                "🔄 启用批量压缩测试",
                value=False,
                help="测试不同压缩参数对VLM识别效果的影响"
            )
            
            if enable_batch_compression and uploaded_file:
                st.info("💡 将使用不同压缩参数创建多个测试任务，评估压缩对模型效果的影响")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    compression_format = st.selectbox(
                        "压缩格式",
                        ["webp", "jpeg", "png"],
                        help="WebP通常压缩率最高，JPEG次之"
                    )
                    
                    quality_start = st.slider(
                        "起始质量",
                        min_value=10,
                        max_value=100,
                        value=30,
                        step=10,
                        help="压缩质量起始值（越低文件越小）"
                    )
                
                with col2:
                    quality_step = st.slider(
                        "质量间隔",
                        min_value=10,
                        max_value=50,
                        value=20,
                        step=10,
                        help="每次测试增加的质量值"
                    )
                    
                    quality_end = st.slider(
                        "结束质量",
                        min_value=10,
                        max_value=100,
                        value=90,
                        step=10,
                        help="压缩质量结束值"
                    )
                
                # 显示将要测试的质量级别
                quality_levels = list(range(quality_start, quality_end + 1, quality_step))
                st.info(f"📊 将测试 {len(quality_levels)} 个质量级别: {quality_levels}")
                
            elif not enable_batch_compression and uploaded_file:
                # 单次压缩设置
                st.subheader("图片压缩设置")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    compression_format = st.selectbox(
                        "压缩格式",
                        ["webp", "jpeg", "png"],
                        help="WebP通常压缩率最高"
                    )
                
                with col2:
                    compression_quality = st.slider(
                        "压缩质量",
                        min_value=1,
                        max_value=100,
                        value=85,
                        help="质量越高文件越大，但图片越清晰"
                    )
                
                with col3:
                    enable_resize = st.checkbox("调整尺寸", value=False)
                    if enable_resize:
                        max_width = st.number_input("最大宽度", min_value=100, max_value=4096, value=1024)
                        max_height = st.number_input("最大高度", min_value=100, max_value=4096, value=1024)
                
                # 预览压缩效果
                if st.button("预览压缩效果"):
                    with st.spinner("处理中..."):
                        max_size = (max_width, max_height) if enable_resize else None
                        compressed_data, compressed_size = compress_image(
                            original_image_bytes,
                            quality=compression_quality,
                            format=compression_format,
                            max_size=max_size
                        )
                        
                        compression_ratio = (1 - compressed_size / len(original_image_bytes)) * 100
                        
                        st.success(f"✓ 压缩完成")
                        col_a, col_b = st.columns(2)
                        col_a.metric("原始大小", f"{len(original_image_bytes)/1024:.1f} KB")
                        col_b.metric("压缩后", f"{compressed_size/1024:.1f} KB", f"-{compression_ratio:.1f}%")
                        
                        # 显示压缩后的图片（从base64解码）
                        import base64
                        import io
                        from PIL import Image
                        img_data = compressed_data.split(',')[1]
                        img_bytes = base64.b64decode(img_data)
                        with st.expander("预览压缩后图片", expanded=True):
                            st.image(img_bytes, caption=f"压缩后 ({compression_format.upper()}, 质量{compression_quality})")
            
            vlm_question = st.text_area(
                "关于图片的问题",
                value="请详细描述这张图片的内容。",
                height=100
            )
            
            messages = []
            if use_system_prompt and system_prompt:
                messages.append(ChatMessage(role="system", content=system_prompt))
            
            # 构建 VLM 消息
            # 注意：batch模式下会在评估时构建多个任务
            if image_source == "URL地址":
                vlm_content = [
                    MessageContent(type="text", text=vlm_question),
                    MessageContent(type="image_url", image_url={"url": image_url})
                ]
                messages.append(ChatMessage(role="user", content=vlm_content))
            elif uploaded_file and not enable_batch_compression:
                # 单次压缩模式
                max_size = (max_width, max_height) if enable_resize else None
                compressed_data, compressed_size = compress_image(
                    original_image_bytes,
                    quality=compression_quality if 'compression_quality' in locals() else 85,
                    format=compression_format if 'compression_format' in locals() else 'webp',
                    max_size=max_size if 'max_size' in locals() else None
                )
                
                vlm_content = [
                    MessageContent(type="text", text=vlm_question),
                    MessageContent(type="image_url", image_url={"url": compressed_data})
                ]
                messages.append(ChatMessage(role="user", content=vlm_content))
        
        else:  # 工具调用
            st.info("工具调用允许模型调用外部函数")
            
            user_message = st.text_area(
                "用户消息",
                value="现在北京几点了？",
                height=100
            )
            
            # 工具定义示例
            tool_example = {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "获取指定城市的当前时间",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "城市名称，如：北京、上海"
                            }
                        },
                        "required": ["city"]
                    }
                }
            }
            
            tools_json = st.text_area(
                "工具定义 (JSON)",
                value=json.dumps([tool_example], indent=2, ensure_ascii=False),
                height=200,
                help="定义模型可以调用的函数"
            )
            
            try:
                tools = json.loads(tools_json)
            except:
                tools = None
                st.error("工具定义 JSON 格式错误")
            
            messages = []
            if use_system_prompt and system_prompt:
                messages.append(ChatMessage(role="system", content=system_prompt))
            messages.append(ChatMessage(role="user", content=user_message))
        
        # 基础参数
        st.subheader("生成参数")
        
        with st.expander("基础参数", expanded=True):
            col_temp, col_tokens = st.columns(2)
            
            with col_temp:
                temperature = st.slider(
                    "Temperature",
                    min_value=0.0,
                    max_value=2.0,
                    value=0.7,
                    step=0.1,
                    help="控制输出的随机性，0=确定性，2=最随机"
                )
            
            with col_tokens:
                use_max_tokens = st.checkbox("限制最大 tokens", value=False)
                max_tokens = None
                if use_max_tokens:
                    max_tokens = st.number_input(
                        "最大 tokens",
                        min_value=1,
                        max_value=8192,
                        value=1024,
                        step=64
                    )
        
        # 高级参数
        with st.expander("高级参数"):
            col1_adv, col2_adv = st.columns(2)
            
            with col1_adv:
                use_top_p = st.checkbox("使用 Top P")
                top_p = st.slider("Top P", 0.0, 1.0, 0.9, 0.05) if use_top_p else None
                
                use_top_k = st.checkbox("使用 Top K")
                top_k = st.number_input("Top K", 1, 100, 50) if use_top_k else None
                
                use_freq_penalty = st.checkbox("使用频率惩罚")
                freq_penalty = st.slider("Frequency Penalty", 0.0, 2.0, 0.5, 0.1) if use_freq_penalty else None
            
            with col2_adv:
                use_stop = st.checkbox("设置停止序列")
                stop = st.text_input("停止序列 (逗号分隔)", "").split(',') if use_stop else None
                if stop:
                    stop = [s.strip() for s in stop if s.strip()]
                
                use_min_p = st.checkbox("使用 Min P (仅Qwen3系列)")
                if use_min_p:
                    min_p = st.slider("Min P", 0.0, 1.0, 0.05, 0.01)
                    st.caption("📌 仅适用于 Qwen3 系列模型")
                else:
                    min_p = None
        
        # Reasoning 模型参数
        with st.expander("Reasoning 模型参数"):
            st.info("💡 **支持思考模式的模型：** Qwen3系列、DeepSeek-V3.1系列、Hunyuan-A13B、GLM-4.5V 等")
            
            use_thinking = st.checkbox(
                "启用思考模式", 
                value=False, 
                help="仅支持特定推理模型。系统会自动过滤不支持的模型。"
            )
            # 关键：未勾选时传 None，勾选时传 True
            enable_thinking = True if use_thinking else None
            
            if use_thinking:
                thinking_budget = st.slider(
                    "思考预算 (tokens)",
                    min_value=128,
                    max_value=8192,
                    value=2048,
                    step=128,
                    help="推理过程最大token数（128-32768）"
                )
                
                st.caption("⚠️ 注意：不支持thinking的模型将自动忽略此参数")
            else:
                thinking_budget = None
        
        # JSON 模式
        with st.expander("JSON 模式"):
            use_json_mode = st.checkbox("启用 JSON 模式", value=False)
            response_format = {"type": "json_object"} if use_json_mode else None
        
        # 流式输出
        with st.expander("流式输出"):
            use_stream = st.checkbox("启用流式输出", value=False, help="实时显示模型生成内容")
    
    with col2:
        # 模型选择
        st.subheader("选择模型")
        
        if not st.session_state.models_info:
            st.warning("请先在侧边栏加载模型信息")
            return
        
        # 按类型筛选
        if task_type == "视觉对话 (VLM)":
            # 筛选支持 VLM 的模型，排除 Embedding 模型
            filtered_models = [
                m for m in st.session_state.models_info 
                if m.get('vlm_support') and m.get('sub_type') != 'embedding'
            ]
            type_label = "VLM 模型"
        else:
            # 获取非 Embedding 的模型类型列表
            non_embedding_models = [
                m for m in st.session_state.models_info 
                if m.get('sub_type') != 'embedding'
            ]
            model_types = list(set([m.get('type', 'unknown') for m in non_embedding_models]))
            selected_type = st.selectbox("模型类型", ['全部'] + sorted(model_types))
            
            if selected_type == '全部':
                # 只显示文本类型且非 Embedding 的模型
                filtered_models = [
                    m for m in st.session_state.models_info 
                    if m.get('type') == 'text' and m.get('sub_type') != 'embedding'
                ]
            else:
                # 筛选指定类型且非 Embedding 的模型
                filtered_models = [
                    m for m in st.session_state.models_info 
                    if m.get('type') == selected_type and m.get('sub_type') != 'embedding'
                ]
            
            type_label = selected_type
        
        # 排序选项
        sort_by = st.selectbox(
            "排序方式",
            ["发布日期（新到旧）", "模型名称", "价格（低到高）", "价格（高到低）", "上下文长度", "模型大小"]
        )
        
        if sort_by == "发布日期（新到旧）":
            # 按发布日期排序，日期为空的放在最后
            filtered_models = sorted(
                filtered_models, 
                key=lambda x: x.get('publish_date', '1970-01-01') or '1970-01-01',
                reverse=True
            )
        elif sort_by == "价格（低到高）":
            filtered_models = sorted(filtered_models, key=lambda x: float(x.get('price_input', 999) or 999))
        elif sort_by == "价格（高到低）":
            filtered_models = sorted(filtered_models, key=lambda x: float(x.get('price_input', 0) or 0), reverse=True)
        elif sort_by == "上下文长度":
            filtered_models = sorted(filtered_models, key=lambda x: x.get('context_length', 0) or 0, reverse=True)
        elif sort_by == "模型大小":
            filtered_models = sorted(filtered_models, key=lambda x: x.get('model_size', 0) or 0, reverse=True)
        else:
            filtered_models = sorted(filtered_models, key=lambda x: x.get('model_name', ''))
        
        # 能力筛选
        capability_filter = st.multiselect(
            "能力筛选（可选）",
            ["工具调用", "JSON模式", "长上下文(>100K)"],
            default=[]
        )
        
        if "工具调用" in capability_filter:
            filtered_models = [m for m in filtered_models if m.get('function_call_support')]
        if "JSON模式" in capability_filter:
            filtered_models = [m for m in filtered_models if m.get('json_mode_support')]
        if "长上下文(>100K)" in capability_filter:
            filtered_models = [m for m in filtered_models if (m.get('context_length', 0) or 0) > 100000]
        
        # 创建模型选择列表
        model_options = {}
        for model in filtered_models[:50]:  # 限制显示前50个
            model_name = model.get('model_name', '')
            if model_name:
                label = f"{model_name}"
                price = model.get('price_input')
                if price:
                    label += f" (¥{price}/M)"
                else:
                    label += " (免费)"
                
                # 添加标签
                tags = []
                if model.get('vlm_support'):
                    tags.append("VLM")
                if model.get('function_call_support'):
                    tags.append("Tools")
                if (model.get('context_length', 0) or 0) > 100000:
                    tags.append(f"{(model.get('context_length', 0) or 0)//1000}K")
                
                if tags:
                    label += f" [{', '.join(tags)}]"
                
                model_options[label] = model_name
        
        selected_models = st.multiselect(
            f"选择要评估的模型 (共{len(model_options)}个)",
            options=list(model_options.keys()),
            default=list(model_options.keys())[:min(3, len(model_options))],
            help="选择一个或多个模型进行对比评估"
        )
        
        # 并行设置
        parallel = st.checkbox("并行执行", value=True, help="同时向多个模型发送请求", disabled=use_stream)
        
        if parallel and not use_stream:
            max_workers = st.slider("并行数", min_value=1, max_value=10, value=5)
        else:
            max_workers = 1
    
    # 开始评估
    st.divider()
    
    if st.button("开始评估", type="primary", use_container_width=True):
        if not selected_models:
            st.error("请至少选择一个模型")
            return
        
        # 批量压缩测试模式
        if task_type == "视觉对话 (VLM)" and enable_batch_compression and uploaded_file:
            st.subheader("🔄 批量压缩测试")
            st.info(f"将测试 {len(quality_levels)} 个质量级别，每个级别评估 {len(selected_models)} 个模型")
            
            all_batch_results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_tasks = len(quality_levels) * len(selected_models)
            completed_tasks = 0
            
            for quality in quality_levels:
                status_text.text(f"正在评估质量级别 {quality}...")
                
                # 压缩图片
                compressed_data, compressed_size = compress_image(
                    original_image_bytes,
                    quality=quality,
                    format=compression_format
                )
                
                compression_ratio = (1 - compressed_size / len(original_image_bytes)) * 100
                
                # 构建消息
                batch_messages = []
                if use_system_prompt and system_prompt:
                    batch_messages.append(ChatMessage(role="system", content=system_prompt))
                
                vlm_content = [
                    MessageContent(type="text", text=vlm_question),
                    MessageContent(type="image_url", image_url={"url": compressed_data})
                ]
                batch_messages.append(ChatMessage(role="user", content=vlm_content))
                
                # 为这个质量级别创建任务
                batch_task = EvaluationTask(
                    task_id=str(uuid.uuid4()),
                    name=f"{task_name}_Q{quality}_{compression_format}",
                    messages=batch_messages,
                    models=[model_options[label] for label in selected_models],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,  # 批量模式不使用流式
                    top_p=top_p,
                    top_k=top_k,
                    frequency_penalty=freq_penalty,
                    stop=stop,
                    enable_thinking=enable_thinking,
                    thinking_budget=thinking_budget,
                    min_p=min_p,
                    response_format=response_format,
                    task_type="vlm"
                )
                
                # 执行评估
                batch_results = st.session_state.evaluator.evaluate(
                    task=batch_task,
                    parallel=parallel,
                    max_workers=max_workers
                )
                
                # 为每个结果添加压缩信息
                for result in batch_results:
                    result.task_name = f"Q{quality}_{compression_format} ({compressed_size/1024:.1f}KB, -{compression_ratio:.1f}%)"
                
                all_batch_results.extend(batch_results)
                completed_tasks += len(batch_results)
                progress_bar.progress(completed_tasks / total_tasks)
            
            progress_bar.empty()
            status_text.empty()
            
            # 保存结果
            st.session_state.evaluation_results.extend(all_batch_results)
            
            st.success(f"✅ 批量测试完成！共完成 {len(all_batch_results)} 次评估")
            
            # 显示压缩对比摘要
            st.subheader("📊 压缩质量对比")
            
            # 按质量级别分组
            for quality in quality_levels:
                with st.expander(f"质量级别 {quality} ({compression_format.upper()})", expanded=False):
                    quality_results = [r for r in all_batch_results if f"Q{quality}_" in r.task_name]
                    
                    if quality_results:
                        col1, col2, col3, col4 = st.columns(4)
                        avg_tokens = sum(r.prompt_tokens for r in quality_results) / len(quality_results)
                        avg_cost = sum(r.cost for r in quality_results) / len(quality_results)
                        avg_time = sum(r.response_time for r in quality_results) / len(quality_results)
                        success_count = sum(1 for r in quality_results if r.success)
                        
                        col1.metric("平均输入Tokens", f"{avg_tokens:.0f}")
                        col2.metric("平均成本", f"¥{avg_cost:.6f}")
                        col3.metric("平均响应时间", f"{avg_time:.2f}s")
                        col4.metric("成功率", f"{success_count}/{len(quality_results)}")
                        
                        # 显示各模型的响应
                        for result in quality_results:
                            st.markdown(f"**{result.model_name}**: {result.response_content[:200]}...")
            
            return  # 批量模式完成后返回
        
        # 常规模式（单次评估）
        if not messages:
            st.error("请配置对话内容")
            return
        
        # 创建任务
        task = EvaluationTask(
            task_id=str(uuid.uuid4()),
            name=task_name,
            messages=messages,
            models=[model_options[label] for label in selected_models],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=use_stream,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=freq_penalty,
            stop=stop,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            min_p=min_p,
            response_format=response_format,
            tools=tools if task_type == "工具调用" else None,
            task_type="vlm" if task_type == "视觉对话 (VLM)" else "text"
        )
        
        # 执行评估
        if use_stream:
            # 流式输出
            st.subheader("流式评估结果")
            
            stream_results = []
            
            # 提取用户提示词
            user_messages = [msg for msg in task.messages if msg.role == "user"]
            prompt = str(user_messages[-1].content) if user_messages else ""
            
            for model in task.models:
                with st.expander(f"模型: {model}", expanded=True):
                    # 显示推理内容（如果有）
                    reasoning_placeholder = st.empty()
                    # 显示主要输出
                    output_placeholder = st.empty()
                    
                    full_output = []
                    reasoning_output = []
                    error_msg = None
                    start_time = time.time()
                    
                    # 构建实际使用的参数（用于显示）
                    actual_params = {
                        "temperature": temperature,
                    }
                    if max_tokens: actual_params["max_tokens"] = max_tokens
                    if top_p: actual_params["top_p"] = top_p
                    if top_k: actual_params["top_k"] = top_k
                    if freq_penalty: actual_params["frequency_penalty"] = freq_penalty
                    if stop: actual_params["stop"] = stop
                    if enable_thinking: actual_params["enable_thinking"] = enable_thinking
                    if thinking_budget: actual_params["thinking_budget"] = thinking_budget
                    if min_p: actual_params["min_p"] = min_p
                    if response_format: actual_params["response_format"] = response_format
                    if task_type == "工具调用" and tools: actual_params["tools"] = f"{len(tools)} 个工具"
                    
                    try:
                        stream_gen = st.session_state.evaluator.client.chat(
                            model=model,
                            messages=messages,
                            stream=True,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            top_p=top_p,
                            top_k=top_k,
                            frequency_penalty=freq_penalty,
                            stop=stop,
                            enable_thinking=enable_thinking,
                            thinking_budget=thinking_budget,
                            min_p=min_p,
                            response_format=response_format,
                            tools=tools if task_type == "工具调用" else None
                        )
                        
                        last_chunk = {}
                        last_usage = None  # 保存最后一个包含usage的chunk的usage信息
                        
                        for chunk in stream_gen:
                            last_chunk = chunk
                            # 检查错误
                            if chunk.get("error"):
                                error_msg = chunk.get("error")
                                st.error(f"❌ 错误: {error_msg}")
                                break
                            
                            # 保存usage信息（每个内容chunk都有，done chunk没有）
                            if chunk.get("usage"):
                                last_usage = chunk.get("usage")
                            
                            # 累积并显示推理内容
                            if chunk.get("reasoning_content"):
                                reasoning_output.append(chunk["reasoning_content"])
                                reasoning_placeholder.info(f"💭 **推理过程：**\n\n{''.join(reasoning_output)}")
                            
                            # 累积并显示主要内容
                            if chunk.get("content"):
                                full_output.append(chunk["content"])
                                output_placeholder.markdown("".join(full_output))
                        
                        response_time = time.time() - start_time
                        
                        # 提取tokens并计算成本
                        # 注意：done chunk不包含usage，需要使用最后保存的usage信息
                        prompt_tokens = last_usage.get("prompt_tokens", 0) if last_usage else 0
                        completion_tokens = last_usage.get("completion_tokens", 0) if last_usage else 0
                        total_tokens = last_usage.get("total_tokens", 0) if last_usage else 0
                        
                        # 使用evaluator的client自动计算成本
                        cost = st.session_state.evaluator.client._calculate_cost(
                            model, prompt_tokens, completion_tokens
                        )
                        
                        # 创建评估结果对象
                        result = EvaluationResult(
                            task_id=task.task_id,
                            task_name=task.name,
                            model_name=model,
                            prompt=prompt,
                            response_content="".join(full_output) if full_output else "",
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            response_time=response_time,
                            cost=cost,
                            success=not error_msg,
                            error=error_msg,
                            timestamp=datetime.now().isoformat(),
                            reasoning_content="".join(reasoning_output) if reasoning_output else None,
                            tool_calls=last_chunk.get("tool_calls"),
                            actual_params=actual_params
                        )
                        stream_results.append(result)
                        
                        if not error_msg:
                            if full_output:
                                st.success("✓ 完成")
                            else:
                                st.warning("⚠️ 模型未返回任何内容")
                            
                            # 显示统计信息和成本
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("响应时间", f"{response_time:.2f}s")
                            col2.metric("输入 Tokens", prompt_tokens)
                            col3.metric("输出 Tokens", completion_tokens)
                            
                            # 成本显示带说明
                            with col4:
                                st.metric("花费", f"¥{cost:.6f}")
                                with st.expander("💡 成本计算说明", expanded=False):
                                    tooltip_text = get_cost_tooltip(
                                        model,
                                        prompt_tokens,
                                        completion_tokens,
                                        cost
                                    )
                                    st.markdown(tooltip_text)
                    
                    except Exception as e:
                        st.error(f"❌ 评估失败: {e}")
                        # 即使失败也保存结果
                        result = EvaluationResult(
                            task_id=task.task_id,
                            task_name=task.name,
                            model_name=model,
                            prompt=prompt,
                            response_content="",
                            prompt_tokens=0,
                            completion_tokens=0,
                            total_tokens=0,
                            response_time=time.time() - start_time,
                            cost=0.0,
                            success=False,
                            error=str(e),
                            timestamp=datetime.now().isoformat(),
                            reasoning_content=None,
                            tool_calls=None,
                            actual_params=actual_params
                        )
                        stream_results.append(result)
            
            # 保存流式评估结果到 session state
            if stream_results:
                st.session_state.evaluation_results.extend(stream_results)
                st.success(f"✅ 评估完成！共评估了 {len(stream_results)} 个模型，结果已保存")
        else:
            # 非流式输出
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(current, total):
                progress = current / total
                progress_bar.progress(progress)
                status_text.text(f"评估进度: {current}/{total}")
            
            with st.spinner("评估进行中..."):
                try:
                    results = st.session_state.evaluator.evaluate(
                        task=task,
                        parallel=parallel,
                        max_workers=max_workers,
                        progress_callback=update_progress
                    )
                    
                    st.session_state.evaluation_results.extend(results)
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    st.success(f"评估完成！共评估了 {len(results)} 个模型")
                    
                    # 显示结果预览
                    st.subheader("评估结果预览")
                    
                    for result in results:
                        with st.expander(f"模型: {result.model_name}", expanded=True):
                            if result.success:
                                # 显示使用的参数
                                if result.actual_params:
                                    with st.expander("📋 使用的参数", expanded=False):
                                        st.json(result.actual_params)
                                
                                st.markdown(f"**回复内容：**\n\n{result.response_content}")
                                
                                if result.reasoning_content:
                                    st.markdown(f"**推理过程：**\n\n{result.reasoning_content}")
                                
                                if result.tool_calls:
                                    st.markdown("**工具调用：**")
                                    st.json(result.tool_calls)
                                
                                col1, col2, col3, col4 = st.columns(4)
                                col1.metric("响应时间", f"{result.response_time:.2f}s")
                                col2.metric("输入 Tokens", result.prompt_tokens)
                                col3.metric("输出 Tokens", result.completion_tokens)
                                
                                # 成本显示带说明
                                with col4:
                                    st.metric("花费", f"¥{result.cost:.6f}")
                                    with st.expander("💡 成本计算说明", expanded=False):
                                        tooltip_text = get_cost_tooltip(
                                            result.model_name,
                                            result.prompt_tokens,
                                            result.completion_tokens,
                                            result.cost
                                        )
                                        st.markdown(tooltip_text)
                            else:
                                st.error(f"错误: {result.error}")
                
                except Exception as e:
                    st.error(f"评估失败: {e}")


def results_tab():
    """评估结果标签页（增强版）"""
    if not st.session_state.evaluation_results:
        st.info("暂无评估结果，请先创建评估任务")
        return
    
    # 获取结果数据
    df = st.session_state.evaluator.get_results_df(st.session_state.evaluation_results)
    
    # 筛选器
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        task_names = df['task_name'].unique().tolist()
        selected_task = st.selectbox("任务筛选", ['全部'] + task_names)
    
    with col2:
        model_names = df['model_name'].unique().tolist()
        selected_model = st.selectbox("模型筛选", ['全部'] + model_names)
    
    with col3:
        success_filter = st.selectbox("状态筛选", ['全部', '成功', '失败'])
    
    with col4:
        sort_column = st.selectbox(
            "排序字段",
            ['timestamp', 'response_time', 'cost', 'total_tokens']
        )
        sort_order = st.radio("排序", ['升序', '降序'], horizontal=True)
    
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
    
    # 排序
    filtered_df = filtered_df.sort_values(
        by=sort_column,
        ascending=(sort_order == '升序')
    )
    
    # 显示统计
    st.subheader("统计概览")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("总评估次数", len(filtered_df))
    
    # 总花费显示带说明
    with col2:
        st.metric("总花费", f"¥{filtered_df['cost'].sum():.6f}")
        with st.expander("💡 成本计算说明", expanded=False):
            total_prompt = filtered_df['prompt_tokens'].sum()
            total_completion = filtered_df['completion_tokens'].sum()
            total_cost = filtered_df['cost'].sum()
            
            st.markdown(f"""**总体成本统计**

📊 **计费公式：**
成本 = (输入tokens × 输入价格 + 输出tokens × 输出价格) / 1,000,000

📝 **本次统计：**
• 总输入tokens: {total_prompt:,}
• 总输出tokens: {total_completion:,}
• 总成本: ¥{total_cost:.6f}

💰 **平均成本：**
• 平均每次评估: ¥{(total_cost / len(filtered_df) if len(filtered_df) > 0 else 0):.6f}

📚 **参考文档：**
• [计费说明](https://docs.siliconflow.cn/cn/userguide/capabilities/text-generation)
• [VLM计费](https://docs.siliconflow.cn/cn/userguide/capabilities/vision)

💡 **提示：**
• VLM模型的图片已自动转换为tokens计入成本
• 不同模型价格不同，可在模型选择时查看
• 免费模型成本为 ¥0.00
""")
    
    col3.metric("平均响应时间", f"{filtered_df['response_time'].mean():.2f}s")
    col4.metric("成功率", f"{(filtered_df['success'].sum() / len(filtered_df) * 100):.1f}%")
    
    # 显示详细结果
    st.subheader("详细结果")
    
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
    st.subheader("导出结果")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("导出为 CSV", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            st.session_state.evaluator.export_to_csv(
                filename,
                st.session_state.evaluation_results
            )
            st.success(f"已导出到 {filename}")
    
    with col2:
        if st.button("导出为 JSON", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            st.session_state.evaluator.export_to_json(
                filename,
                st.session_state.evaluation_results
            )
            st.success(f"已导出到 {filename}")
    
    with col3:
        if st.button("导出为 Excel", use_container_width=True):
            filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            try:
                st.session_state.evaluator.export_to_excel(
                    filename,
                    st.session_state.evaluation_results
                )
                st.success(f"已导出到 {filename}")
            except Exception as e:
                st.error(f"导出失败: {e}\n请确保已安装 openpyxl")


def analysis_tab():
    """数据分析标签页"""
    if not st.session_state.evaluation_results:
        st.info("暂无评估结果，请先创建评估任务")
        return
    
    df = st.session_state.evaluator.get_results_df(st.session_state.evaluation_results)
    success_df = df[df['success'] == True]
    
    if len(success_df) == 0:
        st.warning("暂无成功的评估结果")
        return
    
    # 响应时间对比
    st.subheader("响应时间对比")
    fig_time = px.bar(
        success_df.groupby('model_name')['response_time'].mean().reset_index(),
        x='model_name',
        y='response_time',
        title='各模型平均响应时间',
        labels={'model_name': '模型', 'response_time': '平均响应时间 (秒)'}
    )
    st.plotly_chart(fig_time, use_container_width=True)
    
    # 成本对比
    st.subheader("成本对比")
    fig_cost = px.bar(
        success_df.groupby('model_name')['cost'].sum().reset_index(),
        x='model_name',
        y='cost',
        title='各模型总成本',
        labels={'model_name': '模型', 'cost': '总成本 (¥)'}
    )
    st.plotly_chart(fig_cost, use_container_width=True)
    
    # Token 使用量对比
    st.subheader("Token 使用量对比")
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


def main():
    """主函数"""
    initialize_session_state()
    sidebar_config()
    
    st.markdown('<div class="main-header">LLM 模型评估工具</div>', unsafe_allow_html=True)
    
    if not st.session_state.evaluator:
        st.markdown("""
        <div class="info-box">
            <h3>🎉 欢迎使用 LLM 评估工具</h3>
            <p>👈 请在左侧边栏配置 <strong>SiliconFlow API Key</strong> 即可开始使用</p>
            <p style="color: #666; font-size: 0.9em;">💡 模型信息和评估器将自动初始化</p>
            
            <hr style="margin: 1.5rem 0;">
            
            <h4>✨ 主要功能</h4>
            <ul style="line-height: 1.8;">
                <li>💬 <strong>LLM 评估</strong> - 支持所有文本生成模型</li>
                <li>🖼️ <strong>VLM 评估</strong> - 支持视觉语言模型（图片+文本）</li>
                <li>⚡ <strong>流式输出</strong> - 实时查看模型生成过程</li>
                <li>🛠️ <strong>工具调用</strong> - 测试Function Calling功能</li>
                <li>🎛️ <strong>完整参数</strong> - temperature、top_p、thinking等</li>
                <li>💰 <strong>成本计算</strong> - 详细的tokens和费用统计</li>
                <li>📊 <strong>对比分析</strong> - 多模型并行评估和可视化</li>
            </ul>
            
            <hr style="margin: 1.5rem 0;">
            
            <p><strong>📚 快速开始：</strong></p>
            <ol style="line-height: 1.8;">
                <li>在侧边栏输入并保存 API Key</li>
                <li>如首次使用，点击"获取模型信息"</li>
                <li>切换到"新建评估"标签开始使用</li>
            </ol>
            
            <p style="color: #28a745; font-weight: bold; margin-top: 1rem;">
                ✓ 系统会自动加载模型信息和初始化评估器
            </p>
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


if __name__ == "__main__":
    main()

