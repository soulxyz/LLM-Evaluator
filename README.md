# LLM Evaluator

<div align="center">

专业的大语言模型评估工具，支持多模型并发测试、性能对比和可视化分析

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-SiliconFlow-orange)](https://cloud.siliconflow.cn)

[功能特性](#功能特性) • [快速开始](#快速开始) • [使用指南](./docs/使用指南.md) • [更新日志](./docs/更新日志.md)

</div>

---

## 简介

LLM Evaluator 是一个基于 Streamlit 的 硅基流动API 评估工具，专为对比测试该平台下的多个大语言模型而设计。通过直观的界面和强大的 API，帮助开发者和研究人员快速评估模型性能、成本和质量。

<img width="1778" height="954" alt="image" src="https://github.com/user-attachments/assets/1a9a3530-15d5-47aa-9caa-fd7dc4d3f4b3" />


**核心优势：**
- 🚀 并发评估 - 同时测试多个模型，节省时间
- 💰 成本透明 - 实时计算 Token 使用和 API 费用
- 📊 可视化分析 - 自动生成性能对比图表
- 🔧 完整功能 - 支持 VLM、流式输出、工具调用等高级特性

## 功能特性

### 模型支持

- **文本模型（LLM）** - Qwen、DeepSeek、GLM、Llama 等 100+ 模型
- **视觉模型（VLM）** - 支持图片理解和多模态对话
- **工具调用** - Function Calling 功能评估

### 评估能力

- **并发执行** - 可配置并行数，加速批量评估
- **流式输出** - 实时查看生成过程和推理思路
- **参数控制** - 完整支持 temperature、top_p、thinking 等所有参数
- **结果导出** - CSV、JSON、Excel 多格式导出

### 分析功能

- **性能对比** - 响应时间、成功率统计
- **成本分析** - 详细的 Token 和费用计算
- **可视化图表** - 柱状图、堆叠图等多种图表
- **智能筛选** - 按能力、价格、日期等多维度筛选

## 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/llm-evaluator.git
cd llm-evaluator

# 安装依赖
pip install -r requirements.txt
```

### 运行

```bash
# 启动 Web 界面（完整版，推荐）
streamlit run app.py

# 或启动基础版
streamlit run app_basic.py
```

访问 http://localhost:8501 开始使用。

### 配置

在界面左侧边栏：
1. 输入 [SiliconFlow](https://cloud.siliconflow.cn) API Key
2. 点击"保存"，自动加载模型并初始化
3. 开始评估

## 使用示例

### Web 界面

```python
# 1. 启动工具
streamlit run app.py

# 2. 在界面中：
#    - 输入提示词："解释什么是量子计算"
#    - 选择 3-5 个模型
#    - 点击"开始评估"
#    - 查看对比结果和可视化图表
```

### Python API

```python
from core.evaluator import ModelEvaluator, EvaluationTask, ChatMessage, load_models_info

# 初始化评估器
evaluator = ModelEvaluator(
    api_key="sk-your-api-key",
    models_info=load_models_info()
)

# 创建评估任务
task = EvaluationTask(
    task_id="demo",
    name="对比测试",
    messages=[ChatMessage(role="user", content="介绍一下你自己")],
    models=[
        "Qwen/Qwen2.5-7B-Instruct",
        "deepseek-ai/DeepSeek-V3"
    ],
    temperature=0.7
)

# 执行评估
results = evaluator.evaluate(task, parallel=True)

# 导出结果
evaluator.export_to_excel("results.xlsx")

# 查看统计
for result in results:
    print(f"{result.model_name}: {result.response_time:.2f}s, ¥{result.cost:.6f}")
```

### VLM 评估

```python
from core.llm_client import SiliconFlowClient, ChatMessage, MessageContent

client = SiliconFlowClient(api_key="your-key")

# 图片 + 文本对话
response = client.chat(
    model="Qwen/Qwen-VL-Chat",
    messages=[ChatMessage(
        role="user",
        content=[
            MessageContent(type="text", text="描述这张图片"),
            MessageContent(type="image_url", image_url={
                "url": "https://example.com/image.jpg"
            })
        ]
    )]
)

print(response.content)
```

### 流式输出

```python
# 流式生成，实时输出
stream = client.chat(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[ChatMessage(role="user", content="写一篇短文")],
    stream=True
)

for chunk in stream:
    if chunk.get("content"):
        print(chunk["content"], end='', flush=True)
```

## 项目结构

```
llm-evaluator/
├── app.py                    # Web 界面（完整版）
├── app_basic.py              # Web 界面（基础版）
├── core/                     # 核心模块
│   ├── llm_client.py        # API 客户端
│   ├── evaluator.py         # 评估引擎
│   ├── auto_fetch_models.py # 模型信息获取
│   └── model_capabilities.py # 模型能力定义
├── data/                     # 数据文件
│   └── models_complete_info.json
├── docs/                     # 文档
│   ├── 使用指南.md
│   └── 更新日志.md
├── examples/                 # 示例代码
├── requirements.txt          # 依赖列表
└── README.md                 # 本文档
```

## 配置说明

所以配置都可以在WEB页面很直观的进行配置，你可以忽略本章节，直接通过`streamlit run .\app.py`访问WEB界面进行配置即可。

### API Key

在 Web 界面配置或通过环境变量：

```bash
export SILICONFLOW_API_KEY="sk-your-api-key"
```

### 模型信息

首次使用会自动加载本地模型数据。更新模型列表：

```bash
python core/auto_fetch_models.py
```

或在 Web 界面"高级配置"中配置 Cookie 后点击"重新获取"。

### 配置文件

`config.json` 格式：

```json
{
  "api_key": "sk-your-api-key",
  "cookies": {
    "__SF_auth.session-token": "your-session-token"
  }
}
```

## 版本对比

| 功能 | 基础版 (app_basic.py) | 完整版 (app.py) |
|------|---------------------|-----------------|
| 文本对话 | ✓ | ✓ |
| 并发评估 | ✓ | ✓ |
| VLM 支持 | ✗ | ✓ |
| 流式输出 | ✗ | ✓ |
| 工具调用 | ✗ | ✓ |
| 完整参数 | ✗ | ✓ |
| 高级筛选 | ✗ | ✓ |

**推荐使用完整版以获得所有功能。**

## 依赖要求

- Python 3.8+
- Streamlit 1.28+
- pandas, plotly, requests, Pillow

完整依赖见 `requirements.txt`。

## 常见问题

**Q: 如何获取 API Key？**  
访问 [SiliconFlow](https://cloud.siliconflow.cn) → 注册登录 → API 密钥 → 创建新密钥


**Q: 支持哪些模型平台？**  
当前仅支持 SiliconFlow。可修改 `core/llm_client.py` 适配其他平台

**Q: 评估失败怎么办？**  
检查 API Key、余额、网络连接，查看界面错误提示

更多问题请参考 [使用指南](./docs/使用指南.md)。

## 代办

- [ ]评估数据自动保存
- [ ]支持其他主流平台
- [ ]支持多平台混合测试
- [ ]支持加入目标，对模型进行评测 


## 相关文档

- [完整使用指南](./docs/使用指南.md) - 详细功能说明和使用方法
- [更新日志](./docs/更新日志.md) - 版本历史和功能变更
- [SiliconFlow API 文档](https://docs.siliconflow.cn) - 官方 API 参考

## 贡献

欢迎提交 Issue 和 Pull Request！

## 开源协议

[MIT License](LICENSE)

---

<div align="center">

**当前版本：v0.5.0** | 使用愉快 🚀

</div>
