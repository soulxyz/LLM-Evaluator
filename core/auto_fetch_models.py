"""
硅基流动模型数据获取工具 - 模块化版本
可作为独立脚本运行，也可作为模块导入使用
"""

import os
import json
import re
import requests
from datetime import datetime
from typing import Optional, List, Dict

# 配置
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
CONFIG_FILE = os.path.join(SCRIPT_DIR, 'config.json')
OUTPUT_FILE = os.path.join(SCRIPT_DIR, 'data', 'models_complete_info.json')
TARGET_URL = "https://cloud.siliconflow.cn/me/models"

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
}


class ModelsFetcher:
    """硅基流动模型数据获取器"""
    
    def __init__(self, cookie: Optional[str] = None, config_file: str = CONFIG_FILE):
        """
        初始化
        
        Args:
            cookie: Cookie字符串，格式: "token_value" 或 "__SF_auth.session-token=token_value"
            config_file: 配置文件路径
        """
        self.config_file = config_file
        self.cookie = cookie or self._load_cookie()
    
    def _load_cookie(self) -> Optional[str]:
        """从配置文件加载Cookie"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    return config.get('cookies', {}).get('__SF_auth.session-token')
            except:
                pass
        return None
    
    def _save_cookie(self, cookie: str):
        """保存Cookie到配置文件"""
        config = {'cookies': {'__SF_auth.session-token': cookie}, 
                  'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    
    def set_cookie(self, cookie: str):
        """
        设置并保存Cookie
        
        支持多种格式：
        1. 完整Cookie字符串: "__SF_auth.session-token=xxx; other_cookie=yyy"
        2. 单个Cookie: "__SF_auth.session-token=xxx"
        3. 只有token值: "xxx"
        """
        cookie = cookie.strip()
        
        # 情况1: 包含分号，说明是完整的Cookie字符串
        if ';' in cookie:
            # 分割多个cookie
            cookies = [c.strip() for c in cookie.split(';')]
            # 查找 __SF_auth.session-token
            for c in cookies:
                if c.startswith('__SF_auth.session-token='):
                    cookie = c.split('=', 1)[1].strip()
                    break
            else:
                # 如果没找到，尝试第一个cookie
                if '=' in cookies[0]:
                    cookie = cookies[0].split('=', 1)[1].strip()
        
        # 情况2: 单个cookie格式 "key=value"
        elif '=' in cookie and cookie.startswith('__SF_auth.session-token='):
            cookie = cookie.split('=', 1)[1].strip()
        
        # 情况3: 只有token值，不做处理
        
        self.cookie = cookie
        self._save_cookie(self.cookie)
    
    def fetch_models(self, save_to_file: bool = True) -> Optional[List[Dict]]:
        """
        获取模型数据（主接口）
        
        Args:
            save_to_file: 是否保存到文件
        
        Returns:
            模型列表，失败返回None
        """
        if not self.cookie:
            print("[错误] 未设置Cookie，请先调用 set_cookie()")
            return None
        
        # 获取网页
        html = self._fetch_html()
        if not html or not self._check_cookie_valid(html):
            print("[错误] Cookie无效或已过期")
            return None
        
        # 提取数据
        models = self._extract_models(html)
        if not models:
            return None
        
        # 格式化
        formatted = self._format_models(models)
        
        # 保存
        if save_to_file:
            self._save_to_file(formatted, OUTPUT_FILE)
        
        return formatted
    
    def _fetch_html(self) -> Optional[str]:
        """获取网页内容"""
        try:
            cookies = {'__SF_auth.session-token': self.cookie}
            response = requests.get(TARGET_URL, headers=HEADERS, cookies=cookies, timeout=30)
            return response.text if response.status_code == 200 else None
        except Exception as e:
            print(f"[错误] 请求失败: {e}")
            return None
    
    def _check_cookie_valid(self, html: str) -> bool:
        """检查Cookie是否有效"""
        return html and '\\"models\\":' in html
    
    def _extract_models(self, html: str) -> Optional[List[Dict]]:
        """从HTML提取模型数据"""
        try:
            # 查找models数据
            idx = html.find('\\"models\\":')
            if idx == -1:
                return None
            
            # 找到push调用
            push_start = html.rfind('self.__next_f.push([1,"', 0, idx)
            str_start = push_start + len('self.__next_f.push([1,"')
            
            # 找到结束引号
            i, escape_count, end_pos = str_start, 0, -1
            while i < len(html):
                if html[i] == '\\':
                    escape_count += 1
                elif html[i] == '"':
                    if escape_count % 2 == 0:
                        end_pos = i
                        break
                    escape_count = 0
                else:
                    escape_count = 0
                i += 1
            
            # 提取内容
            content = html[str_start:end_pos]
            models_idx = content.find('\\"models\\":')
            array_start = models_idx + len('\\"models\\":')
            
            # 匹配数组
            brackets, in_string, i = 0, False, array_start
            while i < len(content):
                char = content[i]
                if char == '\\' and i+1 < len(content) and content[i+1] in ['"', '\\']:
                    i += 2
                    continue
                if char == '"':
                    in_string = not in_string
                if not in_string:
                    if char in '[{':
                        brackets += 1
                    elif char in ']}':
                        brackets -= 1
                        if brackets == 0:
                            array_end = i + 1
                            break
                i += 1
            
            # 解码并解析
            array_str = content[array_start:array_end]
            decoded = array_str.replace('\\\\', '\x00').replace('\\"', '"').replace('\x00', '\\')
            return json.loads(decoded)
        
        except Exception as e:
            print(f"[错误] 解析失败: {e}")
            return None
    
    def _format_models(self, models: List[Dict]) -> List[Dict]:
        """格式化模型数据"""
        formatted = []
        for model in models:
            # 检查模型状态，跳过已停用的模型
            # status == 'disable' 表示模型已停用（Deprecated）
            status = model.get('status', '')
            if status == 'disable':
                continue
            
            # 提取价格
            pricing = model.get('pricing', [])
            price_input = pricing[1].get('price') if len(pricing) > 1 else model.get('price')
            price_output = pricing[0].get('price') if len(pricing) > 0 else model.get('priceOut')
            
            # 提取能力
            capabilities = []
            if '_func' in model and model['_func']:
                capabilities = [cap[0] for cap in model['_func'] if isinstance(cap, list) and cap]
            
            # 格式化发布时间
            publish_time = None
            if 'publishTime' in model and 'seconds' in model['publishTime']:
                publish_time = datetime.fromtimestamp(model['publishTime']['seconds']).strftime('%Y-%m-%d')
            
            formatted.append({
                'model_id': model.get('modelId'),
                'model_name': model.get('modelName'),
                'manufacturer': model.get('mf'),
                'description': model.get('desc', '')[:300],
                'tags': model.get('tags', []),
                'status': status,  # 保存status字段，用于后续验证
                'capabilities': capabilities,
                'context_length': model.get('contextLen'),
                'model_size': model.get('size'),
                'price_input': price_input,
                'price_output': price_output,
                'price_unit': model.get('priceUnit', '/ M Tokens'),
                'currency': model.get('currency', '¥'),
                'publish_date': publish_time,
                'type': model.get('type'),
                'sub_type': model.get('subType'),
                'json_mode_support': model.get('jsonModeSupport', False),
                'function_call_support': model.get('functionCallSupport', False),
                'fim_completion_support': model.get('fimCompletionSupport', False),
                'prefix_completion_support': model.get('chatPrefixCompletionSupport', False),
                'vlm_support': model.get('vlm', False),
            })
        
        # 按发布日期排序（从新到旧）
        formatted.sort(key=lambda x: x.get('publish_date') or '1970-01-01', reverse=True)
        
        return formatted
    
    def _save_to_file(self, models: List[Dict], filepath: str):
        """保存到文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(models, f, indent=2, ensure_ascii=False)
        print(f"\n[SUCCESS] Saved {len(models)} models to: {filepath}")


# ==================== 便捷函数 ====================

def fetch_models(cookie: Optional[str] = None) -> Optional[List[Dict]]:
    """
    便捷函数：获取模型数据
    
    Args:
        cookie: Cookie字符串（可选，不提供则从config.json读取）
    
    Returns:
        模型列表
    
    Example:
        >>> models = fetch_models("your_cookie_here")
        >>> for m in models:
        >>>     print(f"{m['model_name']}: ¥{m['price_input']}/M")
    """
    fetcher = ModelsFetcher(cookie)
    return fetcher.fetch_models()


def get_models_by_type(model_type: str, cookie: Optional[str] = None) -> List[Dict]:
    """
    获取指定类型的模型
    
    Args:
        model_type: 模型类型 (text/image/video/audio)
        cookie: Cookie字符串
    
    Returns:
        过滤后的模型列表
    """
    models = fetch_models(cookie)
    return [m for m in models if m['type'] == model_type] if models else []


def get_models_by_capability(capability: str, cookie: Optional[str] = None) -> List[Dict]:
    """
    获取支持特定能力的模型
    
    Args:
        capability: 能力名称 (function_call/json_mode/fim_completion/prefix_completion/vlm)
        cookie: Cookie字符串
    
    Returns:
        过滤后的模型列表
    """
    models = fetch_models(cookie)
    if not models:
        return []
    
    capability_map = {
        'function_call': 'function_call_support',
        'json_mode': 'json_mode_support',
        'fim_completion': 'fim_completion_support',
        'prefix_completion': 'prefix_completion_support',
        'vlm': 'vlm_support',
    }
    
    key = capability_map.get(capability, capability + '_support')
    return [m for m in models if m.get(key, False)]


def load_models(filepath: str = OUTPUT_FILE) -> Optional[List[Dict]]:
    """
    从文件加载模型数据
    
    Args:
        filepath: JSON文件路径
    
    Returns:
        模型列表
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None


# ==================== 命令行接口 ====================

def main():
    """命令行接口"""
    print("="*60)
    print("硅基流动模型数据获取工具")
    print("="*60)
    
    fetcher = ModelsFetcher()
    
    if not fetcher.cookie:
        print("\n首次使用需要配置Cookie")
        print("\n获取步骤：")
        print("1. 访问: https://cloud.siliconflow.cn/me/models")
        print("2. 登录并按F12打开开发者工具")
        print("3. Network标签 -> 找到models请求 -> Request Headers")
        print("4. 找到Cookie行，直接复制整行内容")
        print("\n请输入Cookie (支持以下格式):")
        print("  - 完整Cookie字符串（推荐）")
        print("  - 单个cookie: __SF_auth.session-token=xxx")
        print("  - 只输入token值: xxx")
        print("\nCookie: ", end='')
        cookie = input().strip()
        fetcher.set_cookie(cookie)
        print("[OK] Cookie saved")
    
    print(f"\nFetching models data...")
    models = fetcher.fetch_models()
    
    if models:
        print(f"\n[SUCCESS] Fetched {len(models)} models")
        print(f"Data saved to: {OUTPUT_FILE}")
        
        # 统计
        types = {}
        for m in models:
            t = m.get('type', 'unknown')
            types[t] = types.get(t, 0) + 1
        
        print(f"\nModel type distribution:")
        for t, count in sorted(types.items(), key=lambda x: x[1], reverse=True):
            print(f"  {t}: {count} models")
    else:
        print("\n[ERROR] Failed to fetch models")


if __name__ == "__main__":
    main()
