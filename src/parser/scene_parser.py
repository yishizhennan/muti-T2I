"""
LLM 场景解析器 —— 将文本 prompt 分解为前景描述、空间布局、背景描述
"""

import json
import re
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SceneParsingResult:
    """LLM 解析后的结构化场景描述"""
    foreground_desc: str        # 前景物体描述（详细，给 SDXL inpainting 用）
    foreground_attrs: dict      # 颜色、材质等属性
    background_desc: str        # 背景环境描述
    layout_bbox: Tuple[float, float, float, float]  # (x, y, w, h) 归一化 0-1
    camera_view: str            # 视角: "front", "side", "three-quarter"
    foreground_size: int = 256  # 前景生成分辨率
    simple_foreground: str = ""  # 简化前景名（给 Shap-E 用）


# 用于本地小模型的 system prompt
SYSTEM_PROMPT = """You are a scene parsing assistant. Given a text description of an image, 
decompose it into structured JSON with the following fields:
- foreground_desc: detailed description of the main foreground object/character (appearance, color, material, pose)
- foreground_attrs: dict of key attributes (e.g., {"color": "red", "material": "metal", "type": "armor"})
- background_desc: description of the environment/background ONLY (do NOT include the foreground object)
- layout_bbox: [x, y, width, height] in 0-1. Character MUST stand on ground: y+h≈1.0.
  Example: person center-left [0.15,0.55,0.35,0.45], large object center [0.3,0.4,0.4,0.6].
- camera_view: one of "front", "side", "three-quarter"
- foreground_size: pixel size. Canvas=512. (w+h)/2*512, round to 50.
- simple_foreground: short noun WITH color/material, e.g. "a red knight", "a wooden chair". Max 6 words. MUST include color if foreground_attrs has color.

Output ONLY valid JSON, no extra text."""


class SceneParser:
    """
    使用 LLM 解析文本 prompt，输出结构化的场景分解。

    支持三种 Provider:
    1. "deepseek"  → DeepSeek API (deepseek-chat)
    2. "openai"    → OpenAI API (gpt-4o-mini / gpt-3.5-turbo)
    3. "local"     → 本地 HuggingFace 模型 (Qwen2 等)
    """

    # Provider 默认配置
    PROVIDER_CONFIG = {
        "deepseek": {
            "endpoint": "https://api.deepseek.com/v1/chat/completions",
            "default_model": "deepseek-chat",
            "env_key": "DEEPSEEK_API_KEY",
        },
        "openai": {
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "default_model": "gpt-4o-mini",
            "env_key": "OPENAI_API_KEY",
        },
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-7B-Instruct",
        provider: str = "deepseek",
        use_api: bool = False,
        api_endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.3,
        verify_ssl: bool = True,
    ):
        self.provider = provider
        self.model_name = model_name
        self.use_api = use_api or (provider in ("deepseek", "openai"))
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.temperature = temperature
        self.verify_ssl = verify_ssl

        if self.use_api and provider in self.PROVIDER_CONFIG:
            cfg = self.PROVIDER_CONFIG[provider]
            if not self.api_endpoint:
                self.api_endpoint = cfg["endpoint"]

        if not self.use_api:
            self._load_local_model(model_name)

    def _load_local_model(self, model_name: str):
        """懒加载本地 HuggingFace 模型"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            print(f"[Parser] Loading local model: {model_name} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Parser] Model loaded on {self.device}")
        except Exception as e:
            print(f"[Parser] Failed to load local model: {e}")
            print("[Parser] Falling back to rule-based parsing")
            self.model = None
            self.tokenizer = None

    def parse(self, prompt: str) -> SceneParsingResult:
        """
        解析 prompt → SceneParsingResult
        """
        if self.use_api:
            json_str = self._parse_via_api(prompt)
        elif self.model is not None:
            json_str = self._parse_via_local(prompt)
        else:
            return self._snap_to_ground(self._rule_based_fallback(prompt))

        result = self._json_to_result(json_str, prompt)
        return self._snap_to_ground(result)

    def _snap_to_ground(self, result: SceneParsingResult) -> SceneParsingResult:
        """将 layout_bbox 底部贴地 + 确保 simple_foreground 含颜色"""
        x, y, w, h = result.layout_bbox
        if y + h < 0.95:
            y = max(0.0, 1.0 - h)
            result.layout_bbox = (x, y, w, h)

        # 如果 simple_foreground 缺颜色, 从 attrs 补
        color = result.foreground_attrs.get("color", "")
        if color and color not in result.simple_foreground.lower():
            result.simple_foreground = f"a {color} {result.simple_foreground.removeprefix('a ').removeprefix('an ')}"
        return result

    def _parse_via_local(self, prompt: str) -> str:
        """使用本地模型解析"""
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=self.temperature,
                do_sample=True,
            )
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response

    def _parse_via_api(self, prompt: str) -> str:
        """使用 OpenAI 兼容 API 解析 (DeepSeek / OpenAI / 其他)"""
        import requests
        import time

        if not self.api_endpoint:
            cfg = self.PROVIDER_CONFIG.get(self.provider, {})
            self.api_endpoint = cfg.get(
                "endpoint", "https://api.deepseek.com/v1/chat/completions")

        # 选择模型
        model = self.model_name
        if model == "Qwen/Qwen2-7B-Instruct" and self.provider in self.PROVIDER_CONFIG:
            model = self.PROVIDER_CONFIG[self.provider]["default_model"]

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 512,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._get_api_key()}",
        }

        print(f"[Parser] Calling {self.provider} API: {model}")
        for attempt in range(3):
            try:
                resp = requests.post(self.api_endpoint, json=payload,
                                     headers=headers, timeout=30,
                                     verify=self.verify_ssl)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except requests.exceptions.SSLError:
                if attempt < 2:
                    print(f"[Parser] SSL error, retry {attempt+2}/3 ...")
                    time.sleep(2)
                else:
                    raise RuntimeError(
                        "SSL verification failed. Try verify_ssl=False or check network.")

    def _get_api_key(self) -> str:
        """获取 API Key: 参数传入 > 环境变量 > 默认值"""
        import os

        if self.api_key:
            return self.api_key

        if self.provider in self.PROVIDER_CONFIG:
            env_var = self.PROVIDER_CONFIG[self.provider]["env_key"]
            key = os.environ.get(env_var, "")
            if key:
                return key

        return os.environ.get("OPENAI_API_KEY", "")

    def _json_to_result(self, json_str: str, fallback_prompt: str) -> SceneParsingResult:
        """解析 JSON 字符串为 SceneParsingResult"""
        # 提取 JSON 块
        json_match = re.search(r'\{[\s\S]*\}', json_str)
        if json_match:
            try:
                data = json.loads(json_match.group())
                fg = data.get("foreground_desc", fallback_prompt)
                simple = data.get("simple_foreground", "")
                return SceneParsingResult(
                    foreground_desc=fg,
                    foreground_attrs=data.get("foreground_attrs", {}),
                    background_desc=data.get(
                        "background_desc", fallback_prompt),
                    layout_bbox=tuple(
                        data.get("layout_bbox", [0.25, 0.2, 0.5, 0.6])),
                    camera_view=data.get("camera_view", "front"),
                    foreground_size=data.get("foreground_size", 256),
                    simple_foreground=simple or self._extract_simple(fg),
                )
            except (json.JSONDecodeError, KeyError):
                pass
        return self._rule_based_fallback(fallback_prompt)

    def _rule_based_fallback(self, prompt: str) -> SceneParsingResult:
        """
        规则回退：用简单关键词匹配分离前景/背景。
        """
        # 常见场景介词短语作为分割标记
        separators = [
            " in front of ", " standing before ", " sitting in ",
            " standing in ", " walking through ", " in a ", " near a ",
            " with a background of ", " against a ",
        ]

        foreground = prompt
        background = prompt
        for sep in separators:
            if sep in prompt.lower():
                parts = prompt.lower().split(sep, 1)
                foreground = parts[0].strip()
                background = parts[1].strip() if len(parts) > 1 else prompt
                break

        # 尝试从前景中提取颜色属性
        attrs = {}
        colors = ["red", "blue", "green", "black", "white", "golden", "silver", "purple",
                  "yellow", "orange", "brown", "gray", "pink", "bronze", "crimson"]
        for color in colors:
            if color in foreground.lower():
                attrs["color"] = color
                break

        return SceneParsingResult(
            foreground_desc=foreground,
            foreground_attrs=attrs,
            background_desc=background,
            layout_bbox=(0.15, 0.55, 0.7, 0.45),  # 底部贴地
            camera_view="front",
            foreground_size=256,
            simple_foreground=self._extract_simple(foreground),
        )

    def _extract_simple(self, text: str) -> str:
        """从描述中提取简化名词短语, 适合 Shap-E"""
        core = text.lower().strip()
        for sep in [", ", " in ", " with ", " standing ", " sitting ", " wearing ",
                    " before ", " near ", " front of ", " detailed "]:
            if sep in core:
                core = core.split(sep)[0]
        if core and not core.startswith("a ") and not core.startswith("an "):
            core = "a " + core
        return core
