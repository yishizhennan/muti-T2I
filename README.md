# Hybrid Hierarchical Text-to-Image Generation

> 集成 Shap-E 3D 前景合成 + SDXL 背景扩散 + LLM 场景解析的混合层次化 T2I 生成

四阶段流水线：
1. **LLM 场景解析** — DeepSeek/OpenAI 将 prompt 分解为前景、布局、背景
2. **Shap-E 3D 生成** — 文本 → 3D mesh → 渲染 RGBA 前景
3. **SDXL 背景扩散** — 生成背景场景
4. **合成 & 协调** — 前景-背景融合

## 项目结构

```
text-to-image/
├── configs/
│   └── sdxl_base.yaml          # Pipeline 配置
├── src/
│   ├── parser/
│   │   └── scene_parser.py     # LLM 场景解析
│   ├── threed/
│   │   └── sds_generator.py    # Shap-E 3D 前景生成 + 渲染
│   ├── diffusion/
│   │   └── background.py       # SDXL 背景扩散
│   ├── composite/
│   │   └── harmonizer.py       # 前景-背景合成
│   └── models/
│       └── loader.py           # SDXL 模型加载
├── notebooks/
│   └── demo.ipynb              # 完整 Demo
├── outputs/
├── requirements.txt
└── README.md
```

## 快速开始

```bash
pip install -r requirements.txt
```

在 `demo.ipynb` 中设置 `DEEPSEEK_API_KEY` 环境变量，然后按顺序执行 Stage 1–4。

## 基座模型

| 用途 | 模型 |
|------|------|
| 背景扩散 | `stabilityai/stable-diffusion-xl-base-1.0` |
| 3D 前景 | OpenAI Shap-E (`text300M` + `transmitter`) |
| 场景解析 | DeepSeek API (`deepseek-chat`) |

