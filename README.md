# Hybrid Hierarchical Text-to-Image Generation

> 集成场景解析 + 3D 前景合成 + Motion Diffusion 姿态控制 + SDXL 背景扩散 + 评估指标的混合层次化 T2I 生成

## 整体架构

```mermaid
flowchart TD
    A["📝 Text Prompt"] --> B["① LLM 场景解析<br/>src/parser/"]
    B --> C["② Motion Diffusion<br/>文本 → SMPL 姿态<br/>motion_diffusion/"]
    B --> E["③ SDXL 背景扩散<br/>src/diffusion/"]
    C --> D["② 3D 前景生成<br/>Shap-E 姿态驱动 → RGBA<br/>src/threed/"]
    D --> F["④ 合成 & 协调<br/>src/composite/"]
    E --> F
    F --> G["⑤ 评估指标<br/>身份一致性 · FID · 消融<br/>evaluation/"]
```


## 项目结构

```
muti-T2I/
├── configs/
│   └── sdxl_base.yaml              # Pipeline 全局配置
│
├── src/                            # T2I 主流水线
│   ├── parser/
│   │   └── scene_parser.py         # LLM 场景解析 (DeepSeek/OpenAI)
│   ├── threed/
│   │   └── sds_generator.py        # Shap-E 3D 前景生成 + 渲染
│   ├── diffusion/
│   │   └── background.py           # SDXL 背景扩散
│   ├── composite/
│   │   └── harmonizer.py           # 前景-背景合成 & 协调
│   └── models/
│       └── loader.py               # SDXL 模型加载器
│
├── motion_diffusion/               # Motion Diffusion
│   ├── config.py                   # 模型配置 (SMPL dim, Transformer, DDIM)
│   ├── model.py                    # Transformer Denoiser (AdaLN + Cross-Attn)
│   ├── diffusion_process.py        # DDPM/DDIM 前向与逆向扩散
│   ├── text_encoder.py             # CLIP 文本编码器
│   ├── motion_representation.py    # SMPL 运动表示 & 旋转转换
│   └── inference.py                # Text→Motion Pipeline (CFG 引导)
│
├── evaluation/                     # 评估指标
│   ├── metrics.py                  # 统一评估入口 MetricsEvaluator
│   ├── identity_consistency.py     # CLIP 身份一致性 (跨帧/跨生成)
│   ├── temporal_coherence.py       # 光流 Warping Error + 姿态平滑度
│   └── background_diversity.py     # FID + LPIPS 背景多样性
│
├── main.py                         # Demo: 生成 / 评估 / 消融
├── notebooks/
│   └── demo.ipynb                  # T2I 完整 Demo
├── proposal/                       # 项目提案 & 参考文献
├── requirements.txt
└── README.md
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 设置 API Key
export DEEPSEEK_API_KEY="your-key-here"    # 场景解析
# export OPENAI_API_KEY="your-key-here"    # 备选

# 方式1: T2I 完整流水线 
# 打开 notebooks/demo.ipynb 按 Stage 1-4 执行

# 方式2: Motion Diffusion + 评估 Demo 
python main.py                    # 运行全部 demo
python main.py --mode generate    # 仅姿态生成
python main.py --mode evaluate    # 仅评估指标
python main.py --mode ablation    # 仅消融实验
python main.py --text "a person waving"  # 指定文本生成姿态
python main.py --visualize               # 保存运动可视化 PNG
```

## 基座模型

| 用途            | 模型                                       | 所属模块            |
| --------------- | ------------------------------------------ | ------------------- |
| 背景扩散        | `stabilityai/stable-diffusion-xl-base-1.0` | `src/diffusion/`    |
| 3D 前景         | OpenAI Shap-E (`text300M` + `transmitter`) | `src/threed/`       |
| 场景解析        | DeepSeek API (`deepseek-chat`)             | `src/parser/`       |
| Motion 文本编码 | CLIP ViT-B/32 (open_clip)                  | `motion_diffusion/` |
| 身份一致性评估  | CLIP ViT-B/32 (open_clip)                  | `evaluation/`       |
| FID 评估        | InceptionV3 (torchvision)                  | `evaluation/`       |

## 评估指标说明

| 指标                     | 含义                                                      | 方向         | 适用场景                                |
| ------------------------ | --------------------------------------------------------- | ------------ | --------------------------------------- |
| **Identity Consistency** | CLIP 余弦相似度 — 角色身份在多次生成间的一致性            | ↑ 越高越好   | 比较不同 prompt/seed 下角色外观是否一致 |
| **FID**                  | Fréchet Inception Distance — 生成背景 vs 真实背景分布距离 | ↓ 越低越好   | 评估背景生成质量与多样性                |
| **LPIPS Diversity**      | 感知多样性 — 生成样本间的 LPIPS 距离                      | ↑ 适中为好   | 避免模式坍塌                            |
| **Warping Error**        | 光流 Warping Error — 帧间像素级一致性                     | ↓ 越低越好   | T2V 场景 (T2I 中用于多图连贯性)         |
| **Pose Smoothness**      | SMPL 姿态加速度/速度统计                                  | ↓ 越低越平滑 | 评估 Motion Diffusion 生成的运动质量    |

## Motion Diffusion 模块在 T2I 中的角色

原始 proposal 中 Motion Diffusion 用于生成视频帧间的 SMPL 运动序列。
在 T2I 版本中，它被**重新定位为角色姿态控制器**：

- 从文本生成**单一 SMPL 姿态参数**（而非视频序列）
- 将生成的姿态注入 3D 前景角色（`src/threed/` 中的 Shap-E/DreamGaussian）
- 使角色可以按指定文本（如 "waving", "running pose"）摆出对应姿态
- 保留完整视频运动生成能力，便于未来扩展回 T2V

