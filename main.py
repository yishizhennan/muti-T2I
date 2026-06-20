#!/usr/bin/env python3
"""
Hybrid Hierarchical Text-to-Image Generation
── Motion Diffusion & Evaluation Demo ──

This script demonstrates:
1. Text-to-Pose generation using the Motion Diffusion Model (→ drives 3D character)
2. Bridge: Motion Diffusion output → T2I pipeline (pose → 3D foreground generation)
3. Comprehensive evaluation of generated images (identity, background, temporal)
4. Ablation study comparing identity preservation vs. computational cost

Usage:
    python main.py                      # Full demo (all modes)
    python main.py --mode generate      # Generate pose from text
    python main.py --mode bridge        # Bridge: motion → T2I (mock)
    python main.py --mode evaluate      # Run evaluation metrics
    python main.py --mode ablation      # Run ablation study
    python main.py --text "a person waving"  # Custom text prompt
    python main.py --output results.json     # Save results to JSON
    python main.py --visualize               # Save motion visualization PNG
"""

import matplotlib.pyplot as plt
from evaluation import (
    MetricsEvaluator,
    EvaluationResult,
    IdentityConsistencyMetric,
    TemporalCoherenceMetric,
    FIDMetric,
)
from motion_diffusion import (
    MotionDiffusionConfig,
    TextToMotionPipeline,
    MotionDenoiser,
    GaussianDiffusion,
)
import argparse
import sys
import os
import time
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # headless 服务器兼容

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ═══════════════════════════════════════════════════════════════
#  Demo 1: Motion Generation
# ═══════════════════════════════════════════════════════════════

def demo_motion_generation(text_prompts=None):
    """Demonstrate text-to-motion generation."""
    print("\n" + "=" * 60)
    print("  DEMO: Motion Diffusion - Text-to-Motion Generation")
    print("=" * 60)

    config = MotionDiffusionConfig(
        max_seq_len=60,
        ddim_steps=50,
        guidance_scale=2.5,
    )

    # Initialize pipeline (will use random weights if no checkpoint)
    pipeline = TextToMotionPipeline(config)
    pipeline.initialize()

    print("\n[Info] Using random weights (no pretrained checkpoint loaded).")
    print("[Info] For real results, train on HumanML3D or load a pretrained MDM checkpoint.\n")

    prompts = text_prompts or [
        "a person walks forward",
        "a person runs quickly",
        "a person jumps up and down",
        "a person walks forward then jumps",
    ]

    results = {}
    for prompt in prompts:
        print(f"\n{'─' * 40}")
        print(f"  Prompt: \"{prompt}\"")
        print(f"{'─' * 40}")

        output = pipeline.generate(
            text=prompt,
            seq_len=60,
            progress=False,  # Disable progress bar for cleaner output
            use_ddim=True,
        )

        motion = output['motion']  # (1, 60, 75)

        # Compute basic stats
        vel = torch.norm(motion[:, 1:] - motion[:, :-1], dim=-1).mean().item()
        # Second derivative: motion[t+1] - 2*motion[t] + motion[t-1]
        acc = torch.norm(
            motion[:, 2:] - 2 * motion[:, 1:-1] + motion[:, :-2],
            dim=-1
        ).mean().item()

        print(f"    Output shape:  {motion.shape}")
        print(
            f"    Motion range:  [{motion.min().item():.4f}, {motion.max().item():.4f}]")
        print(f"    Mean velocity: {vel:.4f}")
        print(f"    Mean accel:    {acc:.4f}")

        results[prompt] = output

    return results


# ═══════════════════════════════════════════════════════════════
#  Demo 2: Bridge — Motion Diffusion → T2I Pipeline
# ═══════════════════════════════════════════════════════════════

def demo_bridge_to_t2i(text_prompt="a person waving"):
    """
    Demonstrate how Motion Diffusion output feeds into the T2I pipeline.

    Flow:
      1. Text → Motion Diffusion → SMPL pose parameters
      2. SMPL pose → drives 3D character (src/threed/)
      3. 3D character + SDXL background → composited T2I output

    This demo shows the interface contract; actual 3D rendering
    requires GPU + Shap-E/DreamGaussian installed.
    """
    print("\n" + "=" * 60)
    print("  DEMO: Motion Diffusion → T2I Pipeline Bridge")
    print("=" * 60)

    config = MotionDiffusionConfig(
        max_seq_len=60,
        ddim_steps=50,
        guidance_scale=2.5,
    )

    # Step 1: Generate SMPL pose from text
    print(f"\n[Step 1] Text → Motion Diffusion → SMPL Pose")
    print(f"  Input prompt: \"{text_prompt}\"")

    pipeline = TextToMotionPipeline(config)
    pipeline.initialize()
    output = pipeline.generate(text=text_prompt, seq_len=60, use_ddim=True)
    motion = output['motion']  # (1, 60, 75)

    # Extract a single pose (e.g., the middle frame)
    single_pose = motion[0, 30, :]  # (75,) — frame 30 of 60
    print(f"  Single pose shape: {single_pose.shape}")
    print(f"  Pose components:")
    print(f"    global_orient (3):  {single_pose[0:3].tolist()}")
    print(
        f"    body_pose (69):     [{single_pose[3:6].mean():.4f} ... {single_pose[-9:-6].mean():.4f}]  (mean per joint)")
    print(f"    transl (3):         {single_pose[-3:].tolist()}")

    # Step 2: Bridge interface — pose → T2I foreground
    print(f"\n[Step 2] SMPL Pose → 3D Character Generation (Mock)")
    print(f"  → src/threed/sds_generator.py receives pose parameters")
    print(f"  → Drives Shap-E / DreamGaussian character rigging")
    print(f"  → Renders RGBA foreground at specified bbox")

    # Build bridge payload
    bridge_payload = {
        "pose": single_pose.cpu().numpy().tolist(),
        "global_orient": single_pose[0:3].cpu().numpy().tolist(),
        "body_pose": single_pose[3:-3].cpu().numpy().tolist(),
        "transl": single_pose[-3:].cpu().numpy().tolist(),
        "text_prompt": text_prompt,
    }
    print(f"  Bridge payload keys: {list(bridge_payload.keys())}")
    print(f"  → Ready for src.threed.sds_generator.render_with_pose()")

    # Step 3: Background + Composite (mock)
    print(f"\n[Step 3] Background + Composite (uses src/diffusion/ + src/composite/)")
    print(f"  → SDXL generates background from scene description")
    print(f"  → Alpha compositing with Poisson blending")
    print(f"  → Output: final T2I image")

    print(f"\n[Bridge complete] Integration interface verified.")
    print(f"  Full pipeline: text → (parser) → {text_prompt}")
    print(f"  → (motion) → SMPL pose → (3D render) → RGBA foreground")
    print(f"  → (SDXL) → background → (composite) → final image")

    return bridge_payload, motion


# ═══════════════════════════════════════════════════════════════
#  Demo 3: Evaluation Metrics
# ═══════════════════════════════════════════════════════════════

def demo_evaluation():
    """Demonstrate evaluation metrics with synthetic T2I data.

    In T2I context, metrics are adapted:
    - Identity Consistency: character appearance across different generations
    - Temporal Coherence: frame-to-frame smoothness (multi-view / T2V use)
    - Background Diversity (FID): generated vs. real background distribution
    """
    print("\n" + "=" * 60)
    print("  DEMO: Evaluation Metrics on Synthetic Data")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Create synthetic video frames ──
    N, H, W = 30, 256, 256
    print(f"\n[1] Creating synthetic video frames ({N}, 3, {H}, {W})...")

    # Simulate a character moving across frames (with slight noise for identity drift)
    frames = []
    for i in range(N):
        # Background gradient
        x = torch.linspace(-1, 1, W)
        y = torch.linspace(-1, 1, H)
        yy, _ = torch.meshgrid(y, x, indexing='ij')
        bg = 0.3 + 0.2 * yy  # vertical gradient

        # Character: a circle that moves right
        char_x = int(W * 0.2 + i * (W * 0.6 / N))
        char_y = H // 2
        radius = 40

        yy_idx, xx_idx = torch.meshgrid(
            torch.arange(H), torch.arange(W), indexing='ij'
        )
        dist = torch.sqrt((xx_idx - char_x) ** 2 + (yy_idx - char_y) ** 2)
        char_mask = (dist < radius).float()

        # Character color changes slightly (simulating identity drift)
        char_color = torch.tensor([0.8, 0.2 + 0.005 * i, 0.3])

        frame = torch.zeros(3, H, W)
        for c in range(3):
            frame[c] = bg * 0.7 + char_mask * char_color[c] * 0.8

        # Add small noise
        frame += torch.randn(3, H, W) * 0.02
        frame = frame.clamp(0, 1)
        frames.append(frame)

    video_frames = torch.stack(frames)  # (N, 3, H, W)

    # ── Create synthetic motion params ──
    print("[2] Creating synthetic SMPL motion parameters...")
    T = N
    D = 75
    t = torch.linspace(0, 2 * np.pi, T)
    motion = torch.zeros(T, D)
    # Sinusoidal global rotation and translation
    motion[:, 0] = 0.3 * torch.sin(t)       # global_orient x
    motion[:, 1] = 0.1 * torch.cos(t * 2)   # global_orient y
    motion[:, 72] = t / (2 * np.pi) * 2.0   # transl x (walking forward)
    motion[:, 74] = 0.05 * torch.sin(t * 3)  # transl z (bobbing)
    motion += torch.randn(T, D) * 0.02       # small noise

    # ── Create synthetic background frames ──
    print("[3] Creating synthetic background frames...")
    bg_frames = []
    for i in range(N):
        x = torch.linspace(-1, 1, W)
        y = torch.linspace(-1, 1, H)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        bg = 0.3 + 0.3 * yy + 0.1 * torch.sin(xx * 5 + i * 0.1)
        frame = bg.unsqueeze(0).repeat(3, 1, 1)
        frame += torch.randn(3, H, W) * 0.03
        frame = frame.clamp(0, 1)
        bg_frames.append(frame)

    background_frames = torch.stack(bg_frames)
    real_frames = torch.stack(bg_frames) + torch.randn(N, 3, H, W) * 0.05
    real_frames = real_frames.clamp(0, 1)

    # ── Run all metrics ──
    print("\n[4] Running evaluation...\n")
    evaluator = MetricsEvaluator(device=device)

    start = time.time()
    result = evaluator.evaluate_all(
        video_frames=video_frames,
        motion_params=motion,
        background_frames=background_frames,
        real_background_frames=real_frames,
    )
    elapsed = time.time() - start

    # ── Print results ──
    print(f"  (evaluation took {elapsed:.1f}s)\n")
    print(result.summary())

    # ── Additional: temporal decay analysis ──
    print("\n[5] Identity consistency temporal decay analysis:")
    identity = IdentityConsistencyMetric(device=device)
    decay = identity.compute_temporal_decay(
        identity.extract_character_embeddings(video_frames)
    )
    print("  Frame Gap → Similarity:")
    for gap, sim in list(decay.items())[:10]:
        bar = "█" * int(sim * 40)
        print(f"    gap={gap:3d}: {sim:.4f} {bar}")

    return result


# ═══════════════════════════════════════════════════════════════
#  Demo 4: Ablation Study
# ═══════════════════════════════════════════════════════════════

def demo_ablation():
    """Demonstrate ablation study framework."""
    print("\n" + "=" * 60)
    print("  DEMO: Ablation Study Framework")
    print("=" * 60)

    N, H, W = 30, 256, 256

    # Simulate different model variants with varying identity drift
    print("\n[Simulating 4 model variants with different identity preservation levels]")

    variants = {}
    for v_idx, drift_level in enumerate([0.0, 0.01, 0.03, 0.08]):
        label = f"Variant {v_idx+1} (drift={drift_level:.2f})"
        frames = []
        for i in range(N):
            x = torch.linspace(-1, 1, W)
            y = torch.linspace(-1, 1, H)
            yy, _ = torch.meshgrid(y, x, indexing='ij')
            bg = 0.3 + 0.2 * yy

            char_x = int(W * 0.2 + i * (W * 0.6 / N))
            char_y = H // 2
            radius = 40

            yy_idx, xx_idx = torch.meshgrid(
                torch.arange(H), torch.arange(W), indexing='ij')
            dist = torch.sqrt((xx_idx - char_x) ** 2 + (yy_idx - char_y) ** 2)
            char_mask = (dist < radius).float()

            # Identity drift: character color changes
            char_color = torch.tensor([0.8, 0.2 + drift_level * i, 0.3])
            frame = torch.zeros(3, H, W)
            for c in range(3):
                frame[c] = bg * 0.7 + char_mask * char_color[c] * 0.8
            frame += torch.randn(3, H, W) * 0.02
            frame = frame.clamp(0, 1)
            frames.append(frame)

        variants[label] = torch.stack(frames)

    # Run ablation
    evaluator = MetricsEvaluator()
    # hypothetical FLOPs (lower = more efficient)
    flops_estimated = [100, 80, 50, 30]

    print("\n" + "─" * 50)
    print(f"{'Variant':<30} {'Identity↑':>10} {'Warp Err↓':>12} {'FLOPs':>10}")
    print(f"{'─' * 50}")

    results_table = []
    for (label, frames), flops in zip(variants.items(), flops_estimated):
        ident = evaluator.identity_metric.evaluate(frames)
        temp = evaluator.temporal_metric.compute_warping_error(frames)
        results_table.append({
            'label': label,
            'identity': ident['identity_consistency'],
            'warping_error': temp['warping_error'],
            'flops': flops,
        })
        print(
            f"{label:<30} {ident['identity_consistency']:>10.4f} {temp['warping_error']:>12.6f} {flops:>10.0f}")

    print(f"{'─' * 50}")
    print(
        "\n[Analysis] Trade-off between identity preservation and computational cost:")
    print("  Higher drift → lower identity consistency → worse temporal coherence.")
    print("  In real models, 3D-aware methods should outperform pure 2D diffusion on identity,")
    print("  potentially at higher computational cost (offset by efficient rendering).")

    return results_table


# ═══════════════════════════════════════════════════════════════
#  Visualization
# ═══════════════════════════════════════════════════════════════

def visualize_motion(
    motion: torch.Tensor,
    title: str = "Motion Diffusion Output",
    output_path: str = None,
    max_curves: int = 6,
):
    """
    Generate a visual dashboard of the generated SMPL motion.

    Plots:
      - Top-left:   Root trajectory (transl x, y, z)
      - Top-right:  Selected joint rotation curves
      - Bottom-left:  Velocity & acceleration norms
      - Bottom-right: Motion heatmap (all dims × time)

    Args:
        motion: (1, T, 75) or (T, 75) tensor
        title: plot title
        output_path: path to save PNG (default: auto-generated)
        max_curves: max joint curves to show in top-right
    """
    # Normalize shape to (T, 75)
    if motion.dim() == 3:
        motion = motion[0]
    motion_np = motion.cpu().numpy()
    T = motion_np.shape[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── 1. Root Trajectory (transl: indices 72, 73, 74) ──
    ax1 = axes[0, 0]
    ax1.plot(motion_np[:, 72], label="transl x (forward)", linewidth=1.5)
    ax1.plot(motion_np[:, 73], label="transl y (up)", linewidth=1.5)
    ax1.plot(motion_np[:, 74], label="transl z (lateral)", linewidth=1.5)
    ax1.set_title("Root Translation")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Value")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── 2. Selected Joint Rotations ──
    ax2 = axes[0, 1]
    # Pick equally spaced body joints (indices 3..71, every ~12th)
    joint_indices = list(range(3, 72, max(1, 69 // max_curves)))[:max_curves]
    colors = plt.cm.tab10(np.linspace(0, 1, len(joint_indices)))
    for idx, c in zip(joint_indices, colors):
        ax2.plot(motion_np[:, idx], color=c, linewidth=0.8,
                 label=f"joint {idx}", alpha=0.8)
    ax2.set_title(f"Body Joint Rotations ({len(joint_indices)} selected)")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Axis-angle value")
    if len(joint_indices) <= 8:
        ax2.legend(fontsize=6, ncol=2)
    ax2.grid(True, alpha=0.3)

    # ── 3. Velocity & Acceleration Norms ──
    ax3 = axes[1, 0]
    vel = np.linalg.norm(motion_np[1:] - motion_np[:-1], axis=1)
    acc_full = np.zeros(T)
    acc_full[2:] = np.linalg.norm(
        motion_np[2:] - 2 * motion_np[1:-1] + motion_np[:-2], axis=1
    )
    ax3.plot(vel, label="Velocity ||Δm||", linewidth=1.2, color="steelblue")
    ax3.plot(acc_full, label="Acceleration ||Δ²m||",
             linewidth=1.2, color="coral", alpha=0.7)
    ax3.set_title("Motion Smoothness")
    ax3.set_xlabel("Frame")
    ax3.set_ylabel("Norm")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── 4. Full Motion Heatmap ──
    ax4 = axes[1, 1]
    im = ax4.imshow(motion_np.T, aspect="auto", cmap="RdBu_r",
                    interpolation="bilinear", vmin=-0.5, vmax=0.5)
    ax4.set_title("Motion Heatmap (75 dims × T frames)")
    ax4.set_xlabel("Frame")
    ax4.set_ylabel("Parameter dim")
    # Add horizontal lines to separate SMPL groups
    ax4.axhline(3, color="black", linewidth=0.8, linestyle="--")
    ax4.axhline(72, color="black", linewidth=0.8, linestyle="--")
    ax4.text(T / 2, 1.5, "global_orient", ha="center",
             va="center", fontsize=7, color="black", fontweight="bold")
    ax4.text(T / 2, 37.5, "body_pose (69)", ha="center",
             va="center", fontsize=7, color="black", fontweight="bold")
    ax4.text(T / 2, 73.5, "transl", ha="center",
             va="center", fontsize=7, color="black", fontweight="bold")
    plt.colorbar(im, ax=ax4, shrink=0.85)

    plt.tight_layout()

    # Save
    if output_path is None:
        safe_title = title.replace(" ", "_").replace('"', '').replace("'", "")
        output_path = f"motion_viz_{safe_title[:40]}.png"
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Visualize] Saved → {output_path}")

    return output_path


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Motion Diffusion Model & Evaluation Demo"
    )
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["all", "generate", "bridge", "evaluate", "ablation"],
        help="Demo mode (default: all)"
    )
    parser.add_argument(
        "--text", type=str, nargs="*",
        help="Text prompt(s) for motion generation"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for JSON results"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to use (cpu/cuda)"
    )
    parser.add_argument(
        "--visualize", action="store_true", default=False,
        help="Generate motion visualization PNG"
    )
    parser.add_argument(
        "--vis-output", type=str, default=None,
        help="Output path for visualization PNG (default: auto-named)"
    )

    args = parser.parse_args()

    motion_for_viz = None
    viz_title = "Motion Diffusion Output"

    if args.mode in ["all", "generate"]:
        results = demo_motion_generation(args.text)
        if args.visualize and results:
            # Visualize the first result
            first_key = list(results.keys())[0]
            motion_for_viz = results[first_key]['motion']
            viz_title = f'Motion: "{first_key}"'

    if args.mode in ["all", "bridge"]:
        prompt = args.text[0] if args.text else "a person waving"
        bridge_result, motion = demo_bridge_to_t2i(prompt)
        if args.output:
            bridge_path = args.output.replace('.json', '_bridge.json')
            with open(bridge_path, 'w') as f:
                json.dump(bridge_result, f, indent=2)
            print(f"\n[Saved] Bridge payload → {bridge_path}")
        if args.visualize and motion_for_viz is None:
            motion_for_viz = motion
            viz_title = f'Bridge Pose: "{prompt}"'

    if args.mode in ["all", "evaluate"]:
        result = demo_evaluation()
        if args.output:
            result.to_json(args.output)
            print(f"\n[Saved] Evaluation results → {args.output}")

    if args.mode in ["all", "ablation"]:
        tables = demo_ablation()
        if args.output:
            ablation_path = args.output.replace('.json', '_ablation.json')
            with open(ablation_path, 'w') as f:
                json.dump(tables, f, indent=2)
            print(f"\n[Saved] Ablation results → {ablation_path}")

    # ── Visualization (after all modes) ──
    if args.visualize and motion_for_viz is not None:
        vis_path = args.vis_output
        visualize_motion(motion_for_viz, title=viz_title, output_path=vis_path)

    print("\n" + "=" * 60)
    print("  Demo complete! ")
    print("  Note: For real motion generation, train on HumanML3D")
    print("  or load a pretrained MDM/MotionDiffuse checkpoint.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
