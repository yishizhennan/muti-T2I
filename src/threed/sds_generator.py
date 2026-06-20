"""
前景物体生成 —— 三后端架构

- inpainting : SDXL text-to-image + 白底减法 (默认, 零额外依赖)
- shape      : Shap-E text→3D mesh→render (纯 PyTorch, pip install shap-e)
- dreamgaussian : DreamGaussian subprocess (需 CUDA 编译, 可选)
"""

import os
import sys
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


# ─── 输出数据类型 ──────────────────────────────────

@dataclass
class RenderOutput:
    image: Image.Image          # RGBA 前景
    mask: Image.Image           # Alpha mask (L 模式)
    depth: Optional[Image.Image] = None


# ─── 生成器 ────────────────────────────────────────

class SDSGenerator:
    """前景物体生成器。backend: inpainting | shape | dreamgaussian"""

    def __init__(
        self,
        backend: str = "inpainting",
        dreamgaussian_path: str = "./dreamgaussian",
        inpainting_model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        sds_steps: int = 500,
        camera_dist: float = 1.5,
        resolution: int = 512,
        device: Optional[str] = None,
        # 以下参数仅用于旧接口兼容，不实际使用
        representation: str = "",
        sds_lr: float = 0.01,
        guidance_model: str = "",
    ):
        self.backend = backend
        self.dg_path = Path(dreamgaussian_path)
        self.sds_steps = sds_steps
        self.camera_dist = camera_dist
        self.resolution = resolution
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = None  # SDXL pipeline cache

        # 自动检测后端可用性
        if backend == "dreamgaussian" and not (self.dg_path / "main.py").exists():
            print("[3D] ⚠ DreamGaussian not found, fallback → inpainting")
            self.backend = "inpainting"
        if backend == "shape":
            try:
                import shap_e  # noqa: F401
            except ImportError:
                print("[3D] ⚠ shap-e not installed, fallback → inpainting")
                print("[3D]    pip install -e shap-e")
                self.backend = "inpainting"

    # ─── 主入口 ──────────────────────────────────

    def generate(self, prompt: str, camera_view: str = "front") -> RenderOutput:
        print(f"\n[3D] ========== Foreground ==========")
        print(f"[3D] Prompt:   {prompt}")
        print(f"[3D] Backend:  {self.backend}")

        if self.backend == "inpainting":
            return self._run_sdxl(prompt)
        elif self.backend == "shape":
            return self._run_shap_e(prompt, camera_view)
        elif self.backend == "dreamgaussian":
            return self._run_dreamgaussian(prompt, camera_view)
        else:
            return self._placeholder(prompt)

    # ═══════════════════════════════════════════════
    # 后端: SDXL Text-to-Image (白底前景)
    # ═══════════════════════════════════════════════

    def _load_sdxl(self):
        if self._pipe is not None:
            return
        from diffusers import StableDiffusionXLPipeline
        model = "stabilityai/stable-diffusion-xl-base-1.0"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"[3D] Loading {model} ...")
        self._pipe = StableDiffusionXLPipeline.from_pretrained(
            model, torch_dtype=dtype,
            variant="fp16" if self.device == "cuda" else None,
            use_safetensors=True,
        ).to(self.device)
        if self.device == "cuda":
            self._pipe.enable_attention_slicing()
        print("[3D] ✓ SDXL loaded")

    def _run_sdxl(self, prompt: str) -> RenderOutput:
        try:
            self._load_sdxl()
        except Exception as e:
            print(f"[3D] ⚠ SDXL load failed: {e}")
            return self._placeholder(prompt)

        size = min(self.resolution,
                   512) if self.device == "cpu" else self.resolution
        steps = 20

        pos = f"{prompt}, full body, standing pose, plain white background, isolated, studio lighting, photorealistic"
        neg = "low quality, blurry, distorted, ugly, bad anatomy, cropped, shadows on background, scenery"

        print(f"[3D] Generating {size}×{size}, {steps} steps...")
        gen = torch.Generator(device=self.device).manual_seed(
            hash(prompt) % (2**31))

        try:
            with torch.inference_mode():
                out = self._pipe(prompt=pos, negative_prompt=neg,
                                 height=size, width=size,
                                 num_inference_steps=steps,
                                 guidance_scale=7.5, generator=gen)
        except Exception as e:
            print(f"[3D] ⚠ SDXL failed: {e}")
            return self._placeholder(prompt)

        img = out.images[0]
        arr = np.array(img)
        print(
            f"[3D] Stats: mean={arr.mean():.0f} min={arr.min()} max={arr.max()}")
        if arr.mean() > 250 or arr.mean() < 10:
            print(f"[3D] ⚠ Near-uniform output, fallback")
            return self._placeholder(prompt)

        rgba, mask = self._bg_subtract(img)
        if size != self.resolution:
            rgba = rgba.resize(
                (self.resolution, self.resolution), Image.LANCZOS)
            mask = mask.resize(
                (self.resolution, self.resolution), Image.LANCZOS)

        print(f"[3D] ✓ Done: {rgba.size}")
        return RenderOutput(image=rgba, mask=mask)

    # ═══════════════════════════════════════════════
    # 后端: Shap-E (text → 3D mesh → render)
    # ═══════════════════════════════════════════════

    def _load_shap_e(self):
        if hasattr(self, '_se_loaded') and self._se_loaded:
            return
        print("[3D] Loading Shap-E ...")
        from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
        from shap_e.models.download import load_model, load_config

        self._se_dev = torch.device(self.device)
        self._se_diff = diffusion_from_config(load_config("diffusion"))
        self._se_txm = load_model("text300M", device=self._se_dev)
        # 用 transmitter (含 STF 纹理场) 而非 decoder
        self._se_xm = load_model("transmitter", device=self._se_dev)
        self._se_loaded = True
        print("[3D] ✓ Shap-E loaded")

    def _run_shap_e(self, prompt: str, camera_view: str) -> RenderOutput:
        try:
            self._load_shap_e()
        except Exception as e:
            print(f"[3D] ⚠ Shap-E: {e}")
            return self._placeholder(prompt)

        from shap_e.diffusion.sample import sample_latents
        from shap_e.util.notebooks import decode_latent_mesh

        print("[3D] Sampling 3D latent (~30-60s)...")
        try:
            latents = sample_latents(
                batch_size=1, model=self._se_txm, diffusion=self._se_diff,
                guidance_scale=15.0, model_kwargs=dict(texts=[prompt]),
                progress=True, clip_denoised=True,
                use_fp16=(self.device == "cuda"),
                use_karras=True, karras_steps=64,
                sigma_min=1e-3, sigma_max=160, s_churn=0,
                device=self._se_dev,
            )
        except Exception as e:
            print(f"[3D] ⚠ Sampling: {e}")
            return self._placeholder(prompt)

        print("[3D] Decoding mesh...")
        try:
            mesh = decode_latent_mesh(self._se_xm, latents[0])
        except Exception as e:
            print(f"[3D] ⚠ Decode: {e}")
            return self._placeholder(prompt)

        if mesh is None:
            print("[3D] ⚠ Empty mesh")
            return self._placeholder(prompt)

        # TorchMesh → trimesh (保留 Shap-E 顶点色)
        import trimesh
        vcolors = None
        if hasattr(mesh, 'vertex_channels') and mesh.vertex_channels:
            # Shap-E STF 解码器给的颜色: {"R":..., "G":..., "B":...}
            ch = mesh.vertex_channels
            if all(k in ch for k in ('R', 'G', 'B')):
                vcolors = torch.stack([ch['R'], ch['G'], ch['B']], dim=-1)
                vcolors = vcolors.detach().cpu().numpy()
                print(f"[3D] ✓ Found vertex colors: {vcolors.shape}")

        if hasattr(mesh, 'tri_mesh'):
            mesh = mesh.tri_mesh()
        if not hasattr(mesh, 'vertices') and hasattr(mesh, 'verts'):
            v = np.asarray(mesh.verts).reshape(-1, 3)
            f = np.asarray(mesh.faces).reshape(-1, 3)
            mesh = trimesh.Trimesh(vertices=v, faces=f)

        # 应用顶点色
        if vcolors is not None:
            mesh.visual.vertex_colors = vcolors
            print(f"[3D] ✓ Vertex colors applied")

        # Shap-E 用 Z-up 坐标系, 转为 Y-up 以便相机水平正视
        import trimesh.transformations as tf
        mesh.apply_transform(tf.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        print(f"[3D] ✓ Rotated Z-up → Y-up")

        nv = len(np.asarray(mesh.vertices) if hasattr(
            mesh, 'vertices') else mesh.verts)
        nf = len(np.asarray(mesh.faces) if hasattr(mesh, 'faces') else [])
        print(f"[3D] ✓ Mesh: {nv}v {nf}f")

        # Render — 用 self.resolution 而非硬编码 512
        rgba, mask = self._render_mesh(mesh, camera_view, size=self.resolution)
        print(f"[3D] ✓ Render: {rgba.size}")
        return RenderOutput(image=rgba, mask=mask)

    def _render_mesh(self, mesh, view: str, size: int = 512):
        """trimesh → pyrender → matplotlib 三级降级, 用顶点色"""
        import trimesh

        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)

        # 从 mesh 获取顶点色 (用于 matplotlib 降级)
        if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            colors = np.asarray(mesh.visual.vertex_colors)[:, :3]
        else:
            colors = ((mesh.vertex_normals + 1) / 2 * 255).astype(np.uint8)

        # 1) trimesh (支持顶点色)
        try:
            import trimesh
            data = mesh.scene().save_image(
                resolution=[size, size], visible=True)
            img = Image.open(trimesh.util.wrap_as_stream(data)).convert("RGBA")
            arr = np.array(img)
            is_bg = (arr[:, :, 0] > 245) & (
                arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
            return img, Image.fromarray(((~is_bg)*255).astype(np.uint8), "L")
        except Exception:
            pass

        # 2) pyrender
        try:
            import pyrender
            scene = pyrender.Scene(
                bg_color=[0, 0, 0, 0], ambient_light=[0.6, 0.6, 0.6])
            pm = pyrender.Mesh.from_trimesh(mesh, smooth=True)
            scene.add(pm)
            cam = pyrender.PerspectiveCamera(yfov=np.pi/3)
            pose = self._cam_pose(view)
            scene.add(cam, pose=pose)
            scene.add(pyrender.DirectionalLight([1, 1, 1], 3), pose=pose)
            r = pyrender.OffscreenRenderer(size, size)
            color, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)
            r.delete()
            return Image.fromarray(color, "RGBA"), Image.fromarray((color[:, :, 3] > 0).astype(np.uint8)*255, "L")
        except Exception:
            pass

        # 3) matplotlib (用顶点色, 精确输出尺寸)
        try:
            import matplotlib.pyplot as plt
            import io
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            dpi = 100
            fig = plt.figure(figsize=(size/dpi, size/dpi), dpi=dpi)
            ax = fig.add_subplot(111, projection='3d')
            tri = Poly3DCollection(
                verts[faces], alpha=1.0, linewidth=0.1, edgecolor='gray')
            if colors is not None:
                tri.set_facecolor(colors[faces].mean(axis=1) / 255.0)
            else:
                tri.set_facecolor('lightgray')
            ax.add_collection3d(tri)
            ax.azim = {"front": 0, "three-quarter": 45,
                       "side": 90}.get(view, 0)
            ax.elev = 0  # 水平视角, 不俯视
            ax.axis('off')
            ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
            ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
            ax.set_zlim(verts[:, 2].min(), verts[:, 2].max())
            ax.set_box_aspect([1, 1, 1])
            buf = io.BytesIO()
            plt.savefig(buf, format='png', transparent=True,
                        bbox_inches=None, dpi=dpi, pad_inches=0)
            plt.close()
            buf.seek(0)
            img = Image.open(buf).convert("RGBA")
        except Exception:
            p = self._placeholder("render fail")
            return p.image, p.mask

        arr = np.array(img)
        is_bg = (arr[:, :, 0] > 245) & (
            arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
        return img, Image.fromarray(((~is_bg)*255).astype(np.uint8), "L")

    def _cam_pose(self, view):
        theta = {"front": 0, "three-quarter": np.pi /
                 4, "side": np.pi/2}.get(view, 0)
        c, s = np.cos(theta), np.sin(theta)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[2, 3] = 2.0
        return pose

    # ═══════════════════════════════════════════════
    # 后端: DreamGaussian (subprocess, 需预装)
    # ═══════════════════════════════════════════════

    def _run_dreamgaussian(self, prompt: str, camera_view: str) -> RenderOutput:
        work = Path(tempfile.mkdtemp(prefix="dg_"))
        print(f"[3D] Work dir: {work}")
        try:
            main = self.dg_path / "main.py"
            cmd = [sys.executable, str(main), "--config", "configs/text.yaml",
                   f"prompt={prompt}", f"save_path=fg",
                   f"outdir={work}", f"iters={self.sds_steps}",
                   f"radius={self.camera_dist}"]
            r = subprocess.run(cmd, capture_output=True,
                               text=True, timeout=600, cwd=str(self.dg_path))
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-300:])
            print("[3D] ✓ 3DGS done, meshing + rendering...")

            main2 = self.dg_path / "main2.py"
            cmd2 = [sys.executable, str(main2), "--config", "configs/text.yaml",
                    f"prompt={prompt}", f"save_path=fg", f"outdir={work}"]
            subprocess.run(cmd2, capture_output=True, text=True,
                           timeout=300, cwd=str(self.dg_path))

            objs = list(work.glob("**/*.obj"))
            if objs:
                render_dir = work / "renders"
                render_dir.mkdir(exist_ok=True)
                subprocess.run([sys.executable, "-m", "kiui.render", str(objs[0]),
                               "--save", str(render_dir), "--wogui"],
                               capture_output=True, text=True, timeout=120, cwd=str(self.dg_path))
                pngs = sorted(render_dir.glob("*.png"))
                if pngs:
                    idx = {"front": 0, "three-quarter": 1,
                           "side": 2}.get(camera_view, 0)
                    img = Image.open(pngs[idx] if idx < len(
                        pngs) else pngs[0]).convert("RGBA")
                    mask = self._extract_mask(img)
                    return RenderOutput(image=img, mask=mask)

            raise RuntimeError("No render output")
        except Exception as e:
            print(f"[3D] ⚠ DG error: {e}, fallback → SDXL")
            self._pipe = None
            return self._run_sdxl(prompt)

    # ═══════════════════════════════════════════════
    # 共享工具
    # ═══════════════════════════════════════════════

    def _bg_subtract(self, img: Image.Image, thr: int = 230) -> Tuple[Image.Image, Image.Image]:
        """白色背景减法: 接近白色的像素 → 透明"""
        arr = np.array(img).astype(np.float32)
        alpha = np.clip((255 - arr.max(axis=2)) / (255 - thr), 0, 1)
        alpha = (alpha * 255).astype(np.uint8)

        mask = Image.fromarray(alpha, "L")
        mask = mask.filter(ImageFilter.MaxFilter(3))
        mask = mask.filter(ImageFilter.GaussianBlur(2))
        mask_arr = ((np.array(mask) > 20) * 255).astype(np.uint8)
        mask = Image.fromarray(mask_arr, "L")

        rgba = img.convert("RGBA")
        rgba.putalpha(mask)
        return rgba, mask

    def _extract_mask(self, img: Image.Image) -> Image.Image:
        """从白底图中提取 mask"""
        arr = np.array(img.convert("RGBA"))
        if arr.shape[2] == 4 and arr[:, :, 3].max() < 250:
            return Image.fromarray(arr[:, :, 3], "L")
        is_bg = (arr[:, :, 0] > 240) & (
            arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
        return Image.fromarray(((~is_bg)*255).astype(np.uint8), "L")

    def _placeholder(self, prompt: str) -> RenderOutput:
        size = self.resolution
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        cy, cx = size//2, size//2
        ry, rx = int(size*.45), int(size*.3)
        y, x = np.ogrid[:size, :size]
        ellipse = ((x-cx)**2/rx**2 + (y-cy)**2/ry**2) <= 1
        arr[ellipse, 0] = arr[ellipse, 1] = arr[ellipse, 2] = 128
        arr[ellipse, 3] = 255
        rgba = Image.fromarray(arr, "RGBA")
        mask = Image.fromarray(arr[:, :, 3], "L")
        try:
            from PIL import ImageFont
            draw = ImageDraw.Draw(rgba)
            font = ImageFont.load_default()
            t = f"[Placeholder]\n{prompt[:60]}"
            b = draw.textbbox((0, 0), t, font=font)
            draw.text(((size-b[2]+b[0])//2, (size-b[3]+b[1])//2),
                      t, fill=(0, 0, 0, 255), font=font)
        except Exception:
            pass
        return RenderOutput(image=rgba, mask=mask)


# ─── CLI ──────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="A knight in red armor")
    ap.add_argument("--backend", default="inpainting")
    ap.add_argument("--dg_path", default="./dreamgaussian")
    ap.add_argument("--output", default="outputs/threed_test")
    ap.add_argument("--view", default="front")
    args = ap.parse_args()
    gen = SDSGenerator(backend=args.backend, dreamgaussian_path=args.dg_path)
    out = gen.generate(args.prompt, args.view)
    os.makedirs(args.output, exist_ok=True)
    out.image.save(os.path.join(args.output, "foreground.png"))
    out.mask.save(os.path.join(args.output, "mask.png"))
    print(f"Saved → {args.output}/")
