"""
合成 & 协调模块 —— 将 3D 前景与 2D 背景融合为最终图像
"""

import numpy as np
from PIL import Image, ImageFilter
from typing import Optional, Tuple


class ImageCompositor:
    """
    图像合成器 —— 将 RGBA 前景与 RGB 背景融合。

    三种融合策略：
    1. Alpha Blending: 直接 alpha 混合
    2. Poisson Blending: 泊松融合（消除边缘接缝）
    3. Simple Harmonization: 亮度/色彩匹配 + 边缘羽化
    """

    def __init__(
        self,
        blend_sigma: float = 3.0,
        lighting_correction: bool = True,
    ):
        self.blend_sigma = blend_sigma
        self.lighting_correction = lighting_correction

    def composite(
        self,
        foreground: Image.Image,
        foreground_mask: Image.Image,
        background: Image.Image,
        layout_bbox: Tuple[float, float, float, float],
        method: str = "alpha_blend",
    ) -> Image.Image:
        """
        合成前景与背景。

        Args:
            foreground: RGBA 前景图像
            foreground_mask: Alpha mask (L 模式)
            background: RGB 背景图像
            layout_bbox: (x, y, w, h) 归一化 0-1 坐标
            method: "alpha_blend" | "poisson" | "simple"

        Returns:
            RGB 合成图像
        """
        bg_w, bg_h = background.size

        # layout_bbox (x, y, w, h) 归一化 0-1 —— 决定位置, 等比缩放
        box_w = int(layout_bbox[2] * bg_w)
        box_h = int(layout_bbox[3] * bg_h)
        box_x = int(layout_bbox[0] * bg_w)
        box_y = int(layout_bbox[1] * bg_h)

        # 等比缩放: 保持宽高比, 适应 layout box
        fg_resized = self._resize_keep_aspect(foreground, box_w, box_h)
        mask_resized = self._resize_keep_aspect(foreground_mask, box_w, box_h)
        fg_w, fg_h = fg_resized.size

        # 居中放在 layout box 内
        offset_x = box_x + (box_w - fg_w) // 2
        offset_y = box_y + (box_h - fg_h) // 2
        offset_x = max(0, min(offset_x, bg_w - fg_w))
        offset_y = max(0, min(offset_y, bg_h - fg_h))

        if method == "poisson":
            return self._poisson_blend(
                fg_resized, mask_resized, background,
                offset_x, offset_y,
            )
        elif method == "simple":
            return self._simple_harmonize(
                fg_resized, mask_resized, background,
                offset_x, offset_y,
            )
        else:
            return self._alpha_blend(
                fg_resized, mask_resized, background,
                offset_x, offset_y,
            )

    def _resize_keep_aspect(self, image: Image.Image, target_w: int, target_h: int) -> Image.Image:
        """保持宽高比缩放"""
        iw, ih = image.size
        scale = min(target_w / iw, target_h / ih)
        new_w, new_h = int(iw * scale), int(ih * scale)
        return image.resize((new_w, new_h), Image.LANCZOS)

    def _alpha_blend(
        self,
        fg: Image.Image,
        mask: Image.Image,
        bg: Image.Image,
        offset_x: int,
        offset_y: int,
    ) -> Image.Image:
        """
        标准 Alpha 混合：
        result = alpha * fg + (1 - alpha) * bg
        """
        bg_copy = bg.copy()
        fg_rgba = fg.convert("RGBA")
        mask_blur = mask.filter(ImageFilter.GaussianBlur(self.blend_sigma))

        # 创建带 alpha 的前景
        composite = Image.new("RGBA", bg_copy.size, (0, 0, 0, 0))

        # 用 mask 作为 alpha
        fg_with_alpha = fg_rgba.copy()
        fg_with_alpha.putalpha(mask_blur)

        composite.paste(fg_with_alpha, (offset_x, offset_y), mask_blur)
        bg_copy.paste(composite, (0, 0), composite)

        return bg_copy.convert("RGB")

    def _simple_harmonize(
        self,
        fg: Image.Image,
        mask: Image.Image,
        bg: Image.Image,
        offset_x: int,
        offset_y: int,
    ) -> Image.Image:
        """
        简单协调：亮度匹配 + Alpha 混合。
        """
        fg_np = np.array(fg.convert("RGB")).astype(np.float32)
        mask_np = np.array(mask).astype(np.float32) / 255.0
        bg_np = np.array(bg).astype(np.float32)

        if self.lighting_correction:
            # 匹配背景区域的平均亮度和色彩
            fg_w, fg_h = fg.size
            bg_region = bg_np[
                offset_y:offset_y + fg_h,
                offset_x:offset_x + fg_w
            ]

            if bg_region.size > 0:
                # 计算背景局部统计量
                bg_mean = bg_region.mean(axis=(0, 1))
                bg_std = bg_region.std(axis=(0, 1)) + 1e-6

                # 前景统计量
                fg_mask_3ch = np.stack([mask_np] * 3, axis=-1)
                fg_masked = fg_np * fg_mask_3ch
                fg_nonzero = fg_mask_3ch > 0.1
                if fg_nonzero.sum() > 0:
                    fg_mean = (fg_masked.sum(axis=(0, 1)) /
                               fg_nonzero.sum(axis=(0, 1)))
                    fg_std = np.sqrt(
                        ((fg_masked - fg_mean) ** 2 * fg_mask_3ch).sum(axis=(0, 1))
                        / fg_nonzero.sum(axis=(0, 1))
                    ) + 1e-6

                    # 色彩转移: 只改变不透明像素, 边缘靠 mask 自然混合
                    opaque = mask_np > 0.5
                    fg_np[opaque] = (fg_np[opaque] - fg_mean) / \
                        fg_std * bg_std + bg_mean
                    fg_np[opaque] = np.clip(fg_np[opaque], 0, 255)

        # 羽化 mask 边缘
        mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8))
        mask_blur = mask_pil.filter(ImageFilter.GaussianBlur(self.blend_sigma))
        mask_blur_np = np.array(mask_blur).astype(np.float32) / 255.0
        mask_blur_3ch = np.stack([mask_blur_np] * 3, axis=-1)

        # 混合
        bg_copy = bg_np.copy()
        fg_h, fg_w = fg_np.shape[:2]
        region = bg_copy[offset_y:offset_y + fg_h, offset_x:offset_x + fg_w]
        blended = fg_np * mask_blur_3ch + region * (1 - mask_blur_3ch)
        bg_copy[offset_y:offset_y + fg_h, offset_x:offset_x + fg_w] = blended

        return Image.fromarray(bg_copy.astype(np.uint8))

    def _poisson_blend(
        self,
        fg: Image.Image,
        mask: Image.Image,
        bg: Image.Image,
        offset_x: int,
        offset_y: int,
    ) -> Image.Image:
        """
        泊松融合 —— 消除前景-背景的明显接缝。
        需要 opencv-contrib-python。
        """
        try:
            import cv2
        except ImportError:
            print("[Composite] opencv not available, falling back to alpha_blend")
            return self._alpha_blend(fg, mask, bg, offset_x, offset_y)

        fg_np = np.array(fg.convert("RGB"))
        mask_np = np.array(mask)
        bg_np = np.array(bg)

        fg_h, fg_w = fg_np.shape[:2]

        # 计算中心点
        center = (offset_x + fg_w // 2, offset_y + fg_h // 2)

        # OpenCV 泊松融合
        try:
            result = cv2.seamlessClone(
                fg_np, bg_np, mask_np, center, cv2.NORMAL_CLONE
            )
            return Image.fromarray(result)
        except cv2.error as e:
            print(f"[Composite] Poisson blend failed: {e}, using alpha_blend")
            return self._alpha_blend(fg, mask, bg, offset_x, offset_y)
