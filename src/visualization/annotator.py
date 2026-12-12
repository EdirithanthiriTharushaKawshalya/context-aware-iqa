"""
Image Annotation & Visual Markup Module

Provides decoupled rendering of bounding boxes, telemetry tags,
and isolated subject/face crop extraction for high-resolution event photographs.
"""

import os
from typing import Dict, Any, Optional
from PIL import Image, ImageDraw, ImageFont


class ImageAnnotator:
    """
    Renders clean, high-precision bounding boxes and metadata tags on PIL images
    without label collisions.
    """

    COLOR_SUBJECT = "#06b6d4"  # Cyan
    COLOR_FACE = "#f59e0b"     # Amber / Gold
    COLOR_DEFECT = "#ef4444"   # Red

    @staticmethod
    def get_font(size: int = 18) -> ImageFont.ImageFont:
        """Selects clean system font or falls back cleanly."""
        font_candidates = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for path in font_candidates:
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    @classmethod
    def draw_annotations(
        cls,
        img: Image.Image,
        localization: Dict[str, Any],
        show_subject: bool = True,
        show_face: bool = True,
        *,
        compact: bool = False,
        show_labels: bool = True,
    ) -> Image.Image:
        """
        Draws bounding boxes and non-overlapping labels on an image copy.
        """
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        w, h = img.size

        # Crisp proportional line width and font sizing
        line_w = max(1, round(min(w, h) * 0.0015)) if compact else max(2, int(min(w, h) * 0.003))
        font_size = max(10, round(min(w, h) * 0.013)) if compact else max(14, int(min(w, h) * 0.016))
        font = cls.get_font(font_size)

        if "subjects" in localization:
            for subject in localization["subjects"]:
                annotated = cls.draw_annotations(annotated,
                    dict(subject, subject_detected=True), show_subject, show_face,
                    compact=compact, show_labels=show_labels)
            return annotated

        def tag(label, x, edge_y, fill):
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            pad_x, pad_y = (max(2, font_size//5), max(1, font_size//8)) if compact else (6, 4)
            bw, bh = right-left+2*pad_x, bottom-top+2*pad_y
            x = max(0, min(x, w-bw))
            y = max(0, min(edge_y-bh, h-bh))
            draw.rectangle((x, y, x+bw, y+bh), fill=fill)
            draw.text((x+pad_x-left, y+pad_y-top), label, fill="white", font=font)

        # 1. Primary Subject Box
        subj_box = localization.get("subject_bbox")
        if show_subject and subj_box is not None and localization.get("subject_detected", False):
            sx1, sy1, sx2, sy2 = [float(c) for c in subj_box]
            conf = localization.get("subject_confidence", 0.0)
            subj_label = f"Subject [{conf*100:.0f}%]"

            # Draw crisp bounding box
            draw.rectangle([sx1, sy1, sx2, sy2], outline=cls.COLOR_SUBJECT, width=line_w)

            if show_labels:
                tag(subj_label, sx1, sy2, "#0e7490")

        # 2. Face / Head Region Box
        face_box = localization.get("face_bbox")
        if show_face and face_box is not None and localization.get("face_detected", False):
            fx1, fy1, fx2, fy2 = [float(c) for c in face_box]
            fconf = localization.get("face_confidence", 0.0)
            face_label = f"Face [{fconf*100:.0f}%]"

            draw.rectangle([fx1, fy1, fx2, fy2], outline=cls.COLOR_FACE, width=line_w)

            if show_labels:
                tag(face_label, fx1, fy1, "#b45309")

        # 3. Framing Anomaly Warning Banner (Technical HUD style)
        if show_labels and localization.get("framing_anomaly") == "HEAD_CROPPED" and not compact:
            warn_msg = "ANOMALY: HEAD_CROPPED (UPPER BOUND OVERFLOW)"
            bbox = draw.textbbox((16, 16), warn_msg, font=font)
            bw = bbox[2] - bbox[0] + 20
            bh = bbox[3] - bbox[1] + 12
            draw.rectangle([16, 16, 16 + bw, 16 + bh], fill="#991b1b")
            draw.text((26, 22), warn_msg, fill="#ffffff", font=font)

        return annotated

    @staticmethod
    def extract_crops(
        img: Image.Image,
        localization: Dict[str, Any],
        margin: float = 0.05,
    ) -> Dict[str, Optional[Image.Image]]:
        """
        Extracts cropped regions for the primary subject and isolated face.
        """
        w, h = img.size
        crops: Dict[str, Optional[Image.Image]] = {"subject": None, "face": None}

        if localization.get("subject_bbox"):
            sx1, sy1, sx2, sy2 = localization["subject_bbox"]
            dx = (sx2 - sx1) * margin
            dy = (sy2 - sy1) * margin
            crops["subject"] = img.crop((
                max(0, sx1 - dx),
                max(0, sy1 - dy),
                min(w, sx2 + dx),
                min(h, sy2 + dy),
            ))

        if localization.get("face_bbox") and localization.get("face_detected"):
            fx1, fy1, fx2, fy2 = localization["face_bbox"]
            fdx = (fx2 - fx1) * margin
            fdy = (fy2 - fy1) * margin
            crops["face"] = img.crop((
                max(0, fx1 - fdx),
                max(0, fy1 - fdy),
                min(w, fx2 + fdx),
                min(h, fy2 + fdy),
            ))

        return crops
