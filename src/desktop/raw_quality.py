"""Bounded illumination compensation for RAW focus evidence, never exposure scoring."""
import numpy as np
from PIL import Image, ImageFilter

from src.local_features import LocalFeatureExtractor


def focus_gain(gray):
    sample = gray.copy()
    sample.thumbnail((256, 256))
    level = float(np.percentile(np.asarray(sample), 80))
    if level <= 0 or level >= 80:
        return 1.
    return min(4., 96./level)


def brighten(image, gain):
    # Lift shadows gently while preserving highlight headroom. Linear gain
    # would flatten bright faces in a predominantly dark group photograph.
    table = [round(value*gain/(1+(gain-1)*value/255.)) for value in range(256)]
    return image.point(table * len(image.getbands()))


def exposure_gains(gain):
    # Use a midpoint in stops between the neutral and lifted views.
    return (1., gain**.5, gain) if gain > 1. else (1.,)


def inspect_shadow_detail(image, localization, local, global_features, motion_limit):
    """Check dark subject regions for usable tonal separation and coherent detail."""
    context = localization["assessment_context"]
    scene = context["shot_type"] in ("scene", "detail")
    subjects = localization.get("subjects", []) if not scene else []
    regions = []
    for subject in subjects:
        face = subject.get("face_bbox") if subject.get("face_detected") else None
        if face and min(face[2]-face[0], face[3]-face[1]) >= 24:
            box = face
        else:
            x0, y0, x1, y1 = subject["subject_bbox"]
            dx, dy = (x1-x0)*.15, (y1-y0)*.15
            box = (x0+dx, y0+dy, x1-dx, y1-dy)
        regions.append(box)
    if not regions:
        regions = [None]

    dark_regions = usable_regions = 0
    for box in regions:
        crop = image.crop(tuple(round(v) for v in box)) if box else image.copy()
        crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
        neutral = crop.convert("L")
        gain = focus_gain(neutral)
        if gain <= 1 or min(neutral.size) < 24:
            continue
        dark_regions += 1
        lifted = brighten(neutral, gain)
        pixels = np.asarray(lifted, dtype=np.float32)
        smooth = np.asarray(lifted.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)
        # Isolated sensor noise can raise Laplacian variance without creating
        # stable edges. Measure the smoothed gradients against the residual.
        gy, gx = np.gradient(smooth)
        edge = float(np.percentile(np.hypot(gx, gy), 90))
        noise = float(np.median(np.abs(pixels-smooth)))
        low, high = np.percentile(smooth, (10, 90))
        usable_regions += int(high-low >= 24 and edge >= max(3., noise*2))

    stable_focus = (local.get("local_technical_score", 0.) >= 50.
                    and local.get("motion_blur_metric", 1.) <= motion_limit)
    highlight_risk = max(local.get("subject_highlight_clipping", 0.),
                         global_features.get("highlight_clipping_ratio", 0.)) > .15
    recoverable = bool(dark_regions and dark_regions == usable_regions and stable_focus and not highlight_risk)
    return {"dark_regions": dark_regions, "usable_regions": usable_regions, "recoverable": recoverable}


class RawFocusExtractor(LocalFeatureExtractor):
    def __init__(self):
        self._raw = False
        self._depth = 0
        self._gains = []

    def extract(self, img, localization):
        previous = self._raw
        outer = self._depth == 0
        self._raw = bool(img.info.get('raw_render_profile'))
        if outer:
            self._gains = []
        self._depth += 1
        try:
            result = super().extract(img, localization)
            if outer and self._raw:
                result['raw_focus_gain'] = max(self._gains, default=1.)
            return result
        finally:
            self._depth -= 1
            self._raw = previous

    def _measure(self, gray, measure, as_array=False, percentile=50):
        if not self._raw:
            return measure(np.asarray(gray) if as_array else gray)
        # Edge strength is pixel-scale dependent. Standardize very large RAW
        # crops so sensor resolution alone cannot decide their sharpness score.
        if max(gray.size) > 512:
            gray = gray.copy()
            gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
        gain = focus_gain(gray)
        self._gains.append(gain)
        values = []
        for exposure in exposure_gains(gain):
            view = brighten(gray, exposure) if exposure > 1 else gray
            values.append(measure(np.asarray(view) if as_array else view))
        # A lifted view can amplify noise. Avoid relying on its strongest result.
        return float(np.percentile(values, percentile))

    def _calc_laplacian_var(self, gray):
        return self._measure(gray, super()._calc_laplacian_var, percentile=60)

    def _calc_tenengrad(self, array):
        measure = super()._calc_tenengrad
        return self._measure(Image.fromarray(array), measure, as_array=True) if self._raw else measure(array)

    def _calc_motion_blur_ratio(self, array):
        measure = super()._calc_motion_blur_ratio
        return self._measure(Image.fromarray(array), measure, as_array=True) if self._raw else measure(array)


class RawAwareLocalizer:
    def __init__(self, localizer):
        self.localizer = localizer

    def localize(self, image):
        gain = focus_gain(image.convert('L')) if image.info.get('raw_render_profile') else 1.
        result = self.localizer.localize(brighten(image, gain) if gain > 1 else image)
        if gain > 1:
            if not result.get('subject_detected') and result.get('person_detector_status') == 'ok':
                for fallback_gain in reversed(exposure_gains(gain)[:-1]):
                    fallback = self.localizer.localize(brighten(image, fallback_gain)
                                                       if fallback_gain > 1 else image)
                    if fallback.get('subject_detected'):
                        result, gain = fallback, fallback_gain
                        break
            result['raw_detection_gain'] = gain
        return result

    def __getattr__(self, name):
        return getattr(self.localizer, name)
