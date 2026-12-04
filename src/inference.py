"""Single Predictor used by both the API and the web app."""
from __future__ import annotations
import io, json, os
import numpy as np
from PIL import Image
from scipy.special import softmax

from .config import CLASSES, IMG_SIZE, UNCERTAINTY_THRESHOLD

DISCLAIMER = ("Research prototype. Decision-support only - not a diagnosis. "
              "Must be reviewed by a qualified radiologist/neurosurgeon.")


def load_image(data: bytes, filename: str = "") -> np.ndarray:
    """Return RGB uint8 (IMG_SIZE, IMG_SIZE, 3). Accepts PNG/JPG and DICOM."""
    if filename.lower().endswith((".dcm", ".dicom")):
        import pydicom
        ds = pydicom.dcmread(io.BytesIO(data))
        a = ds.pixel_array.astype(np.float32)
        if a.ndim > 2:
            a = a[a.shape[0] // 2] if a.ndim == 3 and a.shape[-1] not in (3, 4) else a[..., :3].mean(-1)
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / (hi - lo + 1e-8), 0, 1) * 255
        im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
    else:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    if min(im.size) < 64:
        raise ValueError("Image too small to be a usable MRI slice")
    return np.asarray(im.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS))


class Predictor:
    def __init__(self, run_dir: str | None = None):
        import tensorflow as tf
        from .model import get_preprocess
        run_dir = run_dir or os.environ.get("MODEL_DIR", "runs/densenet121")
        self.meta = json.load(open(f"{run_dir}/meta.json"))
        self.model = tf.keras.models.load_model(f"{run_dir}/model.keras", compile=False)
        self.pre = get_preprocess(self.meta["model"])
        self.T = float(self.meta["temperature"])

    def predict(self, rgb: np.ndarray, with_cam: bool = True) -> dict:
        from .gradcam import gradcam, overlay
        x = self.pre(rgb[None].astype("float32"))
        logits = self.model(x, training=False).numpy()[0]
        p = softmax(logits / self.T)
        k = int(p.argmax())
        out = {
            "prediction": CLASSES[k],
            "confidence": float(p[k]),
            "probabilities": {c: float(v) for c, v in zip(CLASSES, p)},
            "needs_manual_review": bool(p[k] < UNCERTAINTY_THRESHOLD),
            "model": self.meta["model"],
            "disclaimer": DISCLAIMER,
        }
        if with_cam:
            out["gradcam_overlay"] = overlay(rgb, gradcam(self.model, x, k))
        return out
