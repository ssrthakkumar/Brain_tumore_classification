"""Grad-CAM for the transfer models (backbone -> gap -> drop -> logits)."""
import numpy as np
import tensorflow as tf
import cv2


def gradcam(model, x_pre: np.ndarray, class_idx: int | None = None):
    """x_pre: (1,H,W,3) already preprocessed. Returns heatmap in [0,1] (H,W)."""
    bb = model.get_layer("backbone")
    gap, logits_layer = model.get_layer("gap"), model.get_layer("logits")
    x = tf.convert_to_tensor(x_pre)
    with tf.GradientTape() as tape:
        fmap = bb(x, training=False)
        tape.watch(fmap)
        logits = logits_layer(gap(fmap))
        if class_idx is None:
            class_idx = int(tf.argmax(logits[0]))
        score = logits[:, class_idx]
    grads = tape.gradient(score, fmap)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cv2.resize(cam, (x_pre.shape[2], x_pre.shape[1]))


def overlay(rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * rgb_uint8 + alpha * heat)


def centre_prior(h: int, w: int, sigma: float = 0.25) -> np.ndarray:
    """Baseline from the paper: a heat-map is 'informative' only if it beats this."""
    yy, xx = np.mgrid[0:h, 0:w]
    g = np.exp(-(((yy - h / 2) / (sigma * h)) ** 2 + ((xx - w / 2) / (sigma * w)) ** 2) / 2)
    return g / g.max()
