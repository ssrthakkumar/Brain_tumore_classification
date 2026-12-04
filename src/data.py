"""Dataset indexing, leakage-aware splitting, and tf.data pipelines.

Expected layout (Kaggle "Brain Tumor MRI Dataset", Nickparvar), or any folder
with one sub-folder per class:

    data_root/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/*.jpg

IMPORTANT: this dataset has NO patient IDs. Splitting by file would put
near-identical slices of one patient in both train and test and inflate accuracy
(see the accompanying paper). We therefore:
  1. use real patient IDs if you supply --patient-csv (columns: path,patient_id), else
  2. group near-duplicate images with a perceptual hash and split by group.
Option 2 reduces, but cannot fully remove, patient-level leakage. Report it as such.
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASSES, CLASS_TO_IDX, IMG_SIZE, SEED, BATCH_SIZE

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def scan(root: str) -> pd.DataFrame:
    """Collect all images whose parent folder name is a class name."""
    rows = []
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXT):
            label = os.path.basename(os.path.dirname(p)).lower()
            if label in CLASS_TO_IDX:
                rows.append((p, label, CLASS_TO_IDX[label]))
    df = pd.DataFrame(rows, columns=["path", "label", "label_idx"])
    if df.empty:
        raise FileNotFoundError(f"No class-labelled images found under {root}")
    return df.sort_values("path").reset_index(drop=True)


# ---------------------------------------------------------------- grouping
def _dhash(path: str) -> int:
    im = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def group_near_duplicates(df: pd.DataFrame, max_hamming: int = 2) -> np.ndarray:
    """Union-find over perceptual-hash neighbours -> group id per image."""
    h = np.array([_dhash(p) for p in df.path], dtype=np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        x = np.bitwise_xor(h[i + 1:], h[i])
        dist = _POP[x.view(np.uint8)].reshape(-1, 8).sum(1)
        for j in np.nonzero(dist <= max_hamming)[0]:
            ri, rj = find(i), find(i + 1 + j)
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


# ------------------------------------------------------------------ split
def make_splits(df: pd.DataFrame, patient_csv: str | None = None,
                test_frac: float = 0.15, val_frac: float = 0.15) -> pd.DataFrame:
    """Adds a 'split' column (train/val/test) and a 'group' column.
    No group appears in more than one split (asserted)."""
    df = df.copy()
    if patient_csv:
        m = pd.read_csv(patient_csv)
        df = df.merge(m[["path", "patient_id"]], on="path", how="left")
        if df.patient_id.isna().any():
            raise ValueError("patient_csv does not cover every image path")
        df["group"] = pd.factorize(df.patient_id)[0]
        df["group_source"] = "patient_id"
    else:
        df["group"] = group_near_duplicates(df)
        df["group_source"] = "phash_near_duplicate"

    def carve(frame, frac):
        k = max(2, round(1 / frac))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        rest, held = next(sgkf.split(frame, frame.label_idx, frame.group))
        return frame.iloc[rest], frame.iloc[held]

    trainval, test = carve(df, test_frac)
    train, val = carve(trainval, val_frac / (1 - test_frac))
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"

    g = {s: set(df[df.split == s].group) for s in ("train", "val", "test")}
    assert not (g["train"] & g["val"]), "LEAK: group in train and val"
    assert not (g["train"] & g["test"]), "LEAK: group in train and test"
    assert not (g["val"] & g["test"]), "LEAK: group in val and test"
    return df


# ------------------------------------------------------------- tf.data
def make_dataset(df: pd.DataFrame, preprocess, train: bool, batch: int = BATCH_SIZE):
    import tensorflow as tf
    from tensorflow import keras

    aug = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ])

    def load(p, y):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        return img, y

    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label_idx.values.astype("int32")))
    if train:
        ds = ds.shuffle(len(df), seed=SEED)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if train:  # augmentation: training batches only, after the split
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)
