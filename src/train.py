"""Train + evaluate one backbone.

python -m src.train --data /path/to/dataset --model densenet121 --out runs/densenet121
"""
import argparse, json, os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight

from . import data as D
from .config import CLASSES, SEED, MODEL_NAMES
from .model import build_model, unfreeze_top, get_preprocess
from .evaluate import full_report, fit_temperature


def logits_of(model, ds):
    L, Y = [], []
    for x, y in ds:
        L.append(model(x, training=False).numpy()); Y.append(y.numpy())
    return np.concatenate(L), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, default="densenet121")
    ap.add_argument("--out", default=None)
    ap.add_argument("--patient-csv", default=None, help="optional CSV: path,patient_id")
    ap.add_argument("--epochs-head", type=int, default=8)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--leaky-control", action="store_true",
                    help="ALSO train with a naive random split to measure the leakage effect")
    a = ap.parse_args()
    out = a.out or f"runs/{a.model}"
    os.makedirs(out, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    df = D.make_splits(D.scan(a.data), a.patient_csv)
    df.to_csv(f"{out}/splits.csv", index=False)
    print(df.groupby(["split", "label"]).size().unstack())
    print("group source:", df.group_source.iloc[0])

    pre = get_preprocess(a.model)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    ds_tr, ds_va, ds_te = (D.make_dataset(x, pre, train=(x is tr)) for x in (tr, va, te))

    cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=tr.label_idx)
    cw = dict(enumerate(cw))

    model = build_model(a.model)
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    cb = lambda: [keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
                  keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3)]
    model.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(ds_tr, validation_data=ds_va, epochs=a.epochs_head, class_weight=cw, callbacks=cb())
    unfreeze_top(model)
    model.compile(keras.optimizers.Adam(1e-4), loss, metrics=["accuracy"])
    model.fit(ds_tr, validation_data=ds_va, epochs=a.epochs_ft, class_weight=cw, callbacks=cb())

    # temperature on validation set, final numbers on untouched test set
    vl, vy = logits_of(model, ds_va)
    T = fit_temperature(vl, vy)
    tl, ty = logits_of(model, ds_te)
    rep = {"raw": full_report(tl, ty, 1.0, te.group.values),
           "calibrated": full_report(tl, ty, T, te.group.values),
           "group_source": df.group_source.iloc[0]}
    json.dump(rep, open(f"{out}/test_report.json", "w"), indent=2)
    model.save(f"{out}/model.keras")
    json.dump({"model": a.model, "classes": CLASSES, "temperature": T},
              open(f"{out}/meta.json", "w"))
    c = rep["calibrated"]
    print(f"TEST acc={c['accuracy']:.4f}  Wilson95={c['accuracy_wilson95']}  "
          f"macroF1={c['macro_f1']:.4f}  ECE {rep['raw']['ece_15bins']:.4f}->{c['ece_15bins']:.4f}  T={T:.2f}")

    if a.leaky_control:  # naive image-level random split, same model, for the paper's Table II
        from sklearn.model_selection import train_test_split
        l_tr, l_te = train_test_split(df, test_size=0.15, stratify=df.label_idx, random_state=SEED)
        m2 = build_model(a.model)
        m2.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
        m2.fit(D.make_dataset(l_tr, pre, True), epochs=a.epochs_head, class_weight=cw)
        unfreeze_top(m2)
        m2.compile(keras.optimizers.Adam(1e-4), loss, metrics=["accuracy"])
        m2.fit(D.make_dataset(l_tr, pre, True), epochs=a.epochs_ft, class_weight=cw)
        ll, ly = logits_of(m2, D.make_dataset(l_te, pre, False))
        json.dump(full_report(ll, ly), open(f"{out}/leaky_control_report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
