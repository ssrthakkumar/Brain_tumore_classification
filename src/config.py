"""Shared constants."""
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 224
SEED = 42
BATCH_SIZE = 32
# Predictions below this (calibrated) confidence are flagged "needs manual review".
UNCERTAINTY_THRESHOLD = 0.80
MODEL_NAMES = ["vgg16", "resnet50", "densenet121", "mobilenetv2"]
