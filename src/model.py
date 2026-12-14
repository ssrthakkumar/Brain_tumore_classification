"""Transfer-learning models (VGG16 / ResNet50 / DenseNet121) with a logits head."""
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import vgg16, resnet50, densenet, mobilenet_v2

from .config import CLASSES, IMG_SIZE

_BACKBONES = {
    "vgg16": (keras.applications.VGG16, vgg16.preprocess_input),
    "resnet50": (keras.applications.ResNet50, resnet50.preprocess_input),
    "densenet121": (keras.applications.DenseNet121, densenet.preprocess_input),
    "mobilenetv2": (keras.applications.MobileNetV2, mobilenet_v2.preprocess_input),
}


def get_preprocess(name: str):
    """Input: float32 RGB 0-255. Used identically in training and inference."""
    return _BACKBONES[name][1]


def build_model(name: str, weights="imagenet", dropout: float = 0.4) -> keras.Model:
    ctor, _ = _BACKBONES[name]
    backbone = ctor(include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3), name="backbone")
    backbone.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = backbone(inp, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="drop")(x)
    out = layers.Dense(len(CLASSES), name="logits")(x)  # logits -> temperature scaling
    return keras.Model(inp, out, name=name)


def unfreeze_top(model: keras.Model, n_layers: int = 30):
    """Fine-tune the top n layers of the backbone; keep BatchNorm frozen."""
    bb = model.get_layer("backbone")
    bb.trainable = True
    for l in bb.layers[:-n_layers]:
        l.trainable = False
    for l in bb.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
