
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, applications


def build_classifier(img_size=128, num_classes=3):
    base = applications.MobileNetV2(input_shape=(img_size, img_size, 3),
                                    include_top=False, weights="imagenet")
    base.trainable = False                     

    inp = layers.Input((img_size, img_size, 3))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomContrast(0.2)(x)
    x = layers.Rescaling(1. / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    m = models.Model(inp, out)
    m.compile(optimizer=optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def unfreeze_for_finetuning(model, n_layers=30, lr=1e-5):
    base = [l for l in model.layers if isinstance(l, tf.keras.Model)][0]
    base.trainable = True
    for l in base.layers[:-n_layers]:
        l.trainable = False
    model.compile(optimizer=optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model