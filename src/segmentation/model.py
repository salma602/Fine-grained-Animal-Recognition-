"""Part B model: small U-Net for 4-class segmentation (background, bird, cat, dog)."""
import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="partB")
class SparseCEDiceLoss(tf.keras.losses.Loss):
    """Pixel-wise cross-entropy + soft Dice.

    The animal covers only a small part of most images, so plain cross-entropy
    tends to favour background. The Dice term pushes the animal overlap up.
    """

    def __init__(self, num_classes=4, dice_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        if y_true.shape.rank == 4:
            y_true = tf.squeeze(y_true, axis=-1)

        ce = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred))

        onehot = tf.one_hot(y_true, self.num_classes, dtype=y_pred.dtype)
        inter = tf.reduce_sum(onehot * y_pred, axis=[0, 1, 2])
        union = tf.reduce_sum(onehot, axis=[0, 1, 2]) + tf.reduce_sum(y_pred, axis=[0, 1, 2])
        dice = (2.0 * inter + 1e-6) / (union + 1e-6)

        return ce + self.dice_weight * (1.0 - tf.reduce_mean(dice))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes, "dice_weight": self.dice_weight})
        return config


def _conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return x


def build_unet(img_size=256, num_classes=4, base_filters=32):
    """U-Net with 4 down-sampling steps. img_size must be divisible by 16."""
    if img_size % 16 != 0:
        raise ValueError("img_size must be divisible by 16 for the 4-level U-Net")

    inputs = layers.Input((img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)

    skips = []
    filters = base_filters
    for _ in range(4):
        x = _conv_block(x, filters)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
        filters *= 2

    x = _conv_block(x, filters)  # bottleneck

    for skip in reversed(skips):
        filters //= 2
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skip])
        x = _conv_block(x, filters)

    outputs = layers.Conv2D(num_classes, 1, activation="softmax", dtype="float32")(x)
    return models.Model(inputs, outputs, name="U-Net_segmenter")
