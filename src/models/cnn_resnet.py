"""ResNet-style Convolutional Neural Network with residual skip connections."""

import tensorflow as tf
from tensorflow.keras.layers import Add, Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D, ReLU
from tensorflow.keras.models import Model

from src.config import INPUT_SHAPE, NUM_CLASSES


def _residual_block(x: tf.Tensor, filters: int) -> tf.Tensor:
    """Build a residual block with skip connection (Add).

    Args:
        x: Input tensor.
        filters: Number of convolutional filters.

    Returns:
        Tensor resulting from ``ReLU(x + Conv2D(Conv2D(x)))``.
    """
    shortcut = x
    # First Conv
    y = Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
    # Second Conv (no activation before add)
    y = Conv2D(filters, (3, 3), padding="same")(y)

    # Match channels if shortcut has different filter count
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, (1, 1), padding="same")(shortcut)

    # Skip connection addition
    out = Add()([y, shortcut])
    out = ReLU()(out)
    return out


def build_resnet_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
) -> Model:
    """Build a ResNet-style Convolutional Neural Network.

    Incorporates residual skip connections to facilitate gradient flow
    and prevent performance degradation in deep feature extractors.

    Args:
        input_shape: Input image tensor shape ``(28, 28, 1)``.
        num_classes: Number of target classes (10).
        dropout_rate: Dropout rate for dense classification head.

    Returns:
        Keras Functional ``Model`` instance.
    """
    inputs = Input(shape=input_shape)

    # Initial Convolution & MaxPool
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = MaxPooling2D((2, 2))(x)

    # Residual Blocks
    x = _residual_block(x, 32)
    x = MaxPooling2D((2, 2))(x)
    x = _residual_block(x, 64)

    # Classification Head
    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)

    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="ResNet_CNN")
    return model
