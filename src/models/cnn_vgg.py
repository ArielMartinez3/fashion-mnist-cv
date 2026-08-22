"""VGG-style Deep Convolutional Neural Network architecture."""

from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential

from src.config import INPUT_SHAPE, NUM_CLASSES


def build_vgg_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
) -> Sequential:
    """Build a VGG-style Convolutional Neural Network.

    Features stacked 3x3 Conv2D layers with ReLU activation, MaxPooling2D,
    and a fully connected classification head.

    Args:
        input_shape: Input image tensor shape ``(28, 28, 1)``.
        num_classes: Number of output target classes (10).
        dropout_rate: Dropout rate for dense layers.

    Returns:
        Keras ``Sequential`` model instance.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            # Block 1
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            MaxPooling2D((2, 2)),
            # Block 2
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            MaxPooling2D((2, 2)),
            # Dense Classification Head
            Flatten(),
            Dense(512, activation="relu"),
            Dropout(dropout_rate),
            Dense(256, activation="relu"),
            Dropout(dropout_rate),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ],
        name="VGG_CNN",
    )
    return model
