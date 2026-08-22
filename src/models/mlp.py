"""Multi-Layer Perceptron (MLP) baseline model architecture."""

from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential

from src.config import INPUT_SHAPE, NUM_CLASSES


def build_mlp_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.2,
) -> Sequential:
    """Build a fully connected Multi-Layer Perceptron baseline.

    Args:
        input_shape: Shape of input image tensor ``(28, 28, 1)``.
        num_classes: Number of output classification targets (10).
        dropout_rate: Dropout regularization probability.

    Returns:
        Compiled Keras ``Sequential`` model instance.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Flatten(),
            Dense(512, activation="relu"),
            Dropout(dropout_rate),
            Dense(256, activation="relu"),
            Dropout(dropout_rate),
            Dense(128, activation="relu"),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ],
        name="MLP_Baseline",
    )
    return model
