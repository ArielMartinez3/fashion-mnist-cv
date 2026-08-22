"""Model Factory and training manager with Keras callbacks and evaluation."""

import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.models import Model

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    MIN_LEARNING_RATE,
    MODELS_DIR,
    NUM_CLASSES,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
)
from src.models.cnn_resnet import build_resnet_model
from src.models.cnn_vgg import build_vgg_model
from src.models.mlp import build_mlp_model

logger = logging.getLogger(__name__)


def create_model(model_name: str) -> Model:
    """Factory function to instantiate candidate models by name.

    Args:
        model_name: One of ``"mlp"``, ``"vgg"``, or ``"resnet"``.

    Returns:
        Uncompiled Keras Model instance.

    Raises:
        ValueError: If model_name is not supported.
    """
    key = model_name.lower().strip()
    if key == "mlp":
        return build_mlp_model()
    elif key == "vgg":
        return build_vgg_model()
    elif key == "resnet":
        return build_resnet_model()
    else:
        raise ValueError(
            f"Unknown model name: '{model_name}'. Choose from ['mlp', 'vgg', 'resnet']."
        )


def compile_and_train(
    model: Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    save_path: Path | None = None,
) -> tf.keras.callbacks.History:
    """Compile model with Adam optimizer and train with production callbacks.

    Callbacks integrated:
    - ``EarlyStopping``: Stops training if validation loss plateaus.
    - ``ReduceLROnPlateau``: Decay learning rate when validation loss stagnates.
    - ``ModelCheckpoint``: Saves the best model weights to disk.

    Args:
        model: Keras Model instance.
        x_train: Training image features.
        y_train: Training labels.
        x_val: Validation image features.
        y_val: Validation labels.
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        learning_rate: Initial Adam optimizer learning rate.
        save_path: Path to save the best model file (.keras).

    Returns:
        Keras ``History`` object containing epoch loss and metrics.
    """
    if save_path is None:
        save_path = MODELS_DIR / f"{model.name.lower()}_best.keras"

    save_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info("Compiled %s -- Params: %d", model.name, model.count_params())

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    logger.info("Starting training for %s (%d epochs)...", model.name, epochs)
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    logger.info("Training complete for %s. Best weights saved to: %s", model.name, save_path)
    return history
