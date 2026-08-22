"""Data pipeline for loading, normalizing, and augmenting Fashion-MNIST."""

import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomTranslation
from tensorflow.keras.models import Sequential

from src.config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CHANNELS,
    NUM_CLASSES,
    RANDOM_STATE,
    VALIDATION_SPLIT,
)

logger = logging.getLogger(__name__)


def load_and_preprocess_data() -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Load Fashion-MNIST dataset, normalize pixel values, and create val split.

    Returns:
        A tuple containing three dataset pairs:
        - ``(x_train, y_train)``: Training images and labels.
        - ``(x_val, y_val)``: Validation images and labels.
        - ``(x_test, y_test)``: Test images and labels.
    """
    logger.info("Loading Fashion-MNIST dataset...")
    (x_train_full, y_train_full), (x_test, y_test) = fashion_mnist.load_data()

    # Normalize pixel values from [0, 255] to [0.0, 1.0]
    x_train_full = x_train_full.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    # Expand channel dimension: (N, 28, 28) -> (N, 28, 28, 1)
    x_train_full = np.expand_dims(x_train_full, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # Perform reproducible train / validation split
    num_val = int(len(x_train_full) * VALIDATION_SPLIT)
    rng = np.random.default_rng(seed=RANDOM_STATE)
    indices = rng.permutation(len(x_train_full))

    val_idx = indices[:num_val]
    train_idx = indices[num_val:]

    x_train, y_train = x_train_full[train_idx], y_train_full[train_idx]
    x_val, y_val = x_train_full[val_idx], y_train_full[val_idx]

    logger.info(
        "Data loaded -- Train: %d, Val: %d, Test: %d | Shape: %s",
        len(x_train),
        len(x_val),
        len(x_test),
        x_train.shape[1:],
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def get_data_augmentation_layer() -> Sequential:
    """Build a Keras data augmentation sequential layer.

    Includes slight random rotations, horizontal flips, and random shifts
    to improve model robustness and reduce overfitting.

    Returns:
        A Keras ``Sequential`` model containing augmentation layers.
    """
    data_augmentation = Sequential(
        [
            RandomFlip("horizontal"),
            RandomRotation(0.05),
            RandomTranslation(height_factor=0.05, width_factor=0.05),
        ],
        name="data_augmentation",
    )
    return data_augmentation
