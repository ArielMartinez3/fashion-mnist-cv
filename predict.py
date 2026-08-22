#!/usr/bin/env python3
"""Run inference on test samples using a saved model.

Usage::

    python predict.py
    python predict.py --model-path outputs/models/resnet_cnn_best.keras --sample-index 42
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, LOG_DATE_FORMAT, LOG_FORMAT, MODELS_DIR
from src.data.dataset import load_and_preprocess_data

logger = logging.getLogger("fashion_mnist_cv")


def _setup_logging() -> None:
    """Configure root logger."""
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Predict Fashion-MNIST item category."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to saved model (.keras file). Uses ResNet by default.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index of test set image to classify (default: 0).",
    )
    return parser.parse_args()


def predict_sample(model_path: Path, sample_idx: int = 0) -> dict:
    """Classify a test set image by index and return prediction details.

    Args:
        model_path: Path to Keras model file.
        sample_idx: Index in the test set.

    Returns:
        Dictionary containing predicted_class, confidence, true_class.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}. Run train.py first.")

    logger.info("Loading model from: %s", model_path)
    model = tf.keras.models.load_model(model_path)

    _, _, (x_test, y_test) = load_and_preprocess_data()

    if sample_idx < 0 or sample_idx >= len(x_test):
        raise ValueError(f"Sample index must be between 0 and {len(x_test) - 1}")

    image = x_test[sample_idx]
    true_label_idx = int(y_test[sample_idx])
    true_label_name = CLASS_NAMES[true_label_idx]

    # Model input shape (1, 28, 28, 1)
    input_tensor = np.expand_dims(image, axis=0)
    probabilities = model.predict(input_tensor, verbose=0)[0]

    pred_label_idx = int(probabilities.argmax())
    pred_label_name = CLASS_NAMES[pred_label_idx]
    confidence = float(probabilities[pred_label_idx])

    top_3_indices = probabilities.argsort()[-3:][::-1]
    top_3 = [
        {"class": CLASS_NAMES[idx], "probability": round(float(probabilities[idx]), 4)}
        for idx in top_3_indices
    ]

    return {
        "sample_index": sample_idx,
        "true_label": true_label_name,
        "predicted_label": pred_label_name,
        "confidence": confidence,
        "top_3": top_3,
    }


def main() -> None:
    """CLI entry point."""
    _setup_logging()
    args = parse_args()

    default_model = MODELS_DIR / "resnet_cnn_best.keras"
    if not default_model.exists():
        # Fallback to any saved model in directory
        saved_models = list(MODELS_DIR.glob("*.keras"))
        if saved_models:
            default_model = saved_models[0]

    model_path = Path(args.model_path) if args.model_path else default_model

    result = predict_sample(model_path, args.sample_index)

    print("\n" + "=" * 50)
    print(f"Sample Index:       {result['sample_index']}")
    print(f"True Class:         {result['true_label']}")
    print(f"Predicted Class:    {result['predicted_label']}")
    print(f"Confidence:         {result['confidence']:.4f}")
    print("-" * 50)
    print("Top-3 Probabilities:")
    for item in result["top_3"]:
        print(f"  - {item['class']:<15} {item['probability'] * 100:.2f}%")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
