#!/usr/bin/env python3
"""Train and benchmark Fashion-MNIST Deep Learning models.

End-to-end training pipeline that:
1. Loads and normalizes the Fashion-MNIST dataset
2. Generates class distribution EDA plots
3. Trains selected deep learning architectures (MLP, VGG, ResNet)
4. Saves training curves, confusion matrices, and benchmark tables
5. Serializes the best-performing model weights

Usage::

    python train.py --epochs 10 --model-type all
    python train.py --epochs 15 --model-type resnet
"""

import argparse
import logging
import sys
import time
import pandas as pd
from sklearn.metrics import classification_report, f1_score

from src.config import CLASS_NAMES, LOG_DATE_FORMAT, LOG_FORMAT, MODELS_DIR
from src.data.dataset import load_and_preprocess_data
from src.models.factory import compile_and_train, create_model
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_sample_images,
    plot_training_history,
)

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
    """Parse command-line arguments.

    Returns:
        Argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Train & benchmark Fashion-MNIST Deep Learning architectures."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of max training epochs (default: 10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size (default: 64).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="all",
        choices=["mlp", "vgg", "resnet", "all"],
        help="Architecture to train ('mlp', 'vgg', 'resnet', or 'all').",
    )
    return parser.parse_args()


def main() -> None:
    """Execute main training and benchmarking pipeline."""
    _setup_logging()
    args = parse_args()
    start_time = time.perf_counter()

    logger.info("=" * 60)
    logger.info("FASHION-MNIST COMPUTER VISION -- Deep Learning Pipeline")
    logger.info("=" * 60)

    # 1. Load Data
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_and_preprocess_data()

    # 2. Plot EDA sample grid
    plot_sample_images(x_train, y_train)

    # 3. Determine models to train
    models_to_run = (
        ["mlp", "vgg", "resnet"] if args.model_type == "all" else [args.model_type]
    )

    results: list[dict] = []

    for model_name in models_to_run:
        logger.info("\n" + "-" * 50)
        logger.info("Benchmarking Architecture: %s", model_name.upper())
        logger.info("-" * 50)

        model = create_model(model_name)
        save_path = MODELS_DIR / f"{model.name.lower()}_best.keras"

        # Train model
        history = compile_and_train(
            model=model,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_path=save_path,
        )

        # Plot learning curves
        plot_training_history(history.history, model.name)

        # Evaluate on test set
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        y_pred_probs = model.predict(x_test, verbose=0)
        y_pred = y_pred_probs.argmax(axis=1)

        f1_macro = f1_score(y_test, y_pred, average="macro")

        # Plot Confusion Matrix
        plot_confusion_matrix(y_test, y_pred, model.name)

        results.append({
            "Model": model.name,
            "Test Accuracy": round(float(test_acc), 4),
            "Test Loss": round(float(test_loss), 4),
            "F1 (macro)": round(float(f1_macro), 4),
        })

        logger.info(
            "%s Benchmark -- Test Acc: %.4f | Test Loss: %.4f | F1 (macro): %.4f",
            model.name,
            test_acc,
            test_loss,
            f1_macro,
        )

    # Print summary benchmark table
    results_df = (
        pd.DataFrame(results)
        .sort_values("F1 (macro)", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("\n" + "=" * 60)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 60)
    logger.info("\n%s\n", results_df.to_string(index=False))

    # Plot comparison bar chart
    if len(results_df) > 1:
        plot_model_comparison(results_df)

    elapsed = time.perf_counter() - start_time
    logger.info("Pipeline completed in %.1f seconds.", elapsed)
    logger.info("Models saved to: outputs/models/")
    logger.info("Figures saved to: outputs/figures/")


if __name__ == "__main__":
    main()
