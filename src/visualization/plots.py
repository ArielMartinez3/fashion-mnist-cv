"""Visualization subpackage for Fashion-MNIST EDA and model evaluation."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CLASS_NAMES, FIGURE_DPI, FIGURES_DIR

logger = logging.getLogger(__name__)

# Apply publication-grade aesthetic theme
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "font.size": 11,
})


def _save_fig(fig: plt.Figure, filename: str, output_dir: Path = FIGURES_DIR) -> Path:
    """Save matplotlib figure to disk.

    Args:
        fig: Figure instance.
        filename: Output image filename.
        output_dir: Target directory.

    Returns:
        Path to saved file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Figure saved: %s", path)
    return path


def plot_sample_images(x_data: np.ndarray, y_data: np.ndarray) -> Path:
    """Display a 2x5 grid showing one representative sample per class.

    Args:
        x_data: Image tensor array of shape ``(N, 28, 28, 1)``.
        y_data: Label array of shape ``(N,)``.

    Returns:
        Path to saved image file.
    """
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i in range(10):
        idx = np.where(y_data == i)[0][0]
        ax = axes[i // 5, i % 5]
        ax.imshow(x_data[idx].squeeze(), cmap="gray")
        ax.set_title(CLASS_NAMES[i], fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Fashion-MNIST Class Categories", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, "class_samples.png")


def plot_training_history(history_dict: dict[str, dict], model_name: str) -> Path:
    """Plot training and validation Loss and Accuracy learning curves.

    Args:
        history_dict: History dictionary containing loss, val_loss, accuracy, val_accuracy.
        model_name: Model identifier for titles.

    Returns:
        Path to saved figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history_dict["loss"]) + 1)

    # Loss plot
    ax1.plot(epochs, history_dict["loss"], "o-", label="Train Loss", color="#e74c3c", linewidth=2)
    ax1.plot(epochs, history_dict["val_loss"], "s--", label="Val Loss", color="#3498db", linewidth=2)
    ax1.set_title(f"{model_name} -- Loss Curves", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(epochs, history_dict["accuracy"], "o-", label="Train Acc", color="#2ecc71", linewidth=2)
    ax2.plot(epochs, history_dict["val_accuracy"], "s--", label="Val Acc", color="#9b59b6", linewidth=2)
    ax2.set_title(f"{model_name} -- Accuracy Curves", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    filename = f"{model_name.lower().replace(' ', '_')}_learning_curves.png"
    return _save_fig(fig, filename)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Path:
    """Plot normalized 10x10 confusion matrix heatmap.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted class labels.
        model_name: Model identifier for plot title.

    Returns:
        Path to saved figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar=True,
    )
    ax.set_title(f"Confusion Matrix -- {model_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual Class", fontsize=12)
    ax.set_xlabel("Predicted Class", fontsize=12)
    plt.xticks(rotation=45, ha="right")

    fig.tight_layout()
    filename = f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    return _save_fig(fig, filename)


def plot_model_comparison(results_df: pd.DataFrame) -> Path:
    """Plot benchmark comparison bar chart across candidate architectures.

    Args:
        results_df: DataFrame containing Model, Test Accuracy, Test Loss, F1 (macro).

    Returns:
        Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1 (macro)"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(
        x="Model",
        y="Score",
        hue="Metric",
        data=melted,
        palette="viridis",
        ax=ax,
    )
    ax.set_title("Architecture Benchmark Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(title="Metric", bbox_to_anchor=(1.05, 1), loc="upper left")

    # Add numeric score annotations on top of bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(
                f"{height:.4f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 3),
                textcoords="offset points",
            )

    fig.tight_layout()
    return _save_fig(fig, "architecture_comparison.png")
