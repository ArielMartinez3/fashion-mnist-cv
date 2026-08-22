#!/usr/bin/env python3
"""Gradio interactive web demo for Fashion-MNIST classification.

Usage::

    python app/app.py
"""

import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import gradio as gr
import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, LOG_DATE_FORMAT, LOG_FORMAT, MODELS_DIR
from src.data.dataset import load_and_preprocess_data

logger = logging.getLogger("fashion_mnist_cv.app")

# Load cached test data for sample selection
_, _, (X_TEST, Y_TEST) = load_and_preprocess_data()


def _get_best_model_path() -> Path:
    """Find the best saved model or fallback to any available model."""
    preferred = MODELS_DIR / "resnet_cnn_best.keras"
    if preferred.exists():
        return preferred

    saved = list(MODELS_DIR.glob("*.keras"))
    if saved:
        return saved[0]

    raise FileNotFoundError(
        f"No saved models found in {MODELS_DIR}. Run train.py first to train a model."
    )


def predict_image(image_input) -> tuple[dict[str, float], str]:
    """Classify an input image array or pre-selected sample.

    Args:
        image_input: Grayscale or RGB image array or dict with test sample.

    Returns:
        Tuple of (confidences dict for Gradio Label, status markdown).
    """
    if image_input is None:
        return {}, "⚠️ Please select a sample image or upload one."

    try:
        model_path = _get_best_model_path()
        model = tf.keras.models.load_model(model_path)

        # Preprocess input image to (1, 28, 28, 1) float32 in [0, 1]
        img = np.array(image_input, dtype=np.float32)

        # Handle RGB to Grayscale conversion if necessary
        if img.ndim == 3 and img.shape[-1] in (3, 4):
            img = img[..., :3] @ [0.2989, 0.5870, 0.1140]

        # Resize to 28x28 if necessary
        if img.shape[:2] != (28, 28):
            img_tensor = tf.image.resize(np.expand_dims(img, axis=-1), (28, 28))
            img = img_tensor.numpy().squeeze()

        # Ensure range [0, 1]
        if img.max() > 1.0:
            img = img / 255.0

        # Expand batch and channel dimensions
        input_tensor = np.expand_dims(img, axis=(0, -1))

        probs = model.predict(input_tensor, verbose=0)[0]
        confidences = {
            CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))
        }

        top_class = CLASS_NAMES[probs.argmax()]
        top_conf = float(probs.max()) * 100

        status = f"### 👕 Predicted: **{top_class}** ({top_conf:.1f}% confidence)\nModel: `{model_path.name}`"
        return confidences, status

    except Exception as e:
        logger.error("Prediction error: %s", e)
        return {}, f"❌ Error during prediction: {str(e)}"


def load_test_sample(sample_index: int):
    """Load a specific test set sample for instant demo classification."""
    idx = int(sample_index) % len(X_TEST)
    sample_img = X_TEST[idx].squeeze()  # (28, 28)
    true_label = CLASS_NAMES[Y_TEST[idx]]
    confidences, _ = predict_image(sample_img)
    return sample_img, confidences, f"Ground Truth Label: **{true_label}**"


def build_app() -> gr.Blocks:
    """Construct Gradio UI blocks."""
    with gr.Blocks(title="👕 Fashion-MNIST CV Classifier", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # 👕 Fashion-MNIST Computer Vision Classifier
            **Benchmarking Deep Neural Networks (MLP vs VGG-CNN vs ResNet)**
            Select a test set sample index or upload a clothing image to classify.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                sample_slider = gr.Slider(
                    minimum=0,
                    maximum=len(X_TEST) - 1,
                    value=0,
                    step=1,
                    label="🎲 Select Test Sample Index (0 - 9999)",
                )
                img_input = gr.Image(
                    label="Input Image (28x28 Grayscale)",
                    type="numpy",
                    image_mode="L",
                )
                classify_btn = gr.Button("🚀 Classify Image", variant="primary", size="lg")

            with gr.Column(scale=1):
                label_output = gr.Label(label="Prediction Probabilities", num_top_classes=3)
                info_output = gr.Markdown()

        # Callbacks
        sample_slider.change(
            fn=load_test_sample,
            inputs=sample_slider,
            outputs=[img_input, label_output, info_output],
        )

        classify_btn.click(
            fn=predict_image,
            inputs=img_input,
            outputs=[label_output, info_output],
        )

        gr.Markdown(
            """
            ---
            *Built with TensorFlow/Keras & Gradio.*
            *Dataset: Fashion-MNIST (Zalando Research, 70k 28x28 grayscale images, 10 apparel classes).*
            """
        )

    return app


def main() -> None:
    """Launch Gradio application."""
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.info("Starting Gradio app...")
    app = build_app()
    app.launch(share=False)


if __name__ == "__main__":
    main()
