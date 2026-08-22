# 👕 Fashion-MNIST Computer Vision Classification

> **Developer:** Ariel Martinez (AI & Data Science Student @ UADE)  
> **Stack:** Python 3.11, TensorFlow/Keras, Gradio, Docker

---

## 📌 Project Motivation & Deep Learning Experiments

As part of my computer vision studies, I built this Deep Learning framework to experiment with how neural network depth and skip connections affect feature representation on 70,000 fashion apparel images (Fashion-MNIST).

### Key Architectures Evaluated
1. **MLP Baseline**: Dense fully connected stack. Serves as a baseline (~86.5% accuracy).
2. **VGG-Style CNN**: Stacked 3x3 convolutions with MaxPooling layers (~90.7% accuracy).
3. **ResNet-Style CNN**: Deep convolutional network incorporating residual skip connections (`Add()`).

### Training Best Practices
- **Data Augmentation**: Added slight random rotations, horizontal flips, and translations to improve generalizability.
- **Production Callbacks**: `EarlyStopping` (patience=5) and `ReduceLROnPlateau` to prevent overfitting and ensure efficient convergence.

---

## 📷 Dataset & Apparel Categories

The dataset contains 70,000 grayscale images (28x28 pixels) across 10 categories: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

### Class Samples Grid
![Class Samples](outputs/figures/class_samples.png)

---

## 📊 Benchmark Results & Training Curves

Evaluating model performance on the 10,000 held-out test images:

| Model Architecture | Test Accuracy | Test Loss | F1 (macro) |
|-------------------|---------------|-----------|------------|
| **VGG-Style CNN** | **0.9073** | **0.2525** | **0.9064** |
| **ResNet-Style CNN** | **0.9011** | **0.2661** | **0.9011** |
| **MLP Baseline** | **0.8652** | **0.3769** | **0.8633** |

### Architecture Comparison
![Architecture Comparison](outputs/figures/architecture_comparison.png)

### ResNet Learning Curves (Loss & Accuracy per Epoch)
![ResNet Curves](outputs/figures/resnet_cnn_learning_curves.png)

### Confusion Matrices
Confusion matrix for the ResNet model:
![ResNet Confusion Matrix](outputs/figures/resnet_cnn_confusion_matrix.png)

---

## 🛠 Project Structure

```
fashion-mnist-cv/
├── src/
│   ├── config.py               # Centralized hyperparameters & paths
│   ├── data/
│   │   └── dataset.py          # Data normalization & augmentation
│   ├── models/
│   │   ├── mlp.py              # Fully connected MLP architecture
│   │   ├── cnn_vgg.py          # VGG-style stacked CNN
│   │   ├── cnn_resnet.py       # Residual CNN (ResNet block)
│   │   └── factory.py          # Model factory & Keras callbacks
│   └── visualization/
│       └── plots.py            # Learning curves & confusion matrix
├── app/
│   └── app.py                  # Gradio interactive Web UI demo
├── outputs/
│   ├── figures/                # Visual plots displayed in README
│   └── models/                 # Saved Keras model weights (.keras)
├── train.py                    # Training CLI script
├── predict.py                  # Single-image prediction tool
├── requirements.txt            # Pinned dependencies
├── Dockerfile                  # Container build file
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models and generate plots
python train.py --epochs 10 --model-type all

# 3. Test prediction on a sample test image
python predict.py --sample-index 42

# 4. Launch interactive Gradio Web UI
python app/app.py
```

---

## 👤 Author

**Ariel Martinez**  
Data Science & AI Student @ UADE  
[LinkedIn](https://www.linkedin.com/) · [GitHub](https://github.com/ArielMartinez3)
