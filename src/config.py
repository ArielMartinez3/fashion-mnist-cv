"""Centralized configuration, paths, hyperparameters, and class constants."""

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
MODELS_DIR: Path = OUTPUTS_DIR / "models"

# Ensure output directories exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Image & Dataset Constants
# -----------------------------------------------------------------------------
IMAGE_HEIGHT: int = 28
IMAGE_WIDTH: int = 28
NUM_CHANNELS: int = 1
INPUT_SHAPE: tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CHANNELS)
NUM_CLASSES: int = 10

# Fashion-MNIST Class Names
CLASS_NAMES: list[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Map label index to class name
LABEL_MAP: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# -----------------------------------------------------------------------------
# Hyperparameters
# -----------------------------------------------------------------------------
RANDOM_STATE: int = 42
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_EPOCHS: int = 15
DEFAULT_LEARNING_RATE: float = 0.001
VALIDATION_SPLIT: float = 0.1

# Early Stopping & LR Scheduler Settings
EARLY_STOPPING_PATIENCE: int = 5
REDUCE_LR_PATIENCE: int = 3
REDUCE_LR_FACTOR: float = 0.5
MIN_LEARNING_RATE: float = 1e-6

# -----------------------------------------------------------------------------
# Visualization Settings
# -----------------------------------------------------------------------------
FIGURE_DPI: int = 300
PLOT_STYLE: str = "whitegrid"

# -----------------------------------------------------------------------------
# Logging Settings
# -----------------------------------------------------------------------------
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
