"""Central settings. Every script imports from here, so values always match."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "emotion_cnn.keras"
CASCADE_PATH = BASE_DIR / "haarcascade" / "haarcascade_frontalface_default.xml"
OUTPUT_DIR = BASE_DIR / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

# The order below defines the model's output neurons. Retrain if you change it.
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
COLORS = {  # hex colours used by the dashboard
    "angry": "#FF6B6B", "disgust": "#8FD16A", "fear": "#B48CFF", "happy": "#FFC857",
    "sad": "#5AA9FF", "surprise": "#FF8FCB", "neutral": "#A9B4C9",
}

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.1
SEED = 42
