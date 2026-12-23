"""Shared helpers for training, webcam detection and the dashboard."""
import os

import cv2
import numpy as np

import config


def read_gray(path):
    """Read an image as 48x48 grayscale. Returns None if the file is damaged.

    np.fromfile is used because cv2.imread fails on some Windows paths
    containing non-English characters.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error):
        return None
    if image is None:
        return None
    return cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE))


def normalize(images):
    """Scale pixels to 0-1 and add the channel axis. Used everywhere."""
    return (np.asarray(images, dtype=np.float32) / 255.0)[..., np.newaxis]


def load_face_detector():
    """Load the Haar Cascade, falling back to the copy shipped with OpenCV."""
    paths = [config.CASCADE_PATH]
    if hasattr(cv2, "data"):
        paths.append(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    for path in paths:
        if os.path.isfile(path):
            detector = cv2.CascadeClassifier(str(path))
            if not detector.empty():
                return detector
    raise FileNotFoundError(
        "Haar Cascade not found. Download haarcascade_frontalface_default.xml from "
        "https://github.com/opencv/opencv/tree/4.x/data/haarcascades "
        "into the haarcascade folder."
    )


def load_emotion_model():
    """Load the trained model and check that its shapes match this project."""
    if not config.MODEL_PATH.is_file():
        raise FileNotFoundError(
            "No trained model found. Train it first:  "
            r".\.venv\Scripts\python.exe train.py"
        )
    import tensorflow as tf  # imported here because it is slow to load

    try:
        model = tf.keras.models.load_model(config.MODEL_PATH, compile=False)
    except Exception as error:
        raise RuntimeError(f"The model file could not be loaded. Retrain it. ({error})")
    expected_in = (config.IMG_SIZE, config.IMG_SIZE, 1)
    if model.input_shape[1:] != expected_in or model.output_shape[-1] != len(config.CLASS_NAMES):
        raise RuntimeError("Model shape does not match config.py. Retrain the model.")
    return model


def open_camera(index=0):
    """Open a webcam, or raise a helpful error."""
    # DirectShow opens faster and more reliably on Windows.
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {index}. Close other apps using it, allow camera "
            "access in Windows Settings > Privacy & security > Camera, or try index 1."
        )
    return camera


def analyze_frame(frame, model, detector):
    """Find faces, predict each expression and draw on the frame.

    Returns a list of (label, confidence, probabilities), largest face first.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        cv2.putText(frame, "No face detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 200, 255), 2)
        return []

    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    crops = [cv2.resize(gray[y:y + h, x:x + w], (config.IMG_SIZE, config.IMG_SIZE))
             for x, y, w, h in faces]
    predictions = model(normalize(crops), training=False).numpy()

    results = []
    for (x, y, w, h), probs in zip(faces, predictions):
        best = int(np.argmax(probs))
        label, confidence = config.CLASS_NAMES[best], float(probs[best])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 140, 157), 2)
        cv2.putText(frame, f"{label.title()} {confidence:.0%}", (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        results.append((label, confidence, probs))
    return results
