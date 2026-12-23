"""Train the CNN on FER-2013 and save the model, graphs and test reports."""
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")  # save graphs to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

import config
import utils


def find_dataset():
    """Return the folder that holds train/ and test/."""
    root = config.DATASET_DIR
    for folder in (root, root / "fer2013", root / "archive"):
        if (folder / "train").is_dir() and (folder / "test").is_dir():
            return folder
    sys.exit(f"ERROR: Dataset missing. Expected {root / 'train'} and {root / 'test'}. "
             "See dataset/README.md.")


def load_split(folder):
    """Load all images of one split into memory (about 83 MB for FER-2013)."""
    images, labels, skipped = [], [], 0
    for index, name in enumerate(config.CLASS_NAMES):
        class_dir = folder / name
        if not class_dir.is_dir():
            sys.exit(f"ERROR: Missing class folder: {class_dir}")
        files = sorted(p for p in class_dir.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        before = len(images)
        for path in files:
            image = utils.read_gray(path)
            if image is None:
                skipped += 1
                continue
            images.append(image)
            labels.append(index)
        count = len(images) - before
        if count == 0:
            sys.exit(f"ERROR: No readable images in {class_dir}")
        print(f"  {folder.name}/{name}: {count}")
    if skipped:
        print(f"  Skipped {skipped} unreadable files")
    return np.array(images, dtype=np.uint8), np.array(labels)


def build_model(learning_rate):
    """Three convolution blocks followed by a dense classifier."""
    model = tf.keras.Sequential([
        layers.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 1)),
        # Random changes applied only during training, to reduce overfitting.
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ])
    for filters in (32, 64, 128):
        for _ in range(2):
            model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
        model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(256, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(len(config.CLASS_NAMES), activation="softmax"))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def save_graphs(history):
    table = pd.DataFrame(history.history)
    table.to_csv(config.OUTPUT_DIR / "history.csv", index_label="epoch")
    for name in ("accuracy", "loss"):
        plt.figure(figsize=(8, 5))
        plt.plot(table[name], label="training")
        plt.plot(table[f"val_{name}"], label="validation")
        plt.xlabel("Epoch (starting at 0)")
        plt.ylabel(name.title())
        plt.legend()
        plt.tight_layout()
        plt.savefig(config.OUTPUT_DIR / f"{name}.png", dpi=120)
        plt.close()


def evaluate(model, x_test, y_test, epochs_run):
    probs = model.predict(utils.normalize(x_test), batch_size=128, verbose=0)
    predicted = probs.argmax(axis=1)
    ids = list(range(len(config.CLASS_NAMES)))
    report = classification_report(y_test, predicted, labels=ids,
                                   target_names=config.CLASS_NAMES, zero_division=0)
    print(report)
    (config.OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, labels=ids, display_labels=config.CLASS_NAMES,
        cmap="Purples", xticks_rotation=45)
    display.figure_.tight_layout()
    display.figure_.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=120)
    plt.close("all")

    loss = tf.keras.losses.sparse_categorical_crossentropy(y_test, probs).numpy().mean()
    metrics = {"test_accuracy": float((predicted == y_test).mean()),
               "test_loss": float(loss), "test_images": int(len(y_test)),
               "epochs_run": epochs_run}
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--class-weights", action="store_true",
                        help="give rare classes (such as disgust) more weight")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be at least 1")

    tf.keras.utils.set_random_seed(config.SEED)
    data_dir = find_dataset()
    print("Loading images...")
    x_train_all, y_train_all = load_split(data_dir / "train")
    x_test, y_test = load_split(data_dir / "test")

    # Stratified: every class keeps the same proportion in both parts.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_all, y_train_all, test_size=config.VALIDATION_SPLIT,
        stratify=y_train_all, random_state=config.SEED)

    weights = None
    if args.class_weights:
        classes = np.unique(y_train)
        values = compute_class_weight("balanced", classes=classes, y=y_train)
        weights = {int(c): float(v) for c, v in zip(classes, values)}

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    # Remove old reports so they are never shown for a new model.
    for name in ("metrics.json", "classification_report.txt", "confusion_matrix.png"):
        (config.OUTPUT_DIR / name).unlink(missing_ok=True)

    model = build_model(args.learning_rate)
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(config.MODEL_PATH), monitor="val_loss",
                                           save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, min_lr=1e-5),
    ]
    one_hot = np.eye(len(config.CLASS_NAMES), dtype=np.float32)
    history = model.fit(
        utils.normalize(x_train), one_hot[y_train],
        validation_data=(utils.normalize(x_val), one_hot[y_val]),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=weights, callbacks=callbacks, verbose=1)

    save_graphs(history)
    evaluate(utils.load_emotion_model(), x_test, y_test, len(history.history["loss"]))
    print(f"Best model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
