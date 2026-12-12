import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]
IMAGE_SIZE = (224, 224)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train or evaluate a diabetic-retinopathy CNN")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the CNN")
    train_parser.add_argument("--train-dir", default="data/train")
    train_parser.add_argument("--test-dir", default="data/test")
    train_parser.add_argument("--model", default="models/cnn_dr.keras")
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=32)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a saved CNN")
    evaluate_parser.add_argument("--model", default="models/cnn_dr.keras")
    evaluate_parser.add_argument("--test-dir", default="data/test")
    evaluate_parser.add_argument("--batch-size", type=int, default=32)

    return parser.parse_args()


def validate_directory(directory):
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {path}")
    return path


def load_dataset(directory, batch_size, shuffle=False, augment=False):
    validate_directory(directory)
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42,
    )

    layers = [
        tf.keras.layers.Rescaling(1.0 / 255),
    ]
    if augment:
        layers.extend([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ])

    preprocessing = tf.keras.Sequential(layers)
    dataset = dataset.map(
        lambda images, labels: (preprocessing(
            images, training=augment), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def create_model():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.Conv2D(
        32, 3, activation="relu", padding="same")(inputs)
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(args):
    train_ds = load_dataset(
        args.train_dir,
        args.batch_size,
        shuffle=True,
        augment=True,
    )
    test_ds = load_dataset(args.test_dir, args.batch_size)
    model = create_model()

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}")

    plot_history(history)
    evaluate_model(model, test_ds)


def evaluate_model(model, test_ds):
    labels = np.concatenate([
        np.argmax(label.numpy(), axis=1)
        for _, label in test_ds
    ])
    probabilities = model.predict(test_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    matrix = confusion_matrix(labels, predictions)
    print("\nConfusion matrix:")
    print(matrix)
    print("\nClassification report:")
    print(classification_report(
        labels,
        predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    ))
    plot_confusion_matrix(matrix)


def evaluate(args):
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)
    test_ds = load_dataset(args.test_dir, args.batch_size)
    evaluate_model(model, test_ds)


def plot_history(history):
    for metric in ("accuracy", "loss"):
        plt.figure()
        plt.plot(history.history[metric], label=f"train {metric}")
        plt.plot(history.history[f"val_{metric}"],
                 label=f"validation {metric}")
        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


def plot_confusion_matrix(matrix):
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    plt.tight_layout()
    plt.show()


def main():
    args = parse_args()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
