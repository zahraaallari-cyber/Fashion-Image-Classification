from pathlib import Path
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.data import load_fashion_mnist, CLASS_NAMES
from src.models import build_ann, build_cnn
from src.ann_from_scratch import ScratchANN


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def plot_training_curves(history, model_name):
    """
    Plot training and validation accuracy and loss.
    `history` is a dictionary with the keys used by Keras.
    """

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["accuracy"]) + 1)

    axes[0].plot(epochs, history["accuracy"], label="Training Accuracy")
    axes[0].plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{model_name} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, history["loss"], label="Training Loss")
    axes[1].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{model_name} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / f"{model_name.lower()}_training_curves.png",
        dpi=150
    )
    plt.close(fig)


def plot_confusion_matrix(y_test, predicted_labels, model_name):
    """Plot actual vs predicted classes as a confusion matrix."""

    matrix = confusion_matrix(y_test, predicted_labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(figsize=(9, 9))
    display.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"{model_name} Confusion Matrix")
    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{model_name.lower()}_confusion_matrix.png",
        dpi=150
    )
    plt.close(fig)


def plot_prediction_samples(images, y_test, predicted_labels, model_name):
    """
    Show test images with their actual and predicted class.
    Green title = correct prediction, red title = wrong prediction.
    """

    rng = np.random.default_rng(0)
    indices = rng.choice(len(images), size=20, replace=False)

    fig, axes = plt.subplots(4, 5, figsize=(12, 10))

    for ax, index in zip(axes.flat, indices):
        actual = CLASS_NAMES[y_test[index]]
        predicted = CLASS_NAMES[predicted_labels[index]]
        color = "green" if actual == predicted else "red"

        ax.imshow(images[index].reshape(28, 28), cmap="gray")
        ax.set_title(
            f"Actual: {actual}\nPredicted: {predicted}",
            color=color,
            fontsize=9
        )
        ax.axis("off")

    fig.suptitle(f"{model_name} Predictions on Test Images")
    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / f"{model_name.lower()}_prediction_samples.png",
        dpi=150
    )
    plt.close(fig)


def save_results(
    model_name,
    history,
    x_test,
    y_test,
    predicted_labels,
    test_loss,
    test_accuracy,
    params,
    train_time
):
    """Save metrics, plots and print a summary for one model."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_test,
        predicted_labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "model": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "parameters": int(params),
        "train_time_sec": round(train_time, 1),
        "classification_report": report
    }

    with open(
        RESULTS_DIR / f"{model_name.lower()}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    plot_training_curves(history, model_name)
    plot_confusion_matrix(y_test, predicted_labels, model_name)
    plot_prediction_samples(x_test, y_test, predicted_labels, model_name)

    print(f"\n{model_name} Test Accuracy: {test_accuracy:.4f}")
    print(
        classification_report(
            y_test,
            predicted_labels,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "parameters": int(params),
        "train_time_sec": round(train_time, 1)
    }


def train_and_evaluate(
    model,
    model_name,
    x_train,
    y_train,
    x_test,
    y_test,
    epochs,
    batch_size
):
    """
    Train a Keras model, evaluate it, and save its results.
    """

    print(f"\nTraining {model_name}...")

    model.summary()

    start = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    train_time = time.perf_counter() - start

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    predicted_labels = np.argmax(model.predict(x_test, verbose=0), axis=1)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / f"{model_name.lower()}.keras")

    return save_results(
        model_name,
        history.history,
        x_test,
        y_test,
        predicted_labels,
        test_loss,
        test_accuracy,
        model.count_params(),
        train_time
    )


def train_and_evaluate_scratch(
    x_train,
    y_train,
    x_test,
    y_test,
    epochs,
    batch_size
):
    """
    Train the NumPy ANN (forward pass, softmax, cross-entropy and
    backpropagation written by hand), evaluate it, and save results.
    """

    model_name = "ANN_Scratch"
    print(f"\nTraining {model_name} (NumPy, no deep-learning library)...")

    model = ScratchANN(hidden_size=128, learning_rate=0.1)

    start = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1
    )
    train_time = time.perf_counter() - start

    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    predicted_labels = model.predict(x_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "ann_scratch.npz")

    return save_results(
        model_name,
        history,
        x_test,
        y_test,
        predicted_labels,
        test_loss,
        test_accuracy,
        model.count_params(),
        train_time
    )


def main():

    # Set random seed for reproducibility.
    tf.keras.utils.set_random_seed(42)

    # Training settings.
    EPOCHS = 10
    BATCH_SIZE = 128

    print("Loading Fashion-MNIST dataset...")

    (x_train_ann, y_train, x_train_cnn), (
        x_test_ann,
        y_test,
        x_test_cnn
    ) = load_fashion_mnist()

    results = {}

    # 1) ANN written from scratch with NumPy (shows the math).
    results["ANN_Scratch"] = train_and_evaluate_scratch(
        x_train_ann,
        y_train,
        x_test_ann,
        y_test,
        EPOCHS,
        BATCH_SIZE
    )

    # 2) The same idea built with Keras.
    results["ANN"] = train_and_evaluate(
        build_ann(),
        "ANN",
        x_train_ann,
        y_train,
        x_test_ann,
        y_test,
        EPOCHS,
        BATCH_SIZE
    )

    # 3) CNN, as an extra comparison.
    results["CNN"] = train_and_evaluate(
        build_cnn(),
        "CNN",
        x_train_cnn,
        y_train,
        x_test_cnn,
        y_test,
        EPOCHS,
        BATCH_SIZE
    )

    best_model = max(results, key=lambda name: results[name]["test_accuracy"])
    comparison = {**results, "better_model": best_model}

    with open(
        RESULTS_DIR / "comparison.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=4)

    print("\n========== FINAL COMPARISON ==========")
    for name, result in results.items():
        print(
            f"{name:<12} accuracy: {result['test_accuracy']:.4f}  "
            f"loss: {result['test_loss']:.4f}  "
            f"params: {result['parameters']:,}  "
            f"time: {result['train_time_sec']}s"
        )
    print(f"Better Model: {best_model}")
    print("\nAll results have been saved successfully.")


if __name__ == "__main__":
    main()