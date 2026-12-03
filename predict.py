from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data import CLASS_NAMES
from src.ann_from_scratch import ScratchANN


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"

MODEL_FILES = {
    "ann_scratch": "ann_scratch.npz",
    "ann": "ann.keras",
    "cnn": "cnn.keras"
}


def load_model(model_type):
    """Load a trained model: 'ann_scratch', 'ann' or 'cnn'."""

    if model_type not in MODEL_FILES:
        raise ValueError("Model type must be 'ann_scratch', 'ann' or 'cnn'.")

    model_path = MODEL_DIR / MODEL_FILES[model_type]

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python main.py first."
        )

    if model_type == "ann_scratch":
        return ScratchANN.load(model_path)

    return tf.keras.models.load_model(model_path)


def predict_probabilities(model, model_type, images):
    """
    Return class probabilities for a group of 28x28 images.
    Output shape: (number_of_images, 10)
    """

    if model_type == "cnn":
        return model.predict(images.reshape(-1, 28, 28, 1), verbose=0)

    if model_type == "ann":
        return model.predict(images.reshape(-1, 784), verbose=0)

    return model.predict_proba(images.reshape(-1, 784))


def show_single_image(image, predicted_label, actual_label, confidence):
    """Window 1: one test image with its actual and predicted class."""

    color = "green" if predicted_label == actual_label else "red"

    plt.figure("Single Prediction", figsize=(5, 5))
    plt.imshow(image, cmap="gray")
    plt.title(
        f"Predicted: {CLASS_NAMES[predicted_label]} ({confidence:.1f}%)\n"
        f"Actual: {CLASS_NAMES[actual_label]}",
        color=color
    )
    plt.axis("off")
    plt.tight_layout()


def show_test_set_predictions(y_test, predicted_labels, model_type):
    """
    Window 2: actual vs predicted counts for ALL 10,000 test images.
    For each class it shows how many images really belong to it,
    how many the model predicted as that class, and how many of
    those predictions were correct.
    """

    actual_counts = np.bincount(y_test, minlength=len(CLASS_NAMES))
    predicted_counts = np.bincount(predicted_labels, minlength=len(CLASS_NAMES))
    correct_counts = np.bincount(
        y_test[predicted_labels == y_test],
        minlength=len(CLASS_NAMES)
    )

    accuracy = np.mean(predicted_labels == y_test) * 100

    positions = np.arange(len(CLASS_NAMES))
    width = 0.27

    plt.figure("Test Set Predictions", figsize=(12, 5))
    plt.bar(positions - width, actual_counts, width, label="Actual")
    plt.bar(positions, predicted_counts, width, label="Predicted")
    plt.bar(positions + width, correct_counts, width, label="Correct")

    plt.xticks(positions, CLASS_NAMES, rotation=30)
    plt.ylabel("Number of images")
    plt.title(
        f"{model_type.upper()}: Actual vs Predicted on "
        f"{len(y_test):,} Test Images (Accuracy: {accuracy:.2f}%)"
    )
    plt.ylim(0, max(actual_counts.max(), predicted_counts.max()) * 1.2)
    plt.legend(loc="upper center", ncol=3)
    plt.tight_layout()


def predict_image(model_type="cnn", image_index=25):

    model_type = model_type.lower()

    # Load Fashion-MNIST test images.
    (_, _), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    if not 0 <= image_index < len(x_test):
        raise ValueError("Image index must be between 0 and 9999.")

    images = x_test.astype("float32") / 255.0
    y_test = y_test.astype(int)

    model = load_model(model_type)

    # Predict every test image once.
    probabilities = predict_probabilities(model, model_type, images)
    predicted_labels = np.argmax(probabilities, axis=1)

    # Details for the selected image.
    predicted_label = int(predicted_labels[image_index])
    actual_label = int(y_test[image_index])
    confidence = probabilities[image_index][predicted_label] * 100

    print(f"Model: {model_type.upper()}")
    print(f"Predicted Class: {CLASS_NAMES[predicted_label]}")
    print(f"Actual Class: {CLASS_NAMES[actual_label]}")
    print(f"Confidence: {confidence:.2f}%")
    print(
        f"Test Set Accuracy: "
        f"{np.mean(predicted_labels == y_test) * 100:.2f}%"
    )

    show_single_image(
        images[image_index],
        predicted_label,
        actual_label,
        confidence
    )
    show_test_set_predictions(y_test, predicted_labels, model_type)

    # Both windows open together; close them to end the program.
    plt.show()


if __name__ == "__main__":

    # Options: "ann_scratch", "ann" or "cnn".
    predict_image(model_type="ann_scratch", image_index=1)