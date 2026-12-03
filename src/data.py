
import tensorflow as tf

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


def load_fashion_mnist():
    """
    Load the Fashion-MNIST dataset and prepare it
    for ANN and CNN models.
    """

    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    # Normalize pixel values between 0 and 1.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Prepare images for ANN: flatten 28x28 into 784.
    x_train_ann = x_train.reshape(-1, 784)
    x_test_ann = x_test.reshape(-1, 784)

    # Prepare images for CNN: keep image dimensions.
    x_train_cnn = x_train.reshape(-1, 28, 28, 1)
    x_test_cnn = x_test.reshape(-1, 28, 28, 1)

    train_data = (x_train_ann, y_train, x_train_cnn)
    test_data = (x_test_ann, y_test, x_test_cnn)

    return train_data, test_data
