
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    Conv2D,
    MaxPooling2D,
    Flatten
)


def build_ann():
    """
    Build an Artificial Neural Network.
    """

    model = Sequential(
        [
            Input(shape=(784,)),

            Dense(256, activation="relu"),
            Dropout(0.3),

            Dense(128, activation="relu"),
            Dropout(0.2),

            Dense(10, activation="softmax")
        ],
        name="Fashion_MNIST_ANN"
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def build_cnn():
    """
    Build a Convolutional Neural Network.
    """

    model = Sequential(
        [
            Input(shape=(28, 28, 1)),

            Conv2D(
                32,
                kernel_size=(3, 3),
                activation="relu"
            ),
            MaxPooling2D(pool_size=(2, 2)),

            Conv2D(
                64,
                kernel_size=(3, 3),
                activation="relu"
            ),
            MaxPooling2D(pool_size=(2, 2)),

            Flatten(),

            Dense(128, activation="relu"),
            Dropout(0.3),

            Dense(10, activation="softmax")
        ],
        name="Fashion_MNIST_CNN"
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
