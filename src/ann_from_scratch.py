"""
Artificial Neural Network implemented from scratch with NumPy.

No deep-learning library is used here: every step is written with
the same equations covered in class.

Architecture:  784 inputs -> 128 hidden (ReLU) -> 10 outputs (Softmax)

Notation: X holds one sample per ROW, shape (m, 784), so a layer is
written Z = X . W + b  (the board writes W . X for a single column
vector; it is the same operation, transposed).

STEP 1 - Forward pass
    Z1 = X . W1 + b1
    H1 = ReLU(Z1) = max(0, Z1)
    Z2 = H1 . W2 + b2
    Y_hat = softmax(Z2),   y_hat_k = e^(z_k) / sum_j e^(z_j)

STEP 2 - Loss (categorical cross-entropy)
    L = -(1/m) * sum_i sum_k  y_ik * log(y_hat_ik)

STEP 3 - Backward pass (backpropagation)
    dZ2 = Y_hat - Y                 (softmax + cross-entropy gradient)
    dW2 = H1^T . dZ2 / m
    db2 = sum(dZ2) / m
    dH1 = dZ2 . W2^T
    dZ1 = dH1 * ReLU'(Z1)           (ReLU'(z) = 1 if z > 0 else 0)
    dW1 = X^T . dZ1 / m
    db1 = sum(dZ1) / m

STEP 4 - Gradient descent update
    W = W - alpha * dW
    b = b - alpha * db
"""

import numpy as np


EPSILON = 1e-12


def relu(z):
    """ReLU(z) = max(0, z)"""
    return np.maximum(0, z)


def relu_derivative(z):
    """ReLU'(z) = 1 if z > 0, otherwise 0"""
    return (z > 0).astype(z.dtype)


def softmax(z):
    """
    softmax(z_k) = e^(z_k) / sum_j e^(z_j)

    The row maximum is subtracted first; this does not change the
    result but prevents overflow in e^z.
    """
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot(labels, num_classes=10):
    """Convert labels like 2 into vectors like [0, 0, 1, 0, ...]."""
    encoded = np.zeros((len(labels), num_classes), dtype=np.float32)
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def cross_entropy(y_true_one_hot, y_pred):
    """L = -(1/m) * sum( y * log(y_hat) )"""
    y_pred = np.clip(y_pred, EPSILON, 1.0)
    return float(-np.sum(y_true_one_hot * np.log(y_pred)) / len(y_pred))


class ScratchANN:
    """Two-layer neural network trained with mini-batch gradient descent."""

    def __init__(
        self,
        input_size=784,
        hidden_size=128,
        output_size=10,
        learning_rate=0.1,
        seed=42
    ):
        self.learning_rate = learning_rate
        self.output_size = output_size
        self.rng = np.random.default_rng(seed)

        # He initialisation: suitable starting weights for ReLU layers.
        self.W1 = self.rng.normal(
            0.0, np.sqrt(2.0 / input_size), (input_size, hidden_size)
        ).astype(np.float32)
        self.b1 = np.zeros(hidden_size, dtype=np.float32)

        self.W2 = self.rng.normal(
            0.0, np.sqrt(2.0 / hidden_size), (hidden_size, output_size)
        ).astype(np.float32)
        self.b2 = np.zeros(output_size, dtype=np.float32)

    # ----------------------------------------------------------------
    # STEP 1: forward pass
    # ----------------------------------------------------------------
    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        h1 = relu(z1)
        z2 = h1 @ self.W2 + self.b2
        y_hat = softmax(z2)

        cache = {"x": x, "z1": z1, "h1": h1, "y_hat": y_hat}
        return y_hat, cache

    # ----------------------------------------------------------------
    # STEP 3: backward pass (backpropagation)
    # ----------------------------------------------------------------
    def backward(self, cache, y_one_hot):
        m = len(y_one_hot)

        dz2 = cache["y_hat"] - y_one_hot
        dw2 = cache["h1"].T @ dz2 / m
        db2 = np.sum(dz2, axis=0) / m

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * relu_derivative(cache["z1"])
        dw1 = cache["x"].T @ dz1 / m
        db1 = np.sum(dz1, axis=0) / m

        return {"W1": dw1, "b1": db1, "W2": dw2, "b2": db2}

    # ----------------------------------------------------------------
    # STEP 4: gradient descent update
    # ----------------------------------------------------------------
    def update(self, gradients):
        self.W1 -= self.learning_rate * gradients["W1"]
        self.b1 -= self.learning_rate * gradients["b1"]
        self.W2 -= self.learning_rate * gradients["W2"]
        self.b2 -= self.learning_rate * gradients["b2"]

    def train_step(self, x_batch, y_batch):
        y_one_hot = one_hot(y_batch, self.output_size)

        y_hat, cache = self.forward(x_batch)
        loss = cross_entropy(y_one_hot, y_hat)
        gradients = self.backward(cache, y_one_hot)
        self.update(gradients)

        return loss

    def fit(
        self,
        x,
        y,
        epochs=10,
        batch_size=128,
        validation_split=0.1,
        verbose=True
    ):
        """
        Train the network. Like Keras, the last `validation_split`
        part of the data is kept for validation. Returns a history
        dictionary with the same keys Keras uses.
        """
        split_index = int(len(x) * (1 - validation_split))
        x_train, x_val = x[:split_index], x[split_index:]
        y_train, y_val = y[:split_index], y[split_index:]

        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}

        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(x_train))

            for start in range(0, len(x_train), batch_size):
                batch = order[start:start + batch_size]
                self.train_step(x_train[batch], y_train[batch])

            train_loss, train_accuracy = self.evaluate(x_train, y_train)
            val_loss, val_accuracy = self.evaluate(x_val, y_val)

            history["loss"].append(train_loss)
            history["accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            if verbose:
                print(
                    f"Epoch {epoch}/{epochs} - "
                    f"loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - "
                    f"val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}"
                )

        return history

    def predict_proba(self, x):
        y_hat, _ = self.forward(x)
        return y_hat

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)

    def evaluate(self, x, y):
        probabilities = self.predict_proba(x)
        loss = cross_entropy(one_hot(y, self.output_size), probabilities)
        accuracy = float(np.mean(np.argmax(probabilities, axis=1) == y))
        return loss, accuracy

    def count_params(self):
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def save(self, path):
        np.savez(
            path,
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            learning_rate=self.learning_rate
        )

    @classmethod
    def load(cls, path):
        weights = np.load(path)
        model = cls(
            input_size=weights["W1"].shape[0],
            hidden_size=weights["W1"].shape[1],
            output_size=weights["W2"].shape[1],
            learning_rate=float(weights["learning_rate"])
        )
        model.W1, model.b1 = weights["W1"], weights["b1"]
        model.W2, model.b2 = weights["W2"], weights["b2"]
        return model


def worked_example():
    """
    A tiny network (4 inputs -> 2 hidden -> 3 classes A, B, C) on ONE
    sample, printing every step like the solution on the board.
    Run with:  python -m src.ann_from_scratch
    """
    np.set_printoptions(precision=4, suppress=True)

    x = np.array([[0.5, 0.1, 0.0, 0.8]])
    y = np.array([[1.0, 0.0, 0.0]])          # true class: A

    w1 = np.array([[0.6, 0.3],
                   [0.2, 0.5],
                   [0.4, 0.1],
                   [0.6, 0.3]])
    b1 = np.array([0.1, 0.1])

    w2 = np.array([[0.3, 0.2, 0.1],
                   [0.1, 0.6, 0.4]])
    b2 = np.array([0.0, 0.0, 0.0])
    alpha = 0.1

    print("STEP 1 - Forward pass (hidden layer)")
    z1 = x @ w1 + b1
    h1 = relu(z1)
    print(f"  Z1 = X.W1 + b1 = {z1[0]}")
    print(f"  H1 = ReLU(Z1)  = {h1[0]}")

    print("\nSTEP 2 - Output layer and Softmax")
    z2 = h1 @ w2 + b2
    y_hat = softmax(z2)
    print(f"  Z2 = H1.W2 + b2         = {z2[0]}")
    print(f"  e^Z2                    = {np.exp(z2[0])}")
    print(f"  Y_hat = e^Z2 / sum(e^Z2) = {y_hat[0]}")

    print("\nSTEP 3 - Cross-entropy loss")
    loss = cross_entropy(y, y_hat)
    print(f"  L = -sum(y * log(y_hat)) = -log({y_hat[0, 0]:.4f}) = {loss:.4f}")

    print("\nSTEP 4 - Backpropagation")
    dz2 = y_hat - y
    dw2 = h1.T @ dz2
    dz1 = (dz2 @ w2.T) * relu_derivative(z1)
    dw1 = x.T @ dz1
    print(f"  dZ2 = Y_hat - Y = {dz2[0]}")
    print(f"  dW2 = H1^T . dZ2 =\n{dw2}")
    print(f"  dZ1 = (dZ2 . W2^T) * ReLU'(Z1) = {dz1[0]}")

    print(f"\nSTEP 5 - Update weights (alpha = {alpha})")
    print(f"  W2_new = W2 - alpha * dW2 =\n{w2 - alpha * dw2}")
    print(f"  W1_new = W1 - alpha * dW1 =\n{w1 - alpha * dw1}")

    new_y_hat = softmax(relu(x @ (w1 - alpha * dw1) + b1) @ (w2 - alpha * dw2) + b2)
    new_loss = cross_entropy(y, new_y_hat)
    print(f"\nLoss before update: {loss:.4f}  ->  after update: {new_loss:.4f}")


if __name__ == "__main__":
    worked_example()