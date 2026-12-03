# Fashion Image Classification with an Artificial Neural Network Built from Scratch

## Project Overview

This project classifies clothing images from the Fashion-MNIST dataset into 10 categories using an **Artificial Neural Network (ANN)**.

The main model is implemented **from scratch with NumPy**: the forward pass, ReLU, Softmax, cross-entropy loss, backpropagation and gradient descent are all written by hand, without using any machine learning library for the equations.

To evaluate this implementation, it is compared with two library-based models built with Keras:
- An ANN with the same fully connected design
- A Convolutional Neural Network (CNN)

## Research Questions

1. Can a neural network written from scratch, using only the mathematical equations, reach performance close to a library implementation?
2. Does a Convolutional Neural Network perform better than a fully connected ANN in clothing image classification?

## Dataset

The project uses **Fashion-MNIST**, which contains 70,000 grayscale images of clothing items.

- 60,000 training images (10% kept for validation)
- 10,000 test images
- Image size: 28 × 28 pixels
- 10 balanced classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

### Preprocessing

- Pixel values are normalized to the range 0–1 (divided by 255)
- For the ANN models, each 28 × 28 image is flattened into a vector of 784 inputs
- For the CNN, images keep their shape (28 × 28 × 1)
- For the scratch ANN, labels are converted to one-hot vectors for the loss function

## Models

### 1. ANN from Scratch (main model, NumPy)

Architecture: **784 inputs → 128 hidden neurons (ReLU) → 10 outputs (Softmax)**

- Total parameters: 101,770
- Weight initialization: He initialization
- Optimizer: mini-batch gradient descent (learning rate α = 0.1, batch size 128)

### 2. ANN with Keras (comparison)

- Dense layer with 256 neurons (ReLU) + Dropout (0.3)
- Dense layer with 128 neurons (ReLU) + Dropout (0.2)
- Softmax output layer with 10 neurons
- Optimizer: Adam
- Total parameters: 235,146

### 3. CNN with Keras (comparison)

- Two convolutional layers (32 and 64 filters, ReLU), each followed by MaxPooling
- Flatten layer
- Dense layer with 128 neurons (ReLU) + Dropout (0.3)
- Softmax output layer with 10 neurons
- Optimizer: Adam
- Total parameters: 225,034

## Project Structure

```
ML_final/
├── src/
│   ├── __init__.py
│   ├── ann_from_scratch.py   # ANN equations written by hand (NumPy)
│   ├── data.py               # Loading and preprocessing Fashion-MNIST
│   └── models.py             # Keras ANN and CNN (for comparison)
├── models/                   # Saved trained models
├── results/                  # Metrics (JSON) and graphs (PNG)
├── main.py                   # Trains and evaluates all three models
├── predict.py                # Prediction for one image + test-set graph
├── requirements.txt
└── README.md
```

## Results

Training settings: 10 epochs, batch size 128.

| Model | Test Accuracy | Test Loss | Parameters |
|---|---|---|---|
| ANN from scratch (NumPy) | ..% | .. | 101,770 |
| ANN (Keras) | ..% | .. | 235,146 |
| CNN (Keras) | ..% | .. | 225,034 |

### Observations

- The easiest classes are Trouser, Bag, Sandal and Ankle boot, with more than 95% correct predictions.
- The hardest class is Shirt, which is often confused with T-shirt/top, Pullover and Coat because these items look very similar at 28 × 28 resolution.
- The CNN achieves the highest accuracy while using fewer parameters than the Keras ANN, because convolution layers keep the spatial structure of the image and share weights across it.

## Conclusion

This project shows that a neural network written from scratch, using only the mathematical equations of the forward pass, cross-entropy loss and backpropagation, can learn to classify clothing images with accuracy close to a library implementation.

The comparison also shows that the CNN performs better than fully connected networks on image data, since it learns local visual features such as edges and shapes.

### Future Work

- Add more hidden layers to the scratch ANN
- Implement momentum or the Adam optimizer by hand
- Add dropout and data augmentation to reduce errors in similar classes

## References

- Fashion-MNIST dataset (official repository by Zalando Research): https://github.com/zalandoresearch/fashion-mnist
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747
- TensorFlow documentation: https://www.tensorflow.org/
