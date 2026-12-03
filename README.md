
# Fashion Image Classification Using ANN and CNN

## Project Overview

This project compares two Artificial Neural Network approaches:
Artificial Neural Network (ANN) and Convolutional Neural Network (CNN).

The models are trained to classify clothing images using the Fashion-MNIST dataset.

The main objective is to investigate whether CNN performs better than ANN in image classification.

## Research Question

Does a Convolutional Neural Network perform better than a traditional Artificial Neural Network in clothing image classification?

## Dataset

The project uses Fashion-MNIST, which contains 70,000 grayscale images divided into 10 clothing categories.

The dataset includes:
- 60,000 training images
- 10,000 test images
- Image size: 28 × 28 pixels
- 10 clothing classes

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn

## Neural Network Models

### 1. Artificial Neural Network (ANN)

The ANN model uses fully connected Dense layers.

Its architecture includes:
- Input layer
- Dense layer with 256 neurons
- Dense layer with 128 neurons
- Dropout layers
- Softmax output layer

### 2. Convolutional Neural Network (CNN)

The CNN model is designed to learn visual features from images.

Its architecture includes:
- Convolutional layers
- ReLU activation
- MaxPooling layers
- Flatten layer
- Dense layer
- Softmax output layer

## Methodology

1. Load the Fashion-MNIST dataset.
2. Normalize image pixel values.
3. Prepare separate input formats for ANN and CNN.
4. Build both neural network models.
5. Train both models using the same training dataset.
6. Evaluate their performance on the test dataset.
7. Compare accuracy and loss.
8. Generate confusion matrices and training graphs.

## Evaluation Metrics

The models are evaluated using:
- Test Accuracy
- Test Loss
- Precision
- Recall
- F1-score
- Confusion Matrix

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train both models:

```bash
python main.py
```

Run a CNN prediction:

```bash
python predict.py
```

## Results

The program automatically saves:
- ANN and CNN trained models
- Training accuracy and loss graphs
- Confusion matrices
- Classification reports
- Final model comparison

Actual performance values should be added after running the experiment.

## Conclusion

This project provides a practical comparison between ANN and CNN for clothing image classification.

It demonstrates how different neural network architectures learn from image data and how their performance can be evaluated.

## Dataset Reference

Fashion-MNIST:
https://github.com/zalandoresearch/fashion-mnist

TensorFlow Documentation:
https://www.tensorflow.org/

## Author

Aysun Allari
