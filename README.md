# Handwritten Digit Recognition using Neural Networks from Scratch

A handwritten digit recognition system built entirely from scratch using **Python, NumPy and Mathematics**, without using deep learning frameworks such as TensorFlow, PyTorch or Keras.

This project demonstrates how a neural network learns to recognize handwritten digits (0–9) through forward propagation, activation functions, loss calculation, backpropagation and gradient descent.

## Project Overview

The objective of this project is to understand and implement the internal working of a neural network rather than relying on pre-built machine learning libraries.

The model accepts a 28 × 28 grayscale image, processes its 784 pixel values and predicts which digit (0–9) is represented.

### Neural Network Architecture

**784 → 64 → 10**

| Component | Description |
|---|---|
| Input Layer | 784 neurons (28 × 28 pixels) |
| Hidden Layer | 64 neurons |
| Activation | ReLU |
| Output Layer | 10 neurons (digits 0–9) |
| Output Activation | Softmax |
| Loss Function | Categorical Cross-Entropy |
| Optimization | Gradient Descent |
| Training Algorithm | Backpropagation |

## Technologies Used

- Python
- NumPy
- Matplotlib
- Pillow (PIL)
- Google Colab

**No TensorFlow, PyTorch, Keras or Scikit-learn was used to implement the neural network.**

## How the Neural Network Works

The network follows these steps:

1. **Data Preprocessing:** Convert handwritten digit images into grayscale, resize them to 28 × 28 pixels, normalize pixel values and flatten them into 784-dimensional input vectors.
2. **Weight Initialization:** Initialize weights using He initialization and biases with zeros.
3. **Forward Propagation:** Pass input data through the hidden and output layers.
4. **ReLU Activation:** Introduce non-linearity into the network.
5. **Softmax:** Convert output scores into class probabilities.
6. **Cross-Entropy Loss:** Measure the difference between predictions and actual labels.
7. **Backpropagation:** Calculate gradients using the chain rule.
8. **Gradient Descent:** Update weights and biases to minimize the loss.
9. **Evaluation:** Measure model performance using accuracy and a confusion matrix.

## Mathematical Implementation

The following equations are implemented directly using NumPy.

### Forward Propagation

First hidden layer:

Z1 = XW1 + b1

ReLU activation:

A1 = max(0, Z1)

Output layer:

Z2 = A1W2 + b2

Softmax:

P(i) = exp(Z2(i)) / sum(exp(Z2))

### Cross-Entropy Loss

L = -1/m × sum(log(P(correct class)))

### Backpropagation

Output gradient:

dZ2 = (P - Y) / m

Second layer gradients:

dW2 = A1.T × dZ2

db2 = sum(dZ2)

First layer gradients:

dA1 = dZ2 × W2.T

dZ1 = dA1 × ReLU'(Z1)

dW1 = X.T × dZ1

db1 = sum(dZ1)

### Gradient Descent

W_new = W_old - learning_rate × dW

## Dataset

The initial educational dataset contains 100 handwritten digit samples.

- 10 digit classes (0–9).
- 10 handwritten samples per digit.
- 80 training samples.
- 20 testing samples.
- 784 features per image.

Each image is resized to 28 × 28 pixels and converted into a numerical vector.

**Note:** This is a small custom dataset, not the full MNIST dataset.

## Model Configuration

| Parameter | Value |
|---|---:|
| Input neurons | 784 |
| Hidden neurons | 64 |
| Output neurons | 10 |
| Learning rate | 0.1 |
| Epochs | 1500 |
| Training samples | 80 |
| Testing samples | 20 |

## Results

Initial experimental results:

| Metric | Result |
|---|---:|
| Training Accuracy | 100% |
| Testing Accuracy | 60% |
| Final Training Loss | Approximately 0.0034 |

The difference between training and testing accuracy indicates overfitting.

The model learned the training examples very well but did not generalize equally well to unseen samples.

Because the dataset contains only 100 images, these results should be treated as an initial educational experiment rather than a benchmark of digit recognition performance.

## Visualizations

The project generates:

- Training loss graph.
- Training accuracy graph.
- Handwritten digit prediction grid.
- Confusion matrix.
- Individual prediction confidence scores.

(Add your generated screenshots to the `screenshots/` folder and embed them here.)

## How to Run the Project

1. Open the Google Colab notebook.
2. Upload the handwritten digit dataset image.
3. Run all notebook cells.
4. Observe the training loss and accuracy.
5. Evaluate the model using the testing dataset.
6. Test a new handwritten digit.

## Key Learnings

Through this project, I explored and implemented:

- How artificial neurons work.
- Weights and biases.
- Matrix multiplication in neural networks.
- Linear and nonlinear transformations.
- ReLU and Softmax activation functions.
- One-Hot Encoding.
- Cross-Entropy Loss.
- Derivatives and the Chain Rule.
- Backpropagation.
- Gradient Descent.
- Overfitting and model evaluation.

## Future Improvements

- Train on the full MNIST dataset.
- Increase the size and diversity of training data.
- Improve image preprocessing.
- Experiment with different network architectures.
- Implement mini-batch gradient descent.
- Experiment with different learning rates.
- Add regularization techniques to reduce overfitting.
- Compare performance on completely unseen handwritten digits.

## Author

**Prem Ashtekar**

Built as a hands-on learning project to understand the mathematics and internal working of neural networks from scratch.

---

*The goal of this project was not just to use a neural network, but to understand how one works mathematically.*
