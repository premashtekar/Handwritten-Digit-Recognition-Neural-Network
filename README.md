<div align="center">

<img src="https://user78347.na.imgto.link/public/20261218/2a5abd8e6f4dccd4f63c3bbc-social-preview.avif" alt="Handwritten Digit Recognition banner" width="100%">

# Handwritten Digit Recognition

### A neural network built from scratch with **Python, NumPy and mathematics**

*No TensorFlow. No PyTorch. No Keras. No Scikit-learn.*

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge)
![Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

![Architecture](https://img.shields.io/badge/Architecture-784%20→%2064%20→%2010-58a6ff?style=flat-square)
![Train Accuracy](https://img.shields.io/badge/Train%20Accuracy-100%25-3fb950?style=flat-square)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-60%25-d29922?style=flat-square)

</div>

---

## 📌 Overview

This project teaches a neural network to recognize handwritten digits (0–9) by implementing every step by hand: forward propagation, activation functions, loss calculation, backpropagation and gradient descent.

The goal is to **understand how a neural network works internally**, not to use a pre-built library. The model takes a 28 × 28 grayscale image, flattens it into 784 pixel values and predicts which digit it shows.

## 🧠 Architecture

```
  Input (784)          Hidden (64)           Output (10)
  28 × 28 pixels   →   ReLU activation   →   Softmax probabilities
  ● ● ● ● ● ●          ● ● ● ● ●             ● ● ● ●  → digits 0–9
```

| Component | Description |
|---|---|
| Input layer | 784 neurons (28 × 28 pixels) |
| Hidden layer | 64 neurons |
| Hidden activation | ReLU |
| Output layer | 10 neurons (digits 0–9) |
| Output activation | Softmax |
| Loss function | Categorical cross-entropy |
| Optimization | Gradient descent |
| Training algorithm | Backpropagation |
| Weight initialization | He initialization (biases start at zero) |

## 🔄 How It Works

1. **Preprocessing:** convert to grayscale, resize to 28 × 28, normalize and flatten to a 784-dimensional vector.
2. **Initialization:** He-initialized weights, zero biases.
3. **Forward propagation:** pass the input through the hidden and output layers.
4. **ReLU:** adds non-linearity.
5. **Softmax:** turns output scores into class probabilities.
6. **Cross-entropy loss:** measures how far predictions are from the labels.
7. **Backpropagation:** computes gradients with the chain rule.
8. **Gradient descent:** updates weights and biases to reduce the loss.
9. **Evaluation:** accuracy and a confusion matrix.

## ➗ The Mathematics

Everything below is implemented directly in NumPy.

<details open>
<summary><b>Forward propagation</b></summary>

```
Z1 = X · W1 + b1              # hidden layer pre-activation
A1 = max(0, Z1)               # ReLU
Z2 = A1 · W2 + b2             # output layer pre-activation
P(i) = exp(Z2[i]) / Σ exp(Z2) # Softmax
```
</details>

<details open>
<summary><b>Cross-entropy loss</b></summary>

```
L = -(1/m) · Σ log( P(correct class) )
```
</details>

<details open>
<summary><b>Backpropagation</b></summary>

```
dZ2 = (P - Y) / m
dW2 = A1ᵀ · dZ2
db2 = Σ dZ2

dA1 = dZ2 · W2ᵀ
dZ1 = dA1 ⊙ ReLU'(Z1)
dW1 = Xᵀ · dZ1
db1 = Σ dZ1
```
</details>

<details open>
<summary><b>Gradient descent</b></summary>

```
W_new = W_old - learning_rate · dW
```
</details>

## 🗂️ Dataset

A small, custom, hand-drawn dataset. **It is not the full MNIST dataset.**

| Property | Value |
|---|---:|
| Digit classes | 10 (0–9) |
| Samples per digit | 10 |
| Total images | 100 |
| Training samples | 80 |
| Testing samples | 20 |
| Features per image | 784 |

<p align="center">
  <img src="screenshots/original-digits.png" alt="Original handwritten digits" width="45%">
  <img src="screenshots/dataset-samples.png" alt="Dataset samples" width="50%">
</p>

## ⚙️ Model Configuration

| Parameter | Value |
|---|---:|
| Input neurons | 784 |
| Hidden neurons | 64 |
| Output neurons | 10 |
| Learning rate | 0.1 |
| Epochs | 1500 |
| Training samples | 80 |
| Testing samples | 20 |

## 📊 Results

| Metric | Result |
|---|---:|
| Training accuracy | **100%** |
| Testing accuracy | **60%** |
| Final training loss | ≈ 0.0034 |

### Training curves

<p align="center">
  <img src="screenshots/training-curves.png" alt="Training loss and accuracy" width="90%">
</p>

### Predictions on test images

<p align="center">
  <img src="screenshots/predictions.png" alt="Predictions with confidence scores" width="90%">
</p>

### Confusion matrix

<p align="center">
  <img src="screenshots/confusion-matrix.png" alt="Confusion matrix" width="50%">
</p>

> **Note on overfitting:** the gap between training (100%) and testing (60%) accuracy shows the model memorized the training examples but did not generalize equally well. With only 100 images, treat these numbers as an initial educational experiment, not a benchmark of digit recognition performance.

## 🚀 How to Run

1. Open the notebook in **Google Colab**.
2. Upload the handwritten digits image (a 10 × 10 grid, one digit per column).
3. Run all cells.
4. Watch the training loss and accuracy.
5. Evaluate on the test set.
6. Optionally, test a new handwritten digit with `predict_custom_image("your_image.png")`.

## 💡 Key Learnings

- How artificial neurons work: weights, biases and matrix multiplication
- Linear and non-linear transformations
- ReLU and Softmax
- One-hot encoding
- Cross-entropy loss
- Derivatives and the chain rule
- Backpropagation and gradient descent
- Overfitting and model evaluation

## 🔭 Future Improvements

- [ ] Train on the full MNIST dataset
- [ ] Increase the size and diversity of the training data
- [ ] Improve image preprocessing
- [ ] Try different network architectures
- [ ] Implement mini-batch gradient descent
- [ ] Experiment with learning rates
- [ ] Add regularization to reduce overfitting
- [ ] Test on completely unseen handwritten digits

## 👤 Author

**Prem Ashtekar**

Built as a hands-on learning project to understand the mathematics and inner workings of neural networks from scratch.

---

<div align="center">

*The goal of this project was not just to use a neural network, but to understand how one works mathematically.*

⭐ If you found this useful, consider starring the repo!

</div>
