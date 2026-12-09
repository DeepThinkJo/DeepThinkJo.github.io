---
title: "00. Project Overview"
date: 2026-12-09
categories: [Projects, Building MLP Library from Scratch]
tags: [mathematics, linear-algebra]
math: true
---

A NumPy-based implementation of a Multi-Layer Perceptron,
from mathematical foundations to practical experiments.

## 1. Introduction

Deep learning frameworks such as PyTorch and TensorFlow make it possible to build and train neural networks with just a few lines of code.

However, using these frameworks does not necessarily mean that we fully understand what happens inside a neural network.

How does a neural network perform forward propagation? How are gradients calculated through backpropagation? How do optimization algorithms update model parameters? And what numerical challenges arise when translating mathematical formulas into actual code?

To better understand these fundamentals, I decided to build a Multi-Layer Perceptron (MLP) from scratch using Python and NumPy, without relying on deep learning frameworks for the core implementation.

The goal of this project was not simply to reproduce an existing neural network, but to understand its underlying mechanisms through implementation, validation, and experimentation.

## 2. Project Goals

This project focuses on three main objectives.

### 2-1. Understanding Neural Network Fundamentals

- Implement forward and backward propagation.

- Understand the chain rule and gradient computation.

- Explore activation functions, loss functions, and weight initialization.

- Implement various optimization algorithms.

### 2-2. Building a Reliable Implementation

- Design a modular and flexible MLP architecture.

- Handle numerical stability issues.

- Validate computations against PyTorch.

- Test different combinations of activation functions, loss functions, and optimizers.

### 2-3. Applying and Evaluating the Model

- Solve nonlinear classification problems using XOR.

- Train the model on the MNIST handwritten digit dataset.

- Benchmark training and inference performance across different computing devices.

## 3. Implementation

The MLP was implemented using Python and NumPy.

The implementation supports flexible network architectures, allowing users to specify the number of layers and neurons in each layer.

Key components include:

- MLP Architecture: Configurable network structures and mini-batch training.

- Activation Functions: ReLU, Sigmoid, Tanh, Identity, and Softmax.

- Loss Functions: Mean Squared Error, Binary Cross-Entropy, and Categorical Cross-Entropy.

- Optimization Algorithms: SGD, Momentum, NAG, AdaGrad, RMSProp, and Adam.

- Weight Initialization: LeCun, Xavier, and He initialization.

- Evaluation Metrics: Accuracy, Precision, Recall, and F1-score.

- Visualization: Loss curves and decision boundary visualization.

Each component was implemented as a separate module to make the project easier to understand, test, and extend.

## 4. Validation and Experiments

Implementing a neural network is only part of the challenge. It is equally important to verify that the implementation behaves as intended.

I conducted several experiments to evaluate the implementation.

### 4.1. Validation Against PyTorch

PyTorch was used as a reference implementation to verify the numerical correctness of the custom MLP.

The comparison included:

- Forward propagation outputs

- Loss values

- Weight and bias gradients

- Parameter updates after optimization

Rather than comparing only the final predictions, I examined intermediate computations to identify potential implementation errors.

### 4.2. XOR Classification

The XOR problem is a classic example of a nonlinear classification task that cannot be solved by a single-layer perceptron.

I used this problem to investigate whether the implemented MLP could learn nonlinear decision boundaries.

### 4.3. MNIST Classification

To evaluate the model on a more practical task, I trained it on MNIST, a dataset of handwritten digits.

This experiment explored how the implementation performs on a larger dataset and provided an opportunity to evaluate its classification performance using multiple metrics.

### 4.4. CPU and GPU Benchmarking

Finally, I compared the performance of the custom MLP and PyTorch under different computing environments.

The benchmark included:

Custom NumPy-based MLP

PyTorch on CPU

PyTorch on Apple Silicon GPU (MPS)

I examined how training and inference performance changed with different batch sizes, and investigated why GPU acceleration does not always result in faster execution.

## 5. Project Structure

The project is organized into several modules:

- jomlp/: Core neural network implementation.

- examples/: Example applications, including XOR, Iris, and MNIST.

- tests/: Unit tests and numerical comparisons against PyTorch.

- benchmarks/: Performance benchmarking scripts.

- data/: Datasets used in experiments (excluded from the public repository where appropriate).

The complete implementation, examples, tests, and experimental scripts are available on GitHub.

GitHub Repository: [DeepThinkJo / mlp-library](https://github.com/DeepThinkJo/mlp-library)

## 6. What to Expect

This project is documented as a series of articles, each focusing on a different aspect of building a neural network from scratch.

1. Model Architecture and Implementation — Understanding forward and backward propagation.

2. Optimization Algorithms — Implementing and understanding gradient-based optimizers.

3. Numerical Stability — Why mathematical formulas are not always sufficient for reliable computation.

4. Implementation Validation — Verifying numerical correctness against PyTorch.

5. Classification Experiments — Applying the MLP to XOR and MNIST.

6. Performance Benchmarking — Comparing CPU and GPU performance.

Through this project, I aim to bridge the gap between the mathematical foundations of neural networks and their practical implementation.

Rather than treating a neural network as a black box, I wanted to understand what happens inside it — one computation at a time.