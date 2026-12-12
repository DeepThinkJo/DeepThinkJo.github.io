---
title: "01. MLP Architecture"
date: 2026-12-09
categories: [Projects, Building MLP Library from Scratch]
tags: [mathematics, linear-algebra]
math: true
---



## 1. Multi-Layer Perceptron

A **multi-layer perceptron (MLP)** is a feedforward neural network
consisting of multiple layers of interconnected neurons with nonlinear activation functions.

One of the fundamental limitations of a single-layer perceptron is its inability to solve nonlinear problems, such as the XOR problem.

The MLP addressed this limitation by introducing hidden layers and nonlinear activation functions.
It can solve the XOR problem and laid the foundation for modern deep learning.

This project begins with the designation of the MLP model.

## 2. Layers and Parameters

An MLP consists of multiple layers, each containing a certain number of neurons.

Each layer passes its output to the next layer.

Let an MLP model has $L$ layers and each layer $l$ has $N_l$ nodes, for $l \in \set{0,1,2,\ldots,L-1}$.

Layer $0$ is the input layer, which receives the input features from the dataset, while layer $L-1$ is the output layer, which produces the model's predictions.

Let $\mathbf{z}^{(l)}$ denote the pre-activation output of layer $l$, and let $\mathbf{h}^{(l)}$ denote its post-activation output.

But how exactly does a layer pass its output to the next layer?

This process is performed through an **affine transformation**.

Specifically, the pre-activation output of layer $l$ is computed from the post-activation output of the previous layer as follows:

$$
\mathbf{z}^{(l)} = \mathbf{h}^{(l-1)} W^{(l)} + \mathbf{b}^{(l)}
$$

Here, $W^{(l)}$ and $\mathbf{b}^{(l)}$ are the trainable parameters of layer $l$, which are optimized during training.

In this implementation, both $\mathbf{z}^{(l)}$ and $\mathbf{h}^{(l)}$ are represented as row vectors. This convention allows each input sample to be directly passed to the model without requiring a transpose operation.

Given the dimensions of the vectors,

$$
\mathbf{z}^{(l)} \in \mathbb{R}^{1 \times N_l}, \quad
\mathbf{h}^{(l-1)} \in \mathbb{R}^{1 \times N_{l-1}}, \quad
l=1,\ldots,L-1
$$

the dimensions of the trainable parameters are determined as follows:

$$
W^{(l)} \in \mathbb{R}^{N_{l-1} \times N_l}, \quad
\mathbf{b}^{(l)} \in \mathbb{R}^{1 \times N_l}, \quad
l=1,\ldots,L-1
$$

Alternatively, if column vectors are used, the affine transformation can be written as:

$$
\mathbf{z}^{(l)} = W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}
$$

## 3. Activation Functions

What would happen if an MLP consisted of multiple layers without any activation functions?

The model's output, $\mathbf{h}^{(L-1)}$, would then be computed as follows:

$$
\begin{align}
    \mathbf{z}^{(1)} =
    \mathbf{h}^{(0)}W^{(1)} + \mathbf{b}^{(1)}&,
    \quad
    \mathbf{h}^{(1)} = \mathbf{z}^{(1)} \\
    \mathbf{z}^{(2)} =
    \mathbf{h}^{(1)}W^{(2)} + \mathbf{b}^{(2)}&,
    \quad
    \mathbf{h}^{(2)} = \mathbf{z}^{(2)} \\
    \vdots \\
    \mathbf{z}^{(L-1)} =
    \mathbf{h}^{(L-2)}W^{(L-1)} + \mathbf{b}^{(L-1)}&,
    \quad
    \mathbf{h}^{(L-1)} = \mathbf{z}^{(L-1)} \\
\end{align}
$$

As a result, all these affine transformation can be combined into a single affine transformation from $\mathbf{h}^{(0)}$ to $\mathbf{h}^{(L-1)}$. In other words, stacking multiple linear layers without activation functions does not increase the expressive power of the network.

Activation functions enable each layer to introduce nonlinearity, allowing the MLP to learn complex patterns that cannot be represented by a single affine transformation.

Let $\sigma^{(l)}(\cdot)$ denote the activation function of layer $l$. Then post-activation output is then given by:

$$
\mathbf{h}^{(l)} = \sigma^{(l)}(\mathbf{z}^{(l)})
$$

## 4. Forward Propagation

From the first layer to the last layer, an MLP passes a sample or batch of given dataset to make an output.

We can understand this process as a chaining.

Let's see how this works when a feature of a single sample was passed.

### 4-1. Forward Propagation with a sample

Let $\mathcal{D} = \set{(\mathbf{x}^{(n)}, \mathbf{y}^{(n)}):n=1,\ldots,M}$ be the given dataset.

If a feature of a sample $n$, $\mathbf{x}^{(n)}$, was passed to the layer $0$ of the model, it works as a 'trigger' of the chaining system.

After the trigger, each layer pass their output to its next layer with an affine transformation and an activation function, inside the model.

And finally the model outputs the prediction, $\mathbf{h}^{(L-1)}$.

$$
\begin{align}
    \mathbf{h}^{(0)} = \mathbf{x}^{(n)} \\
    
    \mathbf{z}^{(l)} = \mathbf{h}^{(l-1)}W^{(l)} + \mathbf{b}^{(l)}, \quad
    \mathbf{h}^{(l)} = \sigma^{(l)}(\mathbf{z}^{(l)}), \quad l=1,\ldots,L-1 \\

    \hat{\mathbf{y}} = \mathbf{h}^{(L-1)}
\end{align}
$$

### 4-2. Forward Propagation with a minibatch

Now, let's see how the forward propagation works when a minibatch which has $B$ samples was passed to the layer $0$.

Consider a minibatch $(X,Y)$

The passed batch $X^{(n)}$ is a $B \times N_0$ matrix. Since the shape of input doesn't change the shapes of $W^{(l)}$ and $\mathbf{b}^{(l)}$, the pre-activation and post-activation output of each layer $l$ have $B$ rows too. Hence $Z^{(l)}, H^{(l)}$

## 5. Loss

## 6. Backpropagation