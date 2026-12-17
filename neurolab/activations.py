"""
NeuroLab AI - Activation Functions Library
Implements the 4 essential activation functions (Sigmoid, Tanh, ReLU, Softmax),
plus Leaky ReLU and Linear, along with their analytical derivatives and properties.
"""

import numpy as np


def sigmoid(z):
    """
    Sigmoid activation function: σ(z) = 1 / (1 + e^(-z))
    Range: (0, 1)
    """
    # Clipped to avoid numerical overflow in exp
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def sigmoid_derivative(z):
    """
    Derivative of Sigmoid: σ'(z) = σ(z) * (1 - σ(z))
    Max value: 0.25 at z = 0
    """
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z):
    """
    Hyperbolic Tangent activation: tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
    Range: (-1, 1) [Zero-Centered]
    """
    return np.tanh(z)


def tanh_derivative(z):
    """
    Derivative of Tanh: tanh'(z) = 1 - tanh^2(z)
    Max value: 1.0 at z = 0
    """
    t = np.tanh(z)
    return 1.0 - (t ** 2)


def relu(z):
    """
    Rectified Linear Unit: ReLU(z) = max(0, z)
    Range: [0, ∞)
    """
    return np.maximum(0.0, z)


def relu_derivative(z):
    """
    Derivative of ReLU:
    1 if z > 0, else 0
    """
    return np.where(z > 0.0, 1.0, 0.0)


def leaky_relu(z, alpha=0.01):
    """
    Leaky ReLU: max(α*z, z)
    Range: (-∞, ∞)
    """
    return np.where(z > 0.0, z, alpha * z)


def leaky_relu_derivative(z, alpha=0.01):
    """
    Derivative of Leaky ReLU:
    1 if z > 0, else α
    """
    return np.where(z > 0.0, 1.0, alpha)


def linear(z):
    """
    Linear / Identity activation: f(z) = z
    Range: (-∞, ∞)
    """
    return np.asarray(z, dtype=float)


def linear_derivative(z):
    """
    Derivative of Linear: f'(z) = 1
    """
    return np.ones_like(z, dtype=float)


def softmax(z, temperature=1.0):
    """
    Numerically stable Softmax activation:
    P(y=i) = exp(z_i / T) / sum(exp(z_j / T))
    
    Parameters:
        z (array-like): Raw logits (scores)
        temperature (float): Temperature parameter T > 0.
            T = 1.0: Standard Softmax
            T < 1.0: Sharper / Confident distribution (closer to argmax)
            T > 1.0: Softer / Uniform distribution (higher entropy)
    
    Range: (0, 1) summing to 1.0
    """
    z_arr = np.array(z, dtype=float)
    t = max(float(temperature), 1e-6)
    scaled_z = z_arr / t
    
    # Subtract max for numerical stability (prevents exp overflow)
    if scaled_z.ndim == 1:
        shifted = scaled_z - np.max(scaled_z)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)
    else:
        shifted = scaled_z - np.max(scaled_z, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


ACTIVATION_REGISTRY = {
    'sigmoid': {
        'fn': sigmoid,
        'derivative': sigmoid_derivative,
        'range': '(0, 1)',
        'zero_centered': False,
        'description': 'Squashes input to a probability between 0 and 1. Best for binary classification output.'
    },
    'tanh': {
        'fn': tanh,
        'derivative': tanh_derivative,
        'range': '(-1, 1)',
        'zero_centered': True,
        'description': 'Zero-centered S-curve. Stronger gradients than sigmoid, great for shallow hidden layers.'
    },
    'relu': {
        'fn': relu,
        'derivative': relu_derivative,
        'range': '[0, ∞)',
        'zero_centered': False,
        'description': 'The standard choice for modern deep learning hidden layers. Fast and prevents vanishing gradients.'
    },
    'leaky_relu': {
        'fn': leaky_relu,
        'derivative': leaky_relu_derivative,
        'range': '(-∞, ∞)',
        'zero_centered': False,
        'description': 'Allows a small gradient (0.01) for negative inputs to prevent the Dying ReLU problem.'
    },
    'linear': {
        'fn': linear,
        'derivative': linear_derivative,
        'range': '(-∞, ∞)',
        'zero_centered': False,
        'description': 'Pass-through linear identity. Used in output layers for continuous regression problems.'
    }
}
