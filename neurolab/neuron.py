"""
NeuroLab AI - Single Artificial Neuron Module
Implements an Artificial Neuron with configurable weights, bias, and activation functions.
"""

import numpy as np
from .activations import ACTIVATION_REGISTRY, sigmoid


class Neuron:
    """
    An Artificial Neuron (Perceptron unit).
    Performs:
        1. Linear Summation: z = w · x + b = Σ(w_i * x_i) + b
        2. Non-Linear Activation: a = f(z)
    """

    def __init__(self, weights, bias=0.0, activation='sigmoid', name="Neuron_1"):
        """
        Parameters:
            weights (list or np.ndarray): Synaptic weights for incoming connections.
            bias (float): Baseline threshold / offset.
            activation (str): Activation function name ('sigmoid', 'tanh', 'relu', 'leaky_relu', 'linear').
            name (str): Label for the neuron.
        """
        self.weights = np.array(weights, dtype=float)
        self.bias = float(bias)
        self.activation_name = activation.lower()
        self.name = name
        
        if self.activation_name not in ACTIVATION_REGISTRY:
            raise ValueError(
                f"Unknown activation '{activation}'. Choose from: {list(ACTIVATION_REGISTRY.keys())}"
            )
            
        self.activation_fn = ACTIVATION_REGISTRY[self.activation_name]['fn']
        self.derivative_fn = ACTIVATION_REGISTRY[self.activation_name]['derivative']
        
        # Cache for last forward computation
        self.last_inputs = None
        self.last_z = None
        self.last_a = None

    def forward(self, inputs):
        """
        Executes forward propagation through this single neuron.
        
        Parameters:
            inputs (list or np.ndarray): Input feature values [x1, x2, ..., xn].
            
        Returns:
            a (float): The activated output of the neuron.
        """
        x = np.array(inputs, dtype=float)
        if len(x) != len(self.weights):
            raise ValueError(
                f"Input dimension mismatch: expected {len(self.weights)} inputs, got {len(x)}"
            )

        self.last_inputs = x
        # 1. Linear combination: z = w · x + b
        self.last_z = float(np.dot(self.weights, x) + self.bias)
        # 2. Activation: a = f(z)
        self.last_a = float(self.activation_fn(self.last_z))
        
        return self.last_a

    def explain(self, inputs=None):
        """
        Returns a rich step-by-step mathematical explanation of the neuron's calculation.
        """
        if inputs is not None:
            self.forward(inputs)
            
        if self.last_inputs is None:
            raise RuntimeError("Neuron has not been fed any inputs yet. Run forward(inputs) first.")

        x = self.last_inputs
        w = self.weights
        b = self.bias
        z = self.last_z
        a = self.last_a
        
        terms = []
        for i in range(len(w)):
            product = float(w[i] * x[i])
            terms.append({
                "index": i + 1,
                "input": float(x[i]),
                "weight": float(w[i]),
                "product": product,
                "formula": f"w{i+1}*x{i+1} = ({w[i]:.2f} * {x[i]:.2f}) = {product:.2f}"
            })
            
        linear_sum_no_bias = float(np.dot(w, x))
        slope = float(self.derivative_fn(z))
        
        return {
            "neuron_name": self.name,
            "inputs": x.tolist(),
            "weights": w.tolist(),
            "bias": b,
            "terms": terms,
            "weighted_sum_no_bias": linear_sum_no_bias,
            "z_score": z,
            "formula_z": f"z = Σ(w_i * x_i) + b = {linear_sum_no_bias:.2f} + ({b:.2f}) = {z:.4f}",
            "activation_name": self.activation_name,
            "activated_output": a,
            "formula_a": f"a = {self.activation_name}({z:.4f}) = {a:.4f}",
            "local_gradient": slope,
            "gradient_formula": f"f'({z:.4f}) = {slope:.4f}",
            "is_firing": bool(a > 0.5 if self.activation_name == 'sigmoid' else (a > 0))
        }

    def __repr__(self):
        return (f"Neuron(name='{self.name}', n_inputs={len(self.weights)}, "
                f"bias={self.bias}, activation='{self.activation_name}')")
