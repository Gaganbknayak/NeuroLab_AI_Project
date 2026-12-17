"""
NeuroLab AI - Multi-Layer Neural Network Architecture & Forward Pass
Implements a modular Feedforward Neural Network in pure NumPy with full layer-by-layer inspection.
"""

import numpy as np
from .activations import (
    ACTIVATION_REGISTRY,
    sigmoid,
    tanh,
    relu,
    leaky_relu,
    linear,
    softmax
)


class Layer:
    """
    A single Dense (Fully Connected) Layer.
    """
    def __init__(self, n_in, n_out, activation='relu', name="DenseLayer", seed=None):
        self.n_in = n_in
        self.n_out = n_out
        self.activation_name = activation.lower()
        self.name = name
        
        if seed is not None:
            np.random.seed(seed)
            
        # He initialization for ReLU, Xavier/Glorot for Tanh/Sigmoid
        if self.activation_name in ['relu', 'leaky_relu']:
            limit = np.sqrt(2.0 / n_in)
        else:
            limit = np.sqrt(1.0 / n_in)
            
        self.W = np.random.randn(n_in, n_out) * limit
        self.b = np.zeros((1, n_out))
        
        # Cache
        self.last_input = None
        self.last_Z = None
        self.last_A = None

    def forward(self, X):
        """
        Forward propagation through layer:
        Z = X * W + b
        A = activation(Z)
        """
        X = np.atleast_2d(X)
        self.last_input = X
        self.last_Z = np.dot(X, self.W) + self.b
        
        if self.activation_name == 'sigmoid':
            self.last_A = sigmoid(self.last_Z)
        elif self.activation_name == 'tanh':
            self.last_A = tanh(self.last_Z)
        elif self.activation_name == 'relu':
            self.last_A = relu(self.last_Z)
        elif self.activation_name == 'leaky_relu':
            self.last_A = leaky_relu(self.last_Z)
        elif self.activation_name == 'softmax':
            self.last_A = softmax(self.last_Z)
        else:  # linear
            self.last_A = linear(self.last_Z)
            
        return self.last_A


class NeuralNetwork:
    """
    Feedforward Multi-Layer Perceptron (MLP) built from scratch.
    Supports arbitrary architectures, detailed forward tracing, and prediction.
    """
    def __init__(self, layer_sizes, activations=None, seed=42):
        """
        Parameters:
            layer_sizes (list[int]): e.g., [3, 4, 2] means 3 inputs, 4 hidden nodes, 2 outputs.
            activations (list[str]): Activation for each layer transition (len = len(layer_sizes) - 1).
                                    Defaults to 'relu' for hidden, 'sigmoid' for output.
        """
        self.layer_sizes = list(layer_sizes)
        self.num_layers = len(layer_sizes)
        
        if activations is None:
            # Default: ReLU for hidden, Sigmoid or Softmax for output
            activations = ['relu'] * (self.num_layers - 2)
            if layer_sizes[-1] == 1:
                activations.append('sigmoid')
            else:
                activations.append('softmax')
        elif len(activations) != self.num_layers - 1:
            raise ValueError(
                f"Expected {self.num_layers - 1} activations, got {len(activations)}"
            )
            
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]
            act = activations[i]
            is_output = (i == len(layer_sizes) - 2)
            name = f"OutputLayer" if is_output else f"HiddenLayer_{i+1}"
            layer = Layer(n_in, n_out, activation=act, name=name, seed=seed + i if seed else None)
            self.layers.append(layer)

    def forward(self, X):
        """
        Runs full forward pass and returns final output predictions.
        """
        current_input = np.atleast_2d(X)
        for layer in self.layers:
            current_input = layer.forward(current_input)
        return current_input

    def trace_forward(self, X):
        """
        Executes forward pass and records detailed state of every single neuron,
        intermediate summation Z, activated output A, and synaptic weights.
        Returns a dictionary structure perfect for UI graph visualization.
        """
        X = np.atleast_2d(X)
        trace = {
            "input_layer": {
                "size": self.layer_sizes[0],
                "values": X[0].tolist()
            },
            "transitions": []
        }
        
        current_activation = X
        
        for idx, layer in enumerate(self.layers):
            Z = np.dot(current_activation, layer.W) + layer.b
            A = layer.forward(current_activation)
            
            transition_data = {
                "layer_index": idx + 1,
                "layer_name": layer.name,
                "activation_function": layer.activation_name,
                "n_in": layer.n_in,
                "n_out": layer.n_out,
                "weights": layer.W.tolist(),
                "biases": layer.b[0].tolist(),
                "linear_sums_z": Z[0].tolist(),
                "activations_a": A[0].tolist(),
                "neurons": []
            }
            
            for j in range(layer.n_out):
                in_values = current_activation[0]
                weights_to_j = layer.W[:, j]
                bias_j = float(layer.b[0, j])
                z_j = float(Z[0, j])
                a_j = float(A[0, j])
                
                products = [float(in_values[k] * weights_to_j[k]) for k in range(len(in_values))]
                transition_data["neurons"].append({
                    "neuron_id": f"L{idx+1}_N{j+1}",
                    "bias": bias_j,
                    "incoming_products": products,
                    "z": z_j,
                    "a": a_j
                })
                
            trace["transitions"].append(transition_data)
            current_activation = A
            
        trace["final_output"] = current_activation[0].tolist()
        return trace
