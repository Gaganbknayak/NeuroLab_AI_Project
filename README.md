# 🧠 NeuroLab AI — Neural Network Fundamentals & Activation Playground

A hands-on, interactive educational project demonstrating **Artificial Neurons**, **Network Layers**, **Weights & Biases**, the **Forward Pass**, and the **4 Essential Activation Functions** (Sigmoid, Tanh, ReLU, and Softmax).

---

## 🌟 Features

1. **⚡ Single Neuron Simulator**:
   - Interactive control over inputs ($x_1, x_2, x_3$), synaptic weights ($w_1, w_2, w_3$), and bias ($b$).
   - Real-time mathematical trace: $z = \mathbf{w}^T \mathbf{x} + b \implies a = f(z)$.
   - Dynamic SVG neuron visualization with synaptic line weights and firing action potential indicator.
   - Built-in logic gate presets (Concert Decider, AND Gate, OR Gate).

2. **🌐 Multi-Layer Forward Pass Visualizer**:
   - Dynamic network architecture selection ($3 \to 4 \to 1$, $2 \to 4 \to 2$, $4 \to 6 \to 3$).
   - Layer-by-layer matrix transformation trace:
     - $\mathbf{Z}^{[1]} = \mathbf{X} \mathbf{W}^{[1]} + \mathbf{b}^{[1]} \implies \mathbf{A}^{[1]} = f(\mathbf{Z}^{[1]})$
     - $\mathbf{Z}^{[2]} = \mathbf{A}^{[1]} \mathbf{W}^{[2]} + \mathbf{b}^{[2]} \implies \mathbf{A}^{[2]} = g(\mathbf{Z}^{[2]})$
   - Interactive SVG node graph with intermediate values displayed inside every node.

3. **📊 Softmax & Logits Studio**:
   - Understand how raw unbounded classification scores (**logits**) transform into valid probabilities summing to $1.0$ ($100\%$).
   - Interactive **Temperature Slider ($\tau$)** demonstrating sharp vs. soft/exploratory probability distributions.

4. **🧪 Non-Linear Playground**:
   - Live training of a Multi-Layer Perceptron (MLP) on non-linear datasets (**Moons**, **Circles**, **XOR**).
   - Real-time rendered **decision boundary map** proving why Linear models fail while ReLU and Tanh carve non-linear curved boundaries.

5. **📖 Quick Reference Cheat Sheet**:
   - Comprehensive comparison table of formulas, ranges, derivatives, vanishing gradient risks, and best use cases.

---

## 🚀 Quick Start

### 1. Run Live Web Dashboard
```bash
cd /home/hemanth/Machine_learning_B02/NeuroLab_AI_Project
./run.sh
```
Open your browser at: **`http://localhost:8060`**

### 2. Run Terminal CLI Demo
```bash
/home/hemanth/jupyterenv/bin/python demo_cli.py
```

### 3. Use as a Python Library
```python
import sys
sys.path.append('/home/hemanth/Machine_learning_B02/NeuroLab_AI_Project')

from neurolab import Neuron, NeuralNetwork, softmax

# Create a single neuron
neuron = Neuron(weights=[4.5, -2.5, 3.5], bias=-2.0, activation='sigmoid')
prob = neuron.forward([1.0, 1.0, 1.0])
print("Activated Output:", prob)

# Inspect step-by-step math
print(neuron.explain())

# Convert logits to probabilities
scores = [3.2, 1.5, 0.1]
print("Softmax Probabilities:", softmax(scores, temperature=1.0))
```

---

## 📁 Project Structure

```
NeuroLab_AI_Project/
├── neurolab/                  # Core Python Package
│   ├── __init__.py           # Package exports
│   ├── activations.py        # Sigmoid, Tanh, ReLU, Leaky ReLU, Linear, Softmax
│   ├── neuron.py             # Neuron class with step-by-step diagnostic breakdown
│   └── network.py            # Multi-layer network with layer-by-layer forward trace
├── static/
│   ├── css/style.css         # Modern dark-mode styling
│   └── js/main.js            # Interactive SVG and AJAX controllers
├── templates/
│   └── index.html            # Dashboard UI with 5 interactive tabs
├── app.py                    # FastAPI server & REST API
├── demo_cli.py               # Terminal interactive demo
├── run.sh                    # 1-command startup script
└── README.md                 # Complete documentation
```

---

## 🧪 Activation Functions Reference

| Function | Formula | Range | Zero-Centered? | Best Used For |
| :--- | :--- | :---: | :---: | :--- |
| **Sigmoid** | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | ❌ No | Output Layer for Binary Classification |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | ✅ Yes | Hidden Layers in shallow networks / RNNs |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | ❌ No | **Default standard for Hidden Layers** in Deep Learning |
| **Leaky ReLU** | $\max(0.01z, z)$ | $(-\infty, \infty)$ | ❌ No | Fixes "Dying ReLU" issue |
| **Softmax** | $\frac{e^{z_i / \tau}}{\sum e^{z_j / \tau}}$ | $(0, 1)$, $\sum=1$ | ❌ No | Output Layer for Multi-Class Classification |
| **Linear** | $f(z) = z$ | $(-\infty, \infty)$ | N/A | Output Layer for Continuous Regression |
