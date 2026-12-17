# NeuroLab AI

An interactive neural-network learning playground built with FastAPI, NumPy, scikit-learn, and Matplotlib.

![Neuron Dashboard](docs/images/neuron-dashboard.png)

NeuroLab demonstrates artificial neurons, network forward propagation, activation functions, softmax probability distributions, and non-linear classification in a browser-based interface.

## Why this project

- Provides visible, step-by-step calculations instead of hiding neural-network behavior inside a black box.
- Uses a pure NumPy implementation for neuron and network forward-pass demonstrations.
- Uses scikit-learn for configurable MLP training experiments.
- Includes a FastAPI REST API and an interactive JavaScript/SVG dashboard.
- Runs entirely as a local educational application.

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

## Screenshots

| Softmax Studio | Non-Linear Playground |
|---|---|
| ![Softmax Studio](docs/images/softmax-studio.png) | ![Non-Linear Playground](docs/images/non-linear-playground.png) |

## Quick Start

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8060**.

### Terminal demo

```bash
python demo_cli.py
```

### Library example

```python
from neurolab import Neuron, NeuralNetwork, softmax

neuron = Neuron(
    weights=[4.5, -2.5, 3.5],
    bias=-2.0,
    activation="sigmoid",
)

probability = neuron.forward([1.0, 1.0, 1.0])
print(probability)
print(neuron.explain())

network = NeuralNetwork(
    layer_sizes=[3, 4, 1],
    activations=["relu", "sigmoid"],
)
print(network.trace_forward([1.5, 0.8, -0.5]))

print(softmax([3.2, 1.5, 0.1], temperature=1.0))
```

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Interactive dashboard |
| `POST` | `/api/neuron/simulate` | Calculate neuron inputs, weighted sum, activation, and gradient |
| `POST` | `/api/network/forward` | Trace a NumPy network forward pass |
| `POST` | `/api/softmax/compute` | Convert logits to temperature-scaled probabilities |
| `POST` | `/api/playground/train` | Train an MLP and return a decision-boundary image |

Interactive API documentation is available at **http://127.0.0.1:8060/docs**.

## Project structure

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
├── requirements.txt          # Python dependencies
├── docs/images/              # Dashboard screenshots
└── README.md                 # Complete documentation
```

## Architecture

```text
Browser UI
  -> HTML/Jinja2 template
  -> JavaScript fetch calls
  -> FastAPI endpoints
  -> Neurolab NumPy classes
  -> NumPy / scikit-learn / Matplotlib
  -> JSON or Base64 image response
```

The custom NumPy network supports forward propagation and detailed diagnostics. It does not include backpropagation or gradient-descent training. The playground tab uses scikit-learn's `MLPClassifier` for that training demonstration.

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
