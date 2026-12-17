"""
NeuroLab AI - Interactive Web Application
FastAPI Server providing API endpoints and Web UI for Neural Network Fundamentals.
"""

import sys
import os
import io
import base64
import numpy as np

# Ensure local package is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from typing import List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from neurolab import Neuron, NeuralNetwork, softmax, ACTIVATION_REGISTRY
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = FastAPI(
    title="NeuroLab AI",
    description="Interactive Neural Network Fundamentals & Activation Functions Playground",
    version="1.0.0"
)

# Mount static and template directories
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


# -------------------------------------------------------------------------
# Pydantic Request Models
# -------------------------------------------------------------------------
class NeuronRequest(BaseModel):
    inputs: List[float] = [1.0, 1.0, 1.0]
    weights: List[float] = [4.5, -2.5, 3.5]
    bias: float = -2.0
    activation: str = "sigmoid"


class NetworkForwardRequest(BaseModel):
    architecture: List[int] = [3, 4, 1]
    hidden_activation: str = "relu"
    output_activation: str = "sigmoid"
    input_vector: List[float] = [1.5, 0.8, -0.5]


class SoftmaxRequest(BaseModel):
    logits: List[float] = [2.8, 1.2, 0.1, -1.5]
    temperature: float = 1.0
    labels: Optional[List[str]] = ["Cat 🐱", "Dog 🐶", "Bird 🐦", "Fox 🦊"]


class TrainPlaygroundRequest(BaseModel):
    dataset: str = "moons"           # 'moons', 'circles', 'xor', 'linear'
    activation: str = "relu"         # 'relu', 'tanh', 'logistic', 'identity'
    hidden_neurons: int = 32
    num_layers: int = 2
    noise: float = 0.2
    max_iter: int = 300


# -------------------------------------------------------------------------
# HTML Page Endpoint
# -------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"activations": list(ACTIVATION_REGISTRY.keys())}
    )


# -------------------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------------------
@app.post("/api/neuron/simulate")
async def simulate_neuron(req: NeuronRequest):
    try:
        neuron = Neuron(
            weights=req.weights,
            bias=req.bias,
            activation=req.activation,
            name="InteractiveNeuron"
        )
        neuron.forward(req.inputs)
        explanation = neuron.explain()
        return JSONResponse(content={"success": True, "data": explanation})
    except Exception as e:
        return JSONResponse(content={"success": False, "error": str(e)}, status_code=400)


@app.post("/api/network/forward")
async def forward_pass(req: NetworkForwardRequest):
    try:
        activations = [req.hidden_activation] * (len(req.architecture) - 2) + [req.output_activation]
        net = NeuralNetwork(
            layer_sizes=req.architecture,
            activations=activations,
            seed=42
        )
        trace = net.trace_forward(req.input_vector)
        return JSONResponse(content={"success": True, "data": trace})
    except Exception as e:
        return JSONResponse(content={"success": False, "error": str(e)}, status_code=400)


@app.post("/api/softmax/compute")
async def compute_softmax(req: SoftmaxRequest):
    try:
        probs = softmax(req.logits, temperature=req.temperature)
        labels = req.labels if req.labels and len(req.labels) == len(req.logits) else [f"Class {i+1}" for i in range(len(req.logits))]
        
        results = []
        for i, (label, logit, prob) in enumerate(zip(labels, req.logits, probs)):
            results.append({
                "index": i,
                "label": label,
                "logit": float(logit),
                "probability": float(prob),
                "percentage": float(prob * 100.0)
            })
            
        winning_idx = int(np.argmax(probs))
        
        return JSONResponse(content={
            "success": True,
            "results": results,
            "winning_class": labels[winning_idx],
            "total_probability": float(np.sum(probs)),
            "temperature": float(req.temperature)
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "error": str(e)}, status_code=400)


@app.post("/api/playground/train")
async def train_playground(req: TrainPlaygroundRequest):
    try:
        # 1. Generate Dataset
        np.random.seed(42)
        n_samples = 400
        
        if req.dataset == "moons":
            X, y = make_moons(n_samples=n_samples, noise=req.noise, random_state=42)
        elif req.dataset == "circles":
            X, y = make_circles(n_samples=n_samples, noise=req.noise, factor=0.5, random_state=42)
        elif req.dataset == "xor":
            X = np.random.uniform(-2, 2, (n_samples, 2))
            y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
            X += np.random.normal(0, req.noise * 0.5, X.shape)
        else:  # linear
            X, y = make_classification(
                n_samples=n_samples, n_features=2, n_redundant=0,
                n_informative=2, n_clusters_per_class=1, flip_y=0.05,
                random_state=42
            )

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        # 2. Configure Architecture & Train
        hidden_layers = tuple([req.hidden_neurons] * max(1, req.num_layers))
        mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation=req.activation,
            solver='adam',
            learning_rate_init=0.03,
            max_iter=req.max_iter,
            random_state=42
        )
        mlp.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, mlp.predict(X_train))
        test_acc = accuracy_score(y_test, mlp.predict(X_test))

        # 3. Generate Decision Boundary Plot
        fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=110)
        
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), np.linspace(y_min, y_max, 150))
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        
        Z_pred = mlp.predict(grid_points).reshape(xx.shape)
        
        # Color mesh
        ax.contourf(xx, yy, Z_pred, alpha=0.35, cmap='coolwarm')
        ax.contour(xx, yy, Z_pred, colors='black', linewidths=1.2, levels=[0.5])
        
        # Scatter data
        ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1],
                   color='#2b6cb0', edgecolors='white', s=45, label='Class 0', alpha=0.85)
        ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1],
                   color='#c53030', edgecolors='white', s=45, label='Class 1', alpha=0.85)
        
        title_color = '#c53030' if req.activation == 'identity' and req.dataset != 'linear' else '#22543d'
        act_display = {
            'identity': 'Linear (No Activation)',
            'logistic': 'Sigmoid (Logistic)',
            'tanh': 'Tanh (Zero-Centered)',
            'relu': 'ReLU'
        }.get(req.activation, req.activation.upper())
        
        ax.set_title(f"{req.dataset.upper()} with {act_display}\nTest Accuracy: {test_acc*100:.1f}%",
                     fontsize=12, fontweight='bold', color=title_color)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.legend(loc='upper right', frameon=True)
        plt.tight_layout()

        # Save plot to base64 buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')

        return JSONResponse(content={
            "success": True,
            "train_accuracy": float(train_acc * 100.0),
            "test_accuracy": float(test_acc * 100.0),
            "epochs_completed": int(mlp.n_iter_),
            "final_loss": float(mlp.loss_),
            "loss_curve": [float(l) for l in mlp.loss_curve_],
            "boundary_image": f"data:image/png;base64,{img_b64}"
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "error": str(e)}, status_code=400)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8060)
