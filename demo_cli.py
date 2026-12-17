"""
NeuroLab AI - Command Line Interactive Demo
Demonstrates Neural Network Fundamentals & Activation Functions in Terminal.
"""

import sys
import os
import numpy as np

# Ensure local neurolab package is imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurolab import Neuron, NeuralNetwork, softmax, ACTIVATION_REGISTRY


def print_banner(title):
    print("\n" + "=" * 70)
    print(f"  {title.upper()}")
    print("=" * 70)


def demo_single_neuron():
    print_banner("1. Artificial Neuron Simulation (The Concert Decision)")
    print("Scenario: Deciding whether to attend an outdoor music festival.")
    print("Inputs:")
    print("  x1: Weather is sunny (1.0 = Yes)")
    print("  x2: Ticket price is expensive (1.0 = High price)")
    print("  x3: Close friends are going (1.0 = Yes)")
    
    weights = [4.5, -2.5, 3.5]
    bias = -2.0
    inputs = [1.0, 1.0, 1.0]
    
    neuron = Neuron(weights=weights, bias=bias, activation='sigmoid', name="ConcertDecisionNeuron")
    output = neuron.forward(inputs)
    exp = neuron.explain()
    
    print("\nCalculations:")
    for term in exp['terms']:
        print(f"  Feature {term['index']}: Input={term['input']:.1f}, Weight={term['weight']:+.1f} -> Product = {term['product']:+.2f}")
    
    print(f"\nLinear Weighted Sum (z): {exp['formula_z']}")
    print(f"Sigmoid Activation  (a): {exp['formula_a']}")
    print(f"Local Gradient     (f'): {exp['gradient_formula']}")
    print(f"Prediction Decision    : {output*100:.1f}% Probability -> {'🎉 ATTEND CONCERT!' if output > 0.5 else '❌ STAY HOME'}")


def demo_forward_pass():
    print_banner("2. Multi-Layer Neural Network: Forward Pass Trace")
    architecture = [3, 4, 1]
    print(f"Network Architecture: Input Layer ({architecture[0]}) -> Hidden Layer ({architecture[1]}, ReLU) -> Output Layer ({architecture[2]}, Sigmoid)")
    
    net = NeuralNetwork(layer_sizes=architecture, activations=['relu', 'sigmoid'], seed=42)
    sample_input = [1.5, 0.8, -0.5]
    
    print(f"\nInput Vector X: {sample_input}")
    trace = net.trace_forward(sample_input)
    
    for transition in trace['transitions']:
        print(f"\n--- {transition['layer_name'].upper()} ({transition['activation_function'].upper()}) ---")
        print(f"  Input Dimension : {transition['n_in']} -> Output Dimension: {transition['n_out']}")
        for neuron in transition['neurons']:
            print(f"  Neuron {neuron['neuron_id']}: Bias={neuron['bias']:+.2f} | z={neuron['z']:+.4f} | a={neuron['a']:.4f}")
            
    print(f"\nFinal Network Output: {trace['final_output'][0]:.4f} ({trace['final_output'][0]*100:.2f}%)")


def demo_softmax():
    print_banner("3. Softmax Function: Converting Logits into Probabilities")
    classes = ["Cat 🐱", "Dog 🐶", "Bird 🐦", "Fox 🦊"]
    raw_logits = [2.8, 1.2, 0.1, -1.5]
    
    print("Raw Model Logits (Scores):")
    for c, z in zip(classes, raw_logits):
        print(f"  {c:<8}: {z:+.2f}")
        
    probs_normal = softmax(raw_logits, temperature=1.0)
    probs_sharp = softmax(raw_logits, temperature=0.5)
    probs_soft = softmax(raw_logits, temperature=2.0)
    
    print("\nSoftmax Probability Distribution Comparison:")
    print(f"{'Class':<8} | {'T=1.0 (Standard)':<18} | {'T=0.5 (Confident/Sharp)':<24} | {'T=2.0 (Softer/Exploratory)'}")
    print("-" * 75)
    for i, c in enumerate(classes):
        p1 = f"{probs_normal[i]*100:5.1f}% " + ("█" * int(probs_normal[i]*15))
        p05 = f"{probs_sharp[i]*100:5.1f}% " + ("█" * int(probs_sharp[i]*15))
        p2 = f"{probs_soft[i]*100:5.1f}% " + ("█" * int(probs_soft[i]*15))
        print(f"{c:<8} | {p1:<18} | {p05:<24} | {p2}")
    print("-" * 75)
    print(f"{'Sum':<8} | {sum(probs_normal)*100:5.1f}%             | {sum(probs_sharp)*100:5.1f}%                  | {sum(probs_soft)*100:5.1f}%")


def demo_activation_summary():
    print_banner("4. Activation Functions Reference Cheat Sheet")
    print(f"{'Activation':<12} | {'Range':<12} | {'Zero-Centered':<14} | {'Description'}")
    print("-" * 75)
    for name, info in ACTIVATION_REGISTRY.items():
        zc = "Yes" if info['zero_centered'] else "No"
        print(f"{name.capitalize():<12} | {info['range']:<12} | {zc:<14} | {info['description'][:45]}...")
    print("=" * 75)


if __name__ == "__main__":
    demo_single_neuron()
    demo_forward_pass()
    demo_softmax()
    demo_activation_summary()
    print("\n✅ All NeuroLab AI demonstrations finished successfully!")
