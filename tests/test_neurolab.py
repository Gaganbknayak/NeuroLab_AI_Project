import unittest

import numpy as np

from neurolab import (
    NeuralNetwork,
    Neuron,
    linear,
    relu,
    sigmoid,
    softmax,
)


class ActivationTests(unittest.TestCase):
    def test_sigmoid_is_bounded(self):
        values = sigmoid(np.array([-100.0, 0.0, 100.0]))
        self.assertGreater(values[0], 0.0)
        self.assertEqual(round(float(values[1]), 2), 0.5)
        self.assertLessEqual(values[2], 1.0)

    def test_relu_returns_only_non_negative_values(self):
        np.testing.assert_array_equal(relu([-2.0, 0.0, 3.0]), [0.0, 0.0, 3.0])

    def test_linear_is_identity(self):
        np.testing.assert_array_equal(linear([-2.0, 0.0, 3.0]), [-2.0, 0.0, 3.0])

    def test_softmax_sums_to_one(self):
        probabilities = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)


class NeuronTests(unittest.TestCase):
    def test_neuron_forward_calculation(self):
        neuron = Neuron(weights=[1.0, 2.0], bias=0.5, activation="linear")
        output = neuron.forward([2.0, -1.0])
        self.assertEqual(output, 0.5)

    def test_neuron_explain_has_calculation_details(self):
        neuron = Neuron(weights=[1.0, 1.0], bias=-1.0, activation="sigmoid")
        neuron.forward([1.0, 1.0])
        explanation = neuron.explain()
        self.assertIn("z_score", explanation)
        self.assertIn("activated_output", explanation)
        self.assertEqual(len(explanation["terms"]), 2)


class NetworkTests(unittest.TestCase):
    def test_forward_pass_returns_expected_output_shape(self):
        network = NeuralNetwork(
            layer_sizes=[3, 4, 1],
            activations=["relu", "sigmoid"],
            seed=42,
        )
        output = network.forward([1.0, 2.0, -1.0])
        self.assertEqual(output.shape, (1, 1))

    def test_trace_contains_all_layers(self):
        network = NeuralNetwork(
            layer_sizes=[2, 3, 1],
            activations=["relu", "sigmoid"],
            seed=42,
        )
        trace = network.trace_forward([1.0, -1.0])
        self.assertEqual(len(trace["transitions"]), 2)
        self.assertEqual(trace["input_layer"]["size"], 2)


if __name__ == "__main__":
    unittest.main()
