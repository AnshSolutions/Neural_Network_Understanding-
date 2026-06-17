# Neural Network Understanding

A hands-on educational project that builds a neural network **from scratch using only NumPy**, trains it to solve the classic **XOR problem**, and compares it with an equivalent **PyTorch** implementation.

## Goal

Understand exactly what happens when someone says *"the model is training"* — no magic, no hand-waving. Every step (forward pass, loss, backpropagation, weight updates) is implemented manually before seeing how PyTorch automates the same ideas.

## Why XOR?

XOR (exclusive or) outputs 1 when inputs are **different** and 0 when they are **the same**:

| Input A | Input B | Output |
|---------|---------|--------|
| 0       | 0       | 0      |
| 0       | 1       | 1      |
| 1       | 0       | 1      |
| 1       | 1       | 0      |

In 1969, Minsky and Papert showed that a **single-layer perceptron cannot learn XOR**. This led to the first AI winter. The fix: **hidden layers**. A network with at least one hidden layer can learn non-linear boundaries and solve XOR — this project proves it.

## What This Project Covers

1. **The XOR Problem** — Visualizing why a single straight line cannot separate the classes
2. **Building a Neural Network** — Forward pass with sigmoid activation from scratch
3. **The Training Loop** — Mean Squared Error loss, backpropagation, and gradient-based weight updates
4. **Watching It Learn** — Loss curves and prediction accuracy over 10,000 iterations
5. **Breaking It** — Experiments with bad hyperparameters (learning rate too high/low, too few hidden neurons)
6. **PyTorch Version** — Same architecture with `loss.backward()` and `optimizer.step()`

## Network Architecture

```
Input Layer (2 neurons) → Hidden Layer (4 neurons) → Output Layer (1 neuron)
```

- **Input:** 2 values (the two XOR inputs)
- **Hidden:** 4 neurons with sigmoid activation
- **Output:** 1 neuron with sigmoid activation (probability between 0 and 1)

**Total trainable parameters:** 17 (weights + biases)

## Key Concepts Demonstrated

- **Forward pass** — Linear combinations + activation functions
- **Loss function** — Mean Squared Error (MSE)
- **Backpropagation** — Chain rule applied layer-by-layer; error flows backward
- **Gradient descent** — Weights updated in the direction that reduces loss
- **Hyperparameters** — Learning rate and hidden layer size strongly affect training
- **Vanishing gradients** — Sigmoid derivative maxes at 0.25, which compounds across deep networks

## Requirements

```bash
pip install numpy matplotlib torch
```

## How to Run

```bash
python neural_network_code.py
```

The script will:

- Print the XOR dataset and training progress
- Display plots (data visualization, sigmoid curves, loss curves, hyperparameter experiments)
- Train both the NumPy and PyTorch models and compare results

> **Note:** Running the full script opens several matplotlib figures. Close each plot window to continue execution.

## File Structure

| File | Description |
|------|-------------|
| `neural_network_code.py` | Complete tutorial: NumPy implementation + PyTorch comparison |
| `class2.ipynb` | Original Jupyter/Colab notebook source |

## Expected Results

After training (~10,000 iterations, learning rate = 2.0), both implementations should correctly predict all four XOR inputs:

```
Input [0, 0] → ~0.0  (target: 0)
Input [0, 1] → ~1.0  (target: 1)
Input [1, 0] → ~1.0  (target: 1)
Input [1, 1] → ~0.0  (target: 0)
```

Loss should decrease from random guessing (~0.25) to near zero.

## Author

[AnshSolutions](https://github.com/AnshSolutions)

## License

Educational use — feel free to learn from and share.
