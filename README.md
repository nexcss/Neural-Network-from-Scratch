# Neural Network from Scratch using NumPy

A complete implementation of a feedforward neural network built from scratch using only NumPy, without relying on deep learning frameworks. This project demonstrates the core concepts of neural networks including forward propagation, backpropagation, and gradient descent optimization.

## Overview

This project implements a 2-layer neural network to classify handwritten digits from the MNIST dataset:
- **Input Layer**: 784 neurons (28×28 pixel images flattened)
- **Hidden Layer**: 64 neurons with ReLU activation
- **Output Layer**: 10 neurons with Softmax activation (for 10 digit classes)

## Features

- ✅ Full forward propagation implementation
- ✅ Complete backpropagation algorithm
- ✅ Gradient descent with momentum optimization
- ✅ ReLU and Softmax activation functions
- ✅ MSE loss calculation
- ✅ Accuracy tracking during training
- ✅ Training progress visualization (loss and accuracy plots)

## Architecture

```
Input (784)
    ↓
Dense Layer + ReLU (64)
    ↓
Dense Layer + Softmax (10)
    ↓
Output (10 classes)
```

## How It Works

### Components

1. **Parameter Initialization** (`init_params()`)
   - Initializes weights with He initialization for better convergence
   - Initializes biases to zeros

2. **Forward Propagation** (`forward_prop()`)
   - Computes linear transformation: `Z = WX + B`
   - Applies ReLU activation to hidden layer
   - Applies Softmax to output layer for probability distribution

3. **Backpropagation** (`back_prop()`)
   - Computes gradients for all weights and biases
   - Uses chain rule to propagate errors backward through the network

4. **Optimization** (`gradient_descent()`)
   - Updates parameters using momentum-based gradient descent
   - Tracks accuracy and loss per epoch
   - Processes data in batches

## Usage

### Requirements
```
numpy
pandas
matplotlib
```

### Installation
```bash
pip install numpy pandas matplotlib
```

### Running the Code

1. **Load and prepare data** (make sure MNIST dataset is in the correct path):
```python
test_data = pd.read_csv("path/to/mnist_test.csv")
train_data = pd.read_csv("path/to/mnist_train.csv")
```

2. **Prepare data**:
   - Convert to numpy arrays
   - Normalize pixel values to [0, 1] by dividing by 255
   - Transpose to shape (features, samples)

3. **Train the model**:
```python
W1, B1, W2, B2, accuracy_history, loss_history, epochs = gradient_desecent(
    x_train, y_train, 
    alpha=0.01,      # Learning rate
    epochs=16        # Number of epochs
)
```

4. **Visualize results**:
```python
# The notebook includes plotting code that shows:
# - Accuracy improvement over epochs
# - Loss decrease over epochs
```

## Key Hyperparameters

- **Learning Rate (alpha)**: 0.01 - Controls step size in gradient descent
- **Epochs**: 16 - Number of complete passes through training data
- **Batch Size**: 64 - Number of samples per gradient update
- **Momentum (beta)**: 0.9 - Momentum coefficient for velocity term
- **Hidden Units**: 64 - Neurons in hidden layer

## Output

The training process outputs:
```
Epoch: 0 | Batch Accuracy: 0.1523 | MSE Loss: 0.0892
Epoch: 1 | Batch Accuracy: 0.3125 | MSE Loss: 0.0645
...
Epoch: 16 | Batch Accuracy: 0.9375 | MSE Loss: 0.0045
```

The visualization shows:
- **Left Plot**: Accuracy trending upward over epochs
- **Right Plot**: Loss trending downward over epochs

## Mathematical Details

### Forward Pass
```
Z1 = W1 × X + B1
A1 = ReLU(Z1) = max(0, Z1)
Z2 = W2 × A1 + B2
A2 = Softmax(Z2)
```

### Loss Function
```
MSE Loss = (1/m) × Σ(A2 - Y)²
where m = number of samples, Y = one-hot encoded labels
```

### Backpropagation
```
dZ2 = A2 - Y_onehot
dW2 = (1/m) × dZ2 × A1^T
dZ1 = (W2^T × dZ2) ⊙ ReLU'(Z1)  [⊙ = element-wise product]
dW1 = (1/m) × dZ1 × X^T
```

### Parameter Update (with Momentum)
```
V_dW = β × V_dW + (1 - β) × dW
W = W - α × V_dW
```

## Files

- **nn_from_scratch.ipynb** - Main Jupyter notebook with all implementation and training code
- **README.md** - This file

## Future Improvements

- Add more layers (deeper networks)
- Implement cross-entropy loss (better for classification)
- Add L1/L2 regularization to prevent overfitting
- Implement different optimizers (Adam, RMSprop)
- Add batch normalization
- Evaluate on test set after training
- Add early stopping mechanism

## Learning Outcomes

This project demonstrates:
- How neural networks learn through gradient descent
- The importance of backpropagation for computing gradients
- Effects of hyperparameter choices on training
- How to track and visualize model performance
- The math behind modern deep learning frameworks

## Notes

- This implementation prioritizes educational clarity over performance
- For production use, consider using PyTorch or TensorFlow for optimized implementations
- The MSE loss is used here, but cross-entropy would be more appropriate for classification
- The network is trained on a subset of MNIST (40,000 samples) for faster training

---

**Author**: Built as a learning project  
**Date**: 2026  
**Purpose**: Understanding neural networks from first principles
