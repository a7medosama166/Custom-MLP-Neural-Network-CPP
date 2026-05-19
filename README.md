# Neural Network From Scratch in C++ (MNIST Classifier)

##  Overview
A complete, from-scratch implementation of a Multilayer Perceptron (MLP) Neural Network built entirely in C++. This project does not rely on any high-level machine learning frameworks (like TensorFlow or PyTorch). It was developed to demonstrate a deep, foundational understanding of neural network mathematics, backpropagation, and optimization algorithms.

The network is trained to classify handwritten digits from the famous **MNIST dataset**.

##  Key Features
- **Pure C++ Implementation:** Custom matrix operations, forward propagation, and backpropagation derived and coded manually.
- **Custom Optimization:** Implements **Mini-batch Stochastic Gradient Descent (SGD)** with **Momentum** to accelerate gradients in the right direction and dampen oscillations.
- **Weight Decay Regularization:** Includes an L2-like weight decay mechanism to penalize large weights and prevent model overfitting.
- **Data Augmentation:** Features a custom image augmentation engine that applies random geometric transformations (shifts and rotations) to the MNIST training data on the fly, improving model generalization.
- **State Management:** The system can save/load network weights, momentum states, and training cycles. This allows for pausing training, resuming with fine-tuning (e.g., lower learning rates), or deploying the model in inference/test mode.

##  Network Architecture
- **Input Layer:** 784 neurons (representing the 28x28 pixel MNIST images).
- **Hidden Layer 1:** 400 neurons.
- **Hidden Layer 2:** 150 neurons.
- **Output Layer:** 10 neurons (representing digits 0-9).
- **Activation Function:** Hyperbolic Tangent (`tanh`).

## 📊 Performance & Results
The model achieves highly competitive accuracy on the official MNIST test dataset (10,000 unseen images) using the implemented Refine Mode and Data Augmentation:
- **Test Errors:** 90 / 10,000
- **Final Accuracy:** **99.1%**

##  How to Use

### Prerequisites
- A standard C++ compiler (GCC, Clang, or MSVC).
- The MNIST dataset binary files (`TRIMG`, `LABEL`, `TSIMG`, `TSLABEL`) placed in the root directory. You can easily download them from [Yann LeCun's official website](http://yann.lecun.com/exdb/mnist/).

### Compilation
Compile all `.cpp` files together. For example, using g++:
```bash
g++ main.cpp layer.cpp net.cpp trainer.cpp trainSet.cpp -o nn_model
```

### Modes of Operation
Upon running the executable, the interactive console offers 4 modes:

- **Start New Training:** Begins standard mini-batch SGD training from random weight initialization.
- **Resume Training (Augmentation):** Loads saved weights and applies random shifts/rotations to the data for robust fine-tuning.
- **Test Mode:** Loads the best-saved weights and evaluates the network on unseen test data, outputting the final accuracy.
- **Refine Mode:** Employs micro-updates with Weight Decay regularization to squeeze out the best possible accuracy and prevent overfitting.

### Repository Structure

- **`main.cpp`:** Entry point and interactive console loop.
- **`net.h` / `net.cpp`:** Network architecture, layer linking, and global state management.
- **`layer.h` / `layer.cpp`:** Core math—Forward Feed (FF), Backpropagation (BP), and weight updates.
- **`trainer.h` / `trainer.cpp`:** Training loop, data shuffling, augmentation logic, and error calculation.
- **`trainSet.h` / `trainSet.cpp`:** Data loader and parser for the MNIST binary format.
- **`matrix.h` / `matrix.cpp`:** Custom dynamic memory allocation for matrices.