"""
Phase 1: MLP from Scratch with Manual Backpropagation
Fashion-MNIST Dataset
"""

import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# ─────────────────────────────────────────
#  Data Loading
# ─────────────────────────────────────────
def load_fashion_mnist():
    transform = transforms.ToTensor()
    train_full = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_set   = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

    X_train = train_full.data.numpy().reshape(-1, 784) / 255.0
    y_train = train_full.targets.numpy()
    X_test  = test_set.data.numpy().reshape(-1, 784) / 255.0
    y_test  = test_set.targets.numpy()

    X_tr, y_tr = X_train[:50000], y_train[:50000]
    X_val, y_val = X_train[50000:], y_train[50000:]

    # Shuffle training set
    perm = np.random.permutation(len(X_tr))
    X_tr = X_tr[perm]
    y_tr = y_tr[perm]
    return X_tr, y_tr, X_val, y_val, X_test, y_test


# ─────────────────────────────────────────
#  Activation & Loss
# ─────────────────────────────────────────
def relu(z):       
    return np.maximum(0, z)

def relu_grad(z):  
    return (z > 0).astype(float)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(probs, y):
    n = len(y)
    return -np.log(probs[np.arange(n), y] + 1e-9).mean()

def one_hot(y, C=10):
    n = len(y)
    oh = np.zeros((n, C))
    oh[np.arange(n), y] = 1
    return oh


# ─────────────────────────────────────────
#  MLP Class
# ─────────────────────────────────────────
class MLP:
    def __init__(self, layer_sizes, init='small'):
        """
        layer_sizes: e.g. [784, 128, 10]
        init: 'small' (std=0.01) or 'he'
        """
        self.weights = []
        self.biases  = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            if init == 'he':
                std = np.sqrt(2.0 / fan_in)
            else:
                std = 0.01
            W = np.random.randn(fan_in, layer_sizes[i+1]) * std
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X):
        self.zs = []   # pre-activations
        self.as_ = [X] # activations (a[0] = input)
        a = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            self.zs.append(z)
            if i < len(self.weights) - 1:
                a = relu(z)
            else:
                a = softmax(z)
            self.as_.append(a)
        return self.as_[-1]  # output probabilities

    def backward(self, y, lr):
        n = len(y)
        # Output layer delta
        delta = self.as_[-1] - one_hot(y)  # (N, C)

        grads_W = []
        grads_b = []

        for i in reversed(range(len(self.weights))):
            dW = self.as_[i].T @ delta / n
            db = delta.mean(axis=0, keepdims=True)
            grads_W.insert(0, dW)
            grads_b.insert(0, db)
            if i > 0:
                delta = (delta @ self.weights[i].T) * relu_grad(self.zs[i-1])

        # SGD update
        for i in range(len(self.weights)):
            self.weights[i] -= lr * grads_W[i]
            self.biases[i]  -= lr * grads_b[i]

        return grads_W, grads_b

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()


# ─────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────
def train(model, X_tr, y_tr, X_val, y_val, lr=0.001, epochs=20,
          batch_size=256, track_grad_norms=False):
    train_losses, val_losses = [], []
    grad_norms_first, grad_norms_last = [], []
    n = len(X_tr)

    for ep in range(epochs):
        # Shuffle
        idx = np.random.permutation(n)
        X_sh, y_sh = X_tr[idx], y_tr[idx]

        # Mini-batch SGD
        for start in range(0, n, batch_size):
            Xb = X_sh[start:start+batch_size]
            yb = y_sh[start:start+batch_size]
            model.forward(Xb)
            gW, _ = model.backward(yb, lr)

        # Record losses
        tr_loss  = cross_entropy(model.forward(X_tr),  y_tr)
        val_loss = cross_entropy(model.forward(X_val), y_val)
        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        # Gradient norms (optional, on last batch)
        if track_grad_norms:
            model.forward(Xb)
            gW, _ = model.backward(yb, lr=0)  # lr=0 → don't update, just get grads
            grad_norms_first.append(np.linalg.norm(gW[0]))
            grad_norms_last.append(np.linalg.norm(gW[-1]))

        print(f"Epoch {ep+1:2d}/{epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f}")

    return train_losses, val_losses, grad_norms_first, grad_norms_last


# ─────────────────────────────────────────
#  Plotting Helpers
# ─────────────────────────────────────────
def plot_losses(train_losses, val_losses, title):
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses,   label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-Entropy Loss')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(title.replace(' ', '_') + '.png', dpi=100)
    plt.show()

def plot_grad_norms(norms_first, norms_last, title):
    plt.figure()
    plt.plot(norms_first, label='First Layer Grad Norm')
    plt.plot(norms_last,  label='Last Layer Grad Norm')
    plt.xlabel('Epoch')
    plt.ylabel('L2 Norm of Gradients')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(title.replace(' ', '_') + '_grads.png', dpi=100)
    plt.show()


# ─────────────────────────────────────────
#  Experiment 1-2: 1 Hidden Layer, small init
# ─────────────────────────────────────────
if __name__ == '__main__':
    np.random.seed(42)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_fashion_mnist()

    print("=" * 50)
    print("Task 1-2: 1 Hidden Layer (128), small init, lr=0.001")
    print("=" * 50)
    model1 = MLP([784, 128, 10], init='small')
    tl1, vl1, _, _ = train(model1, X_tr, y_tr, X_val, y_val, lr=0.001, epochs=20)
    print(f"Test Accuracy: {model1.accuracy(X_te, y_te)*100:.2f}%")
    plot_losses(tl1, vl1, "Task 1-2: 1 Hidden Layer Loss Curve")

    # ─────────────────────────────────────────
    #  Experiment 1-3: 3 Hidden Layers, small init → vanishing gradient
    # ─────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Task 1-3: 3 Hidden Layers, small init → Vanishing Gradient")
    print("=" * 50)
    model2 = MLP([784, 128, 128, 128, 10], init='small')
    tl2, vl2, gf2, gl2 = train(model2, X_tr, y_tr, X_val, y_val,
                                lr=0.001, epochs=20, track_grad_norms=True)
    print(f"Test Accuracy: {model2.accuracy(X_te, y_te)*100:.2f}%")
    plot_losses(tl2, vl2, "Task 1-3: 3 Hidden Layers Loss Curve (small init)")
    plot_grad_norms(gf2, gl2, "Task 1-3: Gradient Norms (small init)")

    # ─────────────────────────────────────────
    #  Experiment 1-4: 3 Hidden Layers, He init
    # ─────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Task 1-4: 3 Hidden Layers, He init, lr=0.01")
    print("=" * 50)
    model3 = MLP([784, 128, 128, 128, 10], init='he')
    tl3, vl3, gf3, gl3 = train(model3, X_tr, y_tr, X_val, y_val,
                                lr=0.01, epochs=20, track_grad_norms=True)
    print(f"Test Accuracy: {model3.accuracy(X_te, y_te)*100:.2f}%")
    plot_losses(tl3, vl3, "Task 1-4: 3 Hidden Layers Loss Curve (He init)")
    plot_grad_norms(gf3, gl3, "Task 1-4: Gradient Norms (He init)")

    # Summary comparison
    print("\n" + "=" * 50)
    print("Summary Comparison")
    print(f"  1 layer  (small init, lr=0.001): {model1.accuracy(X_te, y_te)*100:.2f}%")
    print(f"  3 layers (small init, lr=0.001): {model2.accuracy(X_te, y_te)*100:.2f}%")
    print(f"  3 layers (He init,   lr=0.01):   {model3.accuracy(X_te, y_te)*100:.2f}%")
