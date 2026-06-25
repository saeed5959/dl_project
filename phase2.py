"""
Phase 2: Regularization & Generalization
Fashion-MNIST | PyTorch
- Task 2-1: Dropout
- Task 2-2: Batch Normalization
- Task 2-3: L2 Regularization (random search)
- Task 2-4: Bias-Variance Analysis
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
#  Setup
# ─────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 20
BATCH  = 256

def load_data():
    t = transforms.ToTensor()
    tr = datasets.FashionMNIST('./data', train=True,  download=True, transform=t)
    te = datasets.FashionMNIST('./data', train=False, download=True, transform=t)

    X = tr.data.float().view(-1, 784) / 255.0
    y = tr.targets

    X_tr,  y_tr  = X[:50000], y[:50000]
    X_val, y_val = X[50000:], y[50000:]
    X_te  = te.data.float().view(-1, 784) / 255.0
    y_te  = te.targets

    def make_loader(X, y, shuffle=False):
        return DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=shuffle)

    return make_loader(X_tr, y_tr, True), make_loader(X_val, y_val), make_loader(X_te, y_te)

train_loader, val_loader, test_loader = load_data()


# ─────────────────────────────────────────
#  Model Builder
# ─────────────────────────────────────────
def build_model(hidden=128, n_layers=3, dropout=0.0, batchnorm=False):
    layers = []
    in_dim = 784
    for _ in range(n_layers):
        layers.append(nn.Linear(in_dim, hidden))
        if batchnorm:
            layers.append(nn.BatchNorm1d(hidden))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden
    layers.append(nn.Linear(in_dim, 10))
    model = nn.Sequential(*layers)
    # He initialization
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return model.to(DEVICE)


# ─────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────
def train_model(model, lr=1e-3, weight_decay=0.0, epochs=EPOCHS):
    opt  = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []

    for ep in range(epochs):
        model.train()
        ep_loss = 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        train_losses.append(ep_loss / len(train_loader))

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                v_loss += loss_fn(model(X), y).item()
        val_losses.append(v_loss / len(val_loader))

    return train_losses, val_losses

def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            correct += (model(X).argmax(1) == y).sum().item()
            total   += len(y)
    return correct / total


# ─────────────────────────────────────────
#  Plot Helper
# ─────────────────────────────────────────
def plot_loss(curves, title, fname):
    plt.figure(figsize=(8, 5))
    for label, (tr, val) in curves.items():
        plt.plot(tr,  label=f'{label} Train')
        plt.plot(val, label=f'{label} Val', linestyle='--')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(fname, dpi=100); plt.show()


# ─────────────────────────────────────────
#  Task 2-1: Dropout (rate=0.5)
# ─────────────────────────────────────────
print("=" * 50)
print("Task 2-1: Dropout p=0.5")
print("=" * 50)

model_base    = build_model(dropout=0.0)
model_dropout = build_model(dropout=0.5)

tl_base, vl_base       = train_model(model_base)
tl_drop, vl_drop       = train_model(model_dropout)

acc_base    = accuracy(model_base,    test_loader)
acc_dropout = accuracy(model_dropout, test_loader)

print(f"Baseline  Test Accuracy: {acc_base*100:.2f}%")
print(f"Dropout   Test Accuracy: {acc_dropout*100:.2f}%")
print(f"Baseline  Train-Val gap (last epoch): {abs(tl_base[-1]-vl_base[-1]):.4f}")
print(f"Dropout   Train-Val gap (last epoch): {abs(tl_drop[-1]-vl_drop[-1]):.4f}")

plot_loss(
    {"Baseline": (tl_base, vl_base), "Dropout": (tl_drop, vl_drop)},
    "Task 2-1: Dropout vs Baseline", "task21_dropout.png"
)


# ─────────────────────────────────────────
#  Task 2-2: Batch Normalization
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("Task 2-2: Batch Normalization")
print("=" * 50)

# model_bn    = build_model(batchnorm=True)
model_bn    = build_model(dropout=0)
model_bn_hi = build_model(batchnorm=True)  # higher lr

tl_bn,  vl_bn  = train_model(model_bn,    lr=1e-3)
tl_bnh, vl_bnh = train_model(model_bn_hi, lr=1e-2)

acc_bn    = accuracy(model_bn,    test_loader)
acc_bn_hi = accuracy(model_bn_hi, test_loader)

# Epochs to reach 85% val accuracy
def epochs_to_threshold(model, threshold=0.85):
    # Re-train and record per-epoch val acc
    m = build_model(batchnorm=True)
    opt = optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(EPOCHS):
        m.train()
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss_fn(m(X), y).backward(); opt.step()
        if accuracy(m, val_loader) >= threshold:
            return ep + 1
    return EPOCHS

epochs_bn = epochs_to_threshold(model_bn)
print(f"BN (lr=0.001) Test Acc: {acc_bn*100:.2f}%")
print(f"BN (lr=0.01)  Test Acc: {acc_bn_hi*100:.2f}%")
print(f"Epochs to reach 85% val accuracy with BN: {epochs_bn}")

plot_loss(
    {"BN lr=0.001": (tl_bn, vl_bn), "BN lr=0.01": (tl_bnh, vl_bnh)},
    "Task 2-2: BatchNorm with Different LRs", "task22_batchnorm.png"
)


# ─────────────────────────────────────────
#  Task 2-3: L2 Regularization (Random Search)
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("Task 2-3: L2 Random Search (20 samples)")
print("=" * 50)

np.random.seed(42)
lambdas = np.random.choice([1e-5, 1e-4, 1e-3, 1e-2], size=20)

best_val_acc, best_lambda = 0, None
results = []

for lam in lambdas:
    m = build_model()
    train_model(m, weight_decay=float(lam), epochs=10)
    val_acc = accuracy(m, val_loader)
    results.append((lam, val_acc))
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_lambda  = lam

# Final model with best lambda
model_l2 = build_model()
train_model(model_l2, weight_decay=float(best_lambda), epochs=EPOCHS)
test_acc_l2 = accuracy(model_l2, test_loader)

print(f"Best lambda: {best_lambda:.6f}")
print(f"Best val accuracy: {best_val_acc*100:.2f}%")
print(f"Test accuracy with best lambda: {test_acc_l2*100:.2f}%")

# Plot lambda vs val accuracy
plt.figure(figsize=(8, 4))
lam_vals = [r[0] for r in results]
acc_vals = [r[1]*100 for r in results]
plt.scatter(lam_vals, acc_vals, color='steelblue', s=80)
plt.axvline(best_lambda, color='red', linestyle='--', label=f'Best λ={best_lambda:.5f}')
plt.xscale('log'); plt.xlabel('Lambda (λ)'); plt.ylabel('Val Accuracy (%)')
plt.title('Task 2-3: L2 Random Search'); plt.legend(); plt.tight_layout()
plt.savefig('task23_l2.png', dpi=100); plt.show()


# ─────────────────────────────────────────
#  Task 2-4: Bias-Variance (vary hidden size)
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("Task 2-4: Bias-Variance Analysis")
print("=" * 50)

hidden_sizes = [32, 64, 128, 256, 512]
train_accs, val_accs = [], []

for h in hidden_sizes:
    m = build_model(hidden=h, dropout=0.3, batchnorm=True)
    train_model(m, epochs=EPOCHS)
    tr_acc = accuracy(m, DataLoader(
        torch.utils.data.TensorDataset(
            datasets.FashionMNIST('./data', train=True,  download=False,
                transform=transforms.ToTensor()).data.float().view(-1,784)/255.0,
            datasets.FashionMNIST('./data', train=True,  download=False,
                transform=transforms.ToTensor()).targets
        ), batch_size=BATCH))
    va_acc = accuracy(m, val_loader)
    train_accs.append(tr_acc * 100)
    val_accs.append(va_acc * 100)
    print(f"  Hidden={h:4d} | Train: {tr_acc*100:.2f}% | Val: {va_acc*100:.2f}%")

plt.figure(figsize=(8, 5))
plt.plot(hidden_sizes, train_accs, 'o-', label='Train Accuracy', color='steelblue')
plt.plot(hidden_sizes, val_accs,   's--', label='Val Accuracy',   color='coral')
plt.xlabel('Hidden Layer Size'); plt.ylabel('Accuracy (%)')
plt.title('Task 2-4: Bias-Variance Tradeoff'); plt.legend()
plt.xticks(hidden_sizes); plt.tight_layout()
plt.savefig('task24_bias_variance.png', dpi=100); plt.show()

print("\n Phase 2 Complete")
