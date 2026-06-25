"""
Phase 3: Advanced Optimizers Comparison
Fashion-MNIST | PyTorch
- Task 3-1: SGD+Momentum, Nesterov, AdaGrad, RMSprop, Adam
- Random search for best lr per optimizer
- Comparison table + shared loss curves
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import time

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 30
BATCH  = 256

# ─────────────────────────────────────────
#  Data
# ─────────────────────────────────────────
def load_data():
    t = transforms.ToTensor()
    tr = datasets.FashionMNIST('./data', train=True,  download=True, transform=t)
    te = datasets.FashionMNIST('./data', train=False, download=True, transform=t)
    X = tr.data.float().view(-1, 784) / 255.0
    X_tr, y_tr   = X[:50000], tr.targets[:50000]
    X_val, y_val = X[50000:], tr.targets[50000:]
    X_te, y_te   = te.data.float().view(-1, 784) / 255.0, te.targets
    mk = lambda X, y, s=False: DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=s)
    return mk(X_tr, y_tr, True), mk(X_val, y_val), mk(X_te, y_te)

train_loader, val_loader, test_loader = load_data()


# ─────────────────────────────────────────
#  Model (best config from Phase 2: He + BN)
# ─────────────────────────────────────────
def build_model():
    layers = []
    dims = [784, 128, 128, 128, 10]
    for i in range(len(dims) - 2):
        layers += [nn.Linear(dims[i], dims[i+1]), nn.BatchNorm1d(dims[i+1]), nn.ReLU()]
    layers.append(nn.Linear(128, 10))
    model = nn.Sequential(*layers)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return model.to(DEVICE)


# ─────────────────────────────────────────
#  Optimizer factory
# ─────────────────────────────────────────
def make_optimizer(name, params, lr):
    if name == "SGD_momentum":
        return optim.SGD(params, lr=lr, momentum=0.9)
    elif name == "Nesterov":
        return optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    elif name == "AdaGrad":
        return optim.Adagrad(params, lr=lr)
    elif name == "RMSprop":
        return optim.RMSprop(params, lr=lr, alpha=0.9)
    elif name == "Adam":
        return optim.Adam(params, lr=lr)


# ─────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────
def run_epoch(model, opt, loss_fn):
    model.train()
    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss_fn(model(X), y).backward()
        opt.step()

def get_val_loss(model, loss_fn):
    model.eval()
    total = 0
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            total += loss_fn(model(X), y).item()
    return total / len(val_loader)

def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            correct += (model(X).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


# ─────────────────────────────────────────
#  Random search for best lr (quick)
# ─────────────────────────────────────────
LR_CANDIDATES = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
SEARCH_EPOCHS = 8

def find_best_lr(opt_name):
    best_lr, best_acc = None, 0
    for lr in LR_CANDIDATES:
        m = build_model()
        o = make_optimizer(opt_name, m.parameters(), lr)
        fn = nn.CrossEntropyLoss()
        for _ in range(SEARCH_EPOCHS):
            run_epoch(m, o, fn)
        acc = accuracy(m, val_loader)
        print(f"  lr={lr:.0e} → val_acc={acc*100:.2f}%")
        if acc > best_acc:
            best_acc, best_lr = acc, lr
    return best_lr


# ─────────────────────────────────────────
#  Full training
# ─────────────────────────────────────────
def full_train(opt_name, lr):
    model = build_model()
    opt   = make_optimizer(opt_name, model.parameters(), lr)
    fn    = nn.CrossEntropyLoss()
    val_losses = []
    epoch_85   = None
    t0 = time.time()
    for ep in range(EPOCHS):
        run_epoch(model, opt, fn)
        vl  = get_val_loss(model, fn)
        acc = accuracy(model, val_loader)
        val_losses.append(vl)
        if epoch_85 is None and acc >= 0.85:
            epoch_85 = ep + 1
    elapsed  = time.time() - t0
    test_acc = accuracy(model, test_loader)
    return val_losses, test_acc, epoch_85 or EPOCHS, elapsed


# ─────────────────────────────────────────
#  Main
# ─────────────────────────────────────────
if __name__ == '__main__':
    optimizers = ["SGD_momentum", "Nesterov", "AdaGrad", "RMSprop", "Adam"]
    best_lrs = {}

    print(" Random Search for Best LR ")
    for name in optimizers:
        print(f"\n{name}:")
        best_lrs[name] = find_best_lr(name)
        print(f"  → Best lr: {best_lrs[name]:.0e}")

    print("\n Full Training (30 epochs) ")
    results = {}
    for name in optimizers:
        print(f"\n{name} (lr={best_lrs[name]:.0e})...")
        vl, acc, ep85, t = full_train(name, best_lrs[name])
        results[name] = {"val_losses": vl, "test_acc": acc, "ep85": ep85, "time": t, "lr": best_lrs[name]}
        print(f"  Test acc={acc*100:.2f}% | epoch@85%={ep85} | time={t:.1f}s")

    # Summary table
    print("\n" + "=" * 65)
    print(f"{'Optimizer':<16} {'LR':<8} {'Test Acc':>9} {'ep@85%':>8} {'Time(s)':>9}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<16} {r['lr']:<8.0e} {r['test_acc']*100:>8.2f}% {r['ep85']:>8} {r['time']:>9.1f}")

    # Shared val loss plot
    plt.figure(figsize=(9, 5))
    colors = ['steelblue', 'darkorange', 'green', 'red', 'purple']
    for (name, r), c in zip(results.items(), colors):
        plt.plot(r["val_losses"], label=name, color=c, linewidth=1.8)
    plt.axhline(y=0.45, color='gray', linestyle=':', alpha=0.6, label='~85% acc threshold')
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Phase 3 Optimizer Comparison (Validation Loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("phase3_optimizers.png", dpi=110)
    plt.show()
    print("\n Phase 3 Complete — plot saved as phase3_optimizers.png")
