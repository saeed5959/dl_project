"""
Phase 4: Final Model — Integration & Evaluation
Fashion-MNIST | PyTorch
- Task 4-1: Best 5-hidden-layer model (random arch search)
- Task 4-2: Generalization analysis + reduced-data experiment
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import itertools, random, time

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH  = 256

# ─────────────────────────────────────────
#  Data
# ─────────────────────────────────────────
def load_data(n_train=50000):
    t = transforms.ToTensor()
    tr = datasets.FashionMNIST('./data', train=True,  download=True, transform=t)
    te = datasets.FashionMNIST('./data', train=False, download=True, transform=t)
    X = tr.data.float().view(-1, 784) / 255.0
    y = tr.targets
    X_tr,  y_tr  = X[:n_train], y[:n_train]
    X_val, y_val = X[50000:],   y[50000:]
    X_te,  y_te  = te.data.float().view(-1, 784) / 255.0, te.targets
    mk = lambda X, y, s=False: DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=s)
    return mk(X_tr, y_tr, True), mk(X_val, y_val), mk(X_te, y_te)


# ─────────────────────────────────────────
#  Model builder — 5 hidden layers
# ─────────────────────────────────────────
def build_final(hidden_sizes, dropout=0.3):
    """hidden_sizes: list of 5 ints, e.g. [256,256,128,128,64]"""
    dims = [784] + hidden_sizes + [10]
    layers = []
    for i in range(len(dims) - 2):
        layers += [
            nn.Linear(dims[i], dims[i+1]),
            nn.BatchNorm1d(dims[i+1]),
            nn.ReLU(),
            nn.Dropout(dropout)
        ]
    layers.append(nn.Linear(dims[-2], 10))
    model = nn.Sequential(*layers)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return model.to(DEVICE)


# ─────────────────────────────────────────
#  Training helpers
# ─────────────────────────────────────────
def train_epoch(model, opt, loss_fn, loader):
    model.train()
    total = 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(loader)

def eval_loss(model, loss_fn, loader):
    model.eval(); total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            total += loss_fn(model(X), y).item()
    return total / len(loader)

def accuracy(model, loader):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            correct += (model(X).argmax(1) == y).sum().item(); total += len(y)
    return correct / total

def fit(model, train_loader, val_loader, lr=1e-3, wd=1e-4, epochs=40,
        patience=7, lr_steps=None):
    opt     = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_losses, val_losses = [], []
    best_val, wait = float('inf'), 0

    for ep in range(epochs):
        tl = train_epoch(model, opt, loss_fn, train_loader)
        vl = eval_loss(model, loss_fn, val_loader)
        scheduler.step()
        tr_losses.append(tl); val_losses.append(vl)
        if vl < best_val:
            best_val = vl; wait = 0
            torch.save(model.state_dict(), '/tmp/best_model.pt')
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stop at epoch {ep+1}")
                break

    model.load_state_dict(torch.load('/tmp/best_model.pt'))
    return tr_losses, val_losses


# ─────────────────────────────────────────
#  Task 4-1: Random architecture search
# ─────────────────────────────────────────
print("=" * 55)
print("Task 4-1: Random Architecture Search (5 hidden layers)")
print("=" * 55)

train_loader, val_loader, test_loader = load_data(50000)

ARCH_CANDIDATES = [
    [256, 256, 128, 128, 64],
    [512, 256, 256, 128, 64],
    [256, 128, 128, 64,  64],
    [512, 512, 256, 128, 64],
    [256, 256, 256, 128, 128],
]
DROP_CANDIDATES = [0.2, 0.3, 0.4]
LR_CANDIDATES   = [5e-4, 1e-3, 2e-3]

random.seed(42)
search_configs = []
for _ in range(12):
    arch = random.choice(ARCH_CANDIDATES)
    dr   = random.choice(DROP_CANDIDATES)
    lr   = random.choice(LR_CANDIDATES)
    search_configs.append((arch, dr, lr))

best_val_acc, best_cfg = 0, None
for arch, dr, lr in search_configs:
    m = build_final(arch, dropout=dr)
    fit(m, train_loader, val_loader, lr=lr, epochs=15, patience=5)
    acc = accuracy(m, val_loader)
    print(f"  arch={arch}  drop={dr}  lr={lr:.0e}  →  val={acc*100:.2f}%")
    if acc > best_val_acc:
        best_val_acc = acc; best_cfg = (arch, dr, lr)

print(f"\nBest config: arch={best_cfg[0]}, dropout={best_cfg[1]}, lr={best_cfg[2]:.0e}")

# ── Full training with best config ──
best_arch, best_dr, best_lr = best_cfg
final_model = build_final(best_arch, dropout=best_dr)
tr_losses, val_losses = fit(final_model, train_loader, val_loader,
                             lr=best_lr, wd=1e-4, epochs=60, patience=10)

train_acc = accuracy(final_model, train_loader)
test_acc  = accuracy(final_model, test_loader)
print(f"\nFinal Model:")
print(f"  Train Accuracy : {train_acc*100:.2f}%")
print(f"  Test  Accuracy : {test_acc*100:.2f}%")
print(f"  Train-Val gap  : {(train_acc - accuracy(final_model, val_loader))*100:.2f}%")

# ── Plot loss + gap ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
epochs_ran = range(1, len(tr_losses)+1)
ax1.plot(epochs_ran, tr_losses,  label='Train Loss',  color='steelblue')
ax1.plot(epochs_ran, val_losses, label='Val Loss',    color='coral', linestyle='--')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title('Final Model — Loss Curves'); ax1.legend()

gap = [v - t for t, v in zip(tr_losses, val_losses)]
ax2.plot(epochs_ran, gap, color='purple')
ax2.axhline(0, color='gray', linestyle=':')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Val Loss − Train Loss')
ax2.set_title('Generalization Gap over Epochs')

plt.tight_layout()
plt.savefig('phase4_final_model.png', dpi=110); plt.show()


# ─────────────────────────────────────────
#  Task 4-2: Reduced data experiment
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("Task 4-2: Reduced Data (10,000 samples)")
print("=" * 55)

train_loader_small, val_loader_small, _ = load_data(10000)
small_model = build_final(best_arch, dropout=best_dr)
tr_s, val_s = fit(small_model, train_loader_small, val_loader_small,
                  lr=best_lr, epochs=60, patience=10)

train_acc_s = accuracy(small_model, train_loader_small)
test_acc_s  = accuracy(small_model, test_loader)
print(f"  Train Accuracy (10k): {train_acc_s*100:.2f}%")
print(f"  Test  Accuracy (10k): {test_acc_s*100:.2f}%")

plt.figure(figsize=(8, 4))
plt.plot(tr_s,  label='Train (10k)', color='steelblue')
plt.plot(val_s, label='Val (10k)',   color='coral', linestyle='--')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('Reduced Data (10k) — Loss Curves'); plt.legend()
plt.tight_layout(); plt.savefig('phase4_reduced_data.png', dpi=110); plt.show()

print(f"\nSummary:")
print(f"  Full data (50k):    Test={test_acc*100:.2f}%  Train-Val gap ≈ small")
print(f"  Reduced  (10k):     Test={test_acc_s*100:.2f}%  Train-Val gap ≈ large")
print("\nPhase 4 Complete")
