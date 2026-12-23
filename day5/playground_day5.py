# Day 5 — Matplotlib Training Curves (from Cynaris Learning Playground)
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT_DIR / "docs" / "day5_training_curves.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

# Dataset: ML model training simulation
epochs = list(range(1, 21))
train_loss = [2.5 * np.exp(-0.15 * e) + 0.05 * np.random.randn() for e in epochs]
val_loss = [2.8 * np.exp(-0.12 * e) + 0.10 * np.random.randn() for e in epochs]
train_acc = [1 - 0.9 * np.exp(-0.20 * e) + 0.01 * np.random.randn() for e in epochs]
val_acc = [1 - 0.95 * np.exp(-0.18 * e) + 0.015 * np.random.randn() for e in epochs]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epochs, train_loss, marker="o", label="Train Loss", color="#2563eb")
ax1.plot(epochs, val_loss, marker="s", label="Val Loss", color="#dc2626")
ax1.set_title("Model Loss Over Epochs", fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(epochs, train_acc, marker="o", label="Train Accuracy", color="#16a34a")
ax2.plot(epochs, val_acc, marker="s", label="Val Accuracy", color="#ea580c")
ax2.set_title("Model Accuracy Over Epochs", fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(alpha=0.3)

fig.suptitle("Day 5 Playground — Simulated ML Training Curves", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_PATH, dpi=150)
plt.close(fig)

print(f"Saved training curves plot: {OUT_PATH.relative_to(ROOT_DIR)}")
