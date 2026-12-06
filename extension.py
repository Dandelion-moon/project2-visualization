# -*- coding: utf-8 -*-
"""Task #4 extension: replay the saved classifier states of Project 2.

Question answered by this extension
-----------------------------------
The six required figures show the two fitted models at their final state.
This extension shows *how the three-class petal classifier reached that state*:
it replays the 301 saved parameter states (W, b) from data/learning_states.npz
on the same petal-length / petal-width plane and compares the replay with the
recorded accuracy history in data/learning_history.csv.

The model states take standardized petal measurements [petal length, petal
width], so the scaler is fitted on the same stratified training split as the
supplied main.py and is reused, unchanged, for every epoch.

Outputs (in outputs/)
---------------------
extension_learning_replay.png : 6 selected epochs, decision regions + accuracy
extension_accuracy.png        : recorded train/val accuracy across all epochs
extension_learning.gif        : animation of every 2nd saved epoch
extension_state_check.json    : accuracy check of the replayed states vs CSV
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import CLASS_COLORS, CLASS_NAMES, draw_frame

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

REPLAY_EPOCHS = (0, 2, 5, 15, 60, 300)
ANIMATION_EPOCHS = np.arange(0, 301, 2)


def load_dataset():
    """Iris petal features and the same split/scaler as main.py."""
    iris = load_iris()
    X = iris.data[:, 2:4]                      # petal length, petal width
    y = iris.target
    train, validation = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42,
        )
    scaler = StandardScaler().fit(X[train])
    return X, y, train, validation, scaler


def replay_accuracy(states, scaler, X, y, train, validation):
    """Accuracy of every saved state on the fixed training/validation rows."""
    weights = np.asarray(states["weights"], dtype=float)      # (E, 2, 3)
    biases = np.asarray(states["biases"], dtype=float)        # (E, 3)
    X_scaled = scaler.transform(X)
    # logits[e, n, c] = X_scaled[n] @ weights[e] + biases[e]
    logits = np.einsum("nd,edc->enc", X_scaled, weights) + biases[:, None, :]
    predictions = logits.argmax(axis=2)                       # (E, n)
    train_accuracy = (predictions[:, train] == y[None, train]).mean(axis=1)
    validation_accuracy = (predictions[:, validation] ==
                           y[None, validation]).mean(axis=1)
    return predictions, train_accuracy, validation_accuracy


def accuracy_figure(history, train_accuracy, validation_accuracy, out_path):
    """Recorded accuracy curves with the replayed epochs marked."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    epochs = np.arange(len(history))
    ax.plot(epochs, history["train_accuracy"] * 100.0, color=CLASS_COLORS[0],
            linewidth=1.8, label="Training examples")
    ax.plot(epochs, history["val_accuracy"] * 100.0, color=CLASS_COLORS[1],
            linewidth=1.8, linestyle="--", label="Validation examples")
    ax.scatter(REPLAY_EPOCHS,
               history["val_accuracy"][list(REPLAY_EPOCHS)] * 100.0,
               s=30, color=CLASS_COLORS[1], edgecolors="white", linewidths=0.6,
               zorder=4, label="Epochs shown in replay")
    for epoch in REPLAY_EPOCHS:
        ax.axvline(epoch, color="#CBD5E1", linewidth=0.7, zorder=0)
    final_train = history["train_accuracy"][-1] * 100.0
    final_val = history["val_accuracy"][-1] * 100.0
    ax.annotate(f"epoch 300: train {final_train:.1f}%, validation {final_val:.1f}%",
                xy=(300, final_val), xytext=(160, 58),
                fontsize=8.5, color="#334155",
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    ax.set_xlim(0, 305)
    ax.set_ylim(20, 102)
    ax.set_xlabel("Epoch (one pass through the training examples)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Recorded accuracy of the saved classifier states")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def replay_figure(X, y, grid, xx, yy, scaler, weights, biases, history,
                  out_path):
    """A 2x3 contact sheet of the saved states on the petal plane."""
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), layout="constrained")
    for ax, epoch in zip(axes.ravel(), REPLAY_EPOCHS):
        title = (f"Epoch {epoch}  ·  validation "
                 f"{history['val_accuracy'][epoch] * 100.0:.1f}%")
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y,
                   scaler=scaler, xx=xx, yy=yy, title=title, annotate=False)
    fig.suptitle("Replaying saved classifier states on the same petal grid",
                 fontsize=13)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def animation_figure(X, y, scaler, weights, biases, out_path):
    """GIF of the decision regions while the saved states are replayed."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 100),
                         np.linspace(-0.1, 2.8, 75))
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    def update(epoch):
        ax.clear()
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y,
                   scaler=scaler, xx=xx, yy=yy,
                   title=f"Epoch {epoch}", annotate=False)
        ax.set_xlim(0.6, 7.3)
        ax.set_ylim(-0.1, 2.8)
        return []

    animation = FuncAnimation(fig, update, frames=ANIMATION_EPOCHS,
                              interval=70, blit=False)
    animation.save(out_path, writer=PillowWriter(fps=12))
    plt.close(fig)


def make_extension(output_dir=OUTPUTS):
    """Generate all Task #4 outputs; returns the evidence dictionary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    states = np.load(DATA / "learning_states.npz")
    history = np.genfromtxt(DATA / "learning_history.csv", delimiter=",",
                            names=True)
    X, y, train, validation, scaler = load_dataset()
    predictions, train_accuracy, validation_accuracy = replay_accuracy(
        states, scaler, X, y, train, validation)

    # The replay must reproduce the recorded history; if it does not, the
    # state ordering or the scaler would be wrong and the extension invalid.
    train_error = float(np.abs(train_accuracy - history["train_accuracy"]).max())
    val_error = float(np.abs(validation_accuracy - history["val_accuracy"]).max())

    # Evaluation grid in raw centimetres; draw_frame standardizes it.
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160),
                         np.linspace(-0.1, 2.8, 120))
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    replay_figure(X, y, grid, xx, yy, scaler, states["weights"],
                  states["biases"], history,
                  output_dir / "extension_learning_replay.png")
    accuracy_figure(history, train_accuracy, validation_accuracy,
                    output_dir / "extension_accuracy.png")
    animation_figure(X, y, scaler, states["weights"], states["biases"],
                     output_dir / "extension_learning.gif")

    final_predictions = predictions[-1]
    confusion = np.zeros((3, 3), dtype=int)
    for actual, predicted in zip(y[validation], final_predictions[validation]):
        confusion[actual, predicted] += 1
    correct = int((final_predictions[validation] == y[validation]).sum())
    evidence = {
        "extension": "replay of 301 saved classifier states",
        "selected_epochs": list(REPLAY_EPOCHS),
        "animation_epochs": int(len(ANIMATION_EPOCHS)),
        "train_accuracy_max_error_vs_csv": train_error,
        "validation_accuracy_max_error_vs_csv": val_error,
        "final_train_accuracy": float(train_accuracy[-1]),
        "final_validation_accuracy": float(validation_accuracy[-1]),
        "validation_correct": correct,
        "validation_total": int(len(validation)),
        "validation_confusion_matrix": confusion.tolist(),
        "selected_epoch_validation_accuracy": {
            str(epoch): float(validation_accuracy[epoch])
            for epoch in REPLAY_EPOCHS
        },
    }
    (output_dir / "extension_state_check.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


if __name__ == "__main__":
    result = make_extension()
    print(json.dumps(result, ensure_ascii=False, indent=2))
