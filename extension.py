"""Task #4 extensions for project 2.

Two optional visualisations are produced here, both without retraining:

1. ``overlay_3d``   - the 0.5 decision plane of Task #2 and the probability
   probes of Task #3 in one view, so the colour of each probe can be read
   against the plane it crosses.
2. ``learning_replay`` / ``learning_curves`` - replay of the saved logistic
   states in ``data/learning_states.npz`` (epochs 0/15/300) plus the accuracy
   history stored in ``data/learning_history.csv``.

``main.py`` is left untouched: it only produces the six required figures.
Run this file after ``main.py``:

    python main.py --completed
    python extension.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from tasks import (CLASS_COLORS, PROB_CMAP, SPECIES, draw_frame,
                   _scatter_measured, _style_axes_2d)

OUT = Path("outputs")
EPOCHS = (0, 15, 300)


def load_split():
    """Rebuild the exact split and scaler used by ``main.py``."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                 stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    return X, y, train, val, scaler


def make_grid(rows=120, cols=160):
    """Same probe grid limits as ``main.py``; returns mesh and flat rows."""
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, cols), np.linspace(-.1, 2.8, rows))
    grid = np.c_[xx.ravel(), yy.ravel()]
    return xx, yy, grid


# ---------------------------------------------------------------------------
# Extension 1: probability probes around the 0.5 plane
# ---------------------------------------------------------------------------
def plot_overlay(ax, model, X, y):
    """Colour 3D probes by P(virginica) and draw the same 0.5 plane."""
    class_index = list(model.classes_).index(2)

    x2_axis = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3_axis = np.linspace(X[:, 1].min(), X[:, 1].max(), 9)
    x4_axis = np.linspace(X[:, 2].min(), X[:, 2].max(), 9)
    g2, g3, g4 = np.meshgrid(x2_axis, x3_axis, x4_axis, indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]
    p = model.predict_proba(probes)[:, class_index]

    norm = Normalize(vmin=0.0, vmax=1.0)
    ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=p, cmap=PROB_CMAP,
               norm=norm, s=6, alpha=0.50, depthshade=False)

    # The P = 0.5 plane, solved for x3 over the observed x2 / x4 box.
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2_grid, x4_grid = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 9),
        np.linspace(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05, 9))
    x3_grid = -(w2 * x2_grid + w4 * x4_grid + b) / w3
    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="#666666", alpha=0.35,
                    linewidth=0, antialiased=True)

    for species, colour in ((1, CLASS_COLORS[1]), (2, CLASS_COLORS[2])):
        mask = y == species
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=20, facecolor="none",
                   edgecolors=colour, linewidths=1.1,
                   label=f"{SPECIES[species]} (observed)")

    cbar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=PROB_CMAP),
                              ax=ax, fraction=0.03, pad=0.08)
    cbar.set_label(r"P(virginica | $x_2, x_3, x_4$)", fontsize=7)
    cbar.ax.tick_params(labelsize=7)

    ax.set_xlim(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1)
    ax.set_ylim(min(X[:, 1].min() - 0.1, x3_grid.min()), X[:, 1].max() + 0.1)
    ax.set_zlim(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05)
    ax.set_xlabel(r"Sepal width $x_2$ (cm)", fontsize=8)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", fontsize=8)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", fontsize=8)
    ax.set_title("P(virginica) probes together with the 0.5 plane", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=20, azim=-62)
    ax.legend(loc="upper left", fontsize=7)


# ---------------------------------------------------------------------------
# Extension 2: replay of saved classifier states
# ---------------------------------------------------------------------------
def to_centimetres(weight, bias, scaler):
    """Rewrite a standardised (W, b) pair so it can score raw centimetres.

    ``z = (x - mu) / sigma`` gives ``W z + b = (W / sigma) x + (b - (W/sigma) mu)``,
    which keeps the same predictions but lets us draw the regions on the raw
    petal grid used by the other figures.
    """
    sigma = scaler.scale_[:, None]
    w_raw = weight / sigma
    b_raw = bias - w_raw.T @ scaler.mean_
    return w_raw, b_raw


def replay_states(X, y, train, val, scaler, xx, yy, grid, states, history):
    """Draw the same x3/x4 grid at a few saved epochs and score each state."""
    tree = np.load(states)
    weights, biases = tree["weights"], tree["biases"]
    hist = np.genfromtxt(history, delimiter=",", names=True)

    shape = xx.shape
    scaled_train = scaler.transform(X[train])
    scaled_val = scaler.transform(X[val])

    fig, axes = plt.subplots(1, len(EPOCHS), figsize=(13, 4.2),
                             layout="constrained")
    for ax, epoch in zip(axes, EPOCHS):
        state = to_centimetres(weights[epoch], biases[epoch], scaler)
        draw_frame(ax, state, grid, shape, X, y)
        ax.set_title(f"Epoch {epoch}")
        train_acc = (np.argmax(scaled_train @ weights[epoch] + biases[epoch],
                               axis=1) == y[train]).mean()
        val_acc = (np.argmax(scaled_val @ weights[epoch] + biases[epoch],
                             axis=1) == y[val]).mean()
        print(f"epoch {epoch:3d}  train {train_acc*100:5.1f}%  "
              f"validation {val_acc*100:5.1f}%")
    fig.suptitle("Replaying saved logistic states on the same petal grid",
                 fontsize=11)
    fig.savefig(OUT / "learning_replay.png", dpi=160)
    plt.close(fig)

    # Accuracy history supplied with the saved states.
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    ax.plot(hist["epoch"], hist["train_accuracy"], color=CLASS_COLORS[0],
            label="Training examples")
    ax.plot(hist["epoch"], hist["val_accuracy"], color=CLASS_COLORS[1],
            linestyle="--", label="Validation examples")
    for epoch in EPOCHS:
        ax.axvline(epoch, color="#999999", linewidth=0.6, linestyle=":")
        ax.annotate(f"epoch {epoch}",
                    xy=(epoch, hist["val_accuracy"][epoch]),
                    xytext=(-4 if epoch > 200 else 6, -14),
                    textcoords="offset points", fontsize=7,
                    ha="right" if epoch > 200 else "left")
    ax.set_xlabel("Epoch (one pass through the training examples)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Accuracy at every saved state", fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)
    print("saved learning_replay.png and learning_curves.png")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    iris = load_iris()
    X2, y2, train2, val2, scaler2 = load_split()
    xx, yy, grid = make_grid()

    # Extension 1 reuses the three-feature binary model of Tasks #2 / #3.
    mask = iris.target > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = iris.target[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    fig = plt.figure(figsize=(8.5, 6))
    ax = fig.add_subplot(projection="3d")
    plot_overlay(ax, model3, X3, y3)
    fig.savefig(OUT / "overlay_3d.png", dpi=160)
    plt.close(fig)
    print("saved overlay_3d.png  (3-feature model training accuracy "
          f"{model3.score(X3, y3)*100:.1f}%)")

    # Tie-point check quoted in the report: x2 = 3.00, x3 = 5.00 cm.
    w2, w3, w4 = model3.coef_[0]
    b = model3.intercept_[0]
    x4_tie = -(w2 * 3.00 + w3 * 5.00 + b) / w4
    print(f"tie at x2=3.00, x3=5.00 cm  ->  x4={x4_tie:.3f} cm")

    replay_states(X2, y2, train2, val2, scaler2, xx, yy, grid,
                  Path("data/learning_states.npz"),
                  Path("data/learning_history.csv"))


if __name__ == "__main__":
    main()
