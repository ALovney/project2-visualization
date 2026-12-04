"""Plotting functions for project 2 (classifier visualisation).

Fitting stays in ``main.py``: every function below only *reads* a fitted model
or a pre-computed prediction array, so a figure can be redrawn without
retraining anything.

Feature conventions used everywhere in this file
------------------------------------------------
* 2D tasks (#1, #4): ``X[:, 0]`` is petal length ``x3``, ``X[:, 1]`` is petal
  width ``x4``, both in centimetres.
* 3D tasks (#2, #3): ``X[:, 0]`` is sepal width ``x2``, ``X[:, 1]`` is petal
  length ``x3``, ``X[:, 2]`` is petal width ``x4``, all in centimetres.
"""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D

# One colour per species, reused by every figure so the panels stay comparable.
CLASS_COLORS = ("#4C72B0", "#DD8452", "#55A868")   # setosa, versicolor, virginica
PROB_CMAP = "viridis"                             # probability maps, fixed 0..1
SPECIES = ("setosa", "versicolor", "virginica")


def _scatter_measured(ax, X, y, s=26, filled=True):
    """Scatter the measured flowers with the shared colours and a legend."""
    handles = []
    for k, name in enumerate(SPECIES):
        mask = y == k
        if not np.any(mask):
            continue
        common = dict(s=s, linewidths=0.4)
        if filled:
            ax.scatter(X[mask, 0], X[mask, 1], color=CLASS_COLORS[k],
                       edgecolors="white", **common)
        else:
            ax.scatter(X[mask, 0], X[mask, 1], facecolor="none",
                       edgecolors=CLASS_COLORS[k], linewidths=1.2, s=s)
        handles.append(Line2D([], [], marker="o", linestyle="none",
                              markerfacecolor=CLASS_COLORS[k] if filled else "none",
                              markeredgecolor=CLASS_COLORS[k],
                              markersize=5.5, label=name))
    ax.legend(handles=handles, loc="upper left", fontsize=8,
              title="Observed species", title_fontsize=8, frameon=True)


def _style_axes_2d(ax):
    """Axis titles, units and limits shared by the two-dimensional figures."""
    ax.set_xlabel(r"Petal length $x_3$ (cm)")
    ax.set_ylabel(r"Petal width $x_4$ (cm)")
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)


# ---------------------------------------------------------------------------
# Task #1, slides 15-21 - 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Filled predicted class regions plus the measured flowers on top.

    ``region`` holds one class id per grid point (``region.shape == xx.shape``).
    The level edges sit halfway between the ids, so each tile is filled with the
    colour of the species that wins there; the isolines at 0.5 and 1.5 are
    exactly where the winning class changes.
    """
    if region.shape != xx.shape:
        raise ValueError(f"region {region.shape} does not match grid {xx.shape}")

    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=ListedColormap(CLASS_COLORS), alpha=0.22)
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="#333333",
               linewidths=0.8)
    _scatter_measured(ax, X, y)
    _style_axes_2d(ax)
    ax.set_title("Predicted class regions and observed flowers", fontsize=10)
    return ax


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species, all sharing a fixed 0..1 colour scale.

    ``probabilities[..., k]`` is the probability of ``class_names[k]``, so the
    layer order follows ``model.classes_`` and not the legend order.
    """
    if probabilities.shape[-1] != len(class_names):
        raise ValueError("probability layers do not match the class names")

    levels = np.linspace(0.0, 1.0, 11)
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        mesh = ax.contourf(xx, yy, probabilities[..., k], levels=levels,
                           cmap=PROB_CMAP, vmin=0.0, vmax=1.0)
        mesh.set_clim(0.0, 1.0)          # identical scale in all three panels
        cbar = ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Predicted probability", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        ax.set_title(f"P({name})", fontsize=10)
        ax.set_xlabel("Petal length (cm)", fontsize=8)
        ax.set_ylabel("Petal width (cm)" if k == 0 else "", fontsize=8)
        ax.set_xlim(0.6, 7.3)
        ax.set_ylim(-0.1, 2.8)
        ax.tick_params(labelsize=7)
    return axes


# ---------------------------------------------------------------------------
# Task #2, slides 22-24 - binary decision plane
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers and the plane where P(virginica | x2, x3, x4) = 0.5.

    The supplied binary model is fitted in raw centimetres, so its linear score
    is ``s = w2*x2 + w3*x3 + w4*x4 + b``.  All ties satisfy ``s = 0``: choose a
    grid of ``x2`` and ``x3`` values, solve for ``x4`` and draw that surface.
    """
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    for species, colour in ((1, CLASS_COLORS[1]), (2, CLASS_COLORS[2])):
        mask = y == species
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=16, color=colour,
                   edgecolors="white", linewidths=0.3, alpha=0.85,
                   label=f"{SPECIES[species]} (observed)")

    # The tie plane satisfies w2*x2 + w3*x3 + w4*x4 + b = 0.  Sweeping x2 and x4
    # over their observed ranges and solving for x3 keeps the whole surface
    # inside the plotted cube (solving for x4 instead would leave the box at
    # both ends and squash the flowers).
    x2_axis = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 9)
    x4_axis = np.linspace(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05, 9)
    x2_grid, x4_grid = np.meshgrid(x2_axis, x4_axis)
    x3_grid = -(w2 * x2_grid + w4 * x4_grid + b) / w3

    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="#888888", alpha=0.30,
                    linewidth=0, antialiased=True)
    ax.plot_wireframe(x2_grid, x3_grid, x4_grid, color="#555555",
                      linewidth=0.5, alpha=0.7)

    ax.set_xlim(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1)
    ax.set_ylim(min(X[:, 1].min() - 0.1, x3_grid.min()), X[:, 1].max() + 0.1)
    ax.set_zlim(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05)
    ax.set_xlabel(r"Sepal width $x_2$ (cm)", fontsize=8)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", fontsize=8)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", fontsize=8)
    ax.set_title("P(virginica) = 0.5 decision plane and observed flowers",
                 fontsize=10)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=20, azim=-62)
    ax.legend(loc="upper left", fontsize=7)
    return ax


# ---------------------------------------------------------------------------
# Task #3, slide 25 - probabilities in 3D
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Colour every 3D probe by P(virginica) on a fixed 0..1 scale.

    ``model.classes_`` is ``[1, 2]`` for the binary model, so virginica is the
    *second* probability column here, while the three-species maps used the
    third column.
    """
    class_index = list(model.classes_).index(2)   # read the column from classes_

    x2_axis = np.linspace(X[:, 0].min(), X[:, 0].max(), 15)
    x3_axis = np.linspace(X[:, 1].min(), X[:, 1].max(), 11)
    x4_axis = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    g2, g3, g4 = np.meshgrid(x2_axis, x3_axis, x4_axis, indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]

    p_virginica = model.predict_proba(probes)[:, class_index]
    norm = Normalize(vmin=0.0, vmax=1.0)          # fixed probability scale
    ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=p_virginica,
               cmap=PROB_CMAP, norm=norm, s=6, alpha=0.55, depthshade=False)

    for species, colour in ((1, CLASS_COLORS[1]), (2, CLASS_COLORS[2])):
        mask = y == species
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=22, facecolor="none",
                   edgecolors=colour, linewidths=1.1,
                   label=f"{SPECIES[species]} (observed)")

    cbar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=PROB_CMAP),
                              ax=ax, fraction=0.03, pad=0.08)
    cbar.set_label(r"P(virginica | $x_2, x_3, x_4$)", fontsize=7)
    cbar.ax.tick_params(labelsize=7)

    ax.set_xlabel(r"Sepal width $x_2$ (cm)", fontsize=8)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", fontsize=8)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", fontsize=8)
    ax.set_title(f"P(virginica) on a {len(probes)}-probe 3D grid", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", fontsize=7)
    return ax


# ---------------------------------------------------------------------------
# Task #4, slides 27-29 - replay of a saved classifier state
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one replayed epoch of the saved 3-class logistic model.

    ``state`` is one ``(W, b)`` pair with shapes ``(2, 3)`` and ``(3,)`` and
    ``grid`` holds the ``[x3, x4]`` probe rows in the *same units* as ``state``.
    The saved file ``data/learning_states.npz`` uses standardised petals, so
    ``extension.py`` converts the pair back to centimetres before calling this
    function; the regions then line up with the raw flower positions.
    ``shape`` is the ``(rows, columns)`` shape the probe grid was flattened from.
    """
    weight, bias = state
    labels = np.argmax(np.asarray(grid) @ weight + bias, axis=1).reshape(shape)
    gx = np.asarray(grid)[:, 0].reshape(shape)
    gy = np.asarray(grid)[:, 1].reshape(shape)

    ax.contourf(gx, gy, labels, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=ListedColormap(CLASS_COLORS), alpha=0.22)
    ax.contour(gx, gy, labels, levels=[0.5, 1.5], colors="#333333",
               linewidths=0.7)
    _scatter_measured(ax, X, y, s=10, filled=False)
    _style_axes_2d(ax)
    ax.tick_params(labelsize=7)
    return labels
