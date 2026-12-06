"""Visualization tasks for Project 2 (Matplotlib + scikit-learn Iris data).

Four required plotting functions are implemented at the bottom of this module:
    1. plot_regions          - 2D predicted class regions + observed flowers
    2. plot_probabilities    - one probability map per species
    3. plot_boundary_3d      - 3D binary decision plane
    4. plot_probability_3d   - 3D probability probe grid
Task 4's optional replay hook is draw_frame(), used by extension.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

# ---------------------------------------------------------------------------
# Shared visual language: one colour per species, used consistently in every
# figure so the reader can compare the 2D and 3D views without re-learning it.
# ---------------------------------------------------------------------------
CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#4C78A8", "#F58518", "#54A24B")
REGION_COLORS = ("#DCE9F7", "#FBE3CF", "#D9EFE4")
CLASS_BOUNDS = (-0.5, 0.5, 1.5, 2.5)
PROB_LEVELS = np.linspace(0.0, 1.0, 11)
PROB_CMAP = "viridis"
POINT_SIZE = 16

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Internal helpers (kept together so the four assessed functions stay short).
# ---------------------------------------------------------------------------
def _scatter_species(ax, X, y, s=POINT_SIZE, alpha=0.95, legend=True):
    """Draw measured flowers with the shared species colours."""
    for index, name in enumerate(CLASS_NAMES):
        mask = np.asarray(y) == index
        ax.scatter(X[mask, 0], X[mask, 1], s=s, c=CLASS_COLORS[index],
                   edgecolors="white", linewidths=0.3, alpha=alpha,
                   label=name if legend else None, zorder=3)


def _style_2d(ax, title=None):
    ax.set_xlabel("Petal length  $x_3$  (cm)")
    ax.set_ylabel("Petal width  $x_4$  (cm)")
    if title:
        ax.set_title(title)


def _style_3d(ax, title=None):
    ax.set_xlabel("Sepal width  $x_2$  (cm)", labelpad=6)
    ax.set_ylabel("Petal length  $x_3$  (cm)", labelpad=6)
    ax.set_zlabel("Petal width  $x_4$  (cm)", labelpad=4)
    if title:
        ax.set_title(title, pad=8)


# ---------------------------------------------------------------------------
# Task 1a - predicted regions and observed flowers (TODO A)
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions with the observed Iris flowers on top.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xx, yy : 2-D arrays from meshgrid, axes of petal length / width in cm.
    region : 2-D array of predicted class IDs (same shape as xx).
    X : (n, 2) measured petal length / width in cm.
    y : (n,) measured class IDs (0 setosa, 1 versicolor, 2 virginica).
    """
    ax.contourf(xx, yy, region, levels=CLASS_BOUNDS,
                colors=REGION_COLORS, alpha=0.96, zorder=1)
    # Draw the class boundaries explicitly: the background alone is easy to
    # misread when the pastel colours are printed in greyscale.
    ax.contour(xx, yy, region, levels=CLASS_BOUNDS[1:-1],
               colors="#6B7280", linewidths=0.7, zorder=2)
    _scatter_species(ax, X, y)
    ax.set_xlim(float(np.min(xx)), float(np.max(xx)))
    ax.set_ylim(float(np.min(yy)), float(np.max(yy)))
    _style_2d(ax, "Predicted regions and observed species")
    ax.legend(loc="upper left", framealpha=0.9, title="Observed species")


# ---------------------------------------------------------------------------
# Task 1b - one probability map per species (TODO B)
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one panel per class with a common 0-1 probability scale.

    probabilities has shape (ny, nx, n_classes); column k is the predicted
    probability of class_names[k] in the model's own class order.
    """
    axes = np.atleast_1d(axes)
    for index, ax in enumerate(axes):
        probability = probabilities[..., index]
        contour = ax.contourf(xx, yy, probability, levels=PROB_LEVELS,
                              cmap=PROB_CMAP, vmin=0.0, vmax=1.0)
        ax.set_xlim(float(np.min(xx)), float(np.max(xx)))
        ax.set_ylim(float(np.min(yy)), float(np.max(yy)))
        _style_2d(ax, f"$P({class_names[index]})$")
        ax.text(0.03, 0.95, f"max = {probability.max():.2f}",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1",
                          alpha=0.9))
        colorbar = ax.figure.colorbar(contour, ax=ax, fraction=0.046, pad=0.03)
        colorbar.set_label("Predicted probability", fontsize=8.5)
        colorbar.ax.tick_params(labelsize=8)
    return axes


# ---------------------------------------------------------------------------
# Task 2 - 3D decision boundary of the binary classifier (TODO C)
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """Draw observed flowers and the plane where P(virginica) = 0.5.

    The supplied binary model is fitted in raw centimetres on
        x2 = sepal width, x3 = petal length, x4 = petal width.
    Its logit is linear:  s = w2*x2 + w3*x3 + w4*x4 + b.  Setting s = 0 and
    solving for x4 gives one x4 value for every (x2, x3) grid point.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    coefficients = np.asarray(model.coef_).ravel()[:3]
    intercept = float(np.ravel(model.intercept_)[0])
    w2, w3, w4 = coefficients

    x2_lo, x2_hi = X[:, 0].min() - 0.10, X[:, 0].max() + 0.10
    x3_lo, x3_hi = X[:, 1].min() - 0.10, X[:, 1].max() + 0.10
    z_lo, z_hi = X[:, 2].min() - 0.05, X[:, 2].max() + 0.05
    x2_grid, x3_grid = np.meshgrid(np.linspace(x2_lo, x2_hi, 24),
                                   np.linspace(x3_lo, x3_hi, 24))
    # w2*x2 + w3*x3 + w4*x4 + b = 0  ->  x4 = -(w2*x2 + w3*x3 + b) / w4
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + intercept) / w4
    # 3D artists are not clipped by the axes box: hide the part of the plane
    # that lies outside the plotted petal-width range, otherwise it floats
    # above/below the cube and hides the measured points.
    x4_grid = np.where((x4_grid >= z_lo) & (x4_grid <= z_hi), x4_grid, np.nan)

    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="#94A3B8",
                    alpha=0.35, linewidth=0, edgecolor="none",
                    antialiased=True, shade=False, zorder=1)

    for class_id, name, color in ((1, "versicolor", CLASS_COLORS[1]),
                                  (2, "virginica", CLASS_COLORS[2])):
        mask = y == class_id
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=18, c=color,
                   edgecolors="white", linewidths=0.3, alpha=0.95,
                   label=f"{name} (observed)", depthshade=False, zorder=3)

    ax.set_xlim(x2_lo, x2_hi)
    ax.set_ylim(x3_lo, x3_hi)
    ax.set_zlim(z_lo, z_hi)
    ax.set_box_aspect((1.05, 1.25, 0.85))
    ax.view_init(elev=22, azim=-62)
    _style_3d(ax, "$P(\\mathrm{virginica}) = 0.5$ decision plane")
    ax.legend(loc="upper left", framealpha=0.9)
    return ax


# ---------------------------------------------------------------------------
# Task 3 - probability through the three-feature space (TODO D)
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Sample a 3D probe grid and colour every probe by P(virginica).

    The probe grid is a set of chosen model inputs, not new flowers.  All
    probes share a fixed 0-1 colour scale; observed flowers are overlaid so
    the probability field can be related to the measured data.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n_x2, n_x3, n_x4 = 11, 15, 11
    x2_values = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, n_x2)
    x3_values = np.linspace(X[:, 1].min() - 0.05, X[:, 1].max() + 0.05, n_x3)
    x4_values = np.linspace(X[:, 2].min() - 0.05, X[:, 2].max() + 0.05, n_x4)
    x2_grid, x3_grid, x4_grid = np.meshgrid(x2_values, x3_values, x4_values,
                                            indexing="ij")
    probes = np.column_stack([x2_grid.ravel(), x3_grid.ravel(),
                              x4_grid.ravel()])
    # The binary model.classes_ is [1, 2]: column 1 is P(virginica).
    probability = model.predict_proba(probes)[:, 1]

    scatter = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
                         c=probability, cmap=PROB_CMAP, vmin=0.0, vmax=1.0,
                         s=9, alpha=0.72, linewidths=0,
                         depthshade=False, zorder=1)
    for class_id, name, color in ((1, "versicolor", CLASS_COLORS[1]),
                                  (2, "virginica", CLASS_COLORS[2])):
        mask = y == class_id
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=24, c=color,
                   edgecolors="white", linewidths=0.35, alpha=0.95,
                   depthshade=False, zorder=3,
                   label=f"{name} (observed)")

    colorbar = ax.figure.colorbar(
        ScalarMappable(norm=plt.Normalize(0.0, 1.0), cmap=PROB_CMAP),
        ax=ax, shrink=0.60, pad=0.035, fraction=0.030)
    colorbar.set_label("$P(\\mathrm{virginica})$", fontsize=8, labelpad=4)
    colorbar.ax.tick_params(labelsize=8)
    ax.figure.subplots_adjust(left=0.02, right=0.82, bottom=0.06, top=0.94)

    ax.set_xlim(x2_values.min(), x2_values.max())
    ax.set_ylim(x3_values.min(), x3_values.max())
    ax.set_zlim(x4_values.min(), x4_values.max())
    ax.set_box_aspect((1.0, 1.25, 0.85))
    ax.view_init(elev=22, azim=-60)
    _style_3d(ax, "$P(\\mathrm{virginica})$ on a 3D probe grid")
    ax.legend(loc="upper left", framealpha=0.9)
    return ax


# ---------------------------------------------------------------------------
# Task 4 optional hook - replay a saved (W, b) state on the 2D petal plane
# ---------------------------------------------------------------------------
def softmax(scores):
    """Row-wise softmax with the usual max-subtraction for stability."""
    scores = np.atleast_2d(scores)
    shifted = scores - scores.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def draw_frame(ax, state, grid, shape, X, y, *, scaler=None, xx=None, yy=None,
               title=None, annotate=True):
    """Draw one saved-state prediction map on the raw petal-length/width axes.

    Parameters
    ----------
    ax : 2-D matplotlib axes.
    state : (W, b) saved parameters, W shape (2, 3), b shape (3,).
    grid : (N, 2) probe coordinates.  They are raw centimetres when ``scaler``
        is given, otherwise already-standardized features.
    shape : (ny, nx) shape that reshapes the N probe predictions.
    X : (n, 2) measured petal length / width (raw centimetres).
    y : (n,) measured labels.
    scaler : optional fitted StandardScaler; when provided, ``grid`` and ``X``
        are interpreted in raw centimetres and converted for prediction.
    xx, yy : meshgrid used for contourf.  When omitted, they must match
        ``shape`` and are taken from ``grid``.
    """
    weights, biases = state
    weights = np.asarray(weights, dtype=float)
    biases = np.asarray(biases, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if scaler is not None:
        model_input = scaler.transform(grid)
        X_to_plot = np.asarray(X, dtype=float)
    else:
        model_input = grid
        X_to_plot = np.asarray(X, dtype=float)
    probabilities = softmax(model_input @ weights + biases)
    labels = probabilities.argmax(axis=1).reshape(shape)
    if xx is None or yy is None:
        xx, yy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))

    ax.contourf(xx, yy, labels, levels=CLASS_BOUNDS, colors=REGION_COLORS,
                alpha=0.95, zorder=1)
    ax.contour(xx, yy, labels, levels=CLASS_BOUNDS[1:-1],
               colors="#6B7280", linewidths=0.6, zorder=2)
    _scatter_species(ax, X_to_plot, y, s=12, legend=False)
    _style_2d(ax, title)
    if annotate:
        model_X = scaler.transform(X_to_plot) if scaler is not None else X_to_plot
        observed_probability = softmax(model_X @ weights + biases)
        accuracy = float((observed_probability.argmax(axis=1)
                          == np.asarray(y)).mean()) * 100.0
        ax.text(0.03, 0.05, f"accuracy (all 150) = {accuracy:.1f}%",
                transform=ax.transAxes, fontsize=8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="#CBD5E1", alpha=0.9))
    return ax
