"""
metrics.py
-----------
All accuracy/error metrics used in the paper, implemented exactly as
described in the manuscript's Equations (2)-(11), including the two
formulas corrected during peer review:

  - LSD (Equation 7): bias-corrected log-residual standard deviation,
    per Foss, Stensrud, Kitchenham & Myrtveit (2003).
  - SA / MAE_p0 (Equation 8): exact random-guessing baseline P0
    (Shepperd & MacDonell, 2012), computed in closed form as the mean
    pairwise absolute difference across all projects -- NOT the
    mean-substitution approximation.

Every function takes y_true, y_pred as 1-D numpy arrays (or array-likes)
of actual and predicted effort in hours.
"""
import numpy as np


def rmse(y_true, y_pred):
    """Equation (2): Root Mean Square Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r_squared(y_true, y_pred):
    """Equation (3): Coefficient of determination R^2."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def mae(y_true, y_pred):
    """Equation (4): Mean Absolute Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mbre(y_true, y_pred):
    """Equation (5): Mean Bias Relative Error.
    Denominator = min(actual, predicted) per project."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = np.minimum(y_true, y_pred)
    denom = np.where(denom <= 0, 1e-9, denom)  # numerical safety only
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def mibre(y_true, y_pred):
    """Equation (6): Mean Inverted Balanced Relative Error.
    Denominator = max(actual, predicted) per project."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = np.maximum(y_true, y_pred)
    denom = np.where(denom <= 0, 1e-9, denom)
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def lsd(y_true, y_pred):
    """Equation (7): Logarithmic Standard Deviation (corrected).

    LSD = sqrt( sum_i (lambda_i + s^2/2)^2 / (N-1) )
    where lambda_i = ln(y_i) - ln(y_hat_i)
          s^2      = sample variance of lambda_i (bias-correction term)

    Source: Foss, T.; Stensrud, E.; Kitchenham, B.; Myrtveit, I. (2003).
    "A Simulation Study of the Model Evaluation Criterion MMRE."
    IEEE Transactions on Software Engineering, 29(11), 985-995.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_pred_safe = np.where(y_pred <= 0, 1e-9, y_pred)
    lam = np.log(y_true) - np.log(y_pred_safe)
    n = len(lam)
    s2 = np.var(lam, ddof=1)
    return float(np.sqrt(np.sum((lam + s2 / 2) ** 2) / (n - 1)))


def mmre(y_true, y_pred):
    """Equation (9): Mean Magnitude of Relative Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / y_true))


def mdmre(y_true, y_pred):
    """Equation (10): Median Magnitude of Relative Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.median(np.abs(y_true - y_pred) / y_true))


def pred25(y_true, y_pred):
    """Equation (11): Percentage of predictions within 25% of actual."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / y_true <= 0.25))


def mae_p0(y):
    """MAE_p0 (Equation 8a): exact closed-form expectation of the
    random-guessing baseline P0 (Shepperd & MacDonell, 2012).

    Predicting project i's effort by randomly sampling another
    project's actual value converges, in expectation over infinite
    draws, to the mean pairwise absolute difference across all
    N(N-1) ordered pairs of distinct projects (i != j). This closed
    form avoids the need for Monte Carlo simulation.

    This is a property of the dataset alone -- it does not depend on
    the model, the fold split, or the seed.
    """
    y = np.asarray(y)
    n = len(y)
    diffs = np.abs(y[:, None] - y[None, :])
    total = diffs.sum() - np.trace(diffs)  # exclude i == j
    return float(total / (n * (n - 1)))


def sa(y_true, y_pred, mae_p0_value):
    """Equation (8): Standardized Accuracy.
    SA = 1 - MAE_pi / MAE_p0
    mae_p0_value must be precomputed via mae_p0() on the FULL set of
    actual effort values for the dataset being evaluated (see note
    in mae_p0's docstring: MAE_p0 is a dataset property, not a
    per-fold or per-model quantity)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mae_model = mae(y_true, y_pred)
    if mae_p0_value == 0:
        return 0.0
    return float(1 - (mae_model / mae_p0_value))


ALL_METRIC_NAMES = [
    "RMSE", "R2", "MAE", "MBRE", "MIBRE", "LSD",
    "MMRE", "MdMRE", "PRED25", "SA",
]
