"""Lasso fits of local cluster expansion coefficients (ECIs).

``fit_lce_coefficients`` fits ECIs to target values in memory and returns
``LCEModelParameters``; ``LocalClusterExpansion.fit_data`` and
``LCEBarrierModel.fit`` use it.
"""

import logging
from copy import copy
from datetime import datetime

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import root_mean_squared_error

from kmcpy.models.parameters import LCEModelParameters

logger = logging.getLogger(__name__)

#: Lasso alphas tried by ``select_alpha``.
ALPHA_GRID = np.logspace(-3, 2, 26)


def fit_lasso(
    correlation_matrix,
    e_kra,
    weight,
    alpha,
    max_iter,
    normalize,
    fit_intercept=True,
):
    """Fit Lasso and return unscaled coefficients, intercept, and predictions.

    With ``fit_intercept=False`` the constant term is fixed at 0 (features
    are only scaled, not centered).
    """

    x = np.asarray(correlation_matrix, dtype=float)
    y = np.asarray(e_kra, dtype=float)
    sample_weight = None if weight is None else np.asarray(weight, dtype=float)

    if not fit_intercept:
        x_scale = np.sqrt(np.sum(x ** 2, axis=0)) if normalize else np.ones(x.shape[1])
        x_scale[x_scale == 0.0] = 1.0
        estimator = Lasso(alpha=alpha, max_iter=max_iter, fit_intercept=False)
        fit_kwargs = {} if sample_weight is None else {"sample_weight": sample_weight}
        estimator.fit(x / x_scale, y, **fit_kwargs)
        keci = estimator.coef_ / x_scale
        return keci, 0.0, x @ keci

    if not normalize:
        estimator = Lasso(alpha=alpha, max_iter=max_iter, fit_intercept=True)
        fit_kwargs = (
            {} if sample_weight is None else {"sample_weight": sample_weight}
        )
        estimator.fit(x, y, **fit_kwargs)
        keci = estimator.coef_
        empty_cluster = estimator.intercept_
        return keci, empty_cluster, estimator.predict(x)

    if sample_weight is None:
        x_offset = np.mean(x, axis=0)
        y_offset = float(np.mean(y))
    else:
        x_offset = np.average(x, axis=0, weights=sample_weight)
        y_offset = float(np.average(y, weights=sample_weight))
    x_centered = x - x_offset
    y_centered = y - y_offset

    # Mirror the deprecated sklearn normalize=True path used by the
    # historical fitting workflow: center first, then divide each feature
    # by its unweighted L2 norm.
    x_scale = np.sqrt(np.sum(x_centered ** 2, axis=0))
    x_scale[x_scale == 0.0] = 1.0
    x_normalized = x_centered / x_scale

    estimator = Lasso(alpha=alpha, max_iter=max_iter, fit_intercept=False)
    fit_kwargs = (
        {} if sample_weight is None else {"sample_weight": sample_weight}
    )
    estimator.fit(x_normalized, y_centered, **fit_kwargs)
    keci = estimator.coef_ / x_scale
    empty_cluster = y_offset - float(np.dot(x_offset, keci))
    y_pred = x @ keci + empty_cluster
    return keci, empty_cluster, y_pred


def leave_one_out_rmse(
    correlation_matrix,
    e_kra,
    alpha,
    max_iter,
    normalize,
    fit_intercept=True,
) -> float:
    """Compute the historical unweighted leave-one-out RMSE."""

    x = np.asarray(correlation_matrix, dtype=float)
    y = np.asarray(e_kra, dtype=float)
    squared_errors = []
    for excluded_index in range(len(y)):
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[excluded_index] = False
        keci, empty_cluster, _ = fit_lasso(
            x[train_mask],
            y[train_mask],
            weight=None,
            alpha=alpha,
            max_iter=max_iter,
            normalize=normalize,
            fit_intercept=fit_intercept,
        )
        y_pred = float(x[excluded_index] @ keci + empty_cluster)
        squared_errors.append((float(y[excluded_index]) - y_pred) ** 2)
    return float(np.sqrt(np.mean(squared_errors)))


def fit_lce_coefficients(
    correlation_matrix,
    targets,
    weights=None,
    *,
    alpha,
    max_iter=1000000,
    normalize=True,
    orbit_fingerprints=None,
    local_environment_hash=None,
    fit_intercept=True,
    tie_matrix=None,
) -> tuple[LCEModelParameters, object, object]:
    """Fit ECIs in memory, without reading or writing files.

    Args:
        correlation_matrix: ``(n_samples, n_features)`` correlation vectors.
        targets: ``n_samples`` target values in meV (e.g. E_KRA).
        weights: Optional per-sample weights (default 1).
        alpha: Lasso regularization strength.
        fit_intercept: Fit a constant term (``False`` fixes it at 0).
        tie_matrix: ``(n_features, n_free)`` matrix tying coefficients:
            the fit finds ``n_free`` free coefficients ``c`` and the
            model's coefficients are ``tie_matrix @ c``.

    Returns:
        Fitted parameters, predicted targets, and the targets.
    """

    correlation_matrix = np.asarray(correlation_matrix, dtype=float)
    tie = None if tie_matrix is None else np.asarray(tie_matrix, dtype=float)
    free_matrix = correlation_matrix if tie is None else correlation_matrix @ tie
    e_kra = np.asarray(targets, dtype=float)
    weight = (
        np.ones(len(e_kra)) if weights is None else np.asarray(weights, dtype=float)
    )
    weight_copy = copy(weight)

    keci, empty_cluster, y_pred = fit_lasso(
        correlation_matrix=free_matrix,
        e_kra=e_kra,
        weight=weight,
        alpha=alpha,
        max_iter=max_iter,
        normalize=normalize,
        fit_intercept=fit_intercept,
    )
    if tie is not None:
        keci = tie @ keci
    if orbit_fingerprints is not None and len(keci) != len(orbit_fingerprints):
        raise ValueError(
            "orbit_fingerprints length does not match fitted keci length: "
            f"{len(orbit_fingerprints)} != {len(keci)}"
        )
    logger.info("Lasso Results:")
    logger.info("KECI = \n%s", np.round(keci, 2))
    logger.info(
        "There are %s Non Zero KECI", np.count_nonzero(abs(keci) > 1e-2)
    )
    logger.info("Empty Cluster = %s", empty_cluster)

    y_true = e_kra
    logger.info("index\tNEB\tLCE\tNEB-LCE")
    index = np.linspace(1, len(y_true), num=len(y_true), dtype="int")
    logger.info(
        "\n%s",
        np.round(np.array([index, y_true, y_pred, y_true - y_pred]).T, decimals=2),
    )

    # cv = sqrt(mean(scores)) + N_nonzero_eci*penalty, penalty = 0 here
    loocv = leave_one_out_rmse(
        correlation_matrix=free_matrix,
        e_kra=e_kra,
        alpha=alpha,
        max_iter=max_iter,
        normalize=normalize,
        fit_intercept=fit_intercept,
    )
    logger.info("LOOCV = %s meV", np.round(loocv, 2))
    # compute RMS error
    rmse = root_mean_squared_error(y_true, y_pred)
    logger.info("RMSE = %s meV", np.round(rmse, 2))
    now = datetime.now()
    time_stamp = now.timestamp()
    time = now.strftime("%m/%d/%Y, %H:%M:%S")
    lce_model_params = LCEModelParameters(
        keci=keci.tolist(),
        empty_cluster=empty_cluster,
        cluster_site_indices=[],
        weight=weight_copy.tolist(),
        alpha=alpha,
        time_stamp=time_stamp,
        time=time,
        rmse=rmse,
        loocv=loocv,
        normalize=normalize,
        orbit_fingerprints=orbit_fingerprints,
        local_environment_hash=local_environment_hash,
    )
    return lce_model_params, y_pred, y_true


def select_alpha(correlation_matrix, targets, fit_intercept: bool = True) -> float:
    """Alpha of ``ALPHA_GRID`` with the lowest leave-one-out RMSE (the larger one on ties)."""
    scores = [
        leave_one_out_rmse(correlation_matrix, targets, alpha, 1000000, True, fit_intercept)
        for alpha in ALPHA_GRID
    ]
    best = min(scores)
    return float(max(alpha for alpha, score in zip(ALPHA_GRID, scores) if score <= best * (1 + 1e-6)))
