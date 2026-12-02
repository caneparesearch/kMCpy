import numpy as np
import pytest

import kmcpy

from kmcpy.models.base import RateModel
from kmcpy.models.fitting.lasso import fit_lce_coefficients
from kmcpy.models.local_cluster_expansion import LocalClusterExpansion


def test_lasso_fit_with_default_normalization_matches_legacy_values():
    correlation_matrix = np.array([
        [1.0, 0.0, 2.0],
        [2.0, 1.0, 0.0],
        [3.0, 1.0, 1.0],
        [4.0, 0.0, 3.0],
        [5.0, 2.0, 2.0],
    ])
    target = np.array([10.0, 12.0, 13.0, 16.0, 18.0])
    weight = np.array([1.0, 2.0, 1.5, 0.5, 3.0])

    params, y_pred, y_true = fit_lce_coefficients(correlation_matrix, target, weight, alpha=0.05)

    np.testing.assert_allclose(
        params.keci,
        [1.9533446410834194, 0.0, 0.0],
        atol=1e-12,
    )
    assert params.empty_cluster == pytest.approx(7.967045876411174)
    np.testing.assert_allclose(
        y_pred,
        [
            9.920390517494592,
            11.873735158578013,
            13.827079799661432,
            15.780424440744852,
            17.73376908182827,
        ],
        atol=1e-12,
    )
    np.testing.assert_allclose(y_true, target)
    assert params.rmse == pytest.approx(0.40630870108942163)
    assert params.normalize is True

    plain_params, _, _ = fit_lce_coefficients(correlation_matrix, target, weight, alpha=0.05, normalize=False)
    assert plain_params.normalize is False
    assert not np.allclose(plain_params.keci, params.keci)


def test_models_without_parameters_have_no_fit():
    assert not hasattr(RateModel, "fit")
    assert not hasattr(kmcpy.RuleBarrierModel, "fit")
    assert callable(LocalClusterExpansion.fit) and callable(kmcpy.LCEBarrierModel.fit)
