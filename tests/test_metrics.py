import numpy as np
import pytest
from logistic_regression.metrics import (accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix)


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    assert np.array_equal(confusion_matrix(y, p), [[1, 1], [0, 2]])
    assert accuracy_score(y, p) == pytest.approx(.75)
    assert precision_score(y, p) == pytest.approx(2/3)
    assert recall_score(y, p) == pytest.approx(1.)
    assert f1_score(y, p) == pytest.approx(.8)
