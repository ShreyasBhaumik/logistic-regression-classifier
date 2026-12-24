import numpy as np
import pytest
from logistic_regression import LogisticRegression, StandardScaler


def test_sigmoid_is_stable():
    p = LogisticRegression.sigmoid(np.array([-1000., 0., 1000.]))
    assert np.all(np.isfinite(p))
    assert p[0] == pytest.approx(0.)
    assert p[1] == pytest.approx(.5)
    assert p[2] == pytest.approx(1.)


def test_learns_separable_data_and_loss_falls():
    X = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = LogisticRegression(learning_rate=.1, n_iterations=2000).fit(X, y)
    assert np.mean(model.predict(X) == y) == 1.
    assert model.loss_history[-1] < model.loss_history[0]


def test_probabilities_sum_to_one():
    X = np.array([[-1.], [1.]])
    model = LogisticRegression().fit(X, np.array([0, 1]))
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1.)


def test_unfitted_prediction_raises():
    with pytest.raises(RuntimeError):
        LogisticRegression().predict(np.array([[1.]]))


def test_invalid_labels_raise():
    with pytest.raises(ValueError):
        LogisticRegression().fit(np.array([[1.], [2.]]), np.array([0, 2]))


def test_gradient_matches_finite_difference():
    X = np.array([[-1., .5], [.2, -.3], [1., 1.5], [2., -1.]])
    y = np.array([0., 0., 1., 1.])
    model = LogisticRegression(regularisation=.2)
    model.weights = np.array([.3, -.2])
    model.bias = .1
    model.n_features_in_ = 2
    p = model.sigmoid(X @ model.weights + model.bias)
    analytic = X.T @ (p-y) / len(y) + .2 * model.weights
    numeric = np.zeros(2)
    eps = 1e-6
    for j in range(2):
        old = model.weights[j]
        model.weights[j] = old + eps
        plus = model._loss(X, y)
        model.weights[j] = old - eps
        minus = model._loss(X, y)
        model.weights[j] = old
        numeric[j] = (plus-minus)/(2*eps)
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_scaler_handles_constant_feature():
    X = np.array([[1., 5.], [2., 5.], [3., 5.]])
    scaled = StandardScaler().fit_transform(X)
    assert np.allclose(scaled[:, 1], 0.)
    assert np.allclose(scaled.mean(axis=0), 0.)
