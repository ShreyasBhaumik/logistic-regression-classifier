import numpy as np


class LogisticRegression:
    """Binary logistic regression trained using batch gradient descent."""

    def __init__(self, learning_rate=0.1, n_iterations=1000,
                 regularisation=0.0, threshold=0.5, fit_intercept=True):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_iterations < 1:
            raise ValueError("n_iterations must be at least 1")
        if regularisation < 0:
            raise ValueError("regularisation must be non-negative")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.learning_rate = float(learning_rate)
        self.n_iterations = int(n_iterations)
        self.regularisation = float(regularisation)
        self.threshold = float(threshold)
        self.fit_intercept = bool(fit_intercept)
        self.weights = None
        self.bias = 0.0
        self.loss_history = []
        self.n_features_in_ = None

    @staticmethod
    def sigmoid(z):
        """Numerically stable sigmoid for positive and negative inputs."""
        z = np.asarray(z, dtype=float)
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_z = np.exp(z[~pos])
        out[~pos] = exp_z / (1.0 + exp_z)
        return out

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or 0 in X.shape:
            raise ValueError("X must be a non-empty 2D array")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")
        return X

    @staticmethod
    def _check_y(y, n):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != n:
            raise ValueError("y must be 1D and have one label per sample")
        if not np.all(np.isfinite(y)) or not np.all(np.isin(y, [0, 1])):
            raise ValueError("y must contain only binary labels 0 and 1")
        if np.unique(y).size != 2:
            raise ValueError("Training data must contain both classes")
        return y

    def _loss(self, X, y):
        p = np.clip(self.sigmoid(X @ self.weights + self.bias),
                    np.finfo(float).eps, 1 - np.finfo(float).eps)
        data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        penalty = 0.5 * self.regularisation * (self.weights @ self.weights)
        return float(data_loss + penalty)

    def fit(self, X, y):
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])
        m, n = X.shape
        self.n_features_in_ = n
        self.weights = np.zeros(n)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            p = self.sigmoid(X @ self.weights + self.bias)
            error = p - y
            dw = (X.T @ error) / m + self.regularisation * self.weights
            db = float(np.mean(error)) if self.fit_intercept else 0.0
            self.weights -= self.learning_rate * dw
            if self.fit_intercept:
                self.bias -= self.learning_rate * db
            self.loss_history.append(self._loss(X, y))
        return self

    def _check_fitted(self):
        if self.weights is None:
            raise RuntimeError("Call fit(X, y) before prediction")

    def decision_function(self, X):
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training data")
        return X @ self.weights + self.bias

    def predict_proba(self, X):
        p1 = self.sigmoid(self.decision_function(X))
        return np.column_stack((1 - p1, p1))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
