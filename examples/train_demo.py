import numpy as np
from logistic_regression import (LogisticRegression, StandardScaler,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)


def make_dataset(n=600, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    logits = X @ np.array([1.8, -2.2]) + 0.35
    probs = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)
    return X, y


def main():
    X, y = make_dataset()
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    split = int(0.8 * len(y))
    train, test = idx[:split], idx[split:]
    X_train, X_test = X[train], X[test]
    y_train, y_test = y[train], y[test]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(learning_rate=0.1, n_iterations=2500,
                               regularisation=0.01)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("LOGISTIC REGRESSION — TEST RESULTS")
    print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
    print(f"Precision: {precision_score(y_test, pred):.3f}")
    print(f"Recall   : {recall_score(y_test, pred):.3f}")
    print(f"F1-score : {f1_score(y_test, pred):.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, pred))
    print(f"Final training loss: {model.loss_history[-1]:.4f}")
    print(f"Weights: {model.weights}; bias: {model.bias:.4f}")


if __name__ == "__main__":
    main()
