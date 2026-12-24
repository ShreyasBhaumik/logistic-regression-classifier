# Logistic Regression Classifier

A binary logistic regression classifier implemented from scratch using Python and NumPy. It demonstrates probabilistic classification, maximum likelihood, binary cross-entropy, and batch gradient descent without using a machine-learning estimator library.

## Features
- Numerically stable sigmoid function
- Binary cross-entropy loss
- Batch gradient descent
- Optional L2 regularisation
- Feature standardisation
- Probability prediction and configurable decision threshold
- Accuracy, precision, recall, F1-score, and confusion matrix
- Finite-difference gradient-check test
- Reproducible synthetic-data example

## Structure
```text
logistic-regression-classifier/
├── .github/workflows/ci.yml
├── examples/train_demo.py
├── src/logistic_regression/
│   ├── __init__.py
│   ├── model.py
│   ├── preprocessing.py
│   └── metrics.py
├── tests/
│   ├── test_model.py
│   └── test_metrics.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## Mathematical model
The linear score is `z = Xw + b`. The sigmoid maps it to a probability:
`p = 1 / (1 + exp(-z))`.

The binary cross-entropy objective is
`J = -mean(y log(p) + (1-y) log(1-p))`.

For L2-regularised batch gradient descent:
`dw = X.T @ (p-y) / m + lambda*w`
and `db = mean(p-y)`.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Install:
```bash
pip install -e ".[dev]"
```

Run example:
```bash
python examples/train_demo.py
```

Run tests:
```bash
python -m pytest
```

## Basic usage
```python
import numpy as np
from logistic_regression import LogisticRegression, StandardScaler

X = np.array([[1., 2.], [2., 1.], [3., 4.], [4., 3.]])
y = np.array([0, 0, 1, 1])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LogisticRegression(learning_rate=0.1, n_iterations=2000)
model.fit(X_scaled, y)

print(model.predict_proba(X_scaled))
print(model.predict(X_scaled))
```

Labels must be binary (0 and 1). Standardise using training-set statistics only. This is an educational implementation, not a validated production replacement for established ML libraries.

## Extensions
Try stochastic/mini-batch gradient descent, L1 regularisation, multiclass softmax regression, ROC-AUC, and model persistence.
