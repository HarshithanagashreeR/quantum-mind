"""Post-hoc probability calibration fitted only on held-out validation subjects."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    def __init__(self, method="platt"):
        self.method = method
        self.temperature = 1.0
        self.platt = None

    def fit(self, y, p):
        y = np.asarray(y, float)
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        if self.method == "temperature":
            logits = np.log(p / (1 - p))

            def objective(T):
                z = logits / max(float(T), 1e-3)
                return float(np.mean(np.logaddexp(0, z) - y * z))

            result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
            self.temperature = float(result.x)
        else:
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            self.platt = LogisticRegression(solver="lbfgs").fit(logits, y.astype(int))
        return self

    def transform(self, p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        if self.method == "temperature":
            logits = np.log(p / (1 - p)) / max(self.temperature, 1e-3)
            return 1 / (1 + np.exp(-logits))
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        return self.platt.predict_proba(logits)[:, 1]
