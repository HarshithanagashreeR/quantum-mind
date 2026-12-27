"""Small, dependency-free statevector simulator plus two quantum classifiers.

* `VQC`            - variational quantum classifier (angle encoding + shallow ansatz, local
                     observable, trained with the parameter-shift rule). With `reupload=True`
                     it becomes a data re-uploading quantum neural network.
* `QuantumKernelSVM` - quantum-kernel SVM (QSVM) with fidelity kernel |<phi(x)|phi(y)>|^2.

Both are scikit-learn compatible, expect inputs scaled to roughly [0, pi] (see `models.py`) and
follow the design advice from the review: few qubits, local measurements, optional entanglement
so that it can be ablated. The simulator is exact (noiseless); to use PennyLane/Qiskit or real
hardware, replace `_circuit_expval` / `_states` with the corresponding device calls.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _ry(theta):
    theta = np.atleast_1d(theta).astype(float)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    g = np.zeros((len(theta), 2, 2), dtype=complex)
    g[:, 0, 0], g[:, 0, 1], g[:, 1, 0], g[:, 1, 1] = c, -s, s, c
    return g


def _rz(theta):
    theta = np.atleast_1d(theta).astype(float)
    g = np.zeros((len(theta), 2, 2), dtype=complex)
    g[:, 0, 0], g[:, 1, 1] = np.exp(-0.5j * theta), np.exp(0.5j * theta)
    return g


def _apply(state, gate, q, n):
    """Apply a single-qubit gate (shape (2,2) or (B,2,2)) to qubit q (qubit 0 = most significant)."""
    B = state.shape[0]
    s = state.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
    if gate.ndim == 2:
        s = np.einsum("ij,bajc->baic", gate, s)
    else:
        s = np.einsum("bij,bajc->baic", gate, s)
    return s.reshape(B, 2 ** n)


def _pairs(n):
    return [(0, 1)] if n == 2 else [(i, (i + 1) % n) for i in range(n)] if n > 2 else []


def _zbits(n):
    idx = np.arange(2 ** n)
    return np.array([1 - 2 * ((idx >> (n - 1 - q)) & 1) for q in range(n)])  # (n, 2^n) of +-1


def _cz_ring(state, n):
    z = _zbits(n)
    sign = np.ones(2 ** n)
    for i, j in _pairs(n):
        sign = sign * np.where((z[i] == -1) & (z[j] == -1), -1.0, 1.0)
    return state * sign


def _zz_phase(state, angles, n):
    """exp(-i * angle_ij * Z_i Z_j) for ring pairs; angles: (B, n_pairs)."""
    z = _zbits(n)
    for k, (i, j) in enumerate(_pairs(n)):
        state = state * np.exp(-1j * angles[:, k][:, None] * (z[i] * z[j])[None, :])
    return state


def _zero_state(B, n):
    s = np.zeros((B, 2 ** n), dtype=complex)
    s[:, 0] = 1.0
    return s


# ----------------------------------------------------------------------------- VQC / QNN
class VQC(BaseEstimator, ClassifierMixin):
    def __init__(self, n_qubits=4, layers=2, entangle=True, reupload=False, steps=80, lr=0.1,
                 batch_size=64, scale=4.0, random_state=0):
        self.n_qubits, self.layers, self.entangle, self.reupload = n_qubits, layers, entangle, reupload
        self.steps, self.lr, self.batch_size, self.scale, self.random_state = (
            steps, lr, batch_size, scale, random_state)

    # circuit ------------------------------------------------------------------------
    def _expval(self, X, theta):
        n, B = self.n_qubits, len(X)
        theta = theta.reshape(self.layers, n, 2)
        s = _zero_state(B, n)
        for l in range(self.layers):
            if l == 0 or self.reupload:
                for q in range(n):
                    s = _apply(s, _ry(X[:, q]), q, n)
            for q in range(n):
                s = _apply(s, _ry(np.full(B, theta[l, q, 0])), q, n)
                s = _apply(s, _rz(np.full(B, theta[l, q, 1])), q, n)
            if self.entangle:
                s = _cz_ring(s, n)
        prob = np.abs(s) ** 2
        return (prob @ _zbits(n).T).mean(axis=1)  # mean of local <Z_q>, in [-1, 1]

    def _grad_expval(self, X, theta):
        """Parameter-shift rule: d<O>/dtheta_k = (f(+pi/2) - f(-pi/2)) / 2."""
        G = np.zeros((len(X), len(theta)))
        for k in range(len(theta)):
            e = np.zeros_like(theta)
            e[k] = np.pi / 2
            G[:, k] = 0.5 * (self._expval(X, theta + e) - self._expval(X, theta - e))
        return G

    # sklearn API --------------------------------------------------------------------
    def fit(self, X, y, sample_weight=None, init=None, steps=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, float)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)
        n_par = self.layers * self.n_qubits * 2
        theta = rng.uniform(-0.1, 0.1, n_par) if init is None else init[0].copy()
        bias = 0.0 if init is None else float(init[1])
        m, v, mb, vb = np.zeros(n_par), np.zeros(n_par), 0.0, 0.0
        p_sel = w / w.sum()
        best_loss, best_state, stale = np.inf, None, 0
        patience = 12
        for t in range(1, (steps or self.steps) + 1):
            idx = rng.choice(len(X), size=min(self.batch_size, len(X)), replace=False, p=p_sel) \
                if len(X) > self.batch_size else np.arange(len(X))
            xb, yb = X[idx], y[idx]
            ez = self._expval(xb, theta)
            p = 1 / (1 + np.exp(-(self.scale * ez + bias)))
            err = p - yb  # dBCE/dlogit
            g = (err[:, None] * self.scale * self._grad_expval(xb, theta)).mean(axis=0)
            gb = err.mean()
            for arr, grad, mom, var in ((theta, g, m, v),):
                mom[:] = 0.9 * mom + 0.1 * grad
                var[:] = 0.999 * var + 0.001 * grad ** 2
                arr -= self.lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.999 ** t)) + 1e-8)
            mb, vb = 0.9 * mb + 0.1 * gb, 0.999 * vb + 0.001 * gb ** 2
            bias -= self.lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
            if t % 4 == 0:
                ez = self._expval(X, theta)
                z = self.scale * ez + bias
                loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
                if loss < best_loss - 1e-4:
                    best_loss, best_state, stale = loss, (theta.copy(), float(bias)), 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
        if best_state is not None:
            theta, bias = best_state
        self.theta_, self.bias_ = theta, bias
        return self

    def predict_proba(self, X):
        z = self.scale * self._expval(np.asarray(X, float), self.theta_) + self.bias_
        p1 = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def finetune(self, X, y, sample_weight=None, steps=30):
        """Continue training from current parameters (used for few-shot personalization)."""
        return self.fit(X, y, sample_weight=sample_weight, init=(self.theta_, self.bias_), steps=steps)


# ----------------------------------------------------------------------------- quantum kernel
class QuantumKernelSVM(BaseEstimator, ClassifierMixin):
    """feature_map='product': one RY(gamma*x) per qubit (no entanglement -> classically trivial).
       feature_map='zz'     : H, then `reps` x [RZ(gamma*x_i) ; ZZ(gamma^2 (pi-x_i)(pi-x_j))] on a ring."""

    def __init__(self, n_qubits=4, feature_map="zz", reps=2, gamma=1.0, C=1.0):
        self.n_qubits, self.feature_map, self.reps, self.gamma, self.C = (
            n_qubits, feature_map, reps, gamma, C)
        self._kernel_cache = {}

    def _states(self, X):
        X = np.asarray(X, float) * self.gamma
        n, B = self.n_qubits, len(X)
        s = _zero_state(B, n)
        if self.feature_map == "product":
            for q in range(n):
                s = _apply(s, _ry(X[:, q]), q, n)
            return s
        for q in range(n):
            s = _apply(s, _H, q, n)
        pairs = _pairs(n)
        for _ in range(self.reps):
            for q in range(n):
                s = _apply(s, _rz(X[:, q]), q, n)
            ang = np.column_stack([(np.pi - X[:, i]) * (np.pi - X[:, j]) for i, j in pairs])
            s = _zz_phase(s, ang, n)
        return s

    def kernel(self, A, B):
        ak = (np.asarray(A).tobytes(), self.feature_map, self.reps, self.gamma)
        bk = (np.asarray(B).tobytes(), self.feature_map, self.reps, self.gamma)
        key = (ak, bk)
        if key in self._kernel_cache:
            return self._kernel_cache[key]
        K = np.abs(self._states(A).conj() @ self._states(B).T) ** 2
        self._kernel_cache[key] = K
        return K

    def fit(self, X, y, sample_weight=None):
        self.X_ = np.asarray(X, float)
        self.classes_ = np.array([0, 1])
        self.svc_ = SVC(kernel="precomputed", C=self.C, probability=True, random_state=0)
        self.svc_.fit(self.kernel(self.X_, self.X_), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.svc_.predict_proba(self.kernel(X, self.X_))

    def predict(self, X):
        return self.svc_.predict(self.kernel(X, self.X_))
