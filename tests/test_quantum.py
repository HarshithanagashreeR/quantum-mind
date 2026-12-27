import numpy as np
from quantummind.quantum import VQC, QuantumKernelSVM, _zero_state, _apply, _ry, _cz_ring
from quantummind.calibration import ProbabilityCalibrator


def test_state_stays_normalised():
    s = _zero_state(5, 4)
    for q in range(4):
        s = _apply(s, _ry(np.random.rand(5)), q, 4)
    s = _cz_ring(s, 4)
    assert np.allclose(np.linalg.norm(s, axis=1), 1.0)


def test_kernel_is_valid():
    X = np.random.default_rng(0).uniform(0, np.pi, (12, 4))
    for fm in ("product", "zz"):
        K = QuantumKernelSVM(feature_map=fm).kernel(X, X)
        assert np.allclose(np.diag(K), 1.0) and np.allclose(K, K.T)
        assert np.linalg.eigvalsh(K).min() > -1e-9  # positive semi-definite


def test_parameter_shift_matches_finite_difference():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (6, 4))
    for reup in (False, True):
        m = VQC(layers=2, reupload=reup)
        th = rng.normal(size=16)
        g = m._grad_expval(X, th)
        for k in (0, 5, 11):
            e = np.zeros(16); e[k] = 1e-5
            fd = (m._expval(X, th + e) - m._expval(X, th - e)) / 2e-5
            assert np.allclose(g[:, k], fd, atol=1e-6)


def test_vqc_learns_separable_problem():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, np.pi, (200, 4))
    y = (X[:, 0] > np.pi / 2).astype(int)
    m = VQC(steps=60, lr=0.15).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.8


def test_platt_calibration_preserves_probability_shape():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 100)
    raw = np.clip(rng.beta(2, 2, 100), 1e-6, 1 - 1e-6)
    calibrated = ProbabilityCalibrator("platt").fit(y, raw).transform(raw)
    assert calibrated.shape == raw.shape
    assert np.all((calibrated >= 0) & (calibrated <= 1))
