"""Model zoo: classical baselines, a PCA-matched classical baseline and quantum models."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from .quantum import VQC, QuantumKernelSVM

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def _quantum_front(n_qubits):
    return [("scale", StandardScaler()), ("pca", PCA(n_qubits, random_state=0)),
            ("angles", MinMaxScaler((0, np.pi)))]


def _tuned_svm(seed):
    grid = {"C": [0.5, 1, 4], "gamma": ["scale", 0.03, 0.1]}
    return GridSearchCV(SVC(probability=True, random_state=seed), grid,
                        cv=StratifiedKFold(3), scoring="balanced_accuracy")


def _tuned_qsvm(n_qubits, fmap):
    grid = {"gamma": [0.25, 0.5, 1.0], "C": [0.5, 1, 4], "reps": [1, 2]}
    return GridSearchCV(QuantumKernelSVM(n_qubits, fmap), grid,
                        cv=StratifiedKFold(3), scoring="balanced_accuracy")


def make_models(n_qubits=4, vqc_steps=80, seed=0):
    m = {
        "SVM-RBF": lambda: Pipeline([("scale", StandardScaler()), ("clf", _tuned_svm(seed))]),
        "SVM-RBF (PCA-matched)": lambda: Pipeline([("scale", StandardScaler()),
                                                   ("pca", PCA(n_qubits, random_state=0)),
                                                   ("clf", _tuned_svm(seed))]),
        "Random Forest": lambda: Pipeline([("clf", RandomForestClassifier(200, random_state=seed))]),
        "MLP (deep baseline)": lambda: Pipeline([("scale", StandardScaler()),
                                                 ("clf", MLPClassifier((32, 16), max_iter=500,
                                                                       early_stopping=True, random_state=seed))]),
        "QSVM (ZZ map)": lambda: Pipeline(_quantum_front(n_qubits) + [("clf", _tuned_qsvm(n_qubits, "zz"))]),
        "QSVM (product map)": lambda: Pipeline(_quantum_front(n_qubits) + [("clf", _tuned_qsvm(n_qubits, "product"))]),
        "VQC": lambda: Pipeline(_quantum_front(n_qubits) + [("clf", VQC(n_qubits, steps=vqc_steps,
                                                                     random_state=seed))]),
        "VQC (no entanglement)": lambda: Pipeline(_quantum_front(n_qubits) + [
            ("clf", VQC(n_qubits, entangle=False, steps=vqc_steps, random_state=seed))]),
        "QNN (re-uploading)": lambda: Pipeline(_quantum_front(n_qubits) + [
            ("clf", VQC(n_qubits, reupload=True, steps=vqc_steps, random_state=seed))]),
    }
    if XGBClassifier is not None:
        m["XGBoost"] = lambda: Pipeline([("clf", XGBClassifier(n_estimators=150, max_depth=3,
                                                              learning_rate=0.1, eval_metric="logloss",
                                                              random_state=seed))])
    return m
