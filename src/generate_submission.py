from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
EPS = 1e-6


class FocusedGeomFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, n_pca: int = 5):
        self.n_pca = n_pca

    def fit(self, X, y=None):
        n_comp = min(self.n_pca, X.shape[1], max(1, X.shape[0] - 1))
        self.pca_ = PCA(n_components=n_comp, random_state=42).fit(X)
        return self

    def transform(self, X):
        norm2 = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        unit = X / norm2
        row_mean = np.mean(X, axis=1, keepdims=True)
        row_std = np.std(X, axis=1, keepdims=True) + 1e-8
        row_z = (X - row_mean) / row_std
        diffs = np.diff(X, axis=1)
        pca_feats = self.pca_.transform(X)

        parts = [X, unit, row_z, norm2, row_mean, row_std, diffs, pca_feats]
        if X.shape[1] >= 11:
            f1 = X[:, [0]]
            f10 = X[:, [9]]
            f11 = X[:, [10]]
            parts.extend([
                f10 - f11,
                f10 + f11,
                f10 * f11,
                f10**2 + f11**2,
                f1 * f10,
                f1 * f11,
            ])
        return np.hstack(parts)


class ClassConditionalGMM(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components: int = 2, reg_covar: float = 1e-3, random_state: int = 42):
        self.n_components = n_components
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.gmms_ = []
        self.log_priors_ = []
        for c in self.classes_:
            Xc = X[y == c]
            n_comp = min(self.n_components, max(1, len(Xc) // 20))
            gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="full",
                reg_covar=self.reg_covar,
                n_init=2,
                random_state=self.random_state,
            ).fit(Xc)
            self.gmms_.append(gmm)
            self.log_priors_.append(np.log(len(Xc) / len(y)))
        return self

    def predict_proba(self, X):
        scores = np.column_stack([
            gmm.score_samples(X) + lp for gmm, lp in zip(self.gmms_, self.log_priors_)
        ])
        return softmax(scores, axis=1)


def qn():
    return QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)


def get_models():
    models = {
        "rf_geom": make_pipeline(
            IterativeImputer(random_state=42),
            FocusedGeomFeatures(n_pca=5),
            RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=-1, random_state=42),
        ),
        "svm": make_pipeline(
            IterativeImputer(random_state=42),
            qn(),
            SVC(C=3.0, probability=True, random_state=42),
        ),
        "mlp": make_pipeline(
            IterativeImputer(random_state=42),
            qn(),
            MLPClassifier((128, 64), alpha=0.05, max_iter=300, early_stopping=True, random_state=42),
        ),
        "gmm": make_pipeline(
            IterativeImputer(random_state=42),
            qn(),
            ClassConditionalGMM(n_components=2, reg_covar=1e-3, random_state=42),
        ),
        "qda": make_pipeline(
            IterativeImputer(random_state=42),
            qn(),
            QDA(reg_param=0.05),
        ),
    }
    try:
        from lightgbm import LGBMClassifier

        models["lgbm_geom"] = make_pipeline(
            IterativeImputer(random_state=42),
            FocusedGeomFeatures(n_pca=5),
            LGBMClassifier(
                n_estimators=450,
                learning_rate=0.03,
                num_leaves=31,
                colsample_bytree=0.6,
                subsample=0.8,
                subsample_freq=1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
        )
    except ImportError:
        pass
    return models


def geo_blend(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    # P shape: (n_samples, n_models, n_classes)
    clipped = np.clip(P, EPS, 1.0)
    w_norm = w / np.sum(w)
    logits = np.tensordot(w_norm, np.log(clipped), axes=(0, 1))
    return softmax(logits, axis=1)


def fit_weights(P_oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    M = P_oof.shape[1]

    def loss(w):
        probs = geo_blend(P_oof, w)
        nll = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        reg = 1e-3 * np.sum((w - 1.0 / M) ** 2)
        return nll + reg

    res = minimize(loss, np.full(M, 1.0 / M), bounds=[(0.0, 3.0)] * M, method="L-BFGS-B")
    return res.x


def fit_bias(probs: np.ndarray, y: np.ndarray, n_boot: int = 15, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    K = probs.shape[1]
    log_p = np.log(np.clip(probs, EPS, 1.0))
    grid = np.linspace(-0.8, 0.8, 33)
    biases = []

    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        Lb, yb = log_p[idx], y[idx]
        b = np.zeros(K)

        def macro_f1_with_bias(bb):
            pred = np.argmax(Lb + bb, axis=1)
            return f1_score(yb, pred, average="macro", zero_division=0)

        for _ in range(2):
            for k in range(K):
                best_val = (-1.0, -999.0, 0.0)
                for g in grid:
                    cand = b.copy()
                    cand[k] = g
                    sc = macro_f1_with_bias(cand)
                    key = (sc, -abs(g), g)
                    if key > best_val:
                        best_val = key
                b[k] = best_val[2]
        biases.append(b - np.mean(b))

    return np.mean(biases, axis=0)


def main() -> None:
    data_dir = Path("data")
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    feat_cols = [f"f{i}" for i in range(1, 13)]
    X_train = train_df[feat_cols].to_numpy(dtype=float)
    X_test = test_df[feat_cols].to_numpy(dtype=float)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].to_numpy())
    classes = le.classes_
    n_classes = len(classes)

    idx_k3 = int(np.where(classes == "K3")[0][0])
    idx_k7 = int(np.where(classes == "K7")[0][0])

    models = get_models()
    model_names = list(models.keys())
    n_models = len(model_names)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_P = np.zeros((len(y_train), n_models, n_classes), dtype=float)

    for m_idx, name in enumerate(model_names):
        base_pipe = models[name]
        for tr_idx, va_idx in cv.split(X_train, y_train):
            est = clone(base_pipe)
            est.fit(X_train[tr_idx], y_train[tr_idx])
            oof_P[va_idx, m_idx, :] = est.predict_proba(X_train[va_idx])

        m_oof = oof_P[:, m_idx, :]
        m_f1 = f1_score(y_train, np.argmax(m_oof, axis=1), average="macro", zero_division=0)
        mask_37 = np.isin(y_train, [idx_k3, idx_k7])
        q7 = m_oof[mask_37, idx_k7] / np.clip(m_oof[mask_37, idx_k3] + m_oof[mask_37, idx_k7], 1e-12, None)
        auc_37 = roc_auc_score((y_train[mask_37] == idx_k7).astype(int), q7)
        print(f"{name:<12} | K3v7 AUC: {auc_37:.5f} | OOF Macro-F1: {m_f1:.5f}")

    weights = fit_weights(oof_P, y_train)
    blend_oof = geo_blend(oof_P, weights)
    bias = fit_bias(blend_oof, y_train)

    oof_pred_raw = np.argmax(blend_oof, axis=1)
    oof_pred_bias = np.argmax(np.log(np.clip(blend_oof, EPS, 1.0)) + bias, axis=1)

    f1_raw = f1_score(y_train, oof_pred_raw, average="macro", zero_division=0)
    f1_bias = f1_score(y_train, oof_pred_bias, average="macro", zero_division=0)
    print(f"\nGeo Blend OOF Macro-F1 (no bias) : {f1_raw:.5f}")
    print(f"Geo Blend OOF Macro-F1 (+bias)   : {f1_bias:.5f}")

    # Финальное обучение всех моделей на полном train и предсказание на test
    test_P = np.zeros((len(X_test), n_models, n_classes), dtype=float)
    for m_idx, name in enumerate(model_names):
        est = clone(models[name])
        est.fit(X_train, y_train)
        test_P[:, m_idx, :] = est.predict_proba(X_test)

    test_blend = geo_blend(test_P, weights)
    use_bias = f1_bias >= f1_raw
    if use_bias:
        test_pred_idx = np.argmax(np.log(np.clip(test_blend, EPS, 1.0)) + bias, axis=1)
    else:
        test_pred_idx = np.argmax(test_blend, axis=1)

    pred_labels = classes[test_pred_idx]
    out_path = Path("submission.csv")
    pd.DataFrame(pred_labels).to_csv(out_path, index=False, header=False)

    print(f"\nSaved {out_path.resolve()}")
    print(f"Rows in test: {len(test_df)} | Rows in submission: {len(pred_labels)}")
    print("Predicted class counts:\n", pd.Series(pred_labels).value_counts().to_dict())


if __name__ == "__main__":
    main()  