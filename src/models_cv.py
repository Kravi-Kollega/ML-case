from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.special import softmax

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, QuantileTransformer, label_binarize
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")


class FocusedGeomFeatures(BaseEstimator, TransformerMixin):
    """Компактные построчные инварианты + точечные взаимодействия f1, f10, f11."""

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
    """Байесовский классификатор на смесях гауссиан по каждому классу."""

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


def softened_class_weights(y: np.ndarray, power: float = 0.0, max_ratio: float = 4.0) -> dict[int, float]:
    """Мягкая балансировка весов классов; power=0.0 оставляет единичные веса."""
    n_classes = int(np.max(y)) + 1
    if power <= 0.0:
        return {int(i): 1.0 for i in range(n_classes)}

    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    raw_w = (counts.sum() / (n_classes * counts)) ** power
    norm_w = raw_w / np.min(raw_w)
    clipped_w = np.clip(norm_w, 1.0, max_ratio)
    return {int(i): float(w) for i, w in enumerate(clipped_w)}


def report_k3_k7_feature_signal(X: np.ndarray, y_enc: np.ndarray, feat_cols: list[str], idx_k3: int, idx_k7: int, top_k: int = 6) -> None:
    """Показывает признаки с наибольшим разделяющим сигналом между K3 и K7."""
    mask = np.isin(y_enc, [idx_k3, idx_k7])
    X_sub = X[mask]
    y_bin = (y_enc[mask] == idx_k7).astype(int)

    imp = SimpleImputer(strategy="median").fit_transform(X_sub)
    scores = []
    for j, col in enumerate(feat_cols):
        vals = imp[:, j]
        if np.std(vals) < 1e-12:
            continue
        auc = roc_auc_score(y_bin, vals)
        # Берем отклонение от случайного 0.5, чтобы учитывать оба направления знака
        signal = max(auc, 1.0 - auc)
        direction = f"> {col}" if auc >= 0.5 else f"< {col}"
        scores.append((signal, auc, col, direction))

    scores.sort(key=lambda item: item[0], reverse=True)
    print(f"\n=== TOP-{min(top_k, len(scores))} FEATURES FOR K3 vs K7 SEPARATION ===")
    for _, auc, col, direction in scores[:top_k]:
        print(f"  {col:<5} | ROC-AUC (K7 vs K3): {auc:.4f} | direction: {direction}")


def report_per_class_diagnostics(y_true: np.ndarray, oof_proba: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> None:
    """Выводит per-class F1 и PR AUC для каждого класса K1..K7."""
    n_cls = len(classes)
    y_bin = label_binarize(y_true, classes=np.arange(n_cls))
    per_f1 = f1_score(y_true, y_pred, average=None, labels=np.arange(n_cls), zero_division=0)

    print("\n=== PER-CLASS DIAGNOSTICS (F1 & PR AUC) ===")
    for idx, cls in enumerate(classes):
        sup = int(np.sum(y_true == idx))
        pr_auc = average_precision_score(y_bin[:, idx], oof_proba[:, idx])
        print(f"  {cls:<4} | support: {sup:4d} | F1: {per_f1[idx]:.4f} | PR AUC: {pr_auc:.4f}")


def eval_proba_model(
    name: str, pipe, X: np.ndarray, y_enc: np.ndarray, splits, idx_k3: int, idx_k7: int
) -> np.ndarray:
    oof_proba = np.zeros((len(y_enc), 7), dtype=float)
    for tr_idx, va_idx in splits:
        m = clone(pipe)
        m.fit(X[tr_idx], y_enc[tr_idx])
        oof_proba[va_idx] = m.predict_proba(X[va_idx])

    macro_f1 = f1_score(y_enc, np.argmax(oof_proba, axis=1), average="macro")
    mask_37 = np.isin(y_enc, [idx_k3, idx_k7])
    q7 = oof_proba[mask_37, idx_k7] / np.clip(
        oof_proba[mask_37, idx_k3] + oof_proba[mask_37, idx_k7], 1e-12, None
    )
    auc_37 = roc_auc_score((y_enc[mask_37] == idx_k7).astype(int), q7)
    print(f"{name:<42} | K3v7 AUC: {auc_37:.5f} | 7-cls Macro-F1: {macro_f1:.5f}")
    return oof_proba


def blend_probas(probas: list[np.ndarray] | np.ndarray, weights: np.ndarray, mode: str = "linear") -> np.ndarray:
    arr = np.asarray(probas, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    if mode == "geom":
        clipped = np.clip(arr, 1e-12, 1.0)
        log_blend = np.tensordot(w, np.log(clipped), axes=(0, 0))
        return softmax(log_blend, axis=1)
    return np.tensordot(w, arr, axes=(0, 0))


def fit_model_weights(
    oof_list: list[np.ndarray], y_true: np.ndarray, mode: str = "linear", n_trials: int = 1600
) -> np.ndarray:
    """Подбор весов моделей в бленде строго внутри train-фолдов."""
    rng = np.random.default_rng(42)
    n_models = len(oof_list)
    best_w = np.ones(n_models, dtype=float) / n_models
    best_score = f1_score(y_true, np.argmax(blend_probas(oof_list, best_w, mode=mode), axis=1), average="macro")

    for _ in range(n_trials):
        w = rng.dirichlet(np.ones(n_models))
        blended = blend_probas(oof_list, w, mode=mode)
        score = f1_score(y_true, np.argmax(blended, axis=1), average="macro")
        if score > best_score:
            best_score = score
            best_w = w
    return best_w


def fit_class_multipliers(proba: np.ndarray, y_true: np.ndarray, n_passes: int = 4) -> np.ndarray:
    """Покоординатный подбор множителей классов под Macro-F1 внутри train-фолдов."""
    n_classes = proba.shape[1]
    w = np.ones(n_classes, dtype=float)
    best_score = f1_score(y_true, np.argmax(proba, axis=1), average="macro")
    grid = np.linspace(0.65, 1.75, 56)

    for _ in range(n_passes):
        for c in range(n_classes):
            best_val = w[c]
            for val in grid:
                w_cand = w.copy()
                w_cand[c] = val
                score = f1_score(y_true, np.argmax(proba * w_cand[None, :], axis=1), average="macro")
                if score > best_score:
                    best_score = score
                    best_val = val
            w[c] = best_val
    return w / np.mean(w)


def build_submission(
    models: dict,
    X_train: np.ndarray,
    y_train_enc: np.ndarray,
    model_weights: np.ndarray,
    class_multipliers: np.ndarray | None,
    classes: np.ndarray,
    data_dir: Path,
    blend_mode: str = "linear",
) -> None:
    test_path = data_dir / "test.csv"
    if not test_path.exists():
        print("\n[INFO] data/test.csv не найден — сабмит не генерировался.")
        return

    test_df = pd.read_csv(test_path)
    feat_cols = [f"f{i}" for i in range(1, 13)]
    X_test = test_df[feat_cols].to_numpy(dtype=float)

    test_probas = []
    for pipe in models.values():
        m = clone(pipe)
        m.fit(X_train, y_train_enc)
        test_probas.append(m.predict_proba(X_test))

    blended_test = blend_probas(test_probas, model_weights, mode=blend_mode)
    if class_multipliers is not None:
        blended_test = blended_test * class_multipliers[None, :]

    pred_idx = np.argmax(blended_test, axis=1)
    pred_labels = classes[pred_idx]

    out_path = Path("submission.csv")
    sub = pd.DataFrame(pred_labels)
    sub.to_csv(out_path, index=False, header=False)
    print(f"[OK] Сохранён {out_path}: {len(sub)} строк, 1 колонка, без заголовка.")


def main() -> None:
    data_dir = Path("data")
    train = pd.read_csv(data_dir / "train.csv")
    feat_cols = [f"f{i}" for i in range(1, 13)]
    X_np = train[feat_cols].to_numpy(dtype=float)

    le = LabelEncoder()
    y_enc = le.fit_transform(train["label"].to_numpy())
    idx_k3 = int(np.where(le.classes_ == "K3")[0][0])
    idx_k7 = int(np.where(le.classes_ == "K7")[0][0])

    report_k3_k7_feature_signal(X_np, y_enc, feat_cols, idx_k3, idx_k7, top_k=6)

    # При равных размерах классов (~700 строк на класс) power=0.0 часто чище;
    # при необходимости можно задать power=0.25..0.35.
    soft_w = softened_class_weights(y_enc, power=0.0, max_ratio=4.0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(X_np, y_enc))

    prep_qt = lambda: [
        IterativeImputer(random_state=42),
        QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42),
    ]

    use_calibration = False
    wrap_cal = lambda est: CalibratedClassifierCV(est, method="sigmoid", cv=3) if use_calibration else est

    models = {
        "RF raw median": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=400, class_weight=soft_w, random_state=42, n_jobs=-1),
        ),
        "RF + FocusedGeom": make_pipeline(
            IterativeImputer(random_state=42),
            FocusedGeomFeatures(n_pca=5),
            RandomForestClassifier(n_estimators=400, max_features="sqrt", class_weight=soft_w, random_state=42, n_jobs=-1),
        ),
        "LGBM + FocusedGeom": make_pipeline(
            IterativeImputer(random_state=42),
            FocusedGeomFeatures(n_pca=5),
            LGBMClassifier(
                n_estimators=450,
                learning_rate=0.03,
                num_leaves=31,
                colsample_bytree=0.6,
                subsample=0.8,
                subsample_freq=1,
                class_weight=soft_w,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
        "RBF-SVM + QuantileNorm": make_pipeline(
            *prep_qt(),
            wrap_cal(SVC(kernel="rbf", C=3.0, gamma="scale", class_weight=soft_w, probability=True, random_state=42)),
        ),
        "MLP + QuantileNorm": make_pipeline(
            *prep_qt(),
            wrap_cal(MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, early_stopping=True, max_iter=300, random_state=42)),
        ),
        "ClassGMM M=2 + QuantileNorm": make_pipeline(
            *prep_qt(),
            ClassConditionalGMM(n_components=2, reg_covar=1e-3, random_state=42),
        ),
        "QDA + QuantileNorm": make_pipeline(
            *prep_qt(),
            wrap_cal(QuadraticDiscriminantAnalysis(reg_param=0.05)),
        ),
    }

    print("\n=== 1. INDIVIDUAL 5-FOLD OOF MODELS ===")
    oof_dict = {name: eval_proba_model(name, pipe, X_np, y_enc, splits, idx_k3, idx_k7) for name, pipe in models.items()}
    model_names = list(oof_dict.keys())
    oof_list = [oof_dict[k] for k in model_names]

    equal_blend = blend_probas(oof_list, np.ones(len(oof_list)), mode="linear")
    equal_f1 = f1_score(y_enc, np.argmax(equal_blend, axis=1), average="macro")
    print(f"\n{'Equal Blend (7 models)':<42} | 7-cls Macro-F1: {equal_f1:.5f}")

    best_score = -1.0
    best_config = None

    for mode in ("linear", "geom"):
        oof_w_blend = np.zeros_like(equal_blend)
        oof_mult_pred = np.empty(len(y_enc), dtype=int)
        fold_mw = []
        fold_cw = []

        for tr_idx, va_idx in splits:
            tr_list = [p[tr_idx] for p in oof_list]
            va_list = [p[va_idx] for p in oof_list]

            mw = fit_model_weights(tr_list, y_enc[tr_idx], mode=mode)
            fold_mw.append(mw)

            tr_blend = blend_probas(tr_list, mw, mode=mode)
            va_blend = blend_probas(va_list, mw, mode=mode)
            oof_w_blend[va_idx] = va_blend

            cw = fit_class_multipliers(tr_blend, y_enc[tr_idx])
            fold_cw.append(cw)
            oof_mult_pred[va_idx] = np.argmax(va_blend * cw[None, :], axis=1)

        oof_base_pred = np.argmax(oof_w_blend, axis=1)
        w_f1 = f1_score(y_enc, oof_base_pred, average="macro")
        mult_f1 = f1_score(y_enc, oof_mult_pred, average="macro")
        print(f"{f'Nested {mode.upper()} Blend':<42} | 7-cls Macro-F1: {w_f1:.5f}")
        print(f"{f'Nested {mode.upper()} + Class Mult':<42} | 7-cls Macro-F1: {mult_f1:.5f}")

        if mult_f1 >= w_f1 and mult_f1 > best_score:
            best_score = mult_f1
            best_config = (mode, True, oof_w_blend, oof_mult_pred, np.mean(fold_mw, axis=0), np.mean(fold_cw, axis=0))
        elif w_f1 > best_score:
            best_score = w_f1
            best_config = (mode, False, oof_w_blend, oof_base_pred, np.mean(fold_mw, axis=0), None)

    best_mode, use_mult, best_oof_blend, best_oof_pred, mean_mw, mean_cw = best_config
    mult_tag = " + Class Mult" if use_mult else " (no mult)"
    print(f"\n>>> Лучший вариант на nested CV: {best_mode.upper()}{mult_tag} (Macro-F1: {best_score:.5f})")

    print("\n=== 2. LEARNED WEIGHTS ===")
    print("Model weights:", {k: round(float(v), 3) for k, v in zip(model_names, mean_mw)})
    if use_mult and mean_cw is not None:
        print("Class mults  :", {k: round(float(v), 3) for k, v in zip(le.classes_, mean_cw)})

    report_per_class_diagnostics(y_enc, best_oof_blend, best_oof_pred, le.classes_)
    build_submission(
        models,
        X_np,
        y_enc,
        mean_mw,
        mean_cw if use_mult else None,
        le.classes_,
        data_dir,
        blend_mode=best_mode,
    )


if __name__ == "__main__":
    main()