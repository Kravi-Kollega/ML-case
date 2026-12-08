"""Быстрый бленд: 5-fold OOF, веса и bias с cross-fitting.
python fast_blend.py data/train.csv label [data/test.csv]
"""
import sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
warnings.filterwarnings("ignore", category=UserWarning)

FEATS = [f"f{i}" for i in range(1, 13)]
EPS = 1e-6

def geom(X):
    norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    f10, f11 = X[:, [9]], X[:, [10]]
    return np.hstack([X, X / norm, norm, X.mean(1, keepdims=True), X.std(1, keepdims=True),
                      np.diff(X, axis=1), f10 - f11, f10 * f11, f10**2 + f11**2])

def fit_predict(Xtr, ytr, Xte):
    imp = IterativeImputer(random_state=42).fit(Xtr)         # один раз на фолд
    A, B = imp.transform(Xtr), imp.transform(Xte)
    q = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=0).fit(A)
    Aq, Bq = q.transform(A), q.transform(B)
    out = [
        SVC(C=3, probability=True, random_state=42).fit(Aq, ytr).predict_proba(Bq),
        ExtraTreesClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=42)
            .fit(geom(A), ytr).predict_proba(geom(B)),
        MLPClassifier((128, 64), alpha=0.05, max_iter=300, early_stopping=True, random_state=42)
            .fit(Aq, ytr).predict_proba(Bq),
        QDA(reg_param=0.05).fit(Aq, ytr).predict_proba(Bq),
    ]
    try:
        from lightgbm import LGBMClassifier
        gb = LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15,
                            min_child_samples=30, colsample_bytree=0.8, reg_lambda=5,
                            n_jobs=-1, verbose=-1, random_state=42)
    except ImportError:
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03,
                                            max_leaf_nodes=15, random_state=42)
    out.append(gb.fit(Xtr, ytr).predict_proba(Xte))          # NaN как есть
    return np.clip(np.stack(out, 1), EPS, 1)

def geo(P, w):
    return softmax(np.einsum("nmk,m->nk", np.log(P), w), axis=1)

def fit_meta(P, y):
    M, K = P.shape[1], P.shape[2]
    nll = lambda w: -np.log(geo(P, w)[np.arange(len(y)), y] + 1e-12).mean()
    w = minimize(nll, np.full(M, 1 / M), bounds=[(0, 3)] * M, method="L-BFGS-B").x
    L, bias = np.log(geo(P, w) + EPS), np.zeros(K)
    for _ in range(2):
        for k in range(K):
            cand = []
            for g in np.linspace(-0.4, 0.4, 17):
                t = bias.copy(); t[k] = g
                cand.append((f1_score(y, (L + t).argmax(1), average="macro"), -abs(g), g))
            bias[k] = max(cand)[2]
    return w, bias

def predict(P, w, bias):
    return (np.log(geo(P, w) + EPS) + bias).argmax(1)

def main():
    t0 = time.time()
    df = pd.read_csv(sys.argv[1])
    X = df[FEATS].to_numpy(float)
    classes, y = np.unique(df[sys.argv[2]].astype(str), return_inverse=True)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=100).split(X, y))
    P = None
    for k, (tr, te) in enumerate(folds):
        p = fit_predict(X[tr], y[tr], X[te])
        if P is None:
            P = np.zeros((len(y),) + p.shape[1:])
        P[te] = p
        print(f"fold {k+1}/5, {time.time()-t0:.0f} c", flush=True)

    pred = np.zeros(len(y), int)
    for tr, te in folds:
        pred[te] = predict(P[te], *fit_meta(P[tr], y[tr]))
    np.savez_compressed("oof_fast.npz", P=P, y=y)
    print(classification_report(y, pred, target_names=classes, digits=3))
    print(f"OOF Macro-F1: {f1_score(y, pred, average='macro'):.5f}")

    if len(sys.argv) > 3:
        Xt = pd.read_csv(sys.argv[3])[FEATS].to_numpy(float)
        final = predict(fit_predict(X, y, Xt), *fit_meta(P, y))
        pd.DataFrame({"label": classes[final]}).to_csv("submission.csv", index=False)
        print("Сохранено: submission.csv")

if __name__ == "__main__":
    main()
