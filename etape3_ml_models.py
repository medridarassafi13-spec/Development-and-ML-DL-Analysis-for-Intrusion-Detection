#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 3 — Implémentation des modèles ML (NSL-KDD / KDDTrain+ & KDDTest+)
- Charge X_train/X_test prétraités (npz/npy) + y_train/y_test (npy)
- Entraîne plusieurs algorithmes
- Prédit sur KDDTest+
- Sauvegarde les métriques + modèles + (optionnel) matrices de confusion

Correctif ajouté:
- Résolution automatique du dossier "result etape 2" même si le script est lancé
  depuis un autre dossier que celui du fichier .py.
- Message d'erreur plus clair avec les chemins testés.

Usage (exemples) :
  python etape3_ml_models.py
  python etape3_ml_models.py --data_dir "result etape 2" --out_dir "result etape 3"
  python etape3_ml_models.py --data_dir "result etape 2" --out_dir "result etape 3" --quick
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Iterable
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
    Perceptron,
    RidgeClassifier,
)
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import BernoulliNB

# Guide simple:
# - trouver le dossier de donnees pretraitees (etape 2)
# - charger X_train/X_test et y_train/y_test
# - entrainer plusieurs modeles ML
# - evaluer chaque modele sur le test
# - sauvegarder metriques, modeles et matrices de confusion

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR
PARENT_DIR = os.path.dirname(SCRIPT_DIR)


def _try_import_scipy_sparse():
    try:
        from scipy import sparse  # type: ignore
        return sparse
    except Exception:
        return None


def _normalize_candidate(path: str) -> str:
    return os.path.normpath(os.path.abspath(path))


def _iter_candidate_dirs(user_path: Optional[str]) -> Iterable[str]:
    seen = set()

    raw_candidates = []
    if user_path:
        raw_candidates.extend([
            user_path,
            os.path.join(os.getcwd(), user_path),
            os.path.join(SCRIPT_DIR, user_path),
            os.path.join(PARENT_DIR, user_path),
        ])

    raw_candidates.extend([
        os.path.join(os.getcwd(), "result etape 2"),
        os.path.join(SCRIPT_DIR, "result etape 2"),
        os.path.join(PARENT_DIR, "result etape 2"),
        os.getcwd(),
        SCRIPT_DIR,
        PARENT_DIR,
    ])

    for cand in raw_candidates:
        norm = _normalize_candidate(cand)
        if norm not in seen:
            seen.add(norm)
            yield norm


def _has_expected_xy_files(data_dir: str) -> bool:
    x_train_npz = os.path.join(data_dir, "X_train.npz")
    x_test_npz = os.path.join(data_dir, "X_test.npz")
    x_train_npy = os.path.join(data_dir, "X_train.npy")
    x_test_npy = os.path.join(data_dir, "X_test.npy")
    y_train_npy = os.path.join(data_dir, "y_train.npy")
    y_test_npy = os.path.join(data_dir, "y_test.npy")

    has_x = (
        (os.path.exists(x_train_npz) and os.path.exists(x_test_npz))
        or (os.path.exists(x_train_npy) and os.path.exists(x_test_npy))
    )
    has_y = os.path.exists(y_train_npy) and os.path.exists(y_test_npy)
    return has_x and has_y


def resolve_data_dir(user_path: Optional[str]) -> str:
    tested = []
    for cand in _iter_candidate_dirs(user_path):
        tested.append(cand)
        if _has_expected_xy_files(cand):
            return cand

    tested_text = "\n - ".join(tested)
    raise FileNotFoundError(
        "Je n'ai pas trouvé les fichiers prétraités de l'étape 2.\n"
        "Il faut avoir dans un même dossier :\n"
        "- X_train.npz + X_test.npz  ou  X_train.npy + X_test.npy\n"
        "- y_train.npy\n"
        "- y_test.npy\n\n"
        f"Chemins testés :\n - {tested_text}"
    )


def resolve_out_dir(user_path: Optional[str]) -> str:
    if not user_path:
        return os.path.join(SCRIPT_DIR, "PFE/result_etape 3")

    if os.path.isabs(user_path):
        return user_path

    cwd_path = os.path.join(os.getcwd(), user_path)
    script_path = os.path.join(SCRIPT_DIR, user_path)

    if os.path.isdir(os.path.dirname(cwd_path)):
        return os.path.abspath(cwd_path)
    return os.path.abspath(script_path)


def load_xy(data_dir: str):
    """
    Charge:
      - X_train.npz (sparse) ou X_train.npy (dense)
      - X_test.npz  (sparse) ou X_test.npy  (dense)
      - y_train.npy, y_test.npy
    """
    sparse = _try_import_scipy_sparse()

    x_train_npz = os.path.join(data_dir, "X_train.npz")
    x_test_npz = os.path.join(data_dir, "X_test.npz")
    x_train_npy = os.path.join(data_dir, "X_train.npy")
    x_test_npy = os.path.join(data_dir, "X_test.npy")
    y_train_npy = os.path.join(data_dir, "y_train.npy")
    y_test_npy = os.path.join(data_dir, "y_test.npy")

    if not os.path.exists(y_train_npy) or not os.path.exists(y_test_npy):
        raise FileNotFoundError(
            "Je n'ai pas trouvé y_train.npy / y_test.npy dans : " + data_dir
        )

    if sparse is not None and os.path.exists(x_train_npz) and os.path.exists(x_test_npz):
        X_train = sparse.load_npz(x_train_npz).tocsr()
        X_test = sparse.load_npz(x_test_npz).tocsr()
    elif os.path.exists(x_train_npy) and os.path.exists(x_test_npy):
        X_train = np.load(x_train_npy)
        X_test = np.load(x_test_npy)
    else:
        raise FileNotFoundError(
            "Je n'ai pas trouvé X_train/X_test dans : "
            f"{data_dir}. Attendu: X_train.npz + X_test.npz "
            "(recommandé) ou X_train.npy + X_test.npy."
        )

    y_train = np.load(y_train_npy)
    y_test = np.load(y_test_npy)

    return X_train, y_train, X_test, y_test


@dataclass
class RunResult:
    model: str
    fit_seconds: float
    predict_seconds: float
    n_train: int
    n_test: int
    n_features: int

    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    mcc: float
    roc_auc: Optional[float]
    threshold: Optional[float]
    threshold_metric: Optional[str]
    val_threshold_score: Optional[float]
    pred_mode: str

    tn: int
    fp: int
    fn: int
    tp: int


def get_score_vector(model: BaseEstimator, X_test) -> Optional[np.ndarray]:
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            if proba is not None and proba.shape[1] >= 2:
                return proba[:, 1]
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X_test)
            return np.asarray(scores).ravel()
        except Exception:
            pass

    return None



def _metric_from_name(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "mcc":
        return float(matthews_corrcoef(y_true, y_pred))
    raise ValueError(f"Metric inconnue pour le tuning de seuil: {metric}")



def find_best_threshold(
    y_true: np.ndarray,
    scores: Optional[np.ndarray],
    metric: str = "f1",
) -> tuple[Optional[float], Optional[float]]:
    if scores is None:
        return None, None

    y_true = np.asarray(y_true).ravel()
    scores = np.asarray(scores).ravel()

    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None, None

    quantiles = np.linspace(0.01, 0.99, 99)
    candidates = np.unique(np.quantile(scores, quantiles))
    if candidates.size == 0:
        return None, None

    best_thr: Optional[float] = None
    best_score = -np.inf

    for thr in candidates:
        y_pred = (scores >= thr).astype(np.int64)
        s = _metric_from_name(y_true, y_pred, metric)
        if s > best_score:
            best_score = s
            best_thr = float(thr)

    if best_thr is None:
        return None, None

    return best_thr, float(best_score)



def predict_with_optional_threshold(
    model: BaseEstimator,
    X,
    threshold: Optional[float],
) -> tuple[np.ndarray, Optional[np.ndarray], str]:
    scores = get_score_vector(model, X)

    if threshold is not None and scores is not None:
        y_pred = (scores >= threshold).astype(np.int64)
        return y_pred, scores, "threshold"

    y_pred = model.predict(X)
    return np.asarray(y_pred).ravel(), scores, "predict"



def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



def maybe_plot_confusion_matrix(cm: np.ndarray, title: str, out_png: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Pred")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["normal(0)", "attack(1)"])
    ax.set_yticklabels(["normal(0)", "attack(1)"])

    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)



def train_eval_save(
    model_name: str,
    model: BaseEstimator,
    X_train,
    y_train: np.ndarray,
    X_test,
    y_test: np.ndarray,
    out_dir: str,
    save_model: bool = True,
    plot_cm: bool = True,
    tune_threshold: bool = True,
    val_size: float = 0.2,
    threshold_metric: str = "f1",
    random_state: int = 42,
) -> RunResult:
    best_threshold: Optional[float] = None
    val_threshold_score: Optional[float] = None

    if tune_threshold and 0.0 < val_size < 1.0:
        try:
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train,
                y_train,
                test_size=val_size,
                random_state=random_state,
                stratify=y_train,
            )
            threshold_model = clone(model)
            threshold_model.fit(X_fit, y_fit)
            val_scores = get_score_vector(threshold_model, X_val)
            best_threshold, val_threshold_score = find_best_threshold(
                y_true=y_val,
                scores=val_scores,
                metric=threshold_metric,
            )
        except ValueError:
            best_threshold, val_threshold_score = None, None

    t0 = time.time()
    model.fit(X_train, y_train)
    fit_s = time.time() - t0

    t1 = time.time()
    y_pred, scores, pred_mode = predict_with_optional_threshold(
        model=model,
        X=X_test,
        threshold=best_threshold,
    )
    pred_s = time.time() - t1

    acc = float(accuracy_score(y_test, y_pred))
    bacc = float(balanced_accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    if scores is not None:
        try:
            auc = float(roc_auc_score(y_test, scores))
        except ValueError:
            auc = None
    else:
        auc = None

    if save_model:
        try:
            import joblib  # type: ignore
            ensure_dir(os.path.join(out_dir, "models"))
            joblib.dump(model, os.path.join(out_dir, "models", f"{model_name}.joblib"))
        except Exception:
            pass

    if plot_cm:
        ensure_dir(os.path.join(out_dir, "confusion_matrices"))
        maybe_plot_confusion_matrix(
            cm,
            title=f"{model_name} (acc={acc:.3f}, f1={f1:.3f})",
            out_png=os.path.join(out_dir, "confusion_matrices", f"{model_name}.png"),
        )

    n_train = int(getattr(X_train, "shape")[0])
    n_test = int(getattr(X_test, "shape")[0])
    n_feat = int(getattr(X_train, "shape")[1])

    return RunResult(
        model=model_name,
        fit_seconds=float(fit_s),
        predict_seconds=float(pred_s),
        n_train=n_train,
        n_test=n_test,
        n_features=n_feat,
        accuracy=acc,
        balanced_accuracy=bacc,
        precision=prec,
        recall=rec,
        f1=f1,
        mcc=mcc,
        roc_auc=auc,
        threshold=best_threshold,
        threshold_metric=threshold_metric if best_threshold is not None else None,
        val_threshold_score=val_threshold_score,
        pred_mode=pred_mode,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )



def build_models(quick: bool = False) -> Dict[str, BaseEstimator]:
    models: Dict[str, BaseEstimator] = {}

    models["LogReg_balanced"] = LogisticRegression(
        solver="liblinear",
        max_iter=300,
        class_weight="balanced",
    )

    models["LinearSVC_balanced"] = LinearSVC(
        class_weight="balanced",
    )

    models["SGD_logloss_balanced"] = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=2000,
        tol=1e-3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    models["BernoulliNB"] = BernoulliNB()

    models["SGD_hinge_pa1_balanced"] = SGDClassifier(
        loss="hinge",
        penalty=None,
        learning_rate="pa1",
        eta0=1.0,
        max_iter=2000,
        tol=1e-3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    models["Perceptron_balanced"] = Perceptron(
        max_iter=2000,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )

    models["RidgeClassifier_balanced"] = RidgeClassifier(
        alpha=1.0,
        class_weight="balanced",
    )

    if not quick:
        models["DecisionTree_balanced"] = DecisionTreeClassifier(
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
        )

        models["RandomForest_300"] = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced_subsample",
        )

        models["ExtraTrees_500"] = ExtraTreesClassifier(
            n_estimators=500,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        )

    return models



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        type=str,
        default="result etape 2",
        help="Dossier contenant X_train/X_test/y_train/y_test",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="PFE/result_etape 3",
        help="Dossier de sortie",
    )
    ap.add_argument("--quick", action="store_true", help="Lance une comparaison rapide (sans forêts lourdes)")
    ap.add_argument(
        "--val_size",
        type=float,
        default=0.2,
        help="Taille du split validation pour tuning du seuil (0 = desactive).",
    )
    ap.add_argument(
        "--threshold_metric",
        type=str,
        default="f1",
        choices=["f1", "balanced_accuracy", "mcc"],
        help="Metrique utilisee pour choisir le meilleur seuil sur validation.",
    )
    ap.add_argument(
        "--no_threshold_tuning",
        action="store_true",
        help="Desactive le tuning du seuil (utilise predict() natif).",
    )
    args = ap.parse_args()

    # 1) Resoudre les chemins d'entree/sortie.
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = resolve_out_dir(args.out_dir)
    ensure_dir(out_dir)

    # 2) Charger les donnees deja pretraitees (etape 2).
    X_train, y_train, X_test, y_test = load_xy(data_dir)
    # 3) Construire la liste des modeles a comparer.
    models = build_models(quick=args.quick)

    all_results = []
    run_meta = {
        "data_dir": os.path.abspath(data_dir),
        "out_dir": os.path.abspath(out_dir),
        "quick": bool(args.quick),
        "val_size": float(args.val_size),
        "threshold_metric": str(args.threshold_metric),
        "threshold_tuning": not bool(args.no_threshold_tuning),
        "n_train": int(getattr(X_train, "shape")[0]),
        "n_test": int(getattr(X_test, "shape")[0]),
        "n_features": int(getattr(X_train, "shape")[1]),
        "y_train_counts": [int(x) for x in np.bincount(y_train)],
        "y_test_counts": [int(x) for x in np.bincount(y_test)],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print("=== ETAPE 3: Training & Evaluation ===")
    print("data_dir:", data_dir)
    print("out_dir :", out_dir)
    print("Train:", getattr(X_train, "shape"), "Test:", getattr(X_test, "shape"))
    print("y_train counts [normal, attack]:", np.bincount(y_train))
    print("y_test  counts [normal, attack]:", np.bincount(y_test))
    print(
        "Validation split:",
        args.val_size,
        "| Threshold tuning:",
        not args.no_threshold_tuning,
        "| Threshold metric:",
        args.threshold_metric,
    )
    print()

    # 4) Boucle principale: train + prediction + metriques.
    for name, model in models.items():
        print(f"[{name}] training...")
        rr = train_eval_save(
            model_name=name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            out_dir=out_dir,
            save_model=True,
            plot_cm=True,
            tune_threshold=not args.no_threshold_tuning,
            val_size=args.val_size,
            threshold_metric=args.threshold_metric,
            random_state=42,
        )
        all_results.append(asdict(rr))
        thr_txt = "n/a" if rr.threshold is None else f"{rr.threshold:.4f}"
        print(
            f"  -> acc={rr.accuracy:.4f}  bacc={rr.balanced_accuracy:.4f}  "
            f"prec={rr.precision:.4f}  rec={rr.recall:.4f}  f1={rr.f1:.4f}  "
            f"auc={rr.roc_auc}  mode={rr.pred_mode}  thr={thr_txt}"
        )
        print()

    # 5) Sauvegarder le tableau final des resultats.
    df = pd.DataFrame(all_results)
    df_sorted = df.sort_values(["balanced_accuracy", "f1", "mcc"], ascending=False)

    df.to_csv(os.path.join(out_dir, "metrics_all.csv"), index=False, encoding="utf-8")
    df_sorted.to_csv(os.path.join(out_dir, "metrics_sorted.csv"), index=False, encoding="utf-8")

    try:
        df_sorted.to_excel(os.path.join(out_dir, "metrics_sorted.xlsx"), index=False)
    except Exception:
        pass

    print("✅ Done.")
    print("Saved:")
    print(f"- {os.path.join(out_dir, 'metrics_all.csv')}")
    print(f"- {os.path.join(out_dir, 'metrics_sorted.csv')}")
    print(f"- {os.path.join(out_dir, 'models')}{os.sep}*.joblib")
    print(f"- {os.path.join(out_dir, 'confusion_matrices')}{os.sep}*.png")


if __name__ == "__main__":
    main()
