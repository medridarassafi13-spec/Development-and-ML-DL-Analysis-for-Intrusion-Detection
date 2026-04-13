
"""
ETAPE 5 - Deep Learning / Neural Network pour NSL-KDD

Version robuste :
- detecte automatiquement TensorFlow
- si TensorFlow n'est pas installe, bascule vers sklearn MLPClassifier
- chemins robustes pour kddtrain.csv / KDDtest.csv / KDDTrain+.txt / KDDTest+.txt
- pretraitement complet (StandardScaler + OneHotEncoder)
- sauvegarde metriques, matrice de confusion, courbes, modele et preprocesseur
- compatible Windows / VS Code / Python 3.13

Commande simple:
    python etape5_deep_learning.py

Commande avec options:
    python etape5_deep_learning.py --epochs 20 --batch_size 64 --out_dir "results etape 5"
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# Guide simple:
# - lire les fichiers train/test
# - transformer les donnees en format exploitable
# - entrainer un reseau (ou fallback sklearn)
# - evaluer les predictions sur le test
# - sauvegarder metriques, courbes et modele


# ============================================================
# CONFIGURATION CONSOLE
# ============================================================
def configure_stdout_utf8() -> None:
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    except Exception:
        pass


configure_stdout_utf8()


# ============================================================
# COLONNES NSL-KDD
# ============================================================
NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


# ============================================================
# ARGUMENTS
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETAPE 5 - Deep Learning NSL-KDD")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Dossier contenant les datasets.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default="kddtrain.csv",
        help="Nom ou chemin du dataset train.",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="KDDtest.csv",
        help="Nom ou chemin du dataset test.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results etape 5",
        help="Dossier de sortie.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Nombre d'epoques pour TensorFlow ou max_iter pour sklearn.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size pour TensorFlow.",
    )
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.2,
        help="Part de validation train pour TensorFlow.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aleatoire.",
    )
    return parser.parse_args()


# ============================================================
# OUTILS CHEMINS / DONNEES
# ============================================================
def resolve_path(raw_path: str, base_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p.resolve()
    if p.exists():
        return p.resolve()
    p2 = (base_dir / raw_path).resolve()
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Fichier introuvable: {raw_path}")



def resolve_dataset_path(
    filename: str,
    base_dir: Path,
    data_dir: Optional[Path],
    candidates: list[str],
) -> Path:
    p = Path(filename)

    if p.is_absolute() and p.exists():
        return p.resolve()
    if p.exists():
        return p.resolve()

    search_dirs: list[Path] = []
    if data_dir is not None:
        search_dirs.append(data_dir)
    search_dirs.append(base_dir)

    for directory in search_dirs:
        direct = (directory / filename).resolve()
        if direct.exists():
            return direct

    for directory in search_dirs:
        for candidate_name in candidates:
            candidate = (directory / candidate_name).resolve()
            if candidate.exists():
                return candidate

    searched = [str(d) for d in search_dirs]
    raise FileNotFoundError(
        f"Impossible de trouver le dataset '{filename}'. Dossiers recherches: {searched}. "
        f"Noms essayes: {[filename] + candidates}"
    )



def normalize_label(value: object) -> int:
    label = str(value).strip().rstrip(".").lower()
    return 0 if label == "normal" else 1



def make_onehot_encoder():
    from sklearn.preprocessing import OneHotEncoder

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)



def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    try:
        import tensorflow as tf  # type: ignore

        tf.random.set_seed(seed)
    except Exception:
        pass



def load_raw_data(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    df_test = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)
    return df_train, df_test



def build_preprocessor(df_train: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler

    X_train = df_train.drop(columns=["label", "difficulty"], errors="ignore")
    numerical_cols = [col for col in X_train.columns if col not in CATEGORICAL_COLS]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", make_onehot_encoder(), CATEGORICAL_COLS),
        ]
    )
    return preprocessor



def preprocess_data(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
):
    y_train = df_train["label"].apply(normalize_label).to_numpy(dtype=np.int32)
    y_test = df_test["label"].apply(normalize_label).to_numpy(dtype=np.int32)

    X_train = df_train.drop(columns=["label", "difficulty"], errors="ignore")
    X_test = df_test.drop(columns=["label", "difficulty"], errors="ignore")

    preprocessor = build_preprocessor(df_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
    X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

    return X_train_processed, y_train, X_test_processed, y_test, preprocessor


# ============================================================
# BACKEND MODEL
# ============================================================
def detect_backend() -> str:
    try:
        import tensorflow  # noqa: F401

        return "tensorflow"
    except Exception:
        return "sklearn"



def build_tf_model(input_dim: int):
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model



def train_with_tensorflow(
    X_train: np.ndarray,
    y_train: np.ndarray,
    args: argparse.Namespace,
):
    model = build_tf_model(X_train.shape[1])

    callbacks = []
    try:
        import tensorflow as tf

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ]
    except Exception:
        pass

    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        verbose=1,
        callbacks=callbacks,
    )

    return model, history



def train_with_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    args: argparse.Namespace,
):
    from sklearn.neural_network import MLPClassifier

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=min(args.batch_size, max(16, len(X_train))),
        learning_rate_init=0.001,
        max_iter=args.epochs,
        early_stopping=True,
        validation_fraction=max(0.1, min(0.3, args.validation_split)),
        n_iter_no_change=5,
        random_state=args.seed,
        verbose=True,
    )

    model.fit(X_train, y_train)

    history = {
        "loss": list(getattr(model, "loss_curve_", []) or []),
        "val_loss": [],
        "accuracy": [],
        "val_accuracy": list(getattr(model, "validation_scores_", []) or []),
    }

    return model, history


# ============================================================
# VISUALISATION / EVALUATION / SAUVEGARDE
# ============================================================
def plot_training_curves(history: Any, out_png: Path, backend: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if backend == "tensorflow":
        history_data = history.history
    else:
        history_data = history

    loss = history_data.get("loss", [])
    val_loss = history_data.get("val_loss", [])
    acc = history_data.get("accuracy", [])
    val_acc = history_data.get("val_accuracy", [])

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    if loss:
        plt.plot(loss, label="Train Loss")
    if val_loss:
        plt.plot(val_loss, label="Val Loss")
    plt.title(f"Loss - {backend}")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    if acc:
        plt.plot(acc, label="Train Accuracy")
    if val_acc:
        plt.plot(val_acc, label="Val Accuracy")
    plt.title(f"Accuracy - {backend}")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()



def predict_probabilities(model: Any, X_test: np.ndarray, backend: str) -> np.ndarray:
    if backend == "tensorflow":
        y_pred_probs = model.predict(X_test, verbose=0).ravel()
    else:
        if hasattr(model, "predict_proba"):
            y_pred_probs = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_probs = model.predict(X_test).astype(np.float32)
    return np.asarray(y_pred_probs, dtype=np.float32).ravel()



def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray, backend: str, cm_png: Path) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_test).ravel().astype(np.int32)
    y_pred_probs = predict_probabilities(model, X_test, backend)
    y_pred = (y_pred_probs >= 0.5).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_pred_probs))
    except Exception:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        target_names=["normal", "attack"],
        zero_division=0,
        output_dict=True,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["Normal", "Attack"])
    plt.yticks([0, 1], ["Normal", "Attack"])

    for (i, j), value in np.ndenumerate(cm):
        plt.text(j, i, str(int(value)), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(cm_png, dpi=150)
    plt.close()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }



def save_metrics(metrics: dict[str, Any], out_dir: Path, backend: str) -> None:
    metrics_path = out_dir / "metrics.json"
    summary_path = out_dir / "metrics_resume.txt"

    serializable_metrics = dict(metrics)
    serializable_metrics["backend"] = backend

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(serializable_metrics, f, indent=4, ensure_ascii=False)

    lines = [
        f"Backend   : {backend}",
        f"Accuracy  : {metrics['accuracy']:.4f}",
        f"Precision : {metrics['precision']:.4f}",
        f"Recall    : {metrics['recall']:.4f}",
        f"F1-score  : {metrics['f1']:.4f}",
        f"ROC-AUC   : {metrics['roc_auc']:.4f}",
    ]

    summary_path.write_text("\n".join(lines), encoding="utf-8")



def save_model(model: Any, preprocessor: Any, out_dir: Path, backend: str) -> None:
    import joblib

    preprocessor_path = out_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    if backend == "tensorflow":
        model_path = out_dir / "IDS_DL_model.keras"
        model.save(model_path)
    else:
        model_path = out_dir / "IDS_DL_model.joblib"
        joblib.dump(model, model_path)



def print_banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    # 1) Lire les options utilisateur et preparer les dossiers.
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    out_dir = (base_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data_dir:
        data_dir = resolve_path(args.data_dir, base_dir)
    else:
        data_dir = None

    if not (0.0 < args.validation_split < 1.0):
        raise ValueError("--validation_split doit etre entre 0 et 1.")
    if args.epochs <= 0:
        raise ValueError("--epochs doit etre > 0.")
    if args.batch_size <= 0:
        raise ValueError("--batch_size doit etre > 0.")

    # 2) Fixer la graine pour la reproductibilite.
    set_global_seed(args.seed)

    # 3) Localiser les datasets (nom direct ou detection auto).
    train_path = resolve_dataset_path(
        filename=args.train,
        base_dir=base_dir,
        data_dir=data_dir,
        candidates=["kddtrain.csv", "KDDTrain+.txt", "KDDTrain+.csv"],
    )
    test_path = resolve_dataset_path(
        filename=args.test,
        base_dir=base_dir,
        data_dir=data_dir,
        candidates=["KDDtest.csv", "KDDTest+.txt", "KDDTest+.csv"],
    )

    print_banner("ETAPE 1 - Chargement des datasets")
    print(f"Train file : {train_path}")
    print(f"Test file  : {test_path}")

    # 4) Charger les donnees brutes puis appliquer le pretraitement.
    df_train, df_test = load_raw_data(train_path, test_path)
    X_train, y_train, X_test, y_test, preprocessor = preprocess_data(df_train, df_test)

    print(f"X_train shape : {X_train.shape}")
    print(f"X_test shape  : {X_test.shape}")
    print(f"y_train count : {np.bincount(y_train)}  -> [normal, attack]")
    print(f"y_test count  : {np.bincount(y_test)}  -> [normal, attack]")

    backend = detect_backend()
    print_banner(f"ETAPE 2 - Entrainement du modele ({backend})")

    # 5) Entraîner avec TensorFlow si dispo, sinon fallback sklearn.
    if backend == "tensorflow":
        model, history = train_with_tensorflow(X_train, y_train, args)
        try:
            model.summary()
        except Exception:
            pass
    else:
        print(
            "TensorFlow non detecte. Bascule automatique vers sklearn MLPClassifier.\n"
            "Ceci est normal sur Python 3.13 si tensorflow n'est pas installe."
        )
        model, history = train_with_sklearn(X_train, y_train, args)

    print_banner("ETAPE 3 - Sauvegarde des courbes")
    # 6) Sauvegarder les courbes d'apprentissage.
    curves_png = out_dir / "training_curves.png"
    plot_training_curves(history, curves_png, backend)
    print(f"Courbes sauvegardees : {curves_png}")

    print_banner("ETAPE 4 - Evaluation")
    # 7) Evaluer le modele sur le dataset test.
    cm_png = out_dir / "confusion_matrix.png"
    metrics = evaluate_model(model, X_test, y_test, backend, cm_png)

    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"Matrice de confusion : {cm_png}")

    print_banner("ETAPE 5 - Sauvegarde des resultats")
    # 8) Sauvegarder les resultats et les artefacts du modele.
    save_metrics(metrics, out_dir, backend)
    save_model(model, preprocessor, out_dir, backend)
    print(f"Dossier resultats : {out_dir}")

    print_banner("TERMINE")
    print("Execution terminee avec succes.")


if __name__ == "__main__":
    main()
