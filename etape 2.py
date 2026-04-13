#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# Force l'affichage UTF-8 dans la console Windows quand c'est possible.
try:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass

# Guide simple:
# - verifier que les CSV existent
# - convertir le label en binaire (0/1)
# - appliquer pretraitement numerique + categoriel
# - transformer train/test avec le meme pipeline
# - sauvegarder pipeline + X/y dans "result etape 2"

# ---------- CONFIGURATION ----------
COLUMNS = [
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

TRAIN_PATH = "kddtrain.csv"
TEST_PATH = "KDDtest.csv"
OUT_DIR = "result etape 2"

LOG_COLS_CANDIDATES = ["duration", "src_bytes", "dst_bytes"]
DROP_COLS = ["label", "difficulty"]


# ---------- FONCTIONS UTILITAIRES ----------
def add_binary_label(df: pd.DataFrame) -> pd.DataFrame:
    # 0 = normal, 1 = attaque
    df["binary_label"] = np.where(df["label"] == "normal", 0, 1).astype(int)
    return df


class Log1pSelected(BaseEstimator, TransformerMixin):
    """Applique log1p sur les colonnes numeriques choisies (par nom)."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = np.log1p(X[col].clip(lower=0))
        return X


def make_onehot():
    # Compatibilite anciennes/nouvelles versions sklearn.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def try_save_sparse(path: Path, X):
    """Sauvegarde au format sparse si scipy est disponible."""
    try:
        from scipy import sparse

        if sparse.issparse(X):
            sparse.save_npz(str(path), X.tocsr())
        else:
            sparse.save_npz(str(path), sparse.csr_matrix(X))
        return True
    except Exception:
        return False


def main():
    base_dir = Path(__file__).resolve().parent
    out_dir = (base_dir / OUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = (base_dir / TRAIN_PATH).resolve()
    test_path = (base_dir / TEST_PATH).resolve()

    # 1) Verification des fichiers d'entree.
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Fichier introuvable: {train_path}"
        )
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Fichier introuvable: {test_path}"
        )

    # 2) Chargement des donnees.
    df_train = pd.read_csv(train_path, names=COLUMNS, header=None)
    df_test = pd.read_csv(test_path, names=COLUMNS, header=None)

    # 3) Construction de la cible binaire.
    df_train = add_binary_label(df_train)
    df_test = add_binary_label(df_test)

    # 4) Separation features / labels.
    X_train = df_train.drop(columns=DROP_COLS + ["binary_label"])
    y_train = df_train["binary_label"].to_numpy()
    X_test = df_test.drop(columns=DROP_COLS + ["binary_label"])
    y_test = df_test["binary_label"].to_numpy()

    # 5) Detection des colonnes categorielles et numeriques.
    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [col for col in X_train.columns if col not in cat_cols]

    # 6) Colonnes numeriques transformees par log1p.
    log_cols = [col for col in LOG_COLS_CANDIDATES if col in num_cols]

    num_pipe = Pipeline(
        steps=[
            ("log1p", Log1pSelected(log_cols)),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipe = Pipeline(steps=[("onehot", make_onehot())])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    full_pipe = Pipeline(
        steps=[
            ("prep", preprocess),
            ("var", VarianceThreshold(0.0)),
        ]
    )

    # 7) Entrainement du pipeline et transformation train/test.
    X_train_p = full_pipe.fit_transform(X_train)
    X_test_p = full_pipe.transform(X_test)

    print("Pretraitement termine.")
    print("Train traite :", getattr(X_train_p, "shape", None))
    print("Test traite  :", getattr(X_test_p, "shape", None))
    print("Repartition y_train [normal, attack] :", np.bincount(y_train))
    print("Repartition y_test  [normal, attack] :", np.bincount(y_test))

    # 8) Sauvegarde du pipeline.
    joblib.dump(full_pipe, out_dir / "preprocess_pipe.joblib")

    # 9) Sauvegarde des donnees transformees.
    saved_sparse_train = try_save_sparse(out_dir / "X_train.npz", X_train_p)
    saved_sparse_test = try_save_sparse(out_dir / "X_test.npz", X_test_p)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_test.npy", y_test)

    if saved_sparse_train and saved_sparse_test:
        print("Fichiers sauvegardes : preprocess_pipe.joblib, X_train.npz, X_test.npz, y_train.npy, y_test.npy")
        print(f"Dossier de sortie : {out_dir}")
    else:
        # Mode secours en dense si scipy n'est pas disponible.
        X_train_dense = X_train_p.toarray() if hasattr(X_train_p, "toarray") else np.asarray(X_train_p)
        X_test_dense = X_test_p.toarray() if hasattr(X_test_p, "toarray") else np.asarray(X_test_p)
        np.save(out_dir / "X_train.npy", X_train_dense)
        np.save(out_dir / "X_test.npy", X_test_dense)
        print("Attention : scipy indisponible ou erreur lors de la sauvegarde sparse.")
        print("Sauvegarde de secours : X_train.npy, X_test.npy, preprocess_pipe.joblib, y_train.npy, y_test.npy")
        print(f"Dossier de sortie : {out_dir}")


if __name__ == "__main__":
    main()
