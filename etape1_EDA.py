#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 1 - Exploration du Dataset (EDA) - NSL-KDD

Correctifs principaux:
- Chemins robustes (les CSV sont resolves relativement au script)
- Dossier de sortie cree automatiquement ("result etape 1")
- Backend matplotlib non interactif par defaut (pas de blocage terminal/serveur)
- Affichage UTF-8 console protege (n'explose pas si stdout sans buffer)
"""

from __future__ import annotations

import argparse
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def configure_stdout_utf8() -> None:
    """Essaye de forcer UTF-8 sans planter dans les environnements speciaux."""
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    except Exception:
        # Ne jamais casser le script pour une histoire d'encodage console.
        pass


configure_stdout_utf8()
warnings.filterwarnings("ignore")

# Guide simple:
# - on charge train/test
# - on cree la cible binaire normal/attack
# - on affiche des stats de base
# - on genere 5 figures
# - on sauvegarde tout dans "result etape 1"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETAPE 1 - EDA NSL-KDD")
    parser.add_argument(
        "--train",
        default=None,
        help="Chemin vers le dataset train (defaut: detection auto kddtrain.csv / KDDTrain+.txt).",
    )
    parser.add_argument(
        "--test",
        default=None,
        help="Chemin vers le dataset test (defaut: detection auto KDDtest.csv / KDDTest+.txt).",
    )
    parser.add_argument(
        "--out_dir",
        default="result etape 1",
        help='Dossier de sortie des figures (defaut: "result etape 1").',
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Afficher les figures a l'ecran (sinon sauvegarde uniquement).",
    )
    return parser.parse_args()


def resolve_dataset_path(user_value: str | None, candidates: list[str], base_dir: Path) -> Path:
    if user_value:
        p = Path(user_value)
        if p.exists():
            return p.resolve()
        p2 = (base_dir / user_value).resolve()
        if p2.exists():
            return p2
        raise FileNotFoundError(f"Dataset introuvable: {user_value}")

    for name in candidates:
        p = (base_dir / name).resolve()
        if p.exists():
            return p

    joined = ", ".join(candidates)
    raise FileNotFoundError(f"Aucun dataset detecte automatiquement. Candidats testes: {joined}")


def map_binary_label(value: object) -> str:
    label = str(value).strip().rstrip(".").lower()
    return "Normal" if label == "normal" else "Attack"


def save_and_maybe_show(fig, out_path: Path, show: bool) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        import matplotlib.pyplot as plt  # import local pour eviter effets de bord

        plt.show()
    else:
        import matplotlib.pyplot as plt

        plt.close(fig)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    out_dir = (base_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.show:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    try:
        import seaborn as sns  # type: ignore
        sns.set_style("whitegrid")
    except Exception:
        # Fallback sans seaborn pour eviter un crash en environnement minimal.
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except Exception:
            plt.style.use("ggplot")

    train_path = resolve_dataset_path(args.train, ["kddtrain.csv", "KDDTrain+.txt"], base_dir)
    test_path = resolve_dataset_path(args.test, ["KDDtest.csv", "KDDTest+.txt"], base_dir)

    print("Chargement des datasets...")
    print(f"  Train: {train_path}")
    print(f"  Test : {test_path}")

    df_train = pd.read_csv(train_path, names=COLUMNS, header=None)
    df_test = pd.read_csv(test_path, names=COLUMNS, header=None)
    print("Datasets charges.\n")

    print("=" * 60)
    print("INFORMATIONS GENERALES")
    print("=" * 60)
    print(f"Train - Lignes: {df_train.shape[0]:,} | Colonnes: {df_train.shape[1]}")
    print(f"Test  - Lignes: {df_test.shape[0]:,} | Colonnes: {df_test.shape[1]}")
    print(f"\nValeurs manquantes Train: {df_train.isnull().sum().sum()}")
    print(f"Valeurs manquantes Test : {df_test.isnull().sum().sum()}")
    print(f"\nColonnes numeriques   : {df_train.select_dtypes(include='number').shape[1]}")
    print(f"Colonnes categorielles: {df_train.select_dtypes(include='object').shape[1]}")
    print(f"Colonnes categorielles liste: {df_train.select_dtypes(include='object').columns.tolist()}")
    print("\nApercu Train (5 premieres lignes):")
    print(df_train.head())

    print("\n" + "=" * 60)
    print("DISTRIBUTION DES CLASSES")
    print("=" * 60)

    train_label_counts = df_train["label"].value_counts()
    test_label_counts = df_test["label"].value_counts()

    print("\nTRAIN - Top 15 labels:")
    for label, count in train_label_counts.head(15).items():
        pct = count / len(df_train) * 100
        bar = "#" * int(pct / 2)
        print(f"  {label:20s} {count:7,}  ({pct:5.1f}%)  {bar}")

    print("\nTEST - Top 15 labels:")
    for label, count in test_label_counts.head(15).items():
        pct = count / len(df_test) * 100
        bar = "#" * int(pct / 2)
        print(f"  {label:20s} {count:7,}  ({pct:5.1f}%)  {bar}")

    df_train["binary_label"] = df_train["label"].apply(map_binary_label)
    df_test["binary_label"] = df_test["label"].apply(map_binary_label)

    train_binary = df_train["binary_label"].value_counts()
    test_binary = df_test["binary_label"].value_counts()

    print("\n" + "=" * 60)
    print("DISTRIBUTION BINAIRE (Normal / Attack)")
    print("=" * 60)
    print(f"\nTRAIN -> Normal: {train_binary.get('Normal', 0):,} | Attack: {train_binary.get('Attack', 0):,}")
    ratio_train = train_binary.get("Attack", 0) / max(train_binary.get("Normal", 1), 1)
    print(f"Ratio Attack/Normal (Train): {ratio_train:.2f}x")

    print(f"\nTEST  -> Normal: {test_binary.get('Normal', 0):,} | Attack: {test_binary.get('Attack', 0):,}")
    ratio_test = test_binary.get("Attack", 0) / max(test_binary.get("Normal", 1), 1)
    print(f"Ratio Attack/Normal (Test): {ratio_test:.2f}x")

    if ratio_train > 1.5 or ratio_train < 0.67:
        print("\nAttention: desequilibre detecte dans TRAIN.")
        print("Techniques recommandees: SMOTE, class_weight='balanced'")

    print("\nStatistiques descriptives (features numeriques cles):")
    key_features = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "count",
        "srv_count",
        "serror_rate",
        "rerror_rate",
        "same_srv_rate",
    ]
    print(df_train[key_features].describe().round(3).to_string())

    print("\nGeneration des graphiques...")
    palette = {"Normal": "#2ecc71", "Attack": "#e74c3c"}

    # Figure 1: Distribution binaire Train + Test
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribution Normal vs Attack - NSL-KDD", fontsize=14, fontweight="bold")

    for ax, (df, title) in zip(axes, [(df_train, "KDDTrain+"), (df_test, "KDDTest+")]):
        counts = df["binary_label"].value_counts()
        bars = ax.bar(
            counts.index,
            counts.values,
            color=[palette[k] for k in counts.index],
            edgecolor="white",
            linewidth=1.5,
            width=0.5,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Nombre d'echantillons")
        ax.set_ylim(0, counts.max() * 1.2)
        for bar, val in zip(bars, counts.values):
            pct = val / len(df) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + counts.max() * 0.02,
                f"{val:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.grid(axis="y", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig1_path = out_dir / "fig1_distribution_binaire.png"
    save_and_maybe_show(fig, fig1_path, args.show)
    print(f"  OK {fig1_path.name}")

    # Figure 2: Top 10 types d'attaques
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Top 10 Types d'Attaques", fontsize=14, fontweight="bold")

    for ax, (df, title) in zip(axes, [(df_train, "KDDTrain+"), (df_test, "KDDTest+")]):
        attacks = df[df["binary_label"] == "Attack"]["label"].value_counts().head(10)
        if attacks.empty:
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.text(0.5, 0.5, "Aucune attaque", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue

        colors = plt.cm.Reds_r(np.linspace(0.3, 0.9, len(attacks)))
        bars = ax.barh(attacks.index[::-1], attacks.values[::-1], color=colors[::-1], edgecolor="white")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Nombre d'echantillons")
        for bar, val in zip(bars, attacks.values[::-1]):
            ax.text(val + attacks.max() * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig2_path = out_dir / "fig2_top_attaques.png"
    save_and_maybe_show(fig, fig2_path, args.show)
    print(f"  OK {fig2_path.name}")

    # Figure 3: Histogrammes features numeriques
    num_features = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate", "rerror_rate", "same_srv_rate"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Distribution des Features Numeriques (Train)", fontsize=13, fontweight="bold")
    axes = axes.flatten()

    for i, feat in enumerate(num_features):
        data_clipped = df_train[feat].clip(upper=df_train[feat].quantile(0.99))
        axes[i].hist(data_clipped, bins=40, color="#3498db", edgecolor="white", alpha=0.85)
        axes[i].set_title(feat, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Valeur")
        axes[i].set_ylabel("Frequence")
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    fig3_path = out_dir / "fig3_histogrammes.png"
    save_and_maybe_show(fig, fig3_path, args.show)
    print(f"  OK {fig3_path.name}")

    # Figure 4: Features par classe
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Distribution Features - Normal vs Attack (Train)", fontsize=13, fontweight="bold")
    axes = axes.flatten()
    compare_features = ["duration", "src_bytes", "dst_bytes", "count", "serror_rate", "rerror_rate"]

    for i, feat in enumerate(compare_features):
        for label, color in palette.items():
            data = df_train[df_train["binary_label"] == label][feat]
            data_clipped = data.clip(upper=data.quantile(0.99))
            axes[i].hist(data_clipped, bins=35, alpha=0.6, color=color, label=label, edgecolor="white")
        axes[i].set_title(feat, fontsize=10, fontweight="bold")
        axes[i].legend(fontsize=8)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    fig4_path = out_dir / "fig4_features_par_classe.png"
    save_and_maybe_show(fig, fig4_path, args.show)
    print(f"  OK {fig4_path.name}")

    # Figure 5: Distribution protocoles et services
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Features Categorielles (Train)", fontsize=13, fontweight="bold")

    proto_counts = df_train["protocol_type"].value_counts()
    axes[0].bar(proto_counts.index, proto_counts.values, color="#9b59b6", edgecolor="white")
    axes[0].set_title("Protocoles reseau", fontweight="bold")
    axes[0].set_ylabel("Nombre d'echantillons")
    for i, v in enumerate(proto_counts.values):
        axes[0].text(i, v + proto_counts.max() * 0.01, f"{v:,}", ha="center", fontsize=10)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    top_services = df_train["service"].value_counts().head(12)
    axes[1].barh(top_services.index[::-1], top_services.values[::-1], color="#1abc9c", edgecolor="white")
    axes[1].set_title("Top 12 Services reseau", fontweight="bold")
    axes[1].set_xlabel("Nombre d'echantillons")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig5_path = out_dir / "fig5_cat_features.png"
    save_and_maybe_show(fig, fig5_path, args.show)
    print(f"  OK {fig5_path.name}")

    print("\n" + "=" * 60)
    print("RESUME ETAPE 1 - EDA")
    print("=" * 60)
    print(f"Total Train: {len(df_train):,} echantillons")
    print(f"Total Test : {len(df_test):,} echantillons")
    print(f"Features   : {df_train.shape[1] - 2} (hors label et difficulty)")
    print(f"Types uniques d'attaques (Train): {df_train[df_train['binary_label'] == 'Attack']['label'].nunique()}")
    print(f"Types uniques d'attaques (Test) : {df_test[df_test['binary_label'] == 'Attack']['label'].nunique()}")
    print(f"\nDesequilibre Train: {ratio_train:.2f}x | Test: {ratio_test:.2f}x")
    print("\nGraphiques sauvegardes:")
    for name in [
        "fig1_distribution_binaire.png",
        "fig2_top_attaques.png",
        "fig3_histogrammes.png",
        "fig4_features_par_classe.png",
        "fig5_cat_features.png",
    ]:
        print(f"  OK {name}")
    print(f"\nSortie: {out_dir}")
    print("Pret pour ETAPE 2 - Pretraitement.")


if __name__ == "__main__":
    main()
