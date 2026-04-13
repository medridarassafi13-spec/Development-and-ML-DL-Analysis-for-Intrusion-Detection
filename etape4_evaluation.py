#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETAPE 4 - Evaluation des performances
- Charge les metriques produites par etape3_ml_models.py
- Construit un tableau comparatif (Accuracy, Precision, Recall, F1-score, ...)
- Genere une analyse critique automatique
- Identifie le meilleur modele ML

Usage:
  python etape4_evaluation.py --metrics_csv "result etape 3/metrics_all.csv" --out_dir "results etape 4"
  python etape4_evaluation.py --metrics_csv "result etape 3/metrics_all.csv" --best_metric f1
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import pandas as pd

# Guide simple:
# - lire le CSV des metriques de l'etape 3
# - verifier les colonnes obligatoires
# - classer les modeles par metrique principale
# - generer un tableau + une analyse texte
# - sauvegarder les fichiers de synthese

REQUIRED_COLUMNS = ["model", "accuracy", "precision", "recall", "f1"]
OPTIONAL_COLUMNS = [
    "balanced_accuracy",
    "mcc",
    "roc_auc",
    "fit_seconds",
    "predict_seconds",
    "pred_mode",
    "threshold",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_markdown_fallback(df: pd.DataFrame) -> str:
    """
    Fallback simple si pandas.to_markdown n'est pas disponible.
    """
    headers = [str(c) for c in df.columns]
    rows = [[str(x) for x in row] for row in df.to_numpy()]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: List[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in rows)
    return "\n".join(lines)


def df_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)  # type: ignore[attr-defined]
    except Exception:
        return to_markdown_fallback(df)


def load_metrics(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable: {path}")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes obligatoires manquantes: {missing}")

    numeric_cols = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "mcc",
        "roc_auc",
        "fit_seconds",
        "predict_seconds",
        "threshold",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_comparative_table(df: pd.DataFrame, best_metric: str) -> pd.DataFrame:
    cols = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    table = df[cols].copy()

    sort_cols = [best_metric]
    if "recall" in table.columns and best_metric != "recall":
        sort_cols.append("recall")
    if "precision" in table.columns and best_metric != "precision":
        sort_cols.append("precision")

    table = table.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))

    round_cols = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc", "roc_auc"]
    for col in round_cols:
        if col in table.columns:
            table[col] = table[col].round(4)

    if "fit_seconds" in table.columns:
        table["fit_seconds"] = table["fit_seconds"].round(3)
    if "predict_seconds" in table.columns:
        table["predict_seconds"] = table["predict_seconds"].round(4)
    if "threshold" in table.columns:
        table["threshold"] = table["threshold"].round(4)

    return table


def get_top_model(df: pd.DataFrame, metric: str) -> pd.Series:
    best_idx = df[metric].idxmax()
    return df.loc[best_idx]


def build_critical_analysis(table: pd.DataFrame, best_metric: str) -> str:
    best_row = table.iloc[0]

    top_acc = get_top_model(table, "accuracy")
    top_prec = get_top_model(table, "precision")
    top_rec = get_top_model(table, "recall")
    top_f1 = get_top_model(table, "f1")

    lines = [
        "# ETAPE 4 - Analyse critique",
        "",
        "## 1) Lecture du tableau comparatif",
        f"- Classement principal base sur `{best_metric}`.",
        f"- Meilleur modele global: **{best_row['model']}**.",
        "",
        "## 2) Meilleurs modeles par metrique",
        f"- Accuracy max: **{top_acc['model']}** ({top_acc['accuracy']:.4f})",
        f"- Precision max: **{top_prec['model']}** ({top_prec['precision']:.4f})",
        f"- Recall max: **{top_rec['model']}** ({top_rec['recall']:.4f})",
        f"- F1-score max: **{top_f1['model']}** ({top_f1['f1']:.4f})",
        "",
        "## 3) Analyse critique",
        "- Une precision tres elevee avec un recall faible signifie souvent un modele conservateur",
        "  (peu de faux positifs mais plus de faux negatifs).",
        "- Pour la detection d'attaques, le recall et le F1-score sont en general prioritaires.",
        "- Le meilleur modele est retenu selon la metrique cible, puis confirme par les autres metriques.",
        "",
        "## 4) Identification du meilleur modele",
        f"- Modele retenu: **{best_row['model']}**",
        f"- {best_metric}: **{best_row[best_metric]:.4f}**",
        f"- Accuracy: **{best_row['accuracy']:.4f}** | Precision: **{best_row['precision']:.4f}** | "
        f"Recall: **{best_row['recall']:.4f}** | F1: **{best_row['f1']:.4f}**",
    ]

    if "pred_mode" in table.columns:
        lines.append(f"- Mode de prediction: **{best_row['pred_mode']}**")
    if "threshold" in table.columns and pd.notna(best_row["threshold"]):
        lines.append(f"- Seuil applique: **{best_row['threshold']:.4f}**")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics_csv",
        type=str,
        default=os.path.join("PFE/result_etape 3", "metrics_all.csv"),
        help="Fichier CSV de metriques produit par l'etape 3.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join("PFE/result_etape 4"),
        help="Dossier de sortie pour le tableau comparatif et l'analyse.",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        default="f1",
        choices=["accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc", "roc_auc"],
        help="Metrique principale pour identifier le meilleur modele.",
    )
    args = parser.parse_args()

    # 1) Creer le dossier de sortie.
    ensure_dir(args.out_dir)

    # 2) Charger les metriques puis construire le classement.
    df = load_metrics(args.metrics_csv)
    if args.best_metric not in df.columns:
        raise ValueError(
            f"La metrique '{args.best_metric}' n'existe pas dans le CSV. "
            f"Colonnes disponibles: {list(df.columns)}"
        )

    table = build_comparative_table(df=df, best_metric=args.best_metric)
    analysis = build_critical_analysis(table=table, best_metric=args.best_metric)
    best_row = table.iloc[0]

    comparative_csv = os.path.join(args.out_dir, "tableau_comparatif.csv")
    comparative_md = os.path.join(args.out_dir, "tableau_comparatif.md")
    analysis_md = os.path.join(args.out_dir, "analyse_critique.md")
    best_json = os.path.join(args.out_dir, "best_model.json")

    # 3) Sauvegarder les sorties finales (csv, markdown, json).
    table.to_csv(comparative_csv, index=False, encoding="utf-8")
    with open(comparative_md, "w", encoding="utf-8") as f:
        f.write("# ETAPE 4 - Tableau comparatif\n\n")
        f.write(df_to_markdown(table))
        f.write("\n")

    with open(analysis_md, "w", encoding="utf-8") as f:
        f.write(analysis)

    best_payload = {
        "best_metric": args.best_metric,
        "best_model": str(best_row["model"]),
        "scores": {
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
            "balanced_accuracy": float(best_row["balanced_accuracy"]) if "balanced_accuracy" in table.columns else None,
            "mcc": float(best_row["mcc"]) if "mcc" in table.columns else None,
            "roc_auc": float(best_row["roc_auc"]) if "roc_auc" in table.columns else None,
        },
    }
    if "pred_mode" in table.columns:
        best_payload["pred_mode"] = str(best_row["pred_mode"])
    if "threshold" in table.columns and pd.notna(best_row["threshold"]):
        best_payload["threshold"] = float(best_row["threshold"])

    with open(best_json, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, ensure_ascii=False, indent=2)

    print("=== ETAPE 4: Evaluation ===")
    print(f"Best metric: {args.best_metric}")
    print(f"Best model : {best_row['model']}")
    print("Saved:")
    print(f"- {comparative_csv}")
    print(f"- {comparative_md}")
    print(f"- {analysis_md}")
    print(f"- {best_json}")


if __name__ == "__main__":
    main()
