# ETAPE 4 - Analyse critique

## 1) Lecture du tableau comparatif
- Classement principal base sur `f1`.
- Meilleur modele global: **ExtraTrees_500**.

## 2) Meilleurs modeles par metrique
- Accuracy max: **ExtraTrees_500** (0.9069)
- Precision max: **SGD_hinge_pa1_balanced** (0.9739)
- Recall max: **ExtraTrees_500** (0.9119)
- F1-score max: **ExtraTrees_500** (0.9177)

## 3) Analyse critique
- Une precision tres elevee avec un recall faible signifie souvent un modele conservateur
  (peu de faux positifs mais plus de faux negatifs).
- Pour la detection d'attaques, le recall et le F1-score sont en general prioritaires.
- Le meilleur modele est retenu selon la metrique cible, puis confirme par les autres metriques.

## 4) Identification du meilleur modele
- Modele retenu: **ExtraTrees_500**
- f1: **0.9177**
- Accuracy: **0.9069** | Precision: **0.9237** | Recall: **0.9119** | F1: **0.9177**
- Mode de prediction: **threshold**
- Seuil applique: **0.0720**
