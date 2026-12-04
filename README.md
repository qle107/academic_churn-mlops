# Projet final : Predict Students' Dropout and Academic Success (jeu F)

Membres et rôles : Quang Dat LE (Données + Modèle et MLflow : prepare_data.py, train.py, register_if_better.py, runs et comparaison). Autres membres du groupe à ajouter.
Lien de la vidéo : à ajouter
Lien du code (GitHub) : https://github.com/qle107/academic_churn-mlops (dépôt DagsHub du groupe : https://dagshub.com/AdrienDuval/academic_churn-mlops)
Lien de l'interface MLflow (DagsHub) : https://dagshub.com/AdrienDuval/academic_churn-mlops.mlflow (les 2 runs logreg-none et logreg-balanced). Le DAG et l'alias champion ont tourné sur un MLflow local (docker compose, http://localhost:5050), car l'inscription DagsHub est fermée (captures/00_dagshub_inscription_fermee.png). Pour tout envoyer sur DagsHub : MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD dans .env.

## Données : nombre de lignes, cible, proportion de cas positifs

- Fichier UCI data.csv renommé data/students_dropout.csv (séparateur `;`).
- 4 424 étudiants, 36 variables, aucune valeur manquante.
- Cible `abandon` = 1 si Target vaut Dropout : 1 421 cas, soit 32,1 %.
- Piège : la colonne `Daytime/evening attendance` finit par une tabulation, d'où le `str.strip()`.
- Découpage 80/20 stratifié : 3 539 lignes d'entraînement, 885 de test (284 abandons).

## Métrique : laquelle compte le plus pour notre problème, et pourquoi

Le recall sur la classe abandon. Rater un étudiant qui va abandonner coûte plus cher qu'un rendez-vous de suivi en trop. On regarde aussi la précision pour ne pas noyer l'école sous les fausses alertes.

## Résultats : les 2 runs comparés (réglages et métriques), le réglage retenu

| Run | Réglage | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| logreg_none | `--model logreg --class-weight none` | 0.886 | 0.889 | 0.736 | 0.805 | 0.927 |
| logreg_balanced | `--model logreg --class-weight balanced` | 0.873 | 0.787 | 0.831 | 0.808 | 0.927 |

Réglage retenu : `logreg` + `balanced`. Sur les 284 abandons du test, il en trouve 236 au lieu de 209 (27 de plus), pour 64 fausses alertes au lieu de 26.

DAG `academic_churn_pipeline` : prepare_data, train, register_if_better, avec le paramètre `raw_file`. 1er lancement : version 1 enregistrée avec l'alias champion. 2e lancement : même recall (0.8310), donc aucune nouvelle version.

## Bonus réalisés

Aucun.

## Difficultés rencontrées et solutions

- Inscription DagsHub fermée : MLflow tourne en local dans docker compose, même API, bascule possible par .env.
- Tabulation cachée dans un nom de colonne : `df.columns.str.strip()`.
- Installer `mlflow` complet dans l'image Airflow risque de casser ses dépendances : on installe `mlflow-skinny` (client seul).
- Ports 8080 et 5000 déjà pris sur la machine pilote : Airflow sur 8090, MLflow sur 5050.
