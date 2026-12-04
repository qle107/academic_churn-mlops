# Projet final : pipeline MLOps sur le jeu F (abandon des étudiants)

Partie Données + Modèle et MLflow : Quang Dat LE. Dépôt du groupe : https://dagshub.com/AdrienDuval/academic_churn-mlops. Machine pilote Windows 11, Docker 28.4, Airflow 3.0.0, MLflow 2.22.0, scikit-learn 1.6.1. Date : 4 décembre 2026.

Notre nom de jeu est `academic_churn`, comme le dépôt créé par le groupe. Tout suit ce nom : dossier `academic_churn_mlops`, expérience MLflow `academic_churn`, modèle `academic_churn-model`, DAG `academic_churn_pipeline`.

## Où trouver chaque élément demandé

| Élément demandé | Où le trouver |
|---|---|
| Fichier de données dans data/, Airflow qui tourne | Étape 1, figure 2 |
| prepare_data.py adapté, contrôles, taux de cas positifs | Étape 2, figures 3 et 4 |
| 2 runs avec des réglages différents | Étape 2, figures 5 et 6 |
| Expérience avec les runs dans MLflow | Figure 7 (local) et figure 9 (DagsHub) |
| Comparaison des 2 runs (Compare) | Figure 8 (local) et figure 10 (DagsHub) |
| Métrique choisie et réglage retenu | Étape 2, fin de section |
| Formulaire Déclencher avec le paramètre | Figure 11 (`04_airflow_declencher.png`) |
| Graph du DAG après une exécution | Figure 12 (`01_airflow_graph.png`) |
| Logs de register_if_better des deux lancements | Figures 13 et 14 (`02_`, `03_airflow_log_*.png`) |
| Modèle avec l'alias champion | Figure 16 (`07_mlflow_registry_champion.png`) |
| Pourquoi le 2e lancement ne crée pas de version | Étape 4 |

## 0. Avant de commencer : pas de compte DagsHub possible

Le sujet demande de suivre les runs dans MLflow sur DagsHub. Quand nous avons voulu créer un compte, DagsHub a refusé : les inscriptions sont fermées.

![Figure 1 : page d'inscription DagsHub, "Registration is closed". Impossible de créer un nouveau compte.](captures/00_dagshub_inscription_fermee.png)

Nous avons donc ajouté un serveur MLflow dans le `docker-compose.yaml`. C'est le même MLflow, avec la même interface et la même API. Les scripts ne savent pas où est le serveur : ils lisent seulement la variable `MLFLOW_TRACKING_URI`. Pour envoyer les runs sur le DagsHub du groupe, il suffit d'écrire trois lignes dans `.env` (adresse `https://dagshub.com/AdrienDuval/academic_churn-mlops.mlflow`, nom d'utilisateur et jeton du propriétaire du dépôt). Aucun fichier de code ne change.

## Étape 1 : mettre en place le projet

Le projet du TP 3 n'était pas sur la machine pilote. Nous avons donc refait sa structure avec les mêmes noms : `dags/`, `scripts/prepare_data.py`, `scripts/train.py`, `scripts/register_if_better.py`, `data/`. Le `docker-compose.yaml` vient du TP Airflow, avec quatre changements :

- une image Airflow à nous (fichier `Dockerfile`) qui ajoute MLflow, scikit-learn et pandas ;
- les dossiers `scripts/` et `data/` montés dans les conteneurs ;
- un service `mlflow` (port 5050) ;
- Airflow sur le port 8090, car 8080 était déjà pris par un autre projet.

Le Dockerfile tient en deux lignes :

```dockerfile
FROM apache/airflow:3.0.0
RUN pip install --no-cache-dir mlflow-skinny==2.22.0 scikit-learn==1.6.1 pandas
```

Nous installons `mlflow-skinny` et pas `mlflow`. La version "skinny" est seulement le client : elle envoie les runs au serveur. Le paquet complet apporte aussi un serveur et beaucoup de dépendances, qui peuvent entrer en conflit avec celles d'Airflow.

Le fichier UCI `data.csv` a été renommé `students_dropout.csv` et placé dans `data/`.

![Figure 2 : les conteneurs du projet tournent (Airflow, Postgres, MLflow), les versions installées dans l'image et le fichier de données dans data/.](captures/10_etape1_conteneurs.png)

## Étape 2 : adapter les scripts et comparer 2 runs

### Les données

Avant de coder, nous avons regardé le fichier brut dans le conteneur.

![Figure 3 : le fichier brut. 4 424 lignes, 37 colonnes, une colonne dont le nom finit par une tabulation, et la répartition de Target.](captures/11_etape2_donnees_brutes.png)

Ce que montre la figure 3 :

- le séparateur est le point-virgule, pas la virgule ;
- le nom `Daytime/evening attendance` cache une tabulation à la fin (`\t`). Si on tape ce nom à la main, pandas ne trouve pas la colonne ;
- la colonne `Target` a trois valeurs : Graduate (2 209), Dropout (1 421), Enrolled (794).

Le sujet veut une cible binaire `abandon`. Elle vaut 1 pour Dropout et 0 pour les deux autres. Donc 1 421 cas positifs sur 4 424, soit 32,1 %, un peu moins d'un tiers comme annoncé dans la fiche F.

### prepare_data.py

Au début de `main()`, nous avons mis le code de la fiche F. Ensuite viennent des contrôles. Un contrôle, c'est un `assert` : si la condition est fausse, le script s'arrête avec une erreur, et la tâche Airflow passe en rouge. Ainsi, des données sales ne vont jamais jusqu'à l'entraînement.

```python
df = pd.read_csv(args.raw, sep=";")
df.columns = df.columns.str.strip()                          # tabulation invisible dans un nom
df["abandon"] = (df["Target"] == "Dropout").astype(int)     # 1 = abandon
df = df.drop(columns=["Target"])

assert len(df) > 0, "fichier vide"
assert df.columns.is_unique, "noms de colonnes en double"
assert df.isna().sum().sum() == 0, "valeurs manquantes"
assert set(df[TARGET].unique()) <= {0, 1}, "cible non binaire"
non_num = df.select_dtypes(exclude="number").columns.tolist()
assert not non_num, f"colonnes non numeriques : {non_num}"
```

Puis le script coupe les données en deux : 80 % pour apprendre (train), 20 % pour tester (test). Le découpage est "stratifié" : les deux parties gardent le même taux d'abandon. `random_state=42` donne toujours le même découpage, ce qui sera important à l'étape 4.

Comme le conseille le sujet, nous avons lancé le script à la main dans le conteneur avant de faire le DAG.

![Figure 4 : prepare_data.py lancé à la main dans le conteneur. Tous les contrôles passent, 32,1 % d'abandons, 3 539 lignes train et 885 lignes test.](captures/12_etape2_prepare_data.png)

### train.py

`train.py` lit train.csv et test.csv, entraîne le modèle et envoie tout dans l'expérience MLflow `academic_churn`. Deux options changent le réglage :

- `--model` : `logreg` (régression logistique, avec un StandardScaler qui met toutes les variables à la même échelle) ou `rf` (forêt aléatoire) ;
- `--class-weight` : `none` (toutes les lignes comptent pareil) ou `balanced` (les abandons, moins nombreux, comptent plus fort pendant l'apprentissage).

```python
mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name=f"{args.model}_{args.class_weight}") as run:
    model.fit(X_train, y_train)
    ...
    mlflow.log_params({"model": args.model, "class_weight": args.class_weight, "n_train": len(train)})
    mlflow.log_metrics(metrics)          # accuracy, precision, recall, f1, roc_auc
    mlflow.sklearn.log_model(model, artifact_path="model")
    (data / "last_run_id.txt").write_text(run.info.run_id)
```

La dernière ligne écrit l'identifiant du run dans un fichier. C'est comme ça que la tâche suivante, `register_if_better`, sait quel run elle doit juger.

Nous avons fait deux runs. Seul `class_weight` change, pour bien voir son effet.

![Figure 5 : run 1, logreg sans poids de classe. Recall 0.7359.](captures/13_etape2_run1_logreg_none.png)

![Figure 6 : run 2, logreg avec class_weight balanced. Recall 0.8310.](captures/14_etape2_run2_logreg_balanced.png)

### Les runs dans MLflow

![Figure 7 : l'expérience academic_churn dans MLflow. En bas, les 2 runs faits à la main (logreg_none et un logreg_balanced). Les 2 runs du dessus viennent des deux lancements du DAG (étape 4).](captures/05_mlflow_experience.png)

![Figure 8 : comparaison des 2 runs avec le bouton Compare. Seul class_weight change. Le recall passe de 0.736 à 0.831, la précision baisse de 0.889 à 0.787.](captures/06_mlflow_compare.png)

### Les mêmes runs sur le MLflow DagsHub du groupe

Adrien, qui a pu créer le dépôt DagsHub, a relancé les deux réglages vers le MLflow du groupe : https://dagshub.com/AdrienDuval/academic_churn-mlops.mlflow. L'interface est publique en lecture, donc nous avons pu la capturer sans compte.

![Figure 9 : l'expérience academic_churn sur le MLflow DagsHub du groupe, avec les 2 runs logreg-none et logreg-balanced.](captures/08_dagshub_mlflow_experience.png)

![Figure 10 : comparaison des 2 runs sur DagsHub. Seul class_weight change. Recall 0.736 contre 0.831, précision 0.889 contre 0.787.](captures/09_dagshub_mlflow_compare.png)

Les chiffres sont exactement les mêmes qu'en local (figure 8), jusqu'à la 4e décimale. C'est normal : mêmes données, même découpage (`random_state=42`), même modèle. Cela prouve aussi que le résultat ne dépend pas de la machine.

### Quelle métrique compte le plus, et quel réglage nous gardons

Le but est de repérer les étudiants qui risquent d'abandonner pour les aider à temps. Il y a deux sortes d'erreurs :

- rater un étudiant qui va abandonner. On ne l'aide pas, et il quitte l'école. C'est l'erreur la plus grave ;
- alerter pour un étudiant qui ne va pas abandonner. Il a un entretien de suivi pour rien. Ça coûte un peu de temps, pas plus.

La métrique qui mesure la première erreur est le recall : la part des vrais abandons que le modèle trouve. C'est notre métrique principale. L'accuracy n'est pas un bon choix ici : un modèle qui dit "pas d'abandon" à tout le monde aurait déjà 68 % d'accuracy sans rien trouver.

Nous avons recompté les erreurs sur les 885 étudiants du test, dont 284 abandons :

| Run | Abandons trouvés | Abandons ratés | Fausses alertes |
|---|---|---|---|
| logreg_none | 209 | 75 | 26 |
| logreg_balanced | 236 | 48 | 64 |

Avec `balanced`, nous trouvons 27 abandons de plus. En échange, il y a 38 fausses alertes de plus. Le f1 bouge à peine (0.805 contre 0.808) et le roc_auc est le même (0.927). Le modèle n'est donc pas plus "intelligent" : il déplace juste son seuil vers les abandons, ce qui est ce que nous voulons.

Réglage retenu : `--model logreg --class-weight balanced`. C'est lui que le DAG utilise.

## Étape 3 : le DAG (vérification avec l'équipe orchestration)

Le DAG est le travail du binôme Orchestration. Nous l'avons quand même lancé sur la machine pilote, pour vérifier que nos scripts marchent dans Airflow et pas seulement à la main. Il enchaîne trois tâches, et le fichier à traiter est un paramètre `raw_file`.

```python
with DAG(
    dag_id="academic_churn_pipeline",
    schedule=None,
    params={"raw_file": Param("students_dropout.csv", type="string", description="fichier CSV dans data/")},
    ...
) as dag:
    prepare_data = BashOperator(task_id="prepare_data",
        bash_command=f"python {SCRIPTS}/prepare_data.py --raw {DATA}/{{{{ params.raw_file }}}}")
    train = BashOperator(task_id="train",
        bash_command=f"python {SCRIPTS}/train.py --model logreg --class-weight balanced")
    register_if_better = BashOperator(task_id="register_if_better",
        bash_command=f"python {SCRIPTS}/register_if_better.py --metric recall")

    prepare_data >> train >> register_if_better
```

![Figure 11 : le formulaire Trigger d'Airflow. Le paramètre raw_file apparaît avec sa valeur par défaut students_dropout.csv.](captures/04_airflow_declencher.png)

![Figure 12 : le Graph du DAG après une exécution. Les 3 tâches sont vertes (success).](captures/01_airflow_graph.png)

## Étape 4 : champion / challenger

`register_if_better.py` compare le nouveau run (le challenger) au modèle qui a l'alias `champion`. Il garde la même métrique que nous : le recall.

```python
def is_better(new, old, min_gain):
    """Le challenger gagne seulement s'il depasse le champion d'au moins min_gain."""
    return old is None or new > old + min_gain
```

Il y a trois cas :

- pas encore de champion : le run est enregistré en version 1 et reçoit l'alias champion ;
- le challenger dépasse le champion d'au moins 0.001 : nouvelle version, l'alias passe dessus ;
- sinon : rien n'est créé.

Le fichier contient aussi quatre `assert` qui testent cette règle à chaque lancement (pas de champion, meilleur, égal, moins bon).

### 1er lancement

Il n'y a pas encore de modèle `academic_churn-model`. Le run est donc enregistré en version 1 avec l'alias champion.

![Figure 13 : log de register_if_better, 1er lancement. "Pas encore de champion", puis "Nouveau champion : academic_churn-model version 1, alias 'champion'".](captures/02_airflow_log_1.png)

### 2e lancement

Nous avons relancé le DAG avec le même fichier.

![Figure 14 : log de register_if_better, 2e lancement. Challenger recall 0.8310, champion recall 0.8310, "aucune nouvelle version creee".](captures/03_airflow_log_2.png)

![Figure 15 : le même 2e lancement vu depuis le terminal (déclenché par l'API REST d'Airflow) : les 3 tâches en success et la décision de register_if_better.](captures/15_etape4_2e_lancement.png)

Pourquoi le 2e lancement ne crée pas de nouvelle version ? Tout est identique entre les deux lancements :

- le même fichier, donc les mêmes données ;
- le même découpage train/test (`random_state=42`) ;
- le même réglage, et la régression logistique donne toujours le même résultat sur les mêmes données.

Le challenger a donc exactement le même recall que le champion : 0.8310. Le gain est 0, plus petit que 0.001. Un modèle équivalent ne remplace pas le champion. C'est voulu : sinon chaque lancement créerait une version de plus sans rien améliorer, et le Registry se remplirait de copies.

![Figure 16 : le modèle academic_churn-model dans le Registry MLflow. Une seule version (version 1), avec l'alias champion.](captures/07_mlflow_registry_champion.png)

## Difficultés rencontrées et solutions

- L'inscription DagsHub est fermée (figure 1). Nous avons mis un serveur MLflow dans docker compose. Le dépôt DagsHub du groupe existe grâce à Adrien, et les 2 runs y sont (figures 9 et 10). Le passage complet à DagsHub se fait par trois lignes dans `.env`.
- Un nom de colonne finit par une tabulation invisible. Sans `df.columns.str.strip()`, ce nom ne correspond à rien quand on le tape. Nous l'avons vu en affichant les noms avec `repr` (figure 3).
- Au premier essai, MLflow affichait un long message sur `git` dans chaque log, car l'image Airflow n'a pas git. La variable `GIT_PYTHON_REFRESH=quiet` dans le compose l'a fait disparaître. Nous avons supprimé ces deux premiers runs et refait les deux runs propres montrés ici.
- Les ports 8080 et 5000 étaient déjà pris sur la machine pilote par d'autres projets. Nous ne les avons pas arrêtés : Airflow est sur 8090 et MLflow sur 5050.

## Ce que nous n'avons pas fait

- Le code est sur GitHub (https://github.com/qle107/academic_churn-mlops). Nous n'avons pas pu le pousser sur le dépôt DagsHub : il faut le jeton du propriétaire (AdrienDuval).
- Le DAG et le Registry (alias champion) n'ont tourné que sur le MLflow local. Sur DagsHub, il n'y a pas encore de modèle enregistré.
- Pas de bonus (niveau 2).
- La vidéo et la slide de contribution restent à faire avec le groupe.
- Les captures Airflow sont en anglais : Airflow 3.0.0 n'a pas encore d'interface en français.
