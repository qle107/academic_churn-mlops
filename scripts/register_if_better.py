"""Champion / challenger : enregistre le dernier run seulement s'il bat le champion sur le recall."""
import argparse
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "academic_churn-model"
ALIAS = "champion"


def is_better(new, old, min_gain):
    """Le challenger gagne seulement s'il depasse le champion d'au moins min_gain."""
    return old is None or new > old + min_gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id-file", default="/opt/airflow/data/processed/last_run_id.txt")
    parser.add_argument("--metric", default="recall")
    parser.add_argument("--min-gain", type=float, default=0.001)
    args = parser.parse_args()

    client = MlflowClient()
    run_id = Path(args.run_id_file).read_text().strip()
    new = client.get_run(run_id).data.metrics[args.metric]
    print(f"Challenger : run {run_id}, {args.metric} = {new:.4f}")

    try:
        champ = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        old = client.get_run(champ.run_id).data.metrics[args.metric]
        print(f"Champion actuel : version {champ.version}, {args.metric} = {old:.4f}")
    except MlflowException:
        old = None
        print("Pas encore de champion pour", MODEL_NAME)

    if not is_better(new, old, args.min_gain):
        print(f"Pas mieux que le champion (gain < {args.min_gain}) : aucune nouvelle version creee.")
        return

    mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
    print(f"Nouveau champion : {MODEL_NAME} version {mv.version}, alias '{ALIAS}'")


# auto-controle de la regle de decision
assert is_better(0.7, None, 0.001) and is_better(0.72, 0.70, 0.001)
assert not is_better(0.70, 0.70, 0.001) and not is_better(0.69, 0.70, 0.001)

if __name__ == "__main__":
    main()
