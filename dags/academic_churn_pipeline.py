"""Pipeline du jeu F : preparer -> entrainer (reglage retenu) -> enregistrer si meilleur."""
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

SCRIPTS = "/opt/airflow/scripts"
DATA = "/opt/airflow/data"

with DAG(
    dag_id="academic_churn_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    params={"raw_file": Param("students_dropout.csv", type="string", description="fichier CSV dans data/")},
    tags=["projet-final", "academic_churn"],
) as dag:
    prepare_data = BashOperator(
        task_id="prepare_data",
        bash_command=f"python {SCRIPTS}/prepare_data.py --raw {DATA}/{{{{ params.raw_file }}}}",
    )
    train = BashOperator(
        task_id="train",
        bash_command=f"python {SCRIPTS}/train.py --model logreg --class-weight balanced",
    )
    register_if_better = BashOperator(
        task_id="register_if_better",
        bash_command=f"python {SCRIPTS}/register_if_better.py --metric recall",
    )

    prepare_data >> train >> register_if_better
