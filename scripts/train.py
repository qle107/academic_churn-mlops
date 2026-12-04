"""Entraine un modele sur la cible abandon et trace le run dans l'experience MLflow academic_churn."""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "abandon"
EXPERIMENT = "academic_churn"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/opt/airflow/data/processed")
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    args = parser.parse_args()

    data = Path(args.data)
    train = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    cw = None if args.class_weight == "none" else "balanced"
    if args.model == "logreg":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=cw))
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight=cw)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{args.model}_{args.class_weight}") as run:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        mlflow.log_params({"model": args.model, "class_weight": args.class_weight, "n_train": len(train)})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
        for k, v in metrics.items():
            print(f"{k} = {v:.4f}")
        # le run_id passe a register_if_better par un fichier dans data/
        (data / "last_run_id.txt").write_text(run.info.run_id)
        print(f"run_id = {run.info.run_id}")


if __name__ == "__main__":
    main()
