FROM apache/airflow:3.0.0
# mlflow-skinny = client MLflow sans le serveur (evite de casser les dependances d'Airflow)
RUN pip install --no-cache-dir mlflow-skinny==2.22.0 scikit-learn==1.6.1 pandas
