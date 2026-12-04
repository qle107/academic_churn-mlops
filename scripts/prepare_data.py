"""Prepare le jeu F (abandon des etudiants) : lecture, cible, controles, decoupage train/test."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "abandon"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="fichier CSV brut")
    parser.add_argument("--out", default="/opt/airflow/data/processed")
    args = parser.parse_args()

    # code de la fiche F
    df = pd.read_csv(args.raw, sep=";")
    df.columns = df.columns.str.strip()                          # tabulation invisible dans un nom
    df["abandon"] = (df["Target"] == "Dropout").astype(int)     # 1 = abandon
    df = df.drop(columns=["Target"])

    # controles : on arrete le pipeline si les donnees ne sont pas propres
    assert len(df) > 0, "fichier vide"
    assert df.columns.is_unique, "noms de colonnes en double"
    assert df.isna().sum().sum() == 0, "valeurs manquantes"
    assert set(df[TARGET].unique()) <= {0, 1}, "cible non binaire"
    non_num = df.select_dtypes(exclude="number").columns.tolist()
    assert not non_num, f"colonnes non numeriques : {non_num}"

    taux = df[TARGET].mean()
    print(f"Lignes : {len(df)}, variables : {df.shape[1] - 1}")
    print(f"Cas positifs (abandon = 1) : {df[TARGET].sum()} soit {taux:.1%}")

    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"train : {len(train)} lignes, test : {len(test)} lignes -> {out}")


if __name__ == "__main__":
    main()
