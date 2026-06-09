"""
Sistema Inteligente — Vendas Black Friday

Treina 3 modelos encadeados:
  1. product_category  (circunstância de venda)
  2. payment_method    (circunstância + categoria)
  3. age_group         (circunstância + categoria + pagamento)
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from preprocessamento import (
    TARGET_AGE,
    TARGET_CATEGORY,
    TARGET_PAYMENT,
    features_for_age,
    features_for_category,
    features_for_payment,
    load_and_prepare,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos"
RANDOM_STATE = 42


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
        ]
    )


def build_estimators(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
                ),
            ]
        ),
        "SVM": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LinearSVC(C=1.0, random_state=RANDOM_STATE, max_iter=2000),
                ),
            ]
        ),
        "Regressão Logística": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def train_best_model(
    task_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    model_filename: str,
) -> tuple[Pipeline, str, float]:
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\n{'=' * 60}")
    print(f"TAREFA: {task_name}")
    print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")
    print(f"Atributos: {list(X.columns)}")
    print("=" * 60)

    preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    estimators = build_estimators(preprocessor)

    results: list[tuple[str, float, Pipeline]] = []

    for name, pipeline in estimators.items():
        print(f"\nTreinando {name}...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append((name, acc, pipeline))
        print(f"  Acurácia: {acc:.4f}")

    results.sort(key=lambda item: item[1], reverse=True)
    best_name, best_acc, best_model = results[0]

    print(f"\nMelhor estimador: {best_name} (acurácia: {best_acc:.4f})")
    print("\nRelatório do melhor modelo:")
    print(classification_report(y_test, best_model.predict(X_test)))

    print("\nComparação:")
    for name, acc, _ in results:
        marker = " <-- produção" if name == best_name else ""
        print(f"  {name}: {acc:.4f}{marker}")

    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / model_filename
    joblib.dump(best_model, model_path)
    print(f"\nModelo salvo em: {model_path}")

    return best_model, best_name, best_acc


def main() -> None:
    df = load_and_prepare()

    print(f"Dataset: {len(df)} registros")
    print("\nAtributos removidos (não generalizáveis): transaction_id, customer_id,")
    print("product_id, gender, purchase_date, purchase_hour (convertido em purchase_period)")

    summary = []

    _, name_cat, acc_cat = train_best_model(
        "Categoria do produto (product_category)",
        features_for_category(df),
        df[TARGET_CATEGORY],
        "modelo_categoria.joblib",
    )
    summary.append(("Categoria do produto", name_cat, acc_cat))

    _, name_pay, acc_pay = train_best_model(
        "Método de pagamento (payment_method)",
        features_for_payment(df),
        df[TARGET_PAYMENT],
        "modelo_pagamento.joblib",
    )
    summary.append(("Método de pagamento", name_pay, acc_pay))

    _, name_age, acc_age = train_best_model(
        "Faixa etária (age_group)",
        features_for_age(df),
        df[TARGET_AGE],
        "modelo_idade.joblib",
    )
    summary.append(("Faixa etária", name_age, acc_age))

    print("\n" + "=" * 60)
    print("RESUMO DO SISTEMA INTELIGENTE (3 MODELOS)")
    print("=" * 60)
    for task, estimator, accuracy in summary:
        print(f"  {task}: {estimator} — acurácia {accuracy:.4f}")

    print("\nFluxo: circunstância -> categoria -> pagamento -> faixa etária")
    print("Execute inferencia.py para testar uma venda.")


if __name__ == "__main__":
    main()
