"""
Módulo de inferência — Sistema Inteligente de Vendas Black Friday
"""

from pathlib import Path

import joblib
import pandas as pd

from preprocessamento import CATEGORICAL_BASE, NUMERIC_BASE

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos"


def load_models() -> tuple:
    category_model = joblib.load(MODELS_DIR / "modelo_categoria.joblib")
    payment_model = joblib.load(MODELS_DIR / "modelo_pagamento.joblib")
    age_model = joblib.load(MODELS_DIR / "modelo_idade.joblib")
    return category_model, payment_model, age_model


def build_circumstance_row(circumstance: dict) -> pd.DataFrame:
    required = set(CATEGORICAL_BASE + NUMERIC_BASE)
    missing = required - set(circumstance.keys())
    if missing:
        raise ValueError(f"Atributos faltando na circunstância: {sorted(missing)}")

    return pd.DataFrame([{col: circumstance[col] for col in CATEGORICAL_BASE + NUMERIC_BASE}])


def predict_sale(circumstance: dict) -> dict[str, str]:
    category_model, payment_model, age_model = load_models()

    base = build_circumstance_row(circumstance)
    category = category_model.predict(base)[0]

    payment_input = base.copy()
    payment_input["product_category"] = category
    payment = payment_model.predict(payment_input)[0]

    age_input = payment_input.copy()
    age_input["payment_method"] = payment
    age_group = age_model.predict(age_input)[0]

    return {
        "product_category": category,
        "payment_method": payment,
        "age_group": age_group,
    }


def main() -> None:
    exemplo = {
        "city": "Miami",
        "customer_segment": "VIP",
        "purchase_period": "tarde",
        "original_price": 399.61,
        "discount_pct": 40,
        "final_price": 239.77,
        "quantity": 1,
        "purchase_amount": 239.77,
        "is_weekend": 1,
        "is_black_friday": 1,
    }

    print("Circunstância de venda:")
    for key, value in exemplo.items():
        print(f"  {key}: {value}")

    resultado = predict_sale(exemplo)

    print("\nPredições do sistema inteligente:")
    print(f"  Categoria do produto: {resultado['product_category']}")
    print(f"  Método de pagamento:  {resultado['payment_method']}")
    print(f"  Faixa etária:         {resultado['age_group']}")


if __name__ == "__main__":
    main()
