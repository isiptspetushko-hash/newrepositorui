from __future__ import annotations

import numpy as np
import pandas as pd

from app import mask_personal_data, recommend_products
from prepare_data import generate_dataset
from train_models import metric_row, predict_sentiment


class DummyClassifier:
    def predict_proba(self, embeddings):
        return np.array([[0.12, 0.88]])


def test_mask_personal_data_phone_and_email():
    text = "Мой телефон +7 999 123-45-67 и email test@example.com"
    masked = mask_personal_data(text)
    assert "[phone]" in masked
    assert "[email]" in masked
    assert "test@example.com" not in masked


def test_mask_personal_data_name():
    text = "меня зовут Иван Петров, отзыв хороший"
    masked = mask_personal_data(text)
    assert "[name]" in masked
    assert "Иван Петров" not in masked


def test_predict_sentiment_with_dummy_artifact(monkeypatch):
    import train_models

    monkeypatch.setattr(train_models, "transform_texts", lambda texts, config: np.zeros((len(texts), 3)))
    artifact = {"classifier": DummyClassifier(), "embedding_config": {"type": "dummy"}}
    label, confidence = predict_sentiment("Отличный товар", artifact)
    assert label == "позитивный"
    assert confidence == 88.0


def test_generate_dataset_has_required_columns():
    df = generate_dataset(210)
    required = {"text", "rating", "product", "date", "user", "sentiment"}
    assert required.issubset(df.columns)
    assert len(df) >= 200


def test_metric_row_contains_main_metrics():
    row = metric_row(
        "Dummy",
        "Before tuning",
        pd.Series([0, 1, 1, 0]),
        np.array([0, 1, 0, 0]),
        np.array([0.1, 0.9, 0.4, 0.2]),
    )
    assert {"Accuracy", "Precision", "Recall", "F1", "ROC_AUC"}.issubset(row)
    assert row["Model"] == "Dummy"


def test_recommend_products_returns_items_for_existing_user():
    df = pd.DataFrame(
        [
            {"user": "u1", "product": "A", "rating": 5, "text": "good", "sentiment": "positive"},
            {"user": "u2", "product": "A", "rating": 5, "text": "good", "sentiment": "positive"},
            {"user": "u2", "product": "B", "rating": 5, "text": "good", "sentiment": "positive"},
            {"user": "u3", "product": "B", "rating": 4, "text": "good", "sentiment": "positive"},
        ]
    )
    recs = recommend_products(df, "u1", limit=2)
    assert not recs.empty
    assert "product" in recs.columns
