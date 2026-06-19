from __future__ import annotations

import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
DB_PATH = ROOT / "reviews.db"
MODELS_DIR = ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_sentiment_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.csv"
TUNED_METRICS_PATH = MODELS_DIR / "model_metrics_before_after.csv"
ROC_POINTS_PATH = MODELS_DIR / "roc_points.csv"
CLUSTERS_PATH = MODELS_DIR / "review_clusters.csv"
CLUSTER_SUMMARY_PATH = MODELS_DIR / "cluster_summary.csv"
REPORT_PATH = ROOT / "student_report.png"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

STOPWORDS = {
    "и", "в", "на", "с", "за", "но", "не", "что", "это", "как", "так", "по",
    "товар", "очень", "всё", "все", "итог", "покупкой", "через", "для", "без",
    "есть", "был", "была", "были", "при", "мне", "его", "еще", "уже",
}


def load_reviews() -> pd.DataFrame:
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            return pd.read_sql_query("SELECT * FROM reviews", conn)
    return pd.read_csv(DATA_PATH)


def text_to_embeddings(texts: pd.Series | list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    clean_texts = [str(text) for text in texts]
    if SentenceTransformer is not None:
        try:
            encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
            embeddings = encoder.encode(clean_texts, show_progress_bar=False, normalize_embeddings=True)
            return np.asarray(embeddings), {
                "type": "sentence_transformer",
                "model_name": EMBEDDING_MODEL_NAME,
            }
        except Exception as exc:
            print(f"SentenceTransformer unavailable, using TF-IDF fallback: {exc}")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300)
    matrix = vectorizer.fit_transform(clean_texts)
    components = min(50, matrix.shape[1] - 1)
    if components >= 2:
        reducer = TruncatedSVD(n_components=components, random_state=42)
        embeddings = reducer.fit_transform(matrix)
    else:
        reducer = None
        embeddings = matrix.toarray()
    return embeddings, {
        "type": "tfidf_fallback",
        "vectorizer": vectorizer,
        "reducer": reducer,
    }


def transform_texts(texts: list[str], embedding_config: dict[str, Any]) -> np.ndarray:
    clean_texts = [str(text) for text in texts]
    if embedding_config["type"] == "sentence_transformer":
        encoder = SentenceTransformer(embedding_config["model_name"])
        return np.asarray(encoder.encode(clean_texts, show_progress_bar=False, normalize_embeddings=True))

    matrix = embedding_config["vectorizer"].transform(clean_texts)
    reducer = embedding_config.get("reducer")
    if reducer is not None:
        return reducer.transform(matrix)
    return matrix.toarray()


def model_definitions() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1200, random_state=42),
            {
                "C": [0.3, 1.0],
                "solver": ["lbfgs", "liblinear"],
                "class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [80, 160],
                "max_depth": [None, 6],
                "min_samples_split": [2, 4],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=42),
            {
                "n_estimators": [40, 80],
                "max_depth": [2, 3],
                "learning_rate": [0.08, 0.16],
            },
        ),
        "MLPClassifier": (
            MLPClassifier(max_iter=800, random_state=42, early_stopping=True),
            {
                "hidden_layer_sizes": [(32,), (64,)],
                "activation": ["relu", "tanh"],
                "alpha": [0.0001, 0.001],
            },
        ),
        "CatBoost": (
            CatBoostClassifier(verbose=False, random_seed=42, allow_writing_files=False),
            {
                "iterations": [40, 80],
                "depth": [3, 4],
                "learning_rate": [0.08, 0.16],
            },
        ),
    }


def metric_row(name: str, stage: str, y_true: pd.Series, pred: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    return {
        "Model": name,
        "Stage": stage,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, proba),
    }


def train_and_compare(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    y = (df["sentiment"] == "positive").astype(int)
    embeddings, embedding_config = text_to_embeddings(df["text"])
    x_train, x_test, y_train, y_test = train_test_split(
        embeddings,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    rows = []
    roc_rows = []
    tuned_models: dict[str, Any] = {}

    for name, (base_model, grid) in model_definitions().items():
        print(f"Training {name} baseline")
        base_model.fit(x_train, y_train)
        base_pred = base_model.predict(x_test)
        base_proba = base_model.predict_proba(x_test)[:, 1]
        rows.append(metric_row(name, "Before tuning", y_test, base_pred, base_proba))

        print(f"GridSearchCV for {name}")
        search = GridSearchCV(
            estimator=base_model,
            param_grid=grid,
            scoring="f1",
            cv=3,
            n_jobs=1,
        )
        search.fit(x_train, y_train)
        tuned = search.best_estimator_
        tuned_pred = tuned.predict(x_test)
        tuned_proba = tuned.predict_proba(x_test)[:, 1]
        tuned_row = metric_row(name, "After tuning", y_test, tuned_pred, tuned_proba)
        tuned_row["BestParams"] = search.best_params_
        rows.append(tuned_row)
        tuned_models[name] = tuned

        fpr, tpr, _ = roc_curve(y_test, tuned_proba)
        for x, y_value in zip(fpr, tpr):
            roc_rows.append({"Model": name, "FPR": x, "TPR": y_value})

    metrics = pd.DataFrame(rows)
    after = metrics[metrics["Stage"] == "After tuning"].sort_values("F1", ascending=False)
    best_name = str(after.iloc[0]["Model"])
    best_classifier = tuned_models[best_name]
    best_classifier.fit(embeddings, y)

    pd.DataFrame(roc_rows).to_csv(ROC_POINTS_PATH, index=False, encoding="utf-8-sig")
    artifact = {
        "classifier": best_classifier,
        "model_name": best_name,
        "embedding_config": embedding_config,
        "embedding_model_name": embedding_config.get("model_name", "TF-IDF fallback"),
    }
    return artifact, metrics.sort_values(["Model", "Stage"]).reset_index(drop=True)


def predict_sentiment(text: str, artifact: dict[str, Any]) -> tuple[str, float]:
    embeddings = transform_texts([text], artifact["embedding_config"])
    probabilities = artifact["classifier"].predict_proba(embeddings)[0]
    positive_probability = float(probabilities[1])
    if positive_probability >= 0.5:
        return "позитивный", positive_probability * 100
    return "негативный", (1 - positive_probability) * 100


def top_products_by_positive_share(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    stat = (
        df.assign(is_positive=df["sentiment"].eq("positive"))
        .groupby("product")
        .agg(
            positive_share=("is_positive", "mean"),
            reviews_count=("text", "count"),
            average_rating=("rating", "mean"),
        )
        .sort_values(["positive_share", "reviews_count"], ascending=[False, False])
        .head(top_n)
        .reset_index()
    )
    stat["positive_share"] = stat["positive_share"] * 100
    return stat


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[а-яёa-z]{3,}", str(text).lower())
    return [word for word in words if word not in STOPWORDS and not word.startswith("user")]


def frequent_negative_words(df: pd.DataFrame, top_n: int = 5) -> list[tuple[str, int]]:
    negative_text = " ".join(df.loc[df["sentiment"].eq("negative"), "text"].astype(str)).lower()
    return Counter(tokenize(negative_text)).most_common(top_n)


def build_clusters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    embeddings, _ = text_to_embeddings(df["text"])
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    dbscan = DBSCAN(eps=0.45, min_samples=4)

    result = df.copy().reset_index(drop=True)
    result["pca_x"] = coords[:, 0]
    result["pca_y"] = coords[:, 1]
    result["kmeans_cluster"] = kmeans.fit_predict(embeddings)
    result["dbscan_cluster"] = dbscan.fit_predict(embeddings)
    result["is_positive"] = result["sentiment"].eq("positive").astype(int)

    summary_rows = []
    for method, column in [("KMeans", "kmeans_cluster"), ("DBSCAN", "dbscan_cluster")]:
        for cluster_id, group in result.groupby(column):
            words = Counter(tokenize(" ".join(group["text"].astype(str)))).most_common(10)
            summary_rows.append(
                {
                    "method": method,
                    "cluster": int(cluster_id),
                    "reviews_count": int(len(group)),
                    "positive_share": round(float(group["is_positive"].mean() * 100), 2),
                    "top_words": ", ".join(word for word, _ in words),
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values(["method", "cluster"])
    return result, summary


def create_report(df: pd.DataFrame, metrics: pd.DataFrame, artifact: dict[str, Any]) -> None:
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.9])

    ax_rating = fig.add_subplot(grid[0, 0])
    sns.countplot(data=df, x="rating", hue="rating", palette="viridis", legend=False, ax=ax_rating)
    ax_rating.set_title("Распределение оценок")
    ax_rating.set_xlabel("Оценка")
    ax_rating.set_ylabel("Количество отзывов")

    ax_daily = fig.add_subplot(grid[0, 1])
    daily = df.assign(date=pd.to_datetime(df["date"])).groupby("date").size().reset_index(name="count")
    sns.lineplot(data=daily, x="date", y="count", marker="o", ax=ax_daily)
    ax_daily.set_title("Динамика отзывов по дням")
    ax_daily.set_xlabel("Дата")
    ax_daily.set_ylabel("Отзывы")
    ax_daily.tick_params(axis="x", rotation=30)

    ax_products = fig.add_subplot(grid[1, 0])
    top_products = top_products_by_positive_share(df)
    sns.barplot(
        data=top_products,
        y="product",
        x="positive_share",
        hue="product",
        palette="crest",
        legend=False,
        ax=ax_products,
    )
    ax_products.set_title("Топ товаров по доле позитива")
    ax_products.set_xlabel("Позитивные отзывы, %")
    ax_products.set_ylabel("")
    ax_products.set_xlim(0, 100)

    ax_metrics = fig.add_subplot(grid[1, 1])
    ax_metrics.axis("off")
    after = metrics[metrics["Stage"] == "After tuning"].copy()
    table_data = after[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].copy()
    for column in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
        table_data[column] = table_data[column].map(lambda value: f"{value:.3f}")
    table = ax_metrics.table(cellText=table_data.values, colLabels=table_data.columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax_metrics.set_title("5 моделей после GridSearchCV")

    ax_text = fig.add_subplot(grid[2, :])
    ax_text.axis("off")
    demo_label, demo_conf = predict_sentiment("Отличный товар, быстрая доставка и хорошее качество", artifact)
    negative_words = ", ".join(f"{word} ({count})" for word, count in frequent_negative_words(df))
    best_model = after.sort_values("F1", ascending=False).iloc[0]["Model"]
    summary = (
        f"Лучшая модель: {best_model}\n"
        f"Векторизация отзывов: {artifact['embedding_model_name']}\n"
        f"Пример predict_sentiment: позитивный отзыв -> {demo_label}, уверенность {demo_conf:.1f}%\n"
        f"5 частых слов в негативных отзывах: {negative_words}\n"
        "Вывод: после GridSearchCV сравниваются Accuracy, Precision, Recall, F1 и ROC-AUC для пяти моделей."
    )
    ax_text.text(0.01, 0.9, summary, fontsize=13, va="top")

    fig.suptitle("Student report: анализ отзывов интернет-магазина", fontsize=20, weight="bold")
    fig.tight_layout()
    fig.savefig(REPORT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_reviews()
    artifact, metrics = train_and_compare(df)
    clusters, cluster_summary = build_clusters(df)

    joblib.dump(artifact, BEST_MODEL_PATH)
    metrics.to_csv(TUNED_METRICS_PATH, index=False, encoding="utf-8-sig")
    metrics[metrics["Stage"] == "After tuning"].to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    clusters.to_csv(CLUSTERS_PATH, index=False, encoding="utf-8-sig")
    cluster_summary.to_csv(CLUSTER_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    create_report(df, metrics, artifact)

    print(metrics.to_string(index=False))
    print(f"Saved best model to {BEST_MODEL_PATH}")
    print(f"Saved tuned metrics to {TUNED_METRICS_PATH}")
    print(f"Saved clusters to {CLUSTERS_PATH}")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
