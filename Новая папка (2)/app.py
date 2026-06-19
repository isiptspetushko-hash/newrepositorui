from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from wordcloud import WordCloud

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare_data import DB_PATH, PRODUCTS, sentiment_from_rating
from train_models import (
    BEST_MODEL_PATH,
    CLUSTER_SUMMARY_PATH,
    CLUSTERS_PATH,
    METRICS_PATH,
    REPORT_PATH,
    ROC_POINTS_PATH,
    STOPWORDS,
    TUNED_METRICS_PATH,
    frequent_negative_words,
    top_products_by_positive_share,
    transform_texts,
)


ROOT = Path(__file__).resolve().parent
APP_LOG_PATH = ROOT / "app.log"

logging.basicConfig(
    filename=APP_LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | user_id=%(user_id)s | action=%(action)s | result=%(result)s",
    encoding="utf-8",
)

st.set_page_config(page_title="Анализ отзывов", layout="wide")


def log_action(user_id: str, action: str, result: str) -> None:
    logging.info("", extra={"user_id": user_id, "action": action, "result": result})


def mask_personal_data(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email]", text)
    text = re.sub(r"(\+?\d[\d\s()\-]{8,}\d)", "[phone]", text)
    text = re.sub(r"\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b", "[card]", text)
    text = re.sub(r"(меня зовут|имя)\s+[А-ЯЁA-Z][а-яёa-z]+(?:\s+[А-ЯЁA-Z][а-яёa-z]+)?", r"\1 [name]", text)
    return text


def get_user_id() -> str:
    if "user_id" not in st.session_state:
        st.session_state.user_id = f"web_{uuid.uuid4().hex[:10]}"
    return st.session_state.user_id


@st.cache_resource
def load_model_artifact():
    if BEST_MODEL_PATH.exists():
        return joblib.load(BEST_MODEL_PATH)
    return None


def read_reviews() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM reviews ORDER BY date DESC, id DESC", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df


def save_review(text: str, rating: int, product: str, user: str, sentiment: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO reviews (text, rating, product, date, user, sentiment)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (text, rating, product, date.today().isoformat(), user, sentiment),
        )


def predict_sentiment(text: str) -> tuple[str, float]:
    artifact = load_model_artifact()
    if artifact is None:
        return "модель не обучена", 0.0
    embeddings = transform_texts([text], artifact["embedding_config"])
    probabilities = artifact["classifier"].predict_proba(embeddings)[0]
    positive_probability = float(probabilities[1])
    if positive_probability >= 0.5:
        return "позитивный", positive_probability * 100
    return "негативный", (1 - positive_probability) * 100


def recommend_products(df: pd.DataFrame, user_id: str, limit: int = 5) -> pd.DataFrame:
    ratings = df.pivot_table(index="user", columns="product", values="rating", aggfunc="mean")
    if user_id not in ratings.index:
        popular = (
            df.groupby("product")
            .agg(score=("rating", "mean"), reviews=("rating", "count"))
            .sort_values(["score", "reviews"], ascending=False)
            .head(limit)
            .reset_index()
        )
        popular["reason"] = "популярно среди покупателей"
        return popular

    target = ratings.loc[user_id]
    similarities = ratings.corrwith(target, axis=1).drop(labels=[user_id], errors="ignore").dropna()
    similarities = similarities[similarities > 0].sort_values(ascending=False).head(8)

    if similarities.empty:
        candidates = df.loc[~df["product"].isin(target.dropna().index)]
        fallback = candidates.groupby("product").agg(score=("rating", "mean"), reviews=("rating", "count"))
        result = fallback.sort_values(["score", "reviews"], ascending=False).head(limit).reset_index()
        result["reason"] = "по среднему рейтингу"
        return result

    scores = {}
    rated_products = set(target.dropna().index)
    for similar_user, similarity in similarities.items():
        user_ratings = ratings.loc[similar_user].dropna()
        for product, rating in user_ratings.items():
            if product not in rated_products:
                scores.setdefault(product, []).append(float(rating) * float(similarity))

    if not scores:
        return recommend_products(df.loc[df["user"] != user_id], "new_user", limit)

    result = pd.DataFrame(
        [
            {"product": product, "score": sum(values) / len(values), "reviews": len(values)}
            for product, values in scores.items()
        ]
    ).sort_values("score", ascending=False)
    result["reason"] = "похожие пользователи оценили высоко"
    return result.head(limit)


def make_wordcloud(df: pd.DataFrame) -> BytesIO:
    text = " ".join(df["text"].astype(str))
    cloud = WordCloud(
        width=1100,
        height=430,
        background_color="white",
        colormap="viridis",
        stopwords=STOPWORDS,
        font_path=None,
    ).generate(text)
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    buffer.seek(0)
    return buffer


def forecast_reviews(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    daily = df.groupby(df["date"].dt.date).size().reset_index(name="reviews")
    daily["day_number"] = range(len(daily))
    model = LinearRegression()
    model.fit(daily[["day_number"]], daily["reviews"])
    future = pd.DataFrame(
        {
            "date": [daily["date"].max() + timedelta(days=i) for i in range(1, horizon + 1)],
            "day_number": range(len(daily), len(daily) + horizon),
        }
    )
    future["forecast"] = model.predict(future[["day_number"]]).round().clip(min=0).astype(int)
    return future[["date", "forecast"]]


def product_stats(df: pd.DataFrame) -> pd.DataFrame:
    stat = (
        df.assign(is_positive=df["sentiment"].eq("positive"))
        .groupby("product")
        .agg(
            average_rating=("rating", "mean"),
            reviews_count=("rating", "count"),
            positive_share=("is_positive", "mean"),
        )
        .reset_index()
    )
    stat["average_rating"] = stat["average_rating"].round(2)
    stat["positive_share"] = (stat["positive_share"] * 100).round(1)
    return stat.sort_values(["average_rating", "reviews_count"], ascending=False)


def main_page(df: pd.DataFrame, user_id: str) -> None:
    st.title("Анализ отзывов интернет-магазина")
    st.caption(f"Текущий пользователь: {user_id}")
    log_action(user_id, "open_page", "Главная")

    col_form, col_recs = st.columns([1.05, 0.95])
    with col_form:
        st.subheader("Новый отзыв")
        with st.form("review_form", clear_on_submit=True):
            product = st.selectbox("Товар", PRODUCTS)
            rating = st.slider("Оценка", 1, 5, 5)
            text = st.text_area("Текст отзыва", height=140)
            submitted = st.form_submit_button("Отправить отзыв")

        if submitted:
            if not text.strip():
                log_action(user_id, "submit_review", "empty_text")
                st.warning("Введите текст отзыва.")
            else:
                clean_text = mask_personal_data(text.strip())
                predicted_label, confidence = predict_sentiment(clean_text)
                sentiment = sentiment_from_rating(rating)
                save_review(clean_text, rating, product, user_id, sentiment)
                log_action(user_id, "submit_review", f"{predicted_label}; confidence={confidence:.1f}")
                st.success(f"Сохранено. Модель считает отзыв: {predicted_label}, уверенность {confidence:.1f}%.")
                if clean_text != text.strip():
                    st.info("Персональные данные в тексте были автоматически скрыты.")
                st.rerun()

    with col_recs:
        st.subheader("Рекомендации")
        recs = recommend_products(df, user_id)
        log_action(user_id, "recommendations", f"count={len(recs)}")
        st.dataframe(
            recs.rename(
                columns={
                    "product": "Товар",
                    "score": "Ожидаемая оценка",
                    "reviews": "Сигналов",
                    "reason": "Причина",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего отзывов", len(df))
    c2.metric("Средняя оценка", f"{df['rating'].mean():.2f}")
    c3.metric("Доля позитива", f"{(df['sentiment'].eq('positive').mean() * 100):.1f}%")
    c4.metric("Товаров", df["product"].nunique())

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение оценок")
        st.bar_chart(df["rating"].value_counts().sort_index())
    with right:
        st.subheader("Динамика отзывов")
        daily = df.groupby(df["date"].dt.date).size().reset_index(name="reviews")
        st.line_chart(daily, x="date", y="reviews")

    st.subheader("Облако слов")
    st.image(make_wordcloud(df), width="stretch")

    st.subheader("Прогноз количества отзывов на 7 дней")
    st.dataframe(forecast_reviews(df), hide_index=True, width="stretch")


def analytics_page(df: pd.DataFrame, user_id: str) -> None:
    st.title("Аналитика")
    log_action(user_id, "open_page", "Аналитика")

    st.subheader("Топ товаров по доле позитива")
    st.dataframe(top_products_by_positive_share(df), hide_index=True, width="stretch")

    st.subheader("5 частых слов в негативных отзывах")
    words = pd.DataFrame(frequent_negative_words(df), columns=["word", "count"])
    st.dataframe(words, hide_index=True, width="stretch")

    if REPORT_PATH.exists():
        st.subheader("student_report.png")
        st.image(str(REPORT_PATH), width="stretch")


def models_page(user_id: str) -> None:
    st.title("Сравнение моделей")
    log_action(user_id, "open_page", "Сравнение моделей")

    if TUNED_METRICS_PATH.exists():
        tuned = pd.read_csv(TUNED_METRICS_PATH)
        st.subheader("Метрики до и после GridSearchCV")
        st.dataframe(tuned, hide_index=True, width="stretch")

        chart = px.bar(
            tuned,
            x="Model",
            y="F1",
            color="Stage",
            barmode="group",
            title="F1 до и после подбора гиперпараметров",
        )
        st.plotly_chart(chart, width="stretch")

    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        best = metrics.sort_values("F1", ascending=False).iloc[0]
        st.info(f"Лучшая модель после подбора: {best['Model']} с F1 = {best['F1']:.3f}.")

    if ROC_POINTS_PATH.exists():
        roc = pd.read_csv(ROC_POINTS_PATH)
        fig = px.line(roc, x="FPR", y="TPR", color="Model", title="ROC-кривые моделей")
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
        st.plotly_chart(fig, width="stretch")


def clusters_page(user_id: str) -> None:
    st.title("Кластеризация отзывов")
    log_action(user_id, "open_page", "Кластеры")

    if not CLUSTERS_PATH.exists() or not CLUSTER_SUMMARY_PATH.exists():
        st.warning("Файлы кластеризации не найдены. Запустите: python train_models.py")
        return

    clusters = pd.read_csv(CLUSTERS_PATH)
    summary = pd.read_csv(CLUSTER_SUMMARY_PATH)
    method = st.radio("Метод кластеризации", ["KMeans", "DBSCAN"], horizontal=True)
    cluster_column = "kmeans_cluster" if method == "KMeans" else "dbscan_cluster"

    fig = px.scatter(
        clusters,
        x="pca_x",
        y="pca_y",
        color=cluster_column,
        hover_data=["product", "rating", "sentiment"],
        title=f"{method}: визуализация через PCA",
    )
    selection = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points")

    st.subheader("Описание кластеров")
    st.dataframe(summary[summary["method"] == method], hide_index=True, width="stretch")

    selected_cluster = None
    if selection and selection.selection.points:
        point_index = selection.selection.points[0]["point_index"]
        selected_cluster = clusters.iloc[point_index][cluster_column]
    else:
        selected_cluster = st.selectbox("Показать примеры из кластера", sorted(clusters[cluster_column].unique()))

    examples = clusters[clusters[cluster_column] == selected_cluster].head(10)
    log_action(user_id, "cluster_examples", f"{method}; cluster={selected_cluster}; count={len(examples)}")
    st.subheader(f"Примеры отзывов из кластера {selected_cluster}")
    st.dataframe(examples[["text", "product", "rating", "sentiment"]], hide_index=True, width="stretch")


def products_page(df: pd.DataFrame, user_id: str) -> None:
    st.title("Статистика по товарам")
    log_action(user_id, "open_page", "Товары")
    st.dataframe(
        product_stats(df).rename(
            columns={
                "product": "Товар",
                "average_rating": "Средний рейтинг",
                "reviews_count": "Количество отзывов",
                "positive_share": "Доля позитива, %",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def logs_page(user_id: str) -> None:
    st.title("Журнал приложения")
    log_action(user_id, "open_page", "Логи")
    password = st.text_input("Пароль администратора", type="password")
    if password != "admin":
        st.info("Введите пароль администратора.")
        return
    if not APP_LOG_PATH.exists():
        st.warning("Файл app.log пока не создан.")
        return
    lines = APP_LOG_PATH.read_text(encoding="utf-8").splitlines()[-50:]
    st.code("\n".join(lines), language="text")


def main() -> None:
    if not DB_PATH.exists():
        st.error("База reviews.db не найдена. Запустите: python prepare_data.py")
        return

    user_id = get_user_id()
    df = read_reviews()
    page = st.sidebar.radio(
        "Раздел",
        ["Главная", "Аналитика", "Сравнение моделей", "Кластеры", "Товары", "Логи"],
    )

    if page == "Главная":
        main_page(df, user_id)
    elif page == "Аналитика":
        analytics_page(df, user_id)
    elif page == "Сравнение моделей":
        models_page(user_id)
    elif page == "Кластеры":
        clusters_page(user_id)
    elif page == "Товары":
        products_page(df, user_id)
    else:
        logs_page(user_id)


if __name__ == "__main__":
    main()
