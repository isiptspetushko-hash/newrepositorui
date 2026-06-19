from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
DB_PATH = ROOT / "reviews.db"


PRODUCTS = [
    "Смартфон Nova X",
    "Ноутбук Atlas 14",
    "Наушники BeatAir",
    "Фитнес-браслет Pulse",
    "Кофемашина Barista",
    "Робот-пылесос CleanBot",
    "Планшет TabOne",
    "Умная колонка VoiceBox",
    "Электрочайник QuickHeat",
    "Монитор Vision 27",
]

POSITIVE_TEMPLATES = [
    "Отличный товар, работает стабильно, покупкой очень доволен",
    "Качество хорошее, доставка быстрая, всё понравилось",
    "Удобный и надежный товар, рекомендую к покупке",
    "Приятная цена, красивый дизайн и понятная настройка",
    "Пользуюсь каждый день, никаких проблем не заметил",
    "Товар полностью оправдал ожидания, качество на высоте",
    "Хорошая упаковка, быстро подключился и работает без сбоев",
]

NEGATIVE_TEMPLATES = [
    "Плохое качество, товар быстро сломался и разочаровал",
    "Доставка долгая, упаковка повреждена, впечатление ужасное",
    "Не рекомендую, работает нестабильно и часто зависает",
    "Слабая батарея, шумит, цена явно завышена",
    "Пришел брак, пришлось обращаться в поддержку",
    "Описание не совпадает с реальностью, покупкой недоволен",
    "Через несколько дней появились проблемы, качество низкое",
]

NEUTRAL_TEMPLATES = [
    "Обычный товар, есть плюсы и минусы, пользоваться можно",
    "В целом нормально, но ожидал немного большего качества",
    "Работает приемлемо, хотя доставка была не самой быстрой",
    "Средний вариант за свои деньги, без сильных впечатлений",
]


def sentiment_from_rating(rating: int) -> str:
    return "positive" if rating >= 4 else "negative"


def generate_dataset(rows_count: int = 240) -> pd.DataFrame:
    random.seed(42)
    start = date(2026, 1, 1)
    users = [f"user_{i:03d}" for i in range(1, 61)]
    product_bias = {
        product: random.uniform(-0.6, 0.6)
        for product in PRODUCTS
    }

    rows = []
    for i in range(rows_count):
        product = random.choice(PRODUCTS)
        user = random.choice(users)
        review_date = start + timedelta(days=random.randint(0, 89))

        base = random.choices([5, 4, 3, 2, 1], weights=[28, 29, 18, 14, 11])[0]
        adjusted = round(max(1, min(5, base + product_bias[product])))
        rating = int(adjusted)

        if rating >= 4:
            text = random.choice(POSITIVE_TEMPLATES)
            extra = random.choice(["быстро", "удобно", "качественно", "стильно", "надежно"])
        elif rating <= 2:
            text = random.choice(NEGATIVE_TEMPLATES)
            extra = random.choice(["плохо", "брак", "долго", "слабый", "дорого"])
        else:
            text = random.choice(NEUTRAL_TEMPLATES)
            extra = random.choice(["нормально", "средне", "терпимо", "обычно"])

        rows.append(
            {
                "text": f"{text}. Товар: {product}. Итог: {extra}.",
                "rating": rating,
                "product": product,
                "date": review_date.isoformat(),
                "user": user,
                "sentiment": sentiment_from_rating(rating),
            }
        )

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def init_database(df: pd.DataFrame) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating INTEGER NOT NULL,
                product TEXT NOT NULL,
                date TEXT NOT NULL,
                user TEXT NOT NULL,
                sentiment TEXT NOT NULL
            )
            """
        )
        conn.execute("DELETE FROM reviews")
        df.to_sql("reviews", conn, if_exists="append", index=False)


def main() -> None:
    DATA_PATH.parent.mkdir(exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    init_database(df)
    print(f"Created {DATA_PATH} with {len(df)} rows")
    print(f"Created {DB_PATH}")


if __name__ == "__main__":
    main()
