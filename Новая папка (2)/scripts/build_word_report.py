from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "Отчет_по_проекту_анализ_отзывов.docx"
CONTENT_WIDTH_DXA = 9360

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(34, 34, 34)
MUTED = RGBColor(95, 95, 95)
LIGHT_GRAY = "F2F4F7"
CALLOUT = "F4F6F9"


def set_run_font(run, size: float | None = None, color: RGBColor | None = None, bold: bool | None = None) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, start: int = 120, end: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths_dxa: list[int], indent_dxa: int = 120) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), str(indent_dxa))

    tbl_grid = table._tbl.tblGrid
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths_dxa:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        tbl_grid.append(grid_col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(widths_dxa[idx]))
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)


def set_paragraph_border_bottom(paragraph, color: str = "A6A6A6", size: str = "8", space: str = "8") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    bottom = p_bdr.find(qn("w:bottom"))
    if bottom is None:
        bottom = OxmlElement("w:bottom")
        p_bdr.append(bottom)
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), space)
    bottom.set(qn("w:color"), color)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True


def add_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run("Отчет по проекту | стр. ")
    set_run_font(run, size=9, color=MUTED)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    p._p.append(fld_begin)
    p._p.append(instr)
    p._p.append(fld_end)


def add_title_block(doc: Document) -> None:
    section = doc.sections[0]
    header = section.header.paragraphs[0]
    header.text = "ML-продукт для анализа отзывов интернет-магазина"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.runs[0], size=9, color=MUTED)
    add_footer(section)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("ТЕХНИЧЕСКИЙ ОТЧЕТ")
    set_run_font(run, size=23, color=RGBColor(0, 0, 0), bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(14)
    run = p.add_run("ML-продукт для анализа отзывов интернет-магазина")
    set_run_font(run, size=14, color=MUTED)

    rows = [
        ("Проект:", "классификация тональности, рекомендации и аналитика отзывов"),
        ("Данные:", "240 отзывов, 10 товаров, SQLite-база reviews.db"),
        ("Период данных:", "2026-01-01 — 2026-03-30"),
        ("Дата отчета:", date.today().strftime("%d.%m.%Y")),
        ("Статус:", "веб-приложение Streamlit запущено и проверено локально"),
    ]
    for label, value in rows:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(label + " ")
        set_run_font(r, size=11, color=RGBColor(0, 0, 0), bold=True)
        r = p.add_run(value)
        set_run_font(r, size=11, color=RGBColor(0, 0, 0))

    rule = doc.add_paragraph()
    rule.paragraph_format.space_before = Pt(12)
    rule.paragraph_format.space_after = Pt(14)
    set_paragraph_border_bottom(rule, color="7F9DB9")


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [CONTENT_WIDTH_DXA], indent_dxa=120)
    cell = table.cell(0, 0)
    set_cell_shading(cell, CALLOUT)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(title)
    set_run_font(r, size=11, color=DARK_BLUE, bold=True)
    p = cell.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(body)
    set_run_font(r, size=10.5, color=INK)
    doc.add_paragraph()


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.167
        r = p.add_run(item)
        set_run_font(r, size=11, color=INK)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths_dxa: list[int]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths_dxa, indent_dxa=120)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, LIGHT_GRAY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(header)
        set_run_font(r, size=10, color=RGBColor(0, 0, 0), bold=True)
    for row_values in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row_values):
            p = cells[idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(value))
            set_run_font(r, size=9.5, color=INK)
    set_table_geometry(table, widths_dxa, indent_dxa=120)
    doc.add_paragraph()


def pct(value: float) -> str:
    return f"{value:.1f}%"


def num(value: float) -> str:
    return f"{value:.3f}"


def build() -> None:
    reviews = pd.read_csv(ROOT / "data" / "reviews.csv")
    metrics = pd.read_csv(ROOT / "models" / "model_metrics.csv")
    before_after = pd.read_csv(ROOT / "models" / "model_metrics_before_after.csv")
    clusters = pd.read_csv(ROOT / "models" / "cluster_summary.csv")

    doc = Document()
    style_document(doc)
    add_title_block(doc)

    total = len(reviews)
    positive_share = reviews["sentiment"].eq("positive").mean() * 100
    avg_rating = reviews["rating"].mean()
    best = metrics.sort_values(["F1", "Accuracy"], ascending=False).iloc[0]
    add_callout(
        doc,
        "Краткий вывод",
        (
            f"Проект реализует полный цикл анализа отзывов: подготовка датасета, хранение в SQLite, "
            f"векторизация текстов, сравнение 5 моделей, подбор гиперпараметров через GridSearchCV, "
            f"кластеризация и веб-интерфейс Streamlit. В датасете {total} отзывов; средняя оценка "
            f"{avg_rating:.2f}, доля позитивных отзывов {positive_share:.1f}%. Лучшая модель по F1: "
            f"{best['Model']} ({best['F1']:.3f})."
        ),
    )

    doc.add_heading("1. Цель и назначение проекта", level=1)
    p = doc.add_paragraph()
    p.add_run(
        "Цель проекта — создать учебный ML-продукт, который помогает интернет-магазину анализировать "
        "тональность клиентских отзывов, находить проблемные темы и показывать рекомендации товаров. "
        "Система объединяет аналитическую часть и пользовательский веб-интерфейс."
    )
    add_bullets(
        doc,
        [
            "Прием нового отзыва через Streamlit-форму и сохранение записи в SQLite.",
            "Автоматическое предсказание тональности текста и вывод уверенности модели.",
            "Сравнение пяти алгоритмов машинного обучения до и после GridSearchCV.",
            "Кластеризация отзывов для поиска групп похожих проблем и позитивных сценариев.",
            "Отображение графиков, облака слов, статистики товаров, ROC-кривых и журнала действий администратора.",
        ],
    )

    doc.add_heading("2. Данные", level=1)
    rating_counts = reviews["rating"].value_counts().sort_index()
    add_table(
        doc,
        ["Показатель", "Значение"],
        [
            ["Количество отзывов", str(total)],
            ["Количество товаров", str(reviews["product"].nunique())],
            ["Период данных", f"{reviews['date'].min()} — {reviews['date'].max()}"],
            ["Средняя оценка", f"{avg_rating:.2f}"],
            ["Позитивные отзывы", pct(positive_share)],
            ["Негативные отзывы", pct(100 - positive_share)],
        ],
        [3000, 6360],
    )
    add_table(
        doc,
        ["Оценка", "Количество отзывов"],
        [[str(k), str(v)] for k, v in rating_counts.items()],
        [2200, 7160],
    )

    doc.add_heading("3. Архитектура решения", level=1)
    add_bullets(
        doc,
        [
            "prepare_data.py формирует датасет и SQLite-базу reviews.db.",
            "train_models.py выполняет векторизацию, обучение моделей, GridSearchCV, расчет метрик, ROC-точек и кластеров.",
            "app.py запускает Streamlit-интерфейс, читает данные из SQLite, применяет сохраненную модель и пишет app.log.",
            "models/best_sentiment_model.joblib содержит сохраненный артефакт лучшей модели и конфигурацию векторизации.",
        ],
    )

    doc.add_heading("4. Модели и качество", level=1)
    after_rows = []
    for _, row in metrics.sort_values("F1", ascending=False).iterrows():
        after_rows.append(
            [
                row["Model"],
                num(row["Accuracy"]),
                num(row["Precision"]),
                num(row["Recall"]),
                num(row["F1"]),
                num(row["ROC_AUC"]),
            ]
        )
    add_table(
        doc,
        ["Модель", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        after_rows,
        [2600, 1350, 1350, 1350, 1350, 1360],
    )

    delta_rows = []
    pivot = before_after.pivot_table(index="Model", columns="Stage", values="F1", aggfunc="first")
    for model, row in pivot.sort_values("After tuning", ascending=False).iterrows():
        before = row.get("Before tuning")
        after = row.get("After tuning")
        delta_rows.append([model, num(before), num(after), f"{after - before:+.3f}"])
    add_table(
        doc,
        ["Модель", "F1 до", "F1 после", "Изменение"],
        delta_rows,
        [3400, 1900, 1900, 2160],
    )
    p = doc.add_paragraph()
    p.add_run(
        "Высокие значения метрик объясняются учебным характером датасета: тексты отзывов имеют достаточно явные "
        "лексические маркеры тональности, а разметка согласована с рейтингами. Для промышленного применения "
        "потребовалась бы дополнительная проверка на внешнем датасете и контроль переобучения."
    )

    doc.add_heading("5. Аналитика товаров", level=1)
    product_stats = (
        reviews.assign(is_positive=reviews["sentiment"].eq("positive"))
        .groupby("product")
        .agg(
            reviews_count=("rating", "count"),
            avg_rating=("rating", "mean"),
            positive_share=("is_positive", "mean"),
        )
        .reset_index()
    )
    product_stats["positive_share"] *= 100
    product_stats = product_stats.sort_values(["avg_rating", "reviews_count"], ascending=False)
    add_table(
        doc,
        ["Товар", "Отзывы", "Средняя оценка", "Позитив"],
        [
            [row["product"], str(int(row["reviews_count"])), f"{row['avg_rating']:.2f}", pct(row["positive_share"])]
            for _, row in product_stats.iterrows()
        ],
        [3900, 1200, 2200, 2060],
    )

    doc.add_heading("6. Кластеризация отзывов", level=1)
    kmeans = clusters[clusters["method"].eq("KMeans")].copy().head(5)
    if kmeans.empty:
        kmeans = clusters.head(5)
    add_table(
        doc,
        ["Метод", "Кластер", "Отзывы", "Позитив", "Ключевые слова"],
        [
            [
                row["method"],
                str(int(row["cluster"])),
                str(int(row["reviews_count"])),
                pct(float(row["positive_share"])),
                str(row["top_words"]),
            ]
            for _, row in kmeans.iterrows()
        ],
        [1200, 1200, 1200, 1300, 4460],
    )
    p = doc.add_paragraph()
    p.add_run(
        "Кластеризация помогает отделить группы отзывов с повторяющимися словами: качество, доставка, брак, "
        "работает, быстро и названия конкретных товаров. Это полезно для приоритизации улучшений ассортимента и сервиса."
    )

    doc.add_heading("7. Веб-интерфейс Streamlit", level=1)
    add_bullets(
        doc,
        [
            "Главная страница показывает форму отзыва, рекомендации и ключевые метрики.",
            "Новый отзыв маскирует персональные данные, получает прогноз тональности и сохраняется в SQLite.",
            "Разделы приложения показывают статистику товаров, сравнение моделей, ROC-кривые, кластеры и последние строки app.log.",
            "Учебный пароль для страницы логов: admin.",
        ],
    )

    report_image = ROOT / "student_report.png"
    if report_image.exists():
        doc.add_heading("8. Итоговая визуализация", level=1)
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.add_run("Рисунок 1. Сводная визуализация, сформированная train_models.py.")
        doc.add_picture(str(report_image), width=Cm(16.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("9. Выводы и дальнейшее развитие", level=1)
    add_bullets(
        doc,
        [
            "Проект закрывает требования учебного ML-продукта: данные, база, модели, подбор, визуализация, рекомендации, логирование и тесты.",
            "Для реального магазина стоит добавить больше отзывов, внешнюю валидацию, мониторинг качества модели и обработку нейтральной тональности.",
            "Интерфейс можно расширить фильтрами по периоду, экспортом аналитики и ролями пользователей.",
        ],
    )

    doc.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    build()
