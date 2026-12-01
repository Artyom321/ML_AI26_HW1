import base64
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "car_price_model.pickle"
NOTEBOOK_PATH = ROOT / "HW1_Regression_with_inference_base.ipynb"
EDA_NUMERIC_COLUMNS = [
    "year", "selling_price", "km_driven", "mileage", "engine", "max_power", "seats",
]

st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
st.title("Оценка стоимости автомобиля")


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    eda = pd.read_csv(ROOT / "eda_data.csv")
    required = [*EDA_NUMERIC_COLUMNS, "transmission", "split"]
    missing = [column for column in required if column not in eda.columns]
    if missing:
        raise ValueError(
            f"В eda_data.csv нужны столбцы {', '.join(missing)}. "
            "Выгрузи данные train и test из ноутбука в один файл."
        )
    return eda


def load_notebook_pairplots():
    cells = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    headings = ("### **Задание 6 (", "### **Задание 7 (")
    bounds = [
        i for i, cell in enumerate(cells)
        if cell["cell_type"] == "markdown" and "".join(cell["source"]).startswith(headings)
    ]
    if len(bounds) != 2:
        raise ValueError("В ноутбуке нужны заголовки заданий 6 и 7.")

    start, end = bounds
    pairplots = []
    for cell in cells[start + 1:end]:
        for output in cell.get("outputs", []):
            png = output.get("data", {}).get("image/png")
            if png:
                pairplots.append(base64.b64decode("".join(png)))

    if len(pairplots) != 2:
        raise ValueError("Сохрани два графика задания 6 в ноутбуке.")
    return pairplots


def prepare_features(data, artifact):
    required = artifact["feature_columns"]
    missing_columns = [column for column in required if column not in data.columns]

    if missing_columns:
        raise ValueError(f"В CSV нужны столбцы {', '.join(missing_columns)}")
    if data.empty:
        raise ValueError("Добавь хотя бы одну строку с признаками автомобиля.")

    features = data[required].copy()

    for column in ("mileage", "engine", "max_power"):
        values = features[column].astype("string")
        numbers = values.str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False)
        features[column] = numbers.astype(float)

    for column in ("year", "km_driven", "seats"):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    for column in ("fuel", "seller_type", "transmission", "owner"):
        features[column] = features[column].astype("string").str.strip().replace("", pd.NA)

    features = features.fillna(artifact["train_medians"])

    missing_values = features.columns[features.isna().any()].tolist()
    if missing_values:
        raise ValueError(
            f"Заполни корректными значениями столбцы {', '.join(missing_values)}"
        )

    return features.astype({"engine": int, "seats": int})


try:
    artifact = load_model()
    eda = load_eda()
except FileNotFoundError as error:
    st.error(f"Добавь файл {Path(error.filename).name} рядом с app.py.")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

pipeline = artifact["pipeline"]
eda_tab, predict_tab, weights_tab = st.tabs(["EDA", "Прогноз", "Коэффициенты"])

with eda_tab:
    train = eda.loc[eda["split"].eq("train")]

    st.subheader("Распределение цен")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    sns.histplot(data=train, x="selling_price", bins=30, log_scale=True, ax=ax)
    ax.set(
        xlabel="Цена (логарифмическая шкала)",
        ylabel="Число автомобилей",
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.subheader("Попарные распределения train и test")
    try:
        train_pairplot, test_pairplot = load_notebook_pairplots()
    except (FileNotFoundError, ValueError):
        st.warning("Добавь рядом с app.py ноутбук с двумя сохранёнными графиками задания 6.")
    else:
        st.image(train_pairplot, width="stretch", output_format="PNG", alt="Попарные распределения train")
        st.image(test_pairplot, width="stretch", output_format="PNG", alt="Попарные распределения test")

    st.subheader("Корреляции Пирсона в train")
    correlation = train[EDA_NUMERIC_COLUMNS].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.subheader("Цена по типу коробки передач")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    sns.boxplot(
        data=train, x="transmission", y="selling_price",
        order=["Manual", "Automatic"], fliersize=2, ax=ax,
    )
    ax.set(
        xlabel="Коробка передач",
        ylabel="Цена (логарифмическая шкала)",
        yscale="log",
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

with predict_tab:
    st.subheader("Прогноз по файлу")
    st.caption("Заголовок CSV")
    st.code(",".join(artifact["feature_columns"]), language="text", wrap_lines=True)

    uploaded_file = st.file_uploader("Загрузи CSV с автомобилями", type="csv")

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            features = prepare_features(data, artifact)
            predictions = pipeline.predict(features)
        except ValueError as error:
            st.error(str(error))
        else:
            result = data.assign(predicted_price=predictions.round(2))
            st.dataframe(result, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore",
            )

with weights_tab:
    preprocess = pipeline.named_steps["columntransformer"]
    ridge = pipeline.named_steps["ridge"]

    weights = pd.Series(
        ridge.coef_,
        index=preprocess.get_feature_names_out(),
    ).sort_values(key=abs)

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    colors = ["#2563eb" if weight >= 0 else "#b45309" for weight in weights]

    ax.barh(weights.index, weights, color=colors)
    ax.axvline(0, color="grey", linewidth=1)
    ax.set(title="Коэффициенты Ridge", xlabel="Коэффициент")

    st.caption(
        "Числовые признаки стандартизированы. "
        "Для категориальных признаков применено OneHot-кодирование."
    )
    st.pyplot(fig)
    plt.close(fig)
