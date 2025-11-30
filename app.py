import re
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import matplotlib.pyplot as plt

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from utils.prepare_df import prepare_df


st.set_page_config(page_title="Do you want to know, how much you can get for your car? Just set params", page_icon="🎯", layout="wide")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "ridge.pkl"

FEATURE_NAME_PATH = MODEL_DIR / "feature_names.pkl"
SCALER_PATH = MODEL_DIR / "scaler_for_ridge.pkl"
OHE_PATH = MODEL_DIR / "one_hot_encoder.pkl"

GRAPHICS_DIR = Path(__file__).resolve().parent / "research_data"
GRAPHIC_FILES = [
    "corr_matrix.jpg",
    "box_mustage_1.jpg",
    "box_mustage_2.jpg",
]

EXPECTED_DF_COLUMNS = {
    "year": int,
    "km_driven": int,
    "mileage": str,
    "engine": str,
    "max_power": str,
    "name": str,
    "seats": int,
}


def load_file(path_to_pkl: str):
    print(f"Try to load {path_to_pkl}..")
    with open(path_to_pkl, 'rb') as f:
        return pickle.load(f)


def load_models():
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = list()
        for path_to_pkl in (MODEL_PATH, SCALER_PATH, OHE_PATH, FEATURE_NAME_PATH):
            futures.append(executor.submit(load_file, path_to_pkl))

    return futures


def load_img(path_to_img: str) -> Image:
    return Image.open(path_to_img)


def load_imgs():
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = list()
        for path_to_img in GRAPHIC_FILES:
            full_path_to_img = GRAPHICS_DIR / path_to_img
            futures.append(executor.submit(load_img, full_path_to_img))

    return futures


pkl_futures = load_models()
img_futures = load_imgs()

st.title("🎯 Do you want to know, how much you can get for your car? Just set params")

st.write("""
Мы провели большую работу по обучению наше модели линейной регрессии. 
""")

is_show_figure = st.checkbox("Хочешь посмотреть на графики зависимости основных признаков и их распределения?")
if is_show_figure:
    for image in [future.result() for future in img_futures]:
        st.image(image)

is_show_model = st.checkbox("А покажи ка мне веса модели на графике")
MODEL, SCALER, OHE, FEATURE_NAMES = [future.result() for future in pkl_futures]
if is_show_model:
    feature_name_to_weight = dict(sorted(zip(FEATURE_NAMES, MODEL.coef_), key=lambda name_weight: name_weight[1]))

    fig = px.bar(feature_name_to_weight.keys(), x=feature_name_to_weight.values(), text=feature_name_to_weight.keys())
    st.plotly_chart(fig)

st.header("Ты можешь проверить, как работает модель, загрузив файл:")
uploaded_file = st.file_uploader(
    "Выберите файл",
    type=['csv'],
    help=f"Поддерживаемые форматы: CSV. Обязательные колонки: {EXPECTED_DF_COLUMNS.values()}"
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(
            uploaded_file,
            dtype=EXPECTED_DF_COLUMNS
        )
        car_names, df = prepare_df(df[list(EXPECTED_DF_COLUMNS.keys())], OHE, SCALER)

        prediction = MODEL.predict(df)

        st.header("Предсказания модели:")
        for index, (car_name, price) in enumerate(zip(car_names, prediction)):
            st.write(f"{index+1}. {car_name}: **{int(price)} $**")

    except Exception as e:
        st.error(f"Файл не проходит валидацию. Ошибка: {e}")
