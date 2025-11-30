import re
import numpy as np
import pandas as pd


def convert_to_float_safe(value) -> float | None:
    if pd.isna(value):
        return np.nan
    if isinstance(value, float):
        return value
    match_obj = re.search(r'[\d\.]+', value)
    if not match_obj:
        return np.nan
    return float(match_obj[0])


def prepare_df(df, ohe, scaler):
    df["mileage"] = df.mileage.apply(convert_to_float_safe)
    df["engine"] = df.engine.apply(convert_to_float_safe)
    df["max_power"] = df.max_power.apply(convert_to_float_safe)
    df["brand"] = df.name.apply(lambda name: name.split()[0].lower())

    categories_ohe_values = ohe.transform(df[["brand", "seats"]])
    categories_ohe_columns = ohe.get_feature_names_out(["brand", "seats"])
    categories_df = pd.DataFrame(categories_ohe_values, columns=categories_ohe_columns)

    column_to_drop = ["brand", "seats", "name", "index"]
    car_names = df["name"]
    for column in column_to_drop:
        if column in df:
            df.drop(column, axis=1, inplace=True)

    df = pd.concat([df, categories_df], axis=1)
    df = scaler.transform(df)
    return car_names, df
