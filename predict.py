import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from model_features import CITY_GROUP, METRO_DISTANCE, RESIDUAL_CLIP, add_city_price_group, prepare_categories

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("TREE_ML_MODELS_DIR", BASE_DIR / "models"))


def load_pickle(name):
    with (MODEL_DIR / name).open("rb") as file:
        return pickle.load(file)


features = list(load_pickle("features.pkl"))
categorical_cols = list(load_pickle("categorical_cols.pkl"))
city_groups = load_pickle("city_price_groups.pkl")
residual_bundle = load_pickle("linear_residual_model.pkl")

with (MODEL_DIR / "city_metadata.json").open(encoding="utf-8") as file:
    city_metadata = json.load(file)

cities_with_metro = frozenset(city_metadata["cities_with_metro"])
model_cb = CatBoostRegressor().load_model(str(MODEL_DIR / "catboost_cian_model.bin"))


def predict_price(apartment_data):
    row = pd.DataFrame([apartment_data])
    row["city"] = row["city"].str.strip()
    row = add_city_price_group(row, city_groups)
    if not apartment_data["has_metro"]:
        group = row[CITY_GROUP].iat[0]
        row[METRO_DISTANCE] = city_metadata["metro_distance_by_group_km"].get(
            group, city_metadata["metro_distance_fallback_km"]
        )
    row = prepare_categories(row[features], categorical_cols)

    log_price = float(model_cb.predict(row)[0])
    if residual_bundle is not None:
        residual = float(residual_bundle["model"].predict(row)[0])
        clip = float(residual_bundle.get("clip", RESIDUAL_CLIP))
        log_price += float(np.clip(residual, -clip, clip))
    return max(0.0, float(np.expm1(log_price)))
