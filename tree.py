import argparse
import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_features import (
    CATEGORICAL_FEATURES, CITY_GROUP, FEATURES, METRO_DISTANCE, RESIDUAL_CLIP,
    add_city_price_group, prepare_categories,
)

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
CITY_GROUP_COUNT = 5
MIN_PRICE = 2_000_000
TARGET = "price"


def build_city_price_groups(train):
    prices = train.groupby("city", dropna=False)[TARGET].median()
    group_count = min(CITY_GROUP_COUNT, prices.nunique())
    if group_count <= 1:
        return {city: "city_group_0" for city in prices.index}
    labels = [f"city_group_{index}" for index in range(group_count)]
    return pd.qcut(prices.rank(method="first"), q=group_count, labels=labels).astype(str).to_dict()


def prepare_data(train, other, city_groups):
    train = prepare_categories(add_city_price_group(train, city_groups), CATEGORICAL_FEATURES)
    other = prepare_categories(add_city_price_group(other, city_groups), CATEGORICAL_FEATURES)
    numeric = [column for column in FEATURES if column not in CATEGORICAL_FEATURES]
    group_medians = train.groupby(CITY_GROUP)[numeric].median()
    global_medians = train[numeric].median().fillna(0)
    for frame in (train, other):
        mapped = group_medians.reindex(frame[CITY_GROUP])
        mapped.index = frame.index
        frame[numeric] = frame[numeric].fillna(mapped).fillna(global_medians)
    return train, other


def city_metadata(train, city_groups):
    with_metro = train["has_metro"].eq(1) & train[METRO_DISTANCE].notna()
    cities = sorted(train.loc[with_metro, "city"].unique())
    groups = add_city_price_group(train, city_groups).groupby(CITY_GROUP)[METRO_DISTANCE].median()
    fallback = train[METRO_DISTANCE].median() if train[METRO_DISTANCE].notna().any() else 0
    return {
        "cities_with_metro": cities,
        "metro_distance_by_group_km": groups.fillna(fallback).to_dict(),
        "metro_distance_fallback_km": float(fallback),
    }


def split_features(frame):
    return frame[[*FEATURES, CITY_GROUP]], np.log1p(frame[TARGET])


def fit_catboost(x_train, y_train, x_val, y_val, *, iterations, threads):
    model = CatBoostRegressor(
        iterations=iterations, learning_rate=0.03, depth=10, l2_leaf_reg=5,
        early_stopping_rounds=200, loss_function="RMSE", eval_metric="R2",
        random_seed=43, verbose=False, allow_writing_files=False, thread_count=threads,
    )
    model.fit(x_train, y_train, cat_features=CATEGORICAL_FEATURES, eval_set=(x_val, y_val))
    return model


def fit_residual(x_val, residual):
    numeric = [column for column in FEATURES if column not in CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL_FEATURES),
    ])
    model = make_pipeline(preprocessor, RidgeCV(alphas=np.logspace(-2, 4, 13)))
    return model.fit(x_val, residual)


def score(y_log, prediction_log):
    actual = np.expm1(y_log)
    predicted = np.expm1(prediction_log).clip(min=0)
    return (
        r2_score(actual, predicted),
        mean_absolute_error(actual, predicted),
        root_mean_squared_error(actual, predicted),
    )


def save_bundle(output_dir, model, residual, groups, metadata, metrics):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        bundle = Path(temp_dir) / "bundle"
        bundle.mkdir()
        model.save_model(str(bundle / "catboost_cian_model.bin"))
        for name, value in {
            "features.pkl": [*FEATURES, CITY_GROUP],
            "categorical_cols.pkl": CATEGORICAL_FEATURES,
            "city_price_groups.pkl": groups,
            "linear_residual_model.pkl": {"model": residual, "clip": RESIDUAL_CLIP},
        }.items():
            with (bundle / name).open("wb") as file:
                pickle.dump(value, file)
        (bundle / "city_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (bundle / "catboost_cian_metrics.txt").write_text(metrics, encoding="utf-8")
        bundle.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description="Обучение CatBoost и Ridge на объявлениях о продаже квартир")
    parser.add_argument("--data", type=Path, default=BASE_DIR / "data" / "cleaned_cian_apartments.csv")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "models" / "retrained")
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"CSV не найден: {args.data}. Укажите путь через --data.")
    if args.output_dir.exists():
        parser.error(f"Папка уже существует: {args.output_dir}. Укажите новую через --output-dir.")
    if args.iterations < 1 or args.threads < 1:
        parser.error("--iterations и --threads должны быть положительными.")

    data = pd.read_csv(args.data)
    missing_columns = set([*FEATURES, TARGET]).difference(data.columns)
    if missing_columns:
        parser.error("В CSV отсутствуют колонки: " + ", ".join(sorted(missing_columns)))
    data = data[[*FEATURES, TARGET]].copy()
    for column in [*FEATURES, TARGET]:
        if column not in ("city", "house_type"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["city"] = data["city"].astype("string").str.strip()
    data.loc[data["has_metro"].eq(0), METRO_DISTANCE] = np.nan
    valid_city = data["city"].notna() & data["city"].ne("")
    data = data.loc[np.isfinite(data[TARGET]) & data[TARGET].gt(MIN_PRICE) & valid_city]
    if len(data) < 20:
        parser.error("Для 5 фолдов и отложенного теста нужно не меньше 20 строк после фильтрации.")

    train_raw, test_raw = train_test_split(data, test_size=0.2, random_state=RANDOM_STATE)
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fit_settings = {"iterations": args.iterations, "threads": args.threads}
    cv_scores = []
    for number, (train_idx, val_idx) in enumerate(folds.split(train_raw), start=1):
        fold_train = train_raw.iloc[train_idx]
        fold_groups = build_city_price_groups(fold_train)
        train, val = prepare_data(fold_train, train_raw.iloc[val_idx], fold_groups)
        x_train, y_train = split_features(train)
        x_val, y_val = split_features(val)
        model = fit_catboost(x_train, y_train, x_val, y_val, **fit_settings)
        cv_scores.append(score(y_val, model.predict(x_val))[0])
        print(f"Fold {number}/5 R2: {cv_scores[-1]:.4f}", flush=True)

    groups = build_city_price_groups(train_raw)
    train, test = prepare_data(train_raw, test_raw, groups)
    x_train, x_val, y_train, y_val = train_test_split(
        *split_features(train), test_size=0.1, random_state=RANDOM_STATE,
    )
    x_test, y_test = split_features(test)
    model = fit_catboost(x_train, y_train, x_val, y_val, **fit_settings)
    residual = fit_residual(x_val, y_val - model.predict(x_val))
    base = model.predict(x_test)
    hybrid = base + np.clip(residual.predict(x_test), -RESIDUAL_CLIP, RESIDUAL_CLIP)

    metrics = [f"Mean CV R2: {np.mean(cv_scores):.4f}"]
    for name, prediction in (("CatBoost", base), ("Hybrid", hybrid)):
        r2, mae, rmse = score(y_test, prediction)
        metrics.extend([
            f"{name} Test R2: {r2:.4f}",
            f"{name} Test MAE: {mae:,.0f}",
            f"{name} Test RMSE: {rmse:,.0f}",
        ])
    report = "\n".join(metrics) + "\n"
    save_bundle(args.output_dir, model, residual, groups, city_metadata(train_raw, groups), report)
    print(report, end="")
    print(f"Артефакты сохранены в {args.output_dir}")


if __name__ == "__main__":
    main()
