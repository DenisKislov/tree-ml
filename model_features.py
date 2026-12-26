import pandas as pd


FEATURES = [
    "city",
    "rooms",
    "area_total",
    "area_living",
    "area_kitchen",
    "floor",
    "floors_total",
    "house_type",
    "balcony",
    "is_new_building",
    "distance_to_center_km",
    "has_metro",
    "nearest_metro_distance_km",
]

CITY_GROUP = "city_price_group"
UNKNOWN_CITY_GROUP = "city_group_unknown"
METRO_DISTANCE = "nearest_metro_distance_km"
CATEGORICAL_FEATURES = ["city", CITY_GROUP, "house_type", "has_metro", "is_new_building"]
RESIDUAL_CLIP = 0.7


def add_city_price_group(frame, city_groups):
    return frame.assign(**{CITY_GROUP: frame["city"].map(city_groups).fillna(UNKNOWN_CITY_GROUP)})


def prepare_categories(frame, columns):
    result = frame.copy()
    for column in columns:
        values = result[column]
        if column in ("has_metro", "is_new_building"):
            values = pd.to_numeric(values, errors="coerce").map({0: "0", 1: "1"})
        result[column] = values.fillna("unknown").astype(str)
    return result
