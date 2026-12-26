from math import isclose
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from predict import BASE_DIR, cities_with_metro, city_groups, predict_price

app = FastAPI(title="Оценка стоимости квартир")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class ApartmentFeatures(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    city: str
    rooms: Annotated[int, Field(ge=0, le=6)]
    area_total: Annotated[float, Field(gt=0)]
    area_living: Annotated[float, Field(gt=0)]
    area_kitchen: Annotated[float, Field(ge=0)]
    floor: Annotated[int, Field(ge=1)]
    floors_total: Annotated[int, Field(ge=1)]
    house_type: Literal["monolith", "monolithBrick", "brick", "panel"]
    balcony: Annotated[int, Field(ge=0, le=10)]
    is_new_building: Literal[0, 1]
    distance_to_center_km: Annotated[float, Field(ge=0)]
    has_metro: Literal[0, 1]
    nearest_metro_distance_km: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def check_apartment(self):
        if self.city not in city_groups:
            raise ValueError("Город отсутствует в данных модели")
        if self.floor > self.floors_total:
            raise ValueError("Этаж квартиры выше этажности дома")
        if self.rooms > 0 and self.area_kitchen == 0:
            raise ValueError("Укажите площадь кухни")
        combined_area = self.area_living + self.area_kitchen
        if combined_area > self.area_total and not isclose(combined_area, self.area_total):
            raise ValueError("Сумма жилой площади и площади кухни превышает общую площадь")
        if self.has_metro and self.city not in cities_with_metro:
            raise ValueError("В данных модели для этого города нет станций метро")
        if not self.has_metro and self.nearest_metro_distance_km:
            raise ValueError("При отсутствии метро передайте расстояние 0")
        return self


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError):
    details = [
        {"loc": item["loc"], "type": item["type"], "msg": item["msg"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/", include_in_schema=False)
def read_index():
    return FileResponse(BASE_DIR / "frontend" / "index.html")


@app.get("/cities")
def get_cities():
    return [{"name": city, "has_metro": city in cities_with_metro} for city in sorted(city_groups)]


@app.post("/predict")
def get_prediction(apartment: ApartmentFeatures):
    return {"predicted_price_rubles": predict_price(apartment.model_dump())}
