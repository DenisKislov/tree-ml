import json
import math
import unittest

from fastapi.testclient import TestClient

from main import app


APARTMENT = {
    "city": "Москва", "rooms": 2, "area_total": 55, "area_living": 30, "area_kitchen": 10,
    "floor": 5, "floors_total": 12, "house_type": "panel", "balcony": 1,
    "is_new_building": 0, "distance_to_center_km": 10, "has_metro": 1,
    "nearest_metro_distance_km": 1,
}


class ApartmentApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def assert_price(self, apartment):
        result = self.client.post("/predict", json=apartment)
        self.assertEqual(result.status_code, 200, result.text)
        price = result.json()["predicted_price_rubles"]
        self.assertTrue(math.isfinite(price) and price > 0)
        return price

    def test_form_assets_and_city_coverage(self):
        for path in ("/", "/static/calculator.js", "/static/city1.png", "/static/kartinka.png"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
        response = self.client.get("/cities")
        self.assertEqual(response.status_code, 200)
        cities = {city["name"]: city["has_metro"] for city in response.json()}
        self.assertEqual(len(cities), 30)
        self.assertTrue(cities["Казань"])
        self.assertFalse(cities["Сочи"])
        self.assertNotIn("Владивосток", cities)
        for city, has_metro in cities.items():
            with self.subTest(city=city):
                self.assert_price(APARTMENT | {
                    "city": city,
                    "has_metro": int(has_metro),
                    "nearest_metro_distance_km": int(has_metro),
                })

    def test_default_and_studio(self):
        self.assertAlmostEqual(self.assert_price(APARTMENT), 19_038_130.17, delta=1)
        self.assert_price(APARTMENT | {
            "city": "Сочи", "rooms": 0, "area_total": 25, "area_living": 17,
            "area_kitchen": 0, "has_metro": 0, "nearest_metro_distance_km": 0,
        })

    def test_invalid_values_return_422(self):
        for update in (
            {"floor": 13},
            {"area_total": -55},
            {"area_living": 50},
            {"area_kitchen": 0},
            {"has_metro": 5},
            {"is_new_building": -1},
            {"city": "Владивосток"},
            {"city": "Сочи"},
            {"has_metro": 0},
        ):
            with self.subTest(update=update):
                result = self.client.post("/predict", json=APARTMENT | update)
                self.assertEqual(result.status_code, 422, result.text)

    def test_non_finite_area_returns_422(self):
        payload = json.dumps(APARTMENT | {"area_total": float("inf")})
        result = self.client.post("/predict", content=payload, headers={"Content-Type": "application/json"})
        self.assertEqual(result.status_code, 422, result.text)
        self.assertEqual(result.json()["detail"][0]["loc"], ["body", "area_total"])


if __name__ == "__main__":
    unittest.main()
