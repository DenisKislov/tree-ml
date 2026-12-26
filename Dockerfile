FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py predict.py model_features.py ./
COPY frontend/index.html ./frontend/
COPY static/calculator.js static/city1.png static/kartinka.png ./static/
COPY models/catboost_cian_model.bin models/features.pkl models/categorical_cols.pkl \
     models/city_price_groups.pkl models/city_metadata.json models/linear_residual_model.pkl ./models/

USER 65532:65532
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
