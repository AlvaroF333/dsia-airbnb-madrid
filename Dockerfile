# Imagen de producción: API REST + web del estimador de precio.
#
#   docker build -t airbnb-price .
#   docker run --rm -p 8000:7860 airbnb-price        # http://localhost:8000
#
# Lleva el modelo versionado, el catálogo de barrios y la instantánea de la última
# ejecución real del pipeline (data/demo). No lleva secretos: la configuración llega por
# variables de entorno (AI_PROVIDER, OLLAMA_URL, HF_TOKEN...). Por defecto, IA mock.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Usuario sin privilegios (Hugging Face Spaces ejecuta los contenedores con el uid 1000)
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# 1) Dependencias fijadas: es la capa que más tarda y la que menos cambia
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt

# 2) El paquete (código y web)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . && rm -rf build src/*.egg-info

# 3) Artefactos que sirve la API
COPY models ./models
COPY data/reference ./data/reference
COPY data/demo ./data/demo
COPY data/sample/reviews_sample.csv ./data/sample/reviews_sample.csv
RUN mkdir -p cache reports && chown app:app cache reports

ENV AIRBNB_PRICE_HOME=/app \
    AI_PROVIDER=mock \
    LOG_LEVEL=INFO \
    PORT=7860

USER app
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn airbnb_price.api.app:create_app --factory --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
