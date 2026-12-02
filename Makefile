.PHONY: setup lint format test cov download sample data tune train run all ollama-up ai-smoke hf-smoke \n	serve smoke smoke-prod reference docker-build docker-run up down deploy-hf

PY ?= python
# Por defecto se trabaja con la muestra versionada; para los datos completos:
#   make data LISTINGS=data/raw/listings.csv.gz
LISTINGS ?= data/sample/listings_sample.csv
REVIEWS ?= data/sample/reviews_sample.csv
TOP_N ?= 20

setup:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -q

cov:
	pytest -q --cov --cov-report=term-missing --cov-fail-under=80

# Datos completos de Inside Airbnb (necesita red) y regeneración de la muestra
download:
	$(PY) scripts/download_data.py

sample:
	$(PY) scripts/make_sample.py

# Flujo del Proyecto II: ingesta -> entrenamiento -> pipeline con inferencia e IA
data:
	$(PY) -m airbnb_price ingest --input $(LISTINGS)

# Búsqueda de hiperparámetros con CV sobre train (lenta; escribe models/hparams.json)
tune:
	$(PY) -m airbnb_price tune

train:
	$(PY) -m airbnb_price train

run:
	$(PY) -m airbnb_price run --reviews $(REVIEWS) --top-n $(TOP_N)

all: data train run

# Proveedor real sin claves: Ollama en Docker con un LLM abierto (Qwen2.5 1.5B, ~1 GB)
OLLAMA_MODEL ?= qwen2.5:1.5b
ollama-up:
	docker start dsia-ollama 2>/dev/null || docker run -d --name dsia-ollama -p 11434:11434 -v dsia-ollama:/root/.ollama ollama/ollama:0.12.6
	docker exec dsia-ollama ollama pull $(OLLAMA_MODEL)

# Pruebas de humo de los proveedores reales (dejan evidencia en reports/; nunca en CI)
ai-smoke:
	$(PY) scripts/ai_smoke.py --provider ollama

hf-smoke:
	$(PY) scripts/ai_smoke.py --provider hf

# --- Proyecto III: API, web y despliegue ---------------------------------------------
PORT ?= 8000
URL ?= http://127.0.0.1:$(PORT)
SPACE ?= ALVAROacn/airbnb-madrid
PROD_URL ?= https://dsia-airbnb-madrid.onrender.com

# API REST + web en local (http://127.0.0.1:8000, documentación en /docs)
serve:
	$(PY) -m airbnb_price serve --port $(PORT)

# Prueba de humo contra una URL (local, contenedor o producción)
smoke:
	$(PY) scripts/smoke_test.py $(URL)

# Catálogo de barrios de la web (necesita la ingesta de los datos completos)
reference:
	$(PY) scripts/make_reference.py

# Imagen de producción (IA mock) y contenedor en http://localhost:7860
docker-build:
	docker build -t airbnb-price:latest .

docker-run:
	docker run --rm -p 7860:7860 airbnb-price:latest

# Pila completa con el LLM real (app + Ollama) en http://localhost:8000
up:
	docker compose up -d --build

down:
	docker compose down

# Producción en Render: se despliega solo en cada push a main (render.yaml). Comprobación:
smoke-prod:
	$(PY) scripts/smoke_test.py $(PROD_URL) --retries 12

# Alternativa: Hugging Face Spaces (requiere PRO para Docker; HF_TOKEN de escritura en .env)
deploy-hf:
	$(PY) scripts/deploy_hf_space.py --space $(SPACE)
