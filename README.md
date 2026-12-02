# Estimador de precio de alojamientos en Madrid

Trabajo Final de **Desarrollo de Soluciones de IA** (DSIA 2026-2027). El repositorio contiene el **Proyecto II** (automatización e integración de servicios) y el **Proyecto III**, que lo amplía con una API REST, una web con panel de operación y el despliegue en producción.

Estima el precio por noche de un alojamiento turístico en Madrid con un modelo de **scikit-learn** entrenado con datos reales de Inside Airbnb. Después, **un LLM abierto servido por API** (Ollama con Qwen2.5) enriquece los alojamientos cuyo precio anunciado más se desvía del estimado: puntúa el sentimiento de sus reseñas y explica la desviación en lenguaje natural.

| | |
| --- | --- |
| **Aplicación en producción** | <https://dsia-airbnb-madrid.onrender.com> (plan gratuito: si lleva un rato sin visitas, tarda en torno a un minuto en despertar) |
| Documentación de la API | <https://dsia-airbnb-madrid.onrender.com/docs> |
| Código | <https://github.com/AlvaroF333/dsia-airbnb-madrid> |

> **Estado (v1.0.0):** flujo completo de extremo a extremo: ingesta → procesamiento → modelo y LLM → **API FastAPI** → **web con tres pantallas** (estimar, mercado y operación) → **imagen Docker** desplegada en Render. 218 tests con un 98,1 % de cobertura, y la CI construye la imagen y le pasa una prueba de humo. El modelo es el v0.3.0 del Proyecto II (MAE 47,25 €), sin cambios.

## Arquitectura

```text
            Entradas finas (no contienen lógica de negocio)
  CLI + cron (II)        API REST FastAPI (III)        Web HTML + JS (III)
        │                        │                     consume la API con fetch
        └──────────────┬─────────┘
                pipeline.py · api/service.py
                       │
  data/ (loader · validator · ingest · catalog) → features/ (puro) → model/ (train · predict)
                       │
  ai/: AIClient ── MockClient (por defecto) · OllamaClient (LLM real) · HFClient + caché
```

```text
src/airbnb_price/
  config.py        Settings.from_env(): proveedor, token, modelos, rutas
  exceptions.py    excepciones de dominio con su código de salida (CLI) y su HTTP (API)
  cli.py           info · ingest · tune · train · predict · sentiment · run · serve
  pipeline.py      run_pipeline: ingesta → predicción → desviación → IA → informes; explain_one
  report.py        render_report (puro): informe Markdown de una ejecución
  data/            loader (único acceso a disco), validator (contratos), ingest, catalog
  features/        build_features (puro: DataFrame → DataFrame)
  model/           train (hiperparámetros, entrenamiento, evaluación, guardado), predict
  ai/              base (Protocol), common (prompt, normalización, reintentos), mock, ollama, hf
  api/             app (rutas y errores HTTP), schemas (pydantic), service, run_data, monitoring
  web/             index.html, app.css, app.js (servidos por la API)
```

Reglas de frontera: la CLI y la API no limpian datos ni hablan con el LLM directamente; `features` no toca disco ni red; el cliente de IA no conoce pandas. Por eso la API del Proyecto III reutiliza sin reescribirlos `validate_prediction_input`, `load_model`, `predict`, `get_client` y la misma función de explicación que el pipeline (`explain_one`).

## Puesta en marcha en local

Requiere Python 3.11 o superior (la CI y la imagen usan 3.12). Sin `.env` ni claves:

```bash
git clone https://github.com/AlvaroF333/dsia-airbnb-madrid.git && cd dsia-airbnb-madrid
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m airbnb_price serve       # API + web en http://127.0.0.1:8000 (documentación en /docs)
```

La web funciona nada más clonar: el modelo, el catálogo de barrios y una ejecución real del pipeline están versionados.

### Comandos (con y sin `make`)

| `make` | Sin `make` (Windows incluido) | Qué hace |
| --- | --- | --- |
| `make setup` | `pip install -r requirements.txt` | Instala el paquete y las herramientas de desarrollo |
| `make test` | `pytest -q` | Todos los tests |
| `make cov` | `pytest -q --cov --cov-fail-under=80` | Tests con cobertura mínima |
| `make lint` | `ruff check . && ruff format --check .` | Estilo |
| `make data` | `python -m airbnb_price ingest --input data/sample/listings_sample.csv` | Ingesta |
| `make train` | `python -m airbnb_price train` | Entrena (sobrescribe `models/`) |
| `make run` | `python -m airbnb_price run --reviews data/sample/reviews_sample.csv --top-n 20` | Pipeline completo |
| `make serve` | `python -m airbnb_price serve --port 8000` | API + web |
| `make smoke` | `python scripts/smoke_test.py http://127.0.0.1:8000` | Prueba de humo contra una URL |
| `make docker-build` | `docker build -t airbnb-price:latest .` | Imagen de producción |
| `make docker-run` | `docker run --rm -p 7860:7860 airbnb-price:latest` | Contenedor en <http://localhost:7860> |
| `make up` / `make down` | `docker compose up -d --build` / `docker compose down` | Pila completa con el LLM real |
| (push a `main`) | — | Despliegue en Render: se hace solo, según `render.yaml` |
| `make smoke URL=https://dsia-airbnb-madrid.onrender.com` | `python scripts/smoke_test.py https://dsia-airbnb-madrid.onrender.com --retries 12` | Prueba de humo contra producción |
| `make ollama-up` | ver `Makefile` | Ollama suelto en Docker (para la CLI) |
| `make reference` | `python scripts/make_reference.py` | Regenera el catálogo de barrios |

`make train` reentrena con la muestra y sobrescribe `models/model.joblib`. Para reproducir el modelo versionado con los datos completos: `make download && make data LISTINGS=data/raw/listings.csv.gz && make train`.

## Datos

| Campo | Valor |
| --- | --- |
| Origen | [Inside Airbnb, Madrid](https://insideairbnb.com/get-the-data/): `listings.csv.gz` (detallado) y `reviews.csv.gz` |
| Licencia | [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), según la página de origen |
| Instantánea | 17 de septiembre de 2026 (descargada el 11 nov 2026) |
| Tamaño | 23.109 alojamientos × 90 columnas (11,8 MB comprimido); reseñas: 174 MB comprimido |
| Tras la ingesta | 18.620 alojamientos válidos: 4.324 sin precio y 165 con precio fuera de 10–1.000 € |
| Motivación | Datos reales y abiertos, objetivo supervisado claro (precio) y texto de reseñas en el que un LLM aporta una señal que el modelo tabular no tiene |

Versionado en el repositorio (los datos completos no se suben):

- `data/sample/`: 2.000 alojamientos al azar (semilla 42) y hasta 5 reseñas recientes de cada uno (7.531 reseñas), sin `reviewer_id` ni `reviewer_name`, que son datos personales.
- `data/reference/catalogo.json` (27 KB): los 127 barrios con su distrito, centro y precio mediano, los tipos de inmueble y los servicios más comunes. Lo usa el formulario de la web y lo genera `scripts/make_reference.py` a partir de los 18.620 alojamientos limpios.
- `data/demo/`: la última **ejecución real del pipeline con Ollama** (1 dic 2026). Es lo que muestra la web cuando no hay una ejecución local en `reports/`, como en producción.

## 1. Ingesta

`python -m airbnb_price ingest --input <csv>` valida el **contrato de entrada** (30 columnas obligatorias de `data/validator.py::REQUIRED_COLUMNS`) y aplica las reglas de limpieza: precio presente y entre 10 y 1.000 €, sin ids duplicados, capacidad entre 1 y 16 y coordenadas dentro del municipio. Escribe `data/processed/listings_clean.csv` y `reports/ingest_metrics.json`, con las filas rechazadas por cada regla. `--max-error-rate` corta el job con exit 2 si se rechazan demasiadas filas.

## 2. Entrenamiento

`python -m airbnb_price train` entrena un `HistGradientBoostingRegressor` sobre `log(1 + precio)` con **27 variables**: tamaño, equipamiento, condiciones de reserva, disponibilidad, reseñas, anfitrión y ubicación. Partición 80/20 con `random_state=42`, dos referencias sobre el mismo test y validación cruzada de 5 pliegues. Se excluyen las columnas que **filtran el precio** (`estimated_revenue_l365d`, `price_quote_*`). Los hiperparámetros salen de `python -m airbnb_price tune` (búsqueda aleatoria con CV, solo sobre train).

Salidas: `models/model.joblib` (2,6 MB, versionado), `models/model_meta.json` y `models/model_metrics.json`. La copia de las métricas junto al modelo es nueva en la v1.0.0, para que la API las sirva siempre coherentes con el modelo desplegado. `reports/model_metrics.json` se mantiene.

Métricas con los datos completos (test de 3.724 alojamientos, copiadas de `models/model_metrics.json`):

| Modelo | MAE (€) | RMSE (€) | R² | Error abs. mediano (€) |
| --- | --- | --- | --- | --- |
| **HistGradientBoosting v0.3.0** | **47,25** | **86,29** | **0,6224** | **25,65** |
| Ridge (mismas variables, one-hot + escalado) | 59,96 | 107,40 | 0,4150 | 32,32 |
| Mediana (`DummyRegressor`) | 92,57 | 144,10 | −0,0531 | 63,85 |

Validación cruzada: MAE **46,84 ± 1,34 €**. El mayor límite es que **infraestima los alojamientos caros** (−204 € de media por encima de 400 €). Detalle en la [model card](models/model_card.md).

## 3. Pipeline con inferencia

`python -m airbnb_price run [--input] [--reviews] [--top-n 20]`: ingesta → predicción de todos los alojamientos → **desviación** (anunciado − estimado) → IA solo para los `top_n` más desviados (sentimiento de hasta 5 reseñas y explicación) → informes `reports/predictions.csv`, `run_metrics.json` y `report.md`.

Cada fila de `predictions.csv` sigue el contrato de salida. En la v1.0.0 se añaden distrito, tipo, capacidad, valoración y coordenadas, que usan el mapa de la web y la explicación en vivo de la API:

```json
{"id": "27111785", "barrio": "Universidad", "distrito": "Centro", "tipo": "Private room",
 "capacidad": 3, "valoracion": 5.0, "latitud": 40.42, "longitud": -3.70,
 "precio": 736.0, "precio_estimado": 231.6, "desviacion": 504.4, "modelo_version": "0.3.0",
 "sentimiento": 1.0, "n_resenas": 3, "explicacion": "…", "provider": "ollama", "model": "qwen2.5:1.5b"}
```

`run_metrics.json` guarda la fecha (`generado_en`) y rutas relativas al proyecto, no las de la máquina que lo ejecuta.

**Degradación controlada:** el precio es el producto y la IA lo enriquece. Si el proveedor falla, el pipeline termina con exit 0 y todas las predicciones, cuenta los errores y, tras 3 seguidos, deja de llamar a la IA. `scripts/run_pipeline.sh` lo envuelve para cron (`0 6 * * * /ruta/scripts/run_pipeline.sh --top-n 20`). La API recoge sola la nueva ejecución, sin reiniciar.

## 4. API REST

FastAPI, documentada en `/docs` (Swagger) a partir de los contratos pydantic de `api/schemas.py`.

| Método y ruta | Para qué | Respuesta |
| --- | --- | --- |
| `GET /health` | Salud: modelo, catálogo, última ejecución y proveedor de IA | 200 `ok`/`degraded`, 503 `error` |
| `POST /predict` | Precio estimado de un alojamiento | `{request_id, modelo_version, predicciones: [{id, precio_estimado}]}` |
| `POST /predict/batch` | Lo mismo para una lista (1 a 1.000) | ídem |
| `POST /explain` | Compara un precio anunciado con el estimado; sentimiento de hasta 5 reseñas y explicación del LLM | `{precio_estimado, desviacion, sentimiento, explicacion, provider, model, latency_ms…}` |
| `GET /market` | Todos los alojamientos de la última ejecución, resumen y tabla por distrito | para el mapa |
| `GET /outliers?top_n=20` | Los más desviados, con lo que añadió la IA | |
| `POST /outliers/{id}/explain` | Vuelve a explicar en vivo un alojamiento de la última ejecución | |
| `GET /catalog` | Barrios, tipos de inmueble y servicios | para el formulario |
| `GET /metrics` | Peticiones, errores y latencias p50/p95 por ruta; métricas del modelo y de la ejecución | |
| `GET /logs?limit=50` | Últimas líneas de log | |

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"latitude": 40.4168, "longitude": -3.7038, "room_type": "Entire home/apt", "accommodates": 4,
       "bedrooms": 2, "bathrooms": 1, "n_amenities": 27, "neighbourhood_cleansed": "Sol"}'
```

**Contrato de entrada.** Son obligatorios la ubicación (dentro de Madrid), `room_type` y `accommodates` (1-16). El resto es opcional y el modelo lo imputa. Los nombres son los de Inside Airbnb, con dos atajos para formularios: `bathrooms` (número, se traduce a `bathrooms_text`) y `n_amenities` (número de servicios, si no se envía la lista). Los campos desconocidos se rechazan, para cazar erratas.

**Errores.** Siempre `{"error": "...", "request_id": "..."}`, sin trazas. Siguen la misma taxonomía que los códigos de salida de la CLI:

| Situación | CLI | HTTP | Log |
| --- | --- | --- | --- |
| La entrada no cumple el contrato | exit 2 | **400** (con `detalle` campo a campo) | WARNING |
| Modelo no cargado | exit 2 | **503** | ERROR |
| Proveedor de IA caído en `/explain` | exit 1 | **503** (el precio sigue funcionando) | ERROR |
| Bug propio | exit 1 | **500** genérico | ERROR con traza |

**Observabilidad.** Cada petición lleva un `request_id` (se respeta el de la cabecera `X-Request-ID` si es seguro, si no se genera) que se devuelve en la respuesta y aparece en el log junto a la ruta, el estado y la latencia. `/health` responde 503 solo si no hay modelo. Si falla algo accesorio (IA, catálogo o ejecución), responde 200 con `degraded`, porque el servicio de precio sigue funcionando y no conviene que la plataforma reinicie el contenedor por eso. Con Ollama, el health comprueba que el servidor responde y que el modelo está descargado, con una caché de 15 s.

## 5. Web

La sirve la propia API en `/` (HTML, CSS y JavaScript sin framework; Leaflet y OpenStreetMap para los mapas). **No lleva datos dentro**: todo lo pide a la API con `fetch`. El panel "Ver la última llamada a la API" enseña método, ruta, estado, latencia, `request_id`, petición y respuesta de cada llamada, como evidencia de que consume el backend real.

1. **Estimar precio (anfitrión).** Barrio (o un punto en el mapa), tipo, inmueble, huéspedes, dormitorios, camas, baños, noches mínimas y número de servicios. Devuelve el precio por noche, el error medio del modelo y la mediana del barrio y de Madrid. Opcionalmente compara con el precio que ya cobras y analiza tus reseñas con el LLM (`POST /explain`).
2. **Mercado (quien revisa anuncios).** Mapa de los 1.623 alojamientos de la muestra coloreados por desviación, los 20 más desviados con sentimiento y explicación del LLM, botón para volver a explicarlos en vivo y resumen por distrito.
3. **Operación.** Estado de cada comprobación de `/health`, peticiones, errores y latencias por ruta, métricas del modelo frente a las referencias, error por tramo de precio, duración de cada etapa del pipeline y logs recientes. Se actualiza cada 10 s.

## 6. Borde de IA generativa

El resto del proyecto solo conoce el `Protocol` `AIClient` (`ai/base.py`), con `sentiment(texts)` y `explain(context)`. `ai/factory.py::get_client` elige la implementación según `AI_PROVIDER`.

| | `mock` (por defecto) | **`ollama`** (proveedor real verificado) | `hf` |
| --- | --- | --- | --- |
| Servicio | Ninguno: código local | API REST de [Ollama](https://ollama.com) (`POST /api/chat`) | Hugging Face Inference Providers |
| Modelo | — | **`qwen2.5:1.5b`** (Apache 2.0), configurable con `OLLAMA_MODEL` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` y `Qwen/Qwen2.5-72B-Instruct` |
| Claves y coste | No | No: modelo abierto, sin cuenta | `HF_TOKEN` y crédito de pago |
| Uso | Tests, CI y **despliegue público** | Ejecución real, `docker compose` y demo | Alternativa (sin crédito en esta cuenta) |

Las dos implementaciones reales comparten el prompt (dos frases en español, solo con datos del alojamiento), la normalización del sentimiento a 0..1 y la política de reintentos (solo ante timeout, 429 y 5xx). Los logs registran proveedor, modelo y latencia, nunca el texto ni el token. Detalle y evidencias en [`AI_USAGE.md`](AI_USAGE.md).

**Por qué la IA en vivo de producción es `mock`.** El plan gratuito de Render da 512 MB de RAM y 0,1 CPU: no cabe ni el modelo `qwen2.5:1.5b` (~1 GB), que además ya tarda entre 20 y 30 s por explicación en local (medido). La API de Hugging Face pide crédito de pago (402). Para no simular un LLM real que no existe, en producción:

- la pantalla **Mercado** muestra la ejecución **real** del 1 dic 2026 con Ollama (`data/demo/`: 20 de 20 enriquecidos, 35 llamadas, 0 errores), etiquetada con su proveedor;
- las explicaciones **en vivo** salen del proveedor configurado, y la respuesta lo dice (`provider: mock`).

Con `docker compose up` se levanta la misma aplicación con Ollama y todo es en vivo.

## 7. Despliegue

**Imagen** (`Dockerfile`): `python:3.12-slim`, dependencias fijadas en `requirements-prod.txt` (scikit-learn 1.9.1, la misma con la que se entrenó el modelo), usuario sin privilegios (uid 1000), `HEALTHCHECK` contra `/health` y arranque con `uvicorn --factory`. Lleva el modelo, el catálogo, la instantánea `data/demo/` y las reseñas de la muestra, sin secretos: la configuración llega por variables de entorno (`AI_PROVIDER`, `OLLAMA_URL`, `OLLAMA_MODEL`, `HF_TOKEN`, `LOG_LEVEL`, `PORT`). Pesa 722 MB.

**Pila completa con el LLM real** (`docker-compose.yml`): servicios `app` y `ollama`, más `ollama-pull`, que descarga el modelo una vez y termina. Se levanta con `docker compose up -d --build` y queda en <http://localhost:8000>.

**Producción: Render** (plan gratuito: 512 MB de RAM y 0,1 CPU; la app usa unos 140 MB). `render.yaml` describe el servicio como *Blueprint*:

1. **Build**: Render construye el `Dockerfile` en cada push a `main` (`autoDeploy`). La primera vez: render.com → *New → Blueprint* → este repositorio → *Apply*.
2. **Variables de entorno**: `AI_PROVIDER=mock` y `LOG_LEVEL=INFO`, en `render.yaml`. Los secretos, si hicieran falta, van en el panel de Render, nunca en la imagen ni en el repositorio.
3. **Arranque**: el `CMD` del `Dockerfile` escucha en el `PORT` que asigna Render. Render no da por bueno el despliegue hasta que `/health` responde (`healthCheckPath`).
4. **Smoke**: `python scripts/smoke_test.py https://dsia-airbnb-madrid.onrender.com --retries 12` comprueba health, predicción, un 400, explicación, anuncios desviados y la web. También desde GitHub: *Actions → production-smoke → Run workflow*.
5. **Rollback**: en el panel de Render, *Rollback* a un despliegue anterior, o `git revert` y push.

El plan gratuito se duerme tras 15 minutos sin visitas y la primera petición tarda en torno a un minuto en despertarlo: conviene abrir la URL un rato antes de una demo.

**Alternativa: Hugging Face Spaces.** `scripts/deploy_hf_space.py` sube la misma imagen a un Space de Docker. Desde diciembre de 2026, Hugging Face exige una suscripción PRO para los Spaces de Docker en CPU básica (responde 402), por eso no es el despliegue principal.

## Tests y calidad

```bash
pytest -q                                             # 218 tests
pytest -q -m integration                              # CLI, pipeline y API de extremo a extremo
pytest -q --cov --cov-report=term-missing --cov-fail-under=80
```

- **Sin red ni claves**: el proveedor es siempre `mock` o un cliente falso inyectado.
- **API** (`tests/integration/test_api.py`, con el `TestClient` de FastAPI): contratos y 400 campo a campo, 503 sin modelo y con la IA caída (y el precio sigue funcionando), 500 sin detalles internos, `request_id`, métricas y logs, `/market` y `/outliers`, explicación en vivo, paso de una ejecución antigua a la instantánea, recarga sin reiniciar, web y estáticos. Además, que los **artefactos versionados** (los que van en la imagen) dan un precio plausible.
- **Piezas de la API** (`tests/unit/test_api_units.py`): percentiles, métricas por ruta, buffer de logs, traducción del contrato al formato de Inside Airbnb y health de Ollama con caché.
- **Modelo, pipeline, informe y proveedores de IA**: los del Proyecto II, más `explain_one`, el catálogo y el cálculo de servicios.
- Cobertura actual: **98,1 %**.

Los tests nuevos encontraron un fallo del Proyecto II: si en una predicción por lotes un alojamiento no traía `id`, se sustituían los `id` de todos. Está corregido y tiene su test de regresión.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) se ejecuta en cada push a `main` y en cada pull request, siempre con `AI_PROVIDER=mock`:

1. **test**: lint, tests con cobertura mínima del 80 %, tests de integración, el flujo `make all` sobre la muestra y el envoltorio de cron.
2. **docker**: construye la imagen de producción, la arranca y le pasa `scripts/smoke_test.py`.

## Límites y siguientes pasos

- Una sola instantánea (septiembre de 2026): sin estacionalidad ni eventos. Siguiente paso: varias instantáneas o `calendar.csv.gz`.
- El modelo infraestima los alojamientos caros; el sentimiento de las reseñas aún no es una variable del modelo.
- Las métricas y los logs de la API viven en memoria: valen para una réplica. Con varias, Prometheus y un agregador de logs.
- La API es pública y sin autenticación: no maneja datos personales y en producción la IA es `mock`, sin coste. Con un proveedor de pago, habría que añadir una clave de API y un límite de peticiones en `/explain`.

## Uso de IA

Ver [`AI_USAGE.md`](AI_USAGE.md).
