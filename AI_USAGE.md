# Uso de IA

Registro del uso de IA en este proyecto, según la política de la asignatura.

## 1. IA dentro del producto

| | |
| --- | --- |
| Proveedor por defecto | `mock`: determinista, sin red ni claves. Lo usan siempre los tests y la CI |
| **Proveedor real** | **Ollama** (API REST `POST /api/chat`, en Docker) con el modelo abierto **`qwen2.5:1.5b`** (Apache 2.0). Sin claves ni coste. `AI_PROVIDER=ollama` |
| Alternativa | Hugging Face Inference (`AI_PROVIDER=hf` + `HF_TOKEN`): implementado, pero la cuenta no tiene crédito (`402 Payment Required`) |
| Tareas | 1) **Sentimiento** de hasta 5 reseñas de cada alojamiento muy desviado (0 negativo, 1 positivo). 2) **Explicación** en dos frases de por qué su precio se desvía del estimado |
| Para qué | Enriquecer el modelo de scikit-learn, no sustituirlo: el precio lo estima siempre el modelo propio, y si la IA falla, se entregan igualmente los precios |

**Evidencia (23 nov 2026).** `make ai-smoke` clasifica bien 4 reseñas de prueba (positiva → 1,00, negativas → 0,05, neutra → 0,50) y genera una explicación en español (`reports/ai_smoke_ollama.json`). `AI_PROVIDER=ollama python -m airbnb_price run` enriqueció 20 de 20 alojamientos con 0 errores (`reports/run_metrics.json` y `reports/report.md`).

**Evidencia del Proyecto III (1 dic 2026).**

- Nueva ejecución real con Ollama sobre la muestra: 20 de 20 alojamientos enriquecidos, 35 llamadas, 0 errores y 285,6 s de IA. Está versionada en `data/demo/` y es la que muestra la web en producción.
- La API con `AI_PROVIDER=ollama` (`python -m airbnb_price serve` y `docker compose up`) superó `scripts/smoke_test.py`, con `POST /explain` respondido por `ollama`.
- En producción (Render, plan gratuito con 512 MB y 0,1 CPU) la IA en vivo es `mock`, y cada respuesta lo indica en `provider`. El motivo está en el README, sección 6.

**Límite.** Con un modelo tan pequeño, las explicaciones son correctas pero genéricas. Se puede usar uno mayor con `OLLAMA_MODEL`.

## 2. Asistente de programación

**Qué hice o decidí yo:**

- Diseñé un diagrama del pipeline completo como punto de partida. Sirvió de base para el plan y la estructura del paquete.
- Tomé como referencia la arquitectura de otros trabajos para separar lectura, validación y limpieza de datos.
- Generé con IA el plan del proyecto (`docs/PLAN_PROYECTO_II.md`) a partir del enunciado y lo usé como especificación.
- Iteré con el asistente sobre varias versiones del modelo y del cliente de IA hasta quedarme con las actuales.
- Autoricé descargar los datos reales completos (23.109 alojamientos) en lugar de trabajar solo con datos sintéticos.
- Creé el token de Hugging Face y probé el proveedor real. Ante el `402`, decidí no pagar y usar un proveedor gratuito vía API (Ollama).
- Elegí el alcance de la mejora v0.3.0: más variables, búsqueda de hiperparámetros e informe generado.


**Qué se aceptó y qué se rechazó o corrigió:**

| Propuesta o resultado inicial | Decisión |
| --- | --- |
| Modelo de chat `mistralai/Mistral-7B-Instruct-v0.3` | **Rechazado**: ya no lo sirve ningún proveedor. Sustituido por `Qwen/Qwen2.5-72B-Instruct` |
| Pedir al LLM un `score` de positividad directamente | **Rechazado**: devolvía su confianza en la etiqueta ("negative" con 0,9). Ahora pide `{label, confidence}` y el código hace la conversión |
| Usar `estimated_revenue_l365d` y `price_quote_*` como variables | **Rechazado**: se calculan a partir del precio, así que el test daría resultados falsamente buenos |
| Usar `host_since` e `instant_bookable` | **Rechazado**: están vacías en esta instantánea. Se usa `hosts_time_as_host_*` y `train` avisa si una variable llega vacía |
| Elegir hiperparámetros mirando el test | **Rechazado**: la búsqueda se hace solo con validación cruzada sobre train |
| Una afirmación inicial sobre el error en la periferia | **Corregida**: se calculó el error por distrito antes de redactar los límites del modelo |
| `reviewer_id` y `reviewer_name` en la muestra de reseñas | **Eliminados**: son datos personales y no hacen falta |
| Métricas, `model_card.md` y README | **Aceptados** tras comprobar que las cifras salen de `reports/model_metrics.json` |

## 3. Proyecto III (API, web y despliegue)

- **Herramienta:** Claude Code (asistente de programación), dirigido por Alvaro a partir del enunciado del Proyecto III y del material del Tema 5.
- **Qué generó:** la API FastAPI (`src/airbnb_price/api/`), la web (`src/airbnb_price/web/`), el catálogo de barrios, el `Dockerfile` y `docker-compose.yml`, los scripts de prueba de humo y de despliegue, los workflows de CI/CD, los tests nuevos y la documentación.
- **Cómo se comprobó:** 218 tests (98,1 % de cobertura), prueba de humo contra el servidor local, el contenedor, la pila con Ollama y producción en Render (3 dic 2026), y revisión de las pantallas con capturas. Esa revisión llevó a cambiar el mapa de CARTO, que ahora pide clave, por OpenStreetMap.
- **Decisiones:** web servida por la propia API en lugar de Streamlit (un proceso, una URL); despliegue en Render, porque Hugging Face pasó a exigir PRO para los Spaces de Docker; en producción, IA en vivo `mock` y etiquetada, junto a una ejecución real con Ollama versionada, porque el plan gratuito (512 MB, 0,1 CPU) no admite un LLM.
