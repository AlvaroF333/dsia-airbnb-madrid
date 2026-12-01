"""Servicio de precio de la API: el modelo se carga una vez y lo comparten las peticiones.

No sabe nada de HTTP: recibe contratos (``Listing``) y devuelve datos o lanza
excepciones de dominio. La traducción a códigos HTTP está en ``api/app.py``.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence

import sklearn

from airbnb_price.ai.base import AIClient
from airbnb_price.ai.factory import get_client
from airbnb_price.config import Settings
from airbnb_price.data.validator import validate_prediction_input
from airbnb_price.exceptions import ModelNotFoundError
from airbnb_price.model.predict import load_model, predict
from airbnb_price.pipeline import AIStats, explain_one

logger = logging.getLogger("airbnb_price.api.service")

AI_CHECK_TTL_S = 15.0  # el panel consulta /health a menudo: no se pregunta a Ollama cada vez
AI_CHECK_TIMEOUT_S = 2.0


class PriceService:
    """Modelo de precio y cliente de IA, listos para atender peticiones."""

    def __init__(self, settings: Settings, client: AIClient | None = None) -> None:
        self.settings = settings
        self.client = client or get_client(settings)
        self.model = None
        self.meta: dict = {}
        self.load_error: str | None = None
        try:
            self.model, self.meta = load_model(settings.models_dir)
            logger.info(
                "modelo_cargado version=%s sklearn=%s",
                self.model_version,
                self.meta.get("sklearn_version"),
            )
        except ModelNotFoundError as exc:
            self.load_error = str(exc)
            logger.error("modelo_no_disponible %s", exc)

    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def model_version(self) -> str:
        return str(self.meta.get("modelo_version", "desconocida"))

    def model_check(self) -> dict:
        """Estado del modelo para ``/health``: cargado y con la misma versión de scikit-learn."""
        if not self.ready:
            return {"ok": False, "detalle": "modelo no cargado"}
        trained_with = self.meta.get("sklearn_version")
        detail = f"v{self.model_version}, scikit-learn {sklearn.__version__}"
        if trained_with and trained_with != sklearn.__version__:
            detail += f" (entrenado con {trained_with}: conviene reentrenar)"
        return {"ok": True, "detalle": detail}

    def predict(self, listings: Sequence) -> list[tuple[str, float]]:
        """``(id, precio_estimado)`` de cada alojamiento (contratos ``Listing``)."""
        if not self.ready:
            raise ModelNotFoundError(self.load_error or "modelo no cargado")
        frame = validate_prediction_input([listing.to_record() for listing in listings])
        prices = predict(self.model, frame)
        return [(str(id_), float(price)) for id_, price in zip(frame["id"], prices, strict=True)]

    def explain_row(self, row: Mapping[str, object], reviews: Sequence[str]) -> dict:
        """Sentimiento y explicación de un alojamiento con el proveedor de IA configurado.

        Reutiliza ``pipeline.explain_one``: el mismo prompt y la misma normalización que
        el pipeline. Si el proveedor falla, deja pasar ``AIClientError`` (la API responde 503).
        """
        started = time.perf_counter()
        sentiment, explanation = explain_one(row, reviews, self.client, AIStats())
        return {
            "sentimiento": sentiment,
            "n_resenas": len(reviews),
            "explicacion": explanation,
            "provider": self.client.name,
            "model": self.client.chat_model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def explain(self, listing, asking_price: float, reviews: Sequence[str]) -> dict:
        """Estima el precio, calcula la desviación frente al anunciado y la explica."""
        [(listing_id, estimated)] = self.predict([listing])
        row = {
            "barrio": listing.neighbourhood_cleansed,
            "tipo": listing.room_type,
            "capacidad": listing.accommodates,
            "valoracion": listing.review_scores_rating,
            "precio": asking_price,
            "precio_estimado": estimated,
            "desviacion": round(asking_price - estimated, 2),
        }
        result = self.explain_row(row, reviews)
        return {
            "id": listing_id,
            "precio_anunciado": asking_price,
            "precio_estimado": estimated,
            "desviacion": row["desviacion"],
            **result,
        }


Fetch = Callable[[str, float], bytes]


def _http_get(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - URL de config
        return response.read()


class AIHealth:
    """Comprueba si el proveedor de IA responde, con una caché de unos segundos."""

    def __init__(
        self, settings: Settings, fetch: Fetch = _http_get, clock: Callable[[], float] = time.time
    ) -> None:
        self.settings = settings
        self.fetch = fetch
        self.clock = clock
        self._cached: tuple[float, dict] | None = None

    def check(self) -> dict:
        now = self.clock()
        if self._cached and now - self._cached[0] < AI_CHECK_TTL_S:
            return self._cached[1]
        result = self._check_now()
        self._cached = (now, result)
        return result

    def _check_now(self) -> dict:
        provider = self.settings.ai_provider
        if provider == "mock":
            return {"ok": True, "detalle": "mock (simulado, sin red)"}
        if provider == "hf":
            # No se llama a HF en cada health: cuesta crédito. Basta con saber que hay token.
            return {"ok": bool(self.settings.hf_token), "detalle": "hf (token configurado)"}
        model = self.settings.ollama_model
        try:
            body = self.fetch(f"{self.settings.ollama_url}/api/tags", AI_CHECK_TIMEOUT_S)
            names = {item.get("name") for item in json.loads(body).get("models", [])}
        except Exception as exc:  # cualquier fallo de red o de formato = proveedor no disponible
            logger.warning("ollama_health_error error=%s", type(exc).__name__)
            return {"ok": False, "detalle": "ollama no responde"}
        if model not in names:
            return {"ok": False, "detalle": f"ollama responde, pero falta el modelo {model}"}
        return {"ok": True, "detalle": f"ollama ({model})"}
