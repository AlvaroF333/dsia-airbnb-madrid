"""Lectura de la última ejecución del pipeline para el panel web.

Orden de búsqueda:

1. ``reports/``: la ejecución local más reciente (``python -m airbnb_price run``).
2. ``data/demo/``: instantánea versionada de una ejecución real con Ollama. Es la que
   ve el despliegue público, donde no se ejecuta el pipeline.

Si el pipeline vuelve a ejecutarse con la API arrancada, se recarga solo (se mira la
fecha de modificación de los ficheros).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from airbnb_price.config import Settings
from airbnb_price.data.loader import load_reviews
from airbnb_price.exceptions import DataLoadError, DataValidationError
from airbnb_price.pipeline import PREDICTION_COLUMNS, reviews_by_listing

logger = logging.getLogger("airbnb_price.api.run_data")

DEMO_DIR = Path("data") / "demo"
SAMPLE_REVIEWS = Path("data") / "sample" / "reviews_sample.csv"
POINT_COLUMNS = (
    "id",
    "barrio",
    "distrito",
    "tipo",
    "capacidad",
    "latitud",
    "longitud",
    "precio",
    "precio_estimado",
    "desviacion",
)


@dataclass(frozen=True)
class RunSnapshot:
    """Una ejecución del pipeline: predicciones y métricas."""

    origin: str
    directory: Path
    predictions: pd.DataFrame
    metrics: dict


def load_run(origin: str, directory: Path) -> RunSnapshot:
    """Lee ``predictions.csv`` y ``run_metrics.json`` y comprueba el contrato de columnas."""
    frame = pd.read_csv(directory / "predictions.csv", dtype={"id": "string"})
    missing = [column for column in PREDICTION_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(
            f"predictions.csv sin las columnas {missing}: es de una versión anterior, "
            "vuelve a ejecutar 'python -m airbnb_price run'"
        )
    metrics = json.loads((directory / "run_metrics.json").read_text(encoding="utf-8"))
    return RunSnapshot(origin, directory, frame, metrics)


def to_records(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[dict]:
    """Filas como diccionarios, con ``None`` en lugar de NaN (JSON no admite NaN)."""
    subset = frame[list(columns)].astype(object)
    return subset.where(subset.notna(), None).to_dict(orient="records")


def run_info(snapshot: RunSnapshot) -> dict:
    metrics = snapshot.metrics
    keys = (
        "generado_en",
        "filas_predichas",
        "filas_enriquecidas",
        "modelo_version",
        "ai_provider",
        "ai_chat_model",
        "ai_llamadas",
        "ai_errores",
        "duracion",
    )
    return {"origen": snapshot.origin, **{key: metrics.get(key) for key in keys}}


def market_summary(frame: pd.DataFrame) -> dict:
    """Cifras generales de la ejecución: cuántos anuncios están por encima o por debajo."""
    deviation = frame["desviacion"]
    return {
        "alojamientos": len(frame),
        "precio_mediano": round(float(frame["precio"].median()), 2),
        "estimado_mediano": round(float(frame["precio_estimado"].median()), 2),
        "desviacion_abs_media": round(float(deviation.abs().mean()), 2),
        "desviacion_abs_mediana": round(float(deviation.abs().median()), 2),
        "por_encima": int((deviation > 0).sum()),
        "por_debajo": int((deviation < 0).sum()),
    }


def district_summary(frame: pd.DataFrame) -> list[dict]:
    """Por distrito: anuncios, precio mediano anunciado y estimado y desviación media."""
    grouped = (
        frame.dropna(subset=["distrito"])
        .groupby("distrito")
        .agg(
            alojamientos=("id", "size"),
            precio_mediano=("precio", "median"),
            estimado_mediano=("precio_estimado", "median"),
            desviacion_media=("desviacion", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("alojamientos", ascending=False)
    )
    return grouped.to_dict(orient="records")


class RunStore:
    """Da la última ejecución disponible y las reseñas de sus alojamientos."""

    def __init__(self, settings: Settings) -> None:
        self.home = settings.home
        self.candidates = (("reports", settings.reports_dir), ("demo", settings.home / DEMO_DIR))
        self._snapshot: RunSnapshot | None = None
        self._key: tuple | None = None
        self._rejected: set[tuple] = set()
        self._reviews: dict[Path, pd.DataFrame] = {}

    def latest(self) -> RunSnapshot | None:
        for origin, directory in self.candidates:
            predictions = directory / "predictions.csv"
            metrics = directory / "run_metrics.json"
            if not (predictions.is_file() and metrics.is_file()):
                continue
            key = (origin, predictions.stat().st_mtime_ns, metrics.stat().st_mtime_ns)
            if key == self._key:
                return self._snapshot
            if key in self._rejected:
                continue
            try:
                snapshot = load_run(origin, directory)
            except (DataValidationError, ValueError, OSError) as exc:
                self._rejected.add(key)  # se avisa una vez, no en cada petición
                logger.warning("ejecucion_descartada origen=%s motivo=%s", origin, exc)
                continue
            self._snapshot, self._key = snapshot, key
            logger.info("ejecucion_cargada origen=%s filas=%s", origin, len(snapshot.predictions))
            return snapshot
        return None

    def reviews_for(self, snapshot: RunSnapshot, listing_id: str) -> list[str]:
        """Hasta 5 reseñas recientes del alojamiento (las mismas que vio el pipeline)."""
        path = self._reviews_path(snapshot)
        if path is None:
            return []
        if path not in self._reviews:
            try:
                self._reviews[path] = load_reviews(path)
            except (DataLoadError, DataValidationError) as exc:
                logger.warning("resenas_no_disponibles motivo=%s", exc)
                return []
        return reviews_by_listing(self._reviews[path], {listing_id}).get(listing_id, [])

    def _reviews_path(self, snapshot: RunSnapshot) -> Path | None:
        configured = snapshot.metrics.get("reviews")
        candidates = []
        if configured:
            path = Path(configured)
            candidates.append(path if path.is_absolute() else self.home / path)
        candidates.append(self.home / SAMPLE_REVIEWS)
        return next((path for path in candidates if path.is_file()), None)
