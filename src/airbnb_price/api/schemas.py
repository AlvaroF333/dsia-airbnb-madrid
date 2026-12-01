"""Contratos JSON de la API (pydantic).

Validan tipos y rangos antes de llegar al núcleo y documentan la API en ``/docs``.
Los nombres de los campos de entrada son los de Inside Airbnb (los mismos que el
``predict`` de la CLI); los de salida, los del contrato del Proyecto II
(``precio_estimado``, ``modelo_version``...).

Nota de Python: ``Field(None, ge=0)`` declara un campo opcional (por defecto ``None``)
con un mínimo; pydantic rechaza el JSON que no lo cumpla y la API responde 400.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from airbnb_price.data.validator import (
    ACCOMMODATES_MAX,
    ACCOMMODATES_MIN,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
)

RoomType = Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"]
MAX_BATCH = 1000
MAX_REVIEWS = 5
MAX_REVIEW_CHARS = 2000
Score = Annotated[float | None, Field(ge=0, le=5)]  # puntuación de 0 a 5

LISTING_EXAMPLE = {
    "id": "demo-sol",
    "latitude": 40.4168,
    "longitude": -3.7038,
    "room_type": "Entire home/apt",
    "accommodates": 4,
    "neighbourhood_cleansed": "Sol",
    "neighbourhood_group_cleansed": "Centro",
    "property_type": "Entire rental unit",
    "bedrooms": 2,
    "beds": 2,
    "bathrooms": 1,
    "n_amenities": 27,
    "minimum_nights": 2,
}


class Listing(BaseModel):
    """Un alojamiento. Obligatorios: ubicación, tipo y capacidad; el resto lo imputa el modelo."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [LISTING_EXAMPLE]})

    id: str | None = Field(None, max_length=64, description="Identificador libre")
    latitude: float = Field(ge=LAT_MIN, le=LAT_MAX, description="Latitud (municipio de Madrid)")
    longitude: float = Field(ge=LON_MIN, le=LON_MAX, description="Longitud")
    room_type: RoomType
    accommodates: int = Field(ge=ACCOMMODATES_MIN, le=ACCOMMODATES_MAX, description="Huéspedes")
    neighbourhood_cleansed: str | None = Field(None, max_length=100, description="Barrio")
    neighbourhood_group_cleansed: str | None = Field(None, max_length=100, description="Distrito")
    property_type: str | None = Field(None, max_length=100, description="Tipo de inmueble")
    bedrooms: float | None = Field(None, ge=0, le=50)
    beds: float | None = Field(None, ge=0, le=50)
    bathrooms: float | None = Field(
        None, ge=0, le=20, description="Número de baños (se traduce a bathrooms_text)"
    )
    bathrooms_text: str | None = Field(None, max_length=50, description='Como "1.5 baths"')
    amenities: list[str] | None = Field(None, max_length=300, description="Lista de servicios")
    n_amenities: int | None = Field(
        None, ge=0, le=300, description="Número de servicios, si no se envía la lista"
    )
    minimum_nights: int | None = Field(None, ge=1, le=1125)
    maximum_nights: int | None = Field(None, ge=1, le=100_000)
    number_of_reviews: int | None = Field(None, ge=0)
    number_of_reviews_ltm: int | None = Field(None, ge=0)
    reviews_per_month: float | None = Field(None, ge=0)
    review_scores_rating: Score = None
    review_scores_cleanliness: Score = None
    review_scores_location: Score = None
    review_scores_value: Score = None
    availability_30: int | None = Field(None, ge=0, le=30)
    availability_365: int | None = Field(None, ge=0, le=365)
    host_is_superhost: bool | None = None
    host_listings_count: int | None = Field(None, ge=0)
    calculated_host_listings_count: int | None = Field(None, ge=0)
    hosts_time_as_host_years: float | None = Field(None, ge=0, le=100)
    hosts_time_as_host_months: float | None = Field(None, ge=0, le=12)

    def to_record(self) -> dict:
        """Fila con el formato de Inside Airbnb que espera ``validate_prediction_input``."""
        record = self.model_dump(
            exclude={"bathrooms", "amenities", "host_is_superhost"}, exclude_none=True
        )
        if self.amenities is not None:
            record["amenities"] = json.dumps(self.amenities, ensure_ascii=False)
        if self.bathrooms is not None and self.bathrooms_text is None:
            record["bathrooms_text"] = f"{self.bathrooms:g} baths"
        if self.host_is_superhost is not None:
            record["host_is_superhost"] = "t" if self.host_is_superhost else "f"
        return record


ListingBatch = Annotated[list[Listing], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    id: str
    precio_estimado: float = Field(description="Euros por noche")


class PredictResponse(BaseModel):
    request_id: str
    modelo_version: str
    predicciones: list[Prediction]


ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_REVIEW_CHARS)
]


class ExplainRequest(BaseModel):
    """Un alojamiento, el precio que se anuncia y, opcionalmente, hasta 5 reseñas."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "alojamiento": LISTING_EXAMPLE,
                    "precio_anunciado": 320,
                    "resenas": ["Piso limpio y genial, muy bien situado."],
                }
            ]
        },
    )

    alojamiento: Listing
    precio_anunciado: float = Field(gt=0, le=10_000, description="Euros por noche")
    resenas: list[ReviewText] = Field(default_factory=list, max_length=MAX_REVIEWS)


class ExplainResponse(BaseModel):
    request_id: str
    id: str
    precio_anunciado: float
    precio_estimado: float
    desviacion: float = Field(description="Anunciado − estimado (€)")
    sentimiento: float | None = Field(description="0 negativo, 1 positivo; null sin reseñas")
    n_resenas: int
    explicacion: str
    provider: str
    model: str
    latency_ms: float


class MarketPoint(BaseModel):
    """Un alojamiento de la última ejecución del pipeline (vista ligera para el mapa)."""

    id: str
    barrio: str | None
    distrito: str | None
    tipo: str | None
    capacidad: int | None
    latitud: float | None
    longitud: float | None
    precio: float
    precio_estimado: float
    desviacion: float


class Outlier(MarketPoint):
    """Alojamiento muy desviado, con lo que añadió la IA en la ejecución."""

    valoracion: float | None
    sentimiento: float | None
    n_resenas: int | None
    explicacion: str | None
    provider: str | None
    model: str | None


class RunInfo(BaseModel):
    """De dónde sale la ejecución que se muestra y con qué proveedor de IA se hizo."""

    origen: str = Field(description="reports (ejecución local) o demo (instantánea versionada)")
    generado_en: str | None
    filas_predichas: int | None
    filas_enriquecidas: int | None
    modelo_version: str | None
    ai_provider: str | None
    ai_chat_model: str | None
    ai_llamadas: int | None
    ai_errores: int | None
    duracion: dict[str, float] | None


class DistrictSummary(BaseModel):
    distrito: str
    alojamientos: int
    precio_mediano: float
    estimado_mediano: float
    desviacion_media: float


class MarketResponse(BaseModel):
    ejecucion: RunInfo
    resumen: dict[str, float | int | None]
    distritos: list[DistrictSummary]
    alojamientos: list[MarketPoint]


class OutliersResponse(BaseModel):
    ejecucion: RunInfo
    alojamientos: list[Outlier]


class OutlierExplainResponse(BaseModel):
    request_id: str
    id: str
    sentimiento: float | None
    n_resenas: int
    explicacion: str
    provider: str
    model: str
    latency_ms: float
