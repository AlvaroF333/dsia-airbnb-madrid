"""Catálogo de referencia para la web y la API: barrios, tipos de inmueble y servicios.

Se calcula una vez con los datos limpios completos (``scripts/make_reference.py``) y
se versiona en ``data/reference/catalogo.json`` (unos 30 KB). Así el formulario
ofrece valores reales sin que la imagen de producción lleve los 52 MB de datos.

``build_catalog`` es pura (DataFrame → dict); ``load_catalog`` es la única que lee disco.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from airbnb_price.exceptions import DataLoadError
from airbnb_price.features.build import count_amenities

TOP_PROPERTY_TYPES = 15
TOP_AMENITIES = 30


def _median(values: pd.Series) -> float:
    return round(float(values.median()), 2)


def build_catalog(listings: pd.DataFrame, source: str) -> dict:
    """Resume los alojamientos limpios (salida de ``ingest``, con ``price`` numérico)."""
    data = listings.assign(
        price=pd.to_numeric(listings["price"], errors="coerce"),
        latitude=pd.to_numeric(listings["latitude"], errors="coerce"),
        longitude=pd.to_numeric(listings["longitude"], errors="coerce"),
    )
    barrios = (
        data.groupby("neighbourhood_cleansed")
        .agg(
            distrito=("neighbourhood_group_cleansed", lambda s: s.mode().iat[0]),
            latitud=("latitude", "median"),
            longitud=("longitude", "median"),
            n_anuncios=("id", "size"),
            precio_mediano=("price", "median"),
        )
        .reset_index()
        .rename(columns={"neighbourhood_cleansed": "barrio"})
        .sort_values("barrio")
    )
    barrios[["latitud", "longitud"]] = barrios[["latitud", "longitud"]].round(5)
    barrios["precio_mediano"] = barrios["precio_mediano"].round(2)

    distritos = (
        data.groupby("neighbourhood_group_cleansed")
        .agg(n_anuncios=("id", "size"), precio_mediano=("price", "median"))
        .reset_index()
        .rename(columns={"neighbourhood_group_cleansed": "distrito"})
        .sort_values("distrito")
    )
    distritos["precio_mediano"] = distritos["precio_mediano"].round(2)

    property_types = (
        data.groupby("property_type")
        .agg(room_type=("room_type", lambda s: s.mode().iat[0]), n_anuncios=("id", "size"))
        .reset_index()
        .sort_values(["n_anuncios", "property_type"], ascending=[False, True])
        .head(TOP_PROPERTY_TYPES)
    )

    amenity_lists = data["amenities"].dropna().map(json.loads)
    counter = Counter(name for items in amenity_lists for name in items)
    servicios = [
        {"nombre": name, "frecuencia": round(count / len(data), 3)}
        for name, count in counter.most_common(TOP_AMENITIES)
    ]
    return {
        "fuente": source,
        "n_anuncios": len(data),
        "precio_mediano": _median(data["price"]),
        "n_servicios_mediana": int(data["amenities"].map(count_amenities).median()),
        "barrios": barrios.to_dict(orient="records"),
        "distritos": distritos.to_dict(orient="records"),
        "tipos_inmueble": property_types.to_dict(orient="records"),
        "servicios": servicios,
    }


def load_catalog(path: Path) -> dict:
    """Lee el catálogo versionado."""
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"No existe el catálogo de referencia: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"{path} no es un JSON válido: {exc}") from exc
