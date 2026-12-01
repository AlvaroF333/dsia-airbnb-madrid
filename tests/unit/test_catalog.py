import json

import pandas as pd
import pytest

from airbnb_price.data.catalog import build_catalog, load_catalog
from airbnb_price.exceptions import DataLoadError
from tests.conftest import make_listing


@pytest.fixture
def clean_listings():
    """Alojamientos limpios (``price`` ya numérico) de dos barrios."""
    return pd.DataFrame(
        [
            make_listing(id="1", price=100.0, latitude=40.41, amenities='["Wifi", "Kitchen"]'),
            make_listing(id="2", price=200.0, latitude=40.43, amenities='["Wifi"]'),
            make_listing(
                id="3",
                price=50.0,
                neighbourhood_cleansed="Goya",
                neighbourhood_group_cleansed="Salamanca",
                property_type="Private room in rental unit",
                room_type="Private room",
                amenities="[]",
            ),
        ]
    )


def test_build_catalog_summarises_barrios_and_districts(clean_listings):
    catalog = build_catalog(clean_listings, source="prueba")

    assert catalog["fuente"] == "prueba"
    assert catalog["n_anuncios"] == 3
    assert catalog["precio_mediano"] == 100.0
    sol = next(b for b in catalog["barrios"] if b["barrio"] == "Sol")
    assert sol == {
        "barrio": "Sol",
        "distrito": "Centro",
        "latitud": 40.42,
        "longitud": -3.7038,
        "n_anuncios": 2,
        "precio_mediano": 150.0,
    }
    assert [d["distrito"] for d in catalog["distritos"]] == ["Centro", "Salamanca"]


def test_build_catalog_ranks_property_types_and_amenities(clean_listings):
    catalog = build_catalog(clean_listings, source="prueba")

    assert catalog["tipos_inmueble"][0] == {
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
        "n_anuncios": 2,
    }
    assert catalog["servicios"][0] == {"nombre": "Wifi", "frecuencia": round(2 / 3, 3)}
    assert catalog["n_servicios_mediana"] == 1


def test_load_catalog_reads_json_and_fails_clearly(tmp_path):
    path = tmp_path / "catalogo.json"
    path.write_text(json.dumps({"barrios": []}), encoding="utf-8")

    assert load_catalog(path) == {"barrios": []}
    with pytest.raises(DataLoadError):
        load_catalog(tmp_path / "no_existe.json")
    path.write_text("{roto", encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_catalog(path)


def test_versioned_catalog_has_the_fields_the_web_needs():
    from airbnb_price.config import PROJECT_ROOT

    catalog = load_catalog(PROJECT_ROOT / "data" / "reference" / "catalogo.json")

    assert len(catalog["barrios"]) > 100
    assert {"barrio", "distrito", "latitud", "longitud", "precio_mediano"} <= set(
        catalog["barrios"][0]
    )
