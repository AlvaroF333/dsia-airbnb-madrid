"""API de extremo a extremo con el TestClient de FastAPI: sin red, sin claves y con IA mock.

El proyecto de prueba (``api_home``) tiene un modelo entrenado con datos sintéticos, un
catálogo y una ejecución del pipeline, todo en un directorio temporal.
"""

import json
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from airbnb_price.api.app import create_app
from airbnb_price.config import PROJECT_ROOT, Settings
from airbnb_price.data.catalog import build_catalog
from airbnb_price.model.train import run_train
from airbnb_price.pipeline import run_pipeline
from tests.conftest import make_synthetic_listings
from tests.unit.test_pipeline import FailingClient

pytestmark = pytest.mark.integration

LISTING = {
    "id": "piso-sol",
    "latitude": 40.4168,
    "longitude": -3.7038,
    "room_type": "Entire home/apt",
    "accommodates": 4,
    "neighbourhood_cleansed": "Sol",
}


@pytest.fixture(scope="module")
def api_home(tmp_path_factory):
    """Proyecto mínimo: modelo, catálogo, muestra con reseñas y una ejecución en reports/."""
    home = tmp_path_factory.mktemp("api_home")
    listings = make_synthetic_listings(n=200, seed=3)
    sample = home / "data" / "sample"
    sample.mkdir(parents=True)
    listings.to_csv(sample / "listings_sample.csv", index=False)
    pd.DataFrame(
        {
            "listing_id": [str(i) for i in range(200)],
            "date": ["2026-09-01"] * 200,
            "comments": ["Piso limpio y genial"] * 200,
        }
    ).to_csv(sample / "reviews_sample.csv", index=False)

    clean = home / "data" / "processed" / "listings_clean.csv"
    clean.parent.mkdir(parents=True)
    listings.to_csv(clean, index=False)
    run_train(clean, home / "models", home / "reports" / "model_metrics.json")

    reference = home / "data" / "reference"
    reference.mkdir(parents=True)
    (reference / "catalogo.json").write_text(
        json.dumps(build_catalog(listings, "sintético")), encoding="utf-8"
    )

    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(home)})
    run_pipeline(
        settings,
        input_path=sample / "listings_sample.csv",
        reviews_path=sample / "reviews_sample.csv",
        top_n=5,
    )
    return home


@pytest.fixture
def settings(api_home):
    return Settings.from_env({"AIRBNB_PRICE_HOME": str(api_home)})


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


# --- operación -----------------------------------------------------------------------


def test_health_ok_when_everything_is_available(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ai_provider"] == "mock"
    assert set(body["checks"]) == {"modelo", "catalogo", "ultima_ejecucion", "proveedor_ia"}
    assert body["checks"]["ultima_ejecucion"]["detalle"].startswith("reports")
    assert response.headers["X-Request-ID"]


def test_health_is_degraded_without_catalog_or_run(tmp_path, api_home):
    shutil.copytree(api_home / "models", tmp_path / "models")
    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(tmp_path)})

    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
        market = client.get("/market")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["checks"]["catalogo"]["ok"] is False
    assert market.status_code == 404
    assert "pipeline" in market.json()["error"]


def test_without_model_health_and_predict_answer_503(tmp_path):
    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(tmp_path)})

    with TestClient(create_app(settings)) as client:
        health = client.get("/health")
        predict = client.post("/predict", json=LISTING)

    assert health.status_code == 503
    assert health.json()["status"] == "error"
    assert predict.status_code == 503
    assert predict.json()["request_id"]
    assert "Traceback" not in predict.text


def test_metrics_and_logs_reflect_previous_requests(client):
    client.post("/predict", json=LISTING)
    client.post("/predict", json={**LISTING, "accommodates": 99})

    metrics = client.get("/metrics").json()
    logs = client.get("/logs", params={"limit": 300}).json()["lineas"]

    predict = next(r for r in metrics["api"]["rutas"] if r["ruta"] == "POST /predict")
    assert predict["peticiones"] == 2
    assert predict["errores_4xx"] == 1
    assert metrics["modelo"]["metricas"]["modelo"]["mae"] > 0
    assert metrics["ejecucion"]["origen"] == "reports"
    assert any("status=400" in line["mensaje"] for line in logs)
    assert client.get("/logs", params={"limit": 0}).status_code == 400


def test_request_id_from_the_client_is_kept_only_if_safe(client):
    kept = client.get("/health", headers={"X-Request-ID": "demo-123"})
    replaced = client.get("/health", headers={"X-Request-ID": "<script>"})

    assert kept.headers["X-Request-ID"] == "demo-123"
    assert replaced.headers["X-Request-ID"] != "<script>"


def test_unknown_route_returns_json_404_and_is_not_a_metric_label(client):
    response = client.get("/no-existe")

    assert response.status_code == 404
    assert response.json()["request_id"]
    labels = {r["ruta"] for r in client.get("/metrics").json()["api"]["rutas"]}
    assert "otras" in labels
    assert not any("no-existe" in label for label in labels)


def test_unexpected_error_gives_500_without_internal_details(client, monkeypatch):
    def broken(listings):
        raise RuntimeError("detalle interno que no debe salir")

    monkeypatch.setattr(client.app.state.ctx.service, "predict", broken)

    response = client.post("/predict", json=LISTING)

    assert response.status_code == 500
    assert "detalle interno" not in response.text
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


# --- producto ------------------------------------------------------------------------


def test_predict_returns_price_and_model_version(client):
    response = client.post("/predict", json=LISTING)

    assert response.status_code == 200
    body = response.json()
    assert body["predicciones"][0]["id"] == "piso-sol"
    assert body["predicciones"][0]["precio_estimado"] > 0
    assert body["modelo_version"]
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_predict_accepts_friendly_fields(client):
    small = client.post("/predict", json={**LISTING, "n_amenities": 1, "bathrooms": 1}).json()
    big = client.post("/predict", json={**LISTING, "n_amenities": 60, "bathrooms": 3}).json()

    assert small["predicciones"][0]["precio_estimado"] > 0
    assert big["predicciones"][0]["precio_estimado"] > 0


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({**LISTING, "accommodates": 40}, "accommodates"),
        ({**LISTING, "latitude": 41.9}, "latitude"),
        ({k: v for k, v in LISTING.items() if k != "room_type"}, "room_type"),
        ({**LISTING, "precio": 100}, "precio"),
    ],
)
def test_predict_rejects_invalid_input_with_400(client, payload, field):
    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "La entrada no cumple el contrato"
    assert field in {item["campo"] for item in body["detalle"]}


def test_predict_batch(client):
    batch = [LISTING, {**LISTING, "id": None, "room_type": "Private room", "accommodates": 1}]

    response = client.post("/predict/batch", json=batch)

    assert response.status_code == 200
    ids = [p["id"] for p in response.json()["predicciones"]]
    assert ids == ["piso-sol", "1"]
    assert client.post("/predict/batch", json=[]).status_code == 400
    assert client.post("/predict/batch", json=[{"latitude": 40.4}]).status_code == 400


def test_explain_compares_and_explains_with_mock(client):
    payload = {"alojamiento": LISTING, "precio_anunciado": 500, "resenas": ["Limpio y genial"]}

    response = client.post("/explain", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "mock"
    assert body["sentimiento"] == 1.0
    assert body["n_resenas"] == 1
    assert body["desviacion"] == pytest.approx(500 - body["precio_estimado"], abs=0.01)
    assert body["explicacion"].startswith("[mock]")


def test_explain_answers_503_when_the_ai_provider_fails(settings):
    with TestClient(create_app(settings, client=FailingClient())) as client:
        response = client.post("/explain", json={"alojamiento": LISTING, "precio_anunciado": 90})
        logs = client.get("/logs").json()["lineas"]
        predict = client.post("/predict", json=LISTING)

    assert response.status_code == 503
    assert "no responde" in response.json()["error"]
    assert "proveedor caído" not in response.text  # el detalle va al log, no al cliente
    assert any("ia_no_disponible" in line["mensaje"] for line in logs)
    assert predict.status_code == 200  # el precio sigue funcionando sin IA


def test_market_and_outliers_come_from_the_last_run(client):
    market = client.get("/market").json()
    outliers = client.get("/outliers", params={"top_n": 3}).json()["alojamientos"]

    assert market["ejecucion"]["origen"] == "reports"
    assert market["ejecucion"]["ai_provider"] == "mock"
    assert market["resumen"]["alojamientos"] == len(market["alojamientos"])
    assert market["resumen"]["por_encima"] + market["resumen"]["por_debajo"] <= len(
        market["alojamientos"]
    )
    assert {"distrito", "latitud", "longitud"} <= set(market["alojamientos"][0])
    assert market["distritos"]
    deviations = [abs(o["desviacion"]) for o in outliers]
    assert len(outliers) == 3
    assert deviations == sorted(deviations, reverse=True)
    assert outliers[0]["explicacion"].startswith("[mock]")
    assert client.get("/outliers", params={"top_n": 0}).status_code == 400


def test_explain_outlier_live_uses_its_reviews(client):
    outlier = client.get("/outliers", params={"top_n": 1}).json()["alojamientos"][0]

    response = client.post(f"/outliers/{outlier['id']}/explain")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == outlier["id"]
    assert body["n_resenas"] == 1
    assert body["sentimiento"] == 1.0
    assert client.post("/outliers/no-existe/explain").status_code == 404


def test_catalog(client):
    catalog = client.get("/catalog").json()

    assert catalog["fuente"] == "sintético"
    assert catalog["barrios"]


# --- ejecución mostrada: reports/ o instantánea data/demo/ ------------------------------


def test_old_reports_fall_back_to_the_demo_snapshot(tmp_path, api_home):
    shutil.copytree(api_home / "models", tmp_path / "models")
    shutil.copytree(api_home / "reports", tmp_path / "data" / "demo")
    old = tmp_path / "reports"
    old.mkdir()
    pd.DataFrame({"id": ["1"], "precio": [1.0]}).to_csv(old / "predictions.csv", index=False)
    (old / "run_metrics.json").write_text("{}", encoding="utf-8")
    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(tmp_path)})

    with TestClient(create_app(settings)) as client:
        market = client.get("/market").json()
        logs = client.get("/logs", params={"limit": 300}).json()["lineas"]

    assert market["ejecucion"]["origen"] == "demo"
    assert any("ejecucion_descartada" in line["mensaje"] for line in logs)


def test_a_new_run_is_picked_up_without_restarting(tmp_path, api_home):
    shutil.copytree(api_home / "models", tmp_path / "models")
    shutil.copytree(api_home / "data", tmp_path / "data")
    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(tmp_path)})

    with TestClient(create_app(settings)) as client:
        assert client.get("/market").status_code == 404
        run_pipeline(
            settings, input_path=tmp_path / "data" / "sample" / "listings_sample.csv", top_n=2
        )
        assert client.get("/market").status_code == 200


# --- web ---------------------------------------------------------------------------------


def test_web_page_and_static_files_are_served(client):
    page = client.get("/")
    script = client.get("/static/app.js")

    assert page.status_code == 200
    assert "Estimador de precio" in page.text
    assert script.status_code == 200
    # La web no lleva datos dentro: los pide a la API
    for endpoint in ("/predict", "/explain", "/market", "/outliers", "/health", "/metrics"):
        assert endpoint in script.text


def test_openapi_documents_the_contract(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert {"/health", "/predict", "/predict/batch", "/explain", "/market"} <= set(paths)


# --- artefactos versionados (lo que se despliega) -----------------------------------------


def test_versioned_artifacts_serve_a_plausible_price():
    """Modelo, catálogo e instantánea del repositorio, tal como van en la imagen Docker."""
    settings = Settings.from_env({"AIRBNB_PRICE_HOME": str(PROJECT_ROOT)})

    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
        price = client.post(
            "/predict",
            json={**LISTING, "bedrooms": 2, "bathrooms": 1, "n_amenities": 27},
        ).json()["predicciones"][0]["precio_estimado"]

    assert health["checks"]["modelo"]["ok"]
    assert health["checks"]["catalogo"]["ok"]
    assert 40 < price < 600
