"""Piezas de la API que no necesitan servidor: métricas, logs, contratos y health de la IA."""

import json
import logging

import pytest
from pydantic import ValidationError

from airbnb_price.api.monitoring import (
    LogBuffer,
    RequestStats,
    install_log_buffer,
    percentile,
)
from airbnb_price.api.schemas import ExplainRequest, Listing
from airbnb_price.api.service import AI_CHECK_TTL_S, AIHealth, PriceService
from airbnb_price.config import Settings

MINIMAL = {"latitude": 40.42, "longitude": -3.70, "room_type": "Private room", "accommodates": 2}


def test_percentile_nearest_rank():
    values = list(range(1, 101))

    assert percentile([], 50) is None
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([7.0], 95) == 7.0


def test_request_stats_counts_errors_by_family():
    stats = RequestStats()
    stats.record("POST /predict", 200, 10.0)
    stats.record("POST /predict", 400, 2.0)
    stats.record("POST /explain", 503, 30.0)

    snapshot = stats.snapshot()

    assert snapshot["peticiones"] == 3
    assert snapshot["errores_5xx"] == 1
    predict = next(r for r in snapshot["rutas"] if r["ruta"] == "POST /predict")
    assert (predict["peticiones"], predict["errores_4xx"], predict["errores_5xx"]) == (2, 1, 0)
    assert predict["p95_ms"] == 10.0


def test_log_buffer_keeps_the_most_recent_first():
    buffer = LogBuffer(capacity=2)
    logger = logging.getLogger("tests.buffer")
    logger.addHandler(buffer)
    logger.setLevel(logging.INFO)
    try:
        for i in range(3):
            logger.info("linea %s", i)
    finally:
        logger.removeHandler(buffer)

    lines = buffer.recent(10)
    assert [line["mensaje"] for line in lines] == ["linea 2", "linea 1"]
    assert lines[0]["nivel"] == "INFO"


def test_install_log_buffer_replaces_the_previous_one():
    first = install_log_buffer("tests.install")
    second = install_log_buffer("tests.install")

    handlers = logging.getLogger("tests.install").handlers
    assert second in handlers
    assert first not in handlers
    logging.getLogger("tests.install").removeHandler(second)


def test_listing_to_record_uses_inside_airbnb_format():
    listing = Listing(
        **MINIMAL, bathrooms=1.5, amenities=["Wifi", "Cocina"], host_is_superhost=False
    )

    record = listing.to_record()

    assert record["bathrooms_text"] == "1.5 baths"
    assert json.loads(record["amenities"]) == ["Wifi", "Cocina"]
    assert record["host_is_superhost"] == "f"
    assert "bathrooms" not in record
    assert "bedrooms" not in record  # los vacíos no se envían: el modelo los imputa


def test_listing_keeps_explicit_bathrooms_text():
    record = Listing(**MINIMAL, bathrooms=2, bathrooms_text="1 shared bath").to_record()

    assert record["bathrooms_text"] == "1 shared bath"


@pytest.mark.parametrize(
    "change",
    [
        {"accommodates": 0},
        {"latitude": 41.0},
        {"room_type": "Castle"},
        {"review_scores_rating": 6},
        {"campo_inventado": 1},
    ],
)
def test_listing_rejects_out_of_contract_values(change):
    with pytest.raises(ValidationError):
        Listing(**(MINIMAL | change))


def test_explain_request_limits_reviews():
    with pytest.raises(ValidationError):
        ExplainRequest(alojamiento=MINIMAL, precio_anunciado=100, resenas=["ok"] * 6)
    with pytest.raises(ValidationError):
        ExplainRequest(alojamiento=MINIMAL, precio_anunciado=0)


def _settings(provider: str, **extra) -> Settings:
    env = {"AI_PROVIDER": provider, **extra}
    return Settings.from_env(env)


def test_ai_health_mock_and_hf_do_not_use_the_network():
    def no_network(url, timeout):
        raise AssertionError("no debe llamar a la red")

    assert AIHealth(_settings("mock"), fetch=no_network).check()["ok"] is True
    hf = AIHealth(_settings("hf", HF_TOKEN="hf_prueba"), fetch=no_network).check()
    assert hf["ok"] is True
    assert "hf_prueba" not in json.dumps(hf)


def test_ai_health_ollama_checks_the_model_is_pulled():
    tags = json.dumps({"models": [{"name": "qwen2.5:1.5b"}]}).encode()
    ok = AIHealth(_settings("ollama"), fetch=lambda url, timeout: tags).check()
    missing = AIHealth(
        _settings("ollama", OLLAMA_MODEL="otro:7b"), fetch=lambda url, timeout: tags
    ).check()

    assert ok == {"ok": True, "detalle": "ollama (qwen2.5:1.5b)"}
    assert missing["ok"] is False
    assert "otro:7b" in missing["detalle"]


def test_ai_health_ollama_down_is_cached_for_a_few_seconds():
    calls = []
    now = [1000.0]

    def down(url, timeout):
        calls.append(url)
        raise ConnectionError("rechazada")

    health = AIHealth(_settings("ollama"), fetch=down, clock=lambda: now[0])

    assert health.check() == {"ok": False, "detalle": "ollama no responde"}
    health.check()
    assert len(calls) == 1
    now[0] += AI_CHECK_TTL_S + 1
    health.check()
    assert len(calls) == 2


def test_model_check_warns_when_sklearn_version_differs(tmp_path):
    service = PriceService(Settings.from_env({"AIRBNB_PRICE_HOME": str(tmp_path)}))
    assert service.model_check() == {"ok": False, "detalle": "modelo no cargado"}

    service.model = object()
    service.meta = {"modelo_version": "9.9.9", "sklearn_version": "0.0.1"}
    check = service.model_check()
    assert check["ok"] is True
    assert "conviene reentrenar" in check["detalle"]
