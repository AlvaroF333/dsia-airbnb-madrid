"""API REST y web del estimador (FastAPI).

Entrada fina, como la CLI: valida el JSON (pydantic), delega en el núcleo y traduce
los errores de dominio a HTTP, igual que la CLI los traduce a códigos de salida:

=============================  ==============  ============
Situación                      CLI             HTTP
=============================  ==============  ============
Entrada inválida               exit 2          400
Modelo no cargado              exit 2          503
Proveedor de IA caído          exit 1          503
Error inesperado (bug)         exit 1          500
=============================  ==============  ============

Nunca se devuelven trazas al cliente. Cada respuesta lleva ``X-Request-ID``, que
aparece también en el log, para cruzar una queja con su línea de log.

Arranque: ``python -m airbnb_price serve`` o
``uvicorn airbnb_price.api.app:create_app --factory --port 8000``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from airbnb_price import __version__
from airbnb_price.ai.base import AIClient
from airbnb_price.api import schemas
from airbnb_price.api.monitoring import LogBuffer, RequestStats, install_log_buffer
from airbnb_price.api.run_data import (
    POINT_COLUMNS,
    RunStore,
    district_summary,
    market_summary,
    run_info,
    to_records,
)
from airbnb_price.api.service import AIHealth, PriceService
from airbnb_price.config import Settings
from airbnb_price.data.catalog import load_catalog
from airbnb_price.exceptions import (
    AIClientError,
    AirbnbPriceError,
    DataLoadError,
    DataValidationError,
    ModelNotFoundError,
)
from airbnb_price.logging_conf import setup_logging
from airbnb_price.pipeline import PREDICTION_COLUMNS, select_outliers

logger = logging.getLogger("airbnb_price.api")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
CATALOG_PATH = Path("data") / "reference" / "catalogo.json"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# Rutas que el panel consulta cada pocos segundos: se registran en DEBUG para no tapar el resto
QUIET_ROUTES = {"GET /", "GET /health", "GET /metrics", "GET /logs", "GET /static"}

DESCRIPTION = """
Estima el **precio por noche** de un alojamiento turístico en Madrid con un modelo de
scikit-learn entrenado con datos reales de Inside Airbnb, y **explica con un LLM** por
qué un precio anunciado se desvía del estimado.

- Producto: `POST /predict`, `POST /predict/batch`, `POST /explain`, `GET /market`,
  `GET /outliers`, `GET /catalog`.
- Operación: `GET /health`, `GET /metrics`, `GET /logs`.
- Web: [`/`](/).

Errores: `{"error": "...", "request_id": "..."}`. 400 si la entrada no cumple el
contrato, 503 si el modelo o el proveedor de IA no están disponibles.
"""


@dataclass
class AppContext:
    """Objetos que comparten todas las peticiones (se crean una vez al arrancar)."""

    settings: Settings
    service: PriceService
    runs: RunStore
    catalog: dict | None
    catalog_error: str | None
    ai_health: AIHealth
    stats: RequestStats
    logs: LogBuffer


def create_app(settings: Settings | None = None, client: AIClient | None = None) -> FastAPI:
    """Construye la aplicación. Sin argumentos lee la configuración del entorno (``.env``)."""
    if settings is None:
        load_dotenv()
        settings = Settings.from_env()
        setup_logging(settings.log_level)
    logging.getLogger("airbnb_price").setLevel(settings.log_level)
    logs = install_log_buffer()

    catalog, catalog_error = None, None
    try:
        catalog = load_catalog(settings.home / CATALOG_PATH)
    except DataLoadError as exc:
        catalog_error = str(exc)
        logger.error("catalogo_no_disponible %s", exc)

    app = FastAPI(
        title="Estimador de precio · Airbnb Madrid",
        version=__version__,
        description=DESCRIPTION,
    )
    app.state.ctx = AppContext(
        settings=settings,
        service=PriceService(settings, client),
        runs=RunStore(settings),
        catalog=catalog,
        catalog_error=catalog_error,
        ai_health=AIHealth(settings),
        stats=RequestStats(),
        logs=logs,
    )
    _register_middleware(app)
    _register_error_handlers(app)
    _register_routes(app)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    logger.info(
        "api_lista version=%s ai_provider=%s modelo=%s",
        __version__,
        settings.ai_provider,
        app.state.ctx.service.model_version,
    )
    return app


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def _error(request: Request, status: int, message: str, detail: object = None) -> JSONResponse:
    body: dict[str, object] = {"error": message, "request_id": _request_id(request)}
    if detail is not None:
        body["detalle"] = detail
    return JSONResponse(body, status_code=status)


def _route_label(request: Request) -> str:
    """Ruta como plantilla (``/outliers/{listing_id}/explain``) para no disparar las métricas."""
    route = request.scope.get("route")
    if route is not None and hasattr(route, "path"):
        return f"{request.method} {route.path}"
    if request.url.path.startswith("/static"):
        return f"{request.method} /static"
    return "otras"


def _register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def observe(request: Request, call_next):
        """Asigna un request_id, mide la latencia y registra cada petición."""
        incoming = request.headers.get("x-request-id", "")
        request.state.request_id = (
            incoming if REQUEST_ID_PATTERN.match(incoming) else uuid.uuid4().hex
        )
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Bug propio: traza completa en el log, mensaje genérico al cliente
            logger.exception(
                "error_inesperado path=%s request_id=%s",
                request.url.path,
                request.state.request_id,
            )
            response = _error(request, 500, "Error interno. Indica el request_id si lo reportas.")
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        route = _route_label(request)
        _ctx(request).stats.record(route, response.status_code, latency_ms)
        if response.status_code >= 500:
            level = logging.ERROR
        elif response.status_code >= 400:
            level = logging.WARNING
        elif route in QUIET_ROUTES:
            level = logging.DEBUG
        else:
            level = logging.INFO
        logger.log(
            level,
            "peticion ruta=%r status=%s latency_ms=%s request_id=%s",
            route,
            response.status_code,
            latency_ms,
            request.state.request_id,
        )
        response.headers["X-Request-ID"] = request.state.request_id
        return response


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        detail = [
            {
                "campo": ".".join(str(part) for part in error["loc"] if part != "body"),
                "error": error["msg"],
            }
            for error in exc.errors()
        ]
        return _error(request, 400, "La entrada no cumple el contrato", detail)

    @app.exception_handler(DataValidationError)
    async def invalid_data(request: Request, exc: DataValidationError):
        return _error(request, 400, str(exc))

    @app.exception_handler(ModelNotFoundError)
    async def model_missing(request: Request, exc: ModelNotFoundError):
        return _error(request, 503, "El modelo no está disponible. Inténtalo más tarde.")

    @app.exception_handler(AIClientError)
    async def ai_down(request: Request, exc: AIClientError):
        logger.error("ia_no_disponible request_id=%s error=%s", _request_id(request), exc)
        provider = _ctx(request).settings.ai_provider
        return _error(
            request, 503, f"El proveedor de IA ({provider}) no responde. Inténtalo más tarde."
        )

    @app.exception_handler(AirbnbPriceError)
    async def domain_error(request: Request, exc: AirbnbPriceError):
        logger.error("error_dominio request_id=%s %s", _request_id(request), exc)
        return _error(request, 500, "Error interno. Indica el request_id si lo reportas.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        message = exc.detail if isinstance(exc.detail, str) else "Error"
        return _error(request, exc.status_code, message)


def _latest_run_or_404(ctx: AppContext):
    snapshot = ctx.runs.latest()
    if snapshot is None:
        raise HTTPException(
            404, "No hay ninguna ejecución del pipeline (python -m airbnb_price run)"
        )
    return snapshot


def _register_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health", tags=["operación"])
    def health(request: Request) -> JSONResponse:
        """Estado del servicio. 503 solo si no hay modelo (no puede estimar precios).

        Si falla algo accesorio (IA, catálogo o última ejecución), responde 200 con
        ``status: degraded``: el precio, que es el producto, sigue funcionando.
        """
        ctx = _ctx(request)
        snapshot = ctx.runs.latest()
        checks = {
            "modelo": ctx.service.model_check(),
            "catalogo": {
                "ok": ctx.catalog is not None,
                "detalle": f"{len(ctx.catalog['barrios'])} barrios"
                if ctx.catalog
                else "no disponible",
            },
            "ultima_ejecucion": {
                "ok": snapshot is not None,
                "detalle": f"{snapshot.origin} · {_short_date(snapshot.metrics.get('generado_en'))}"
                if snapshot
                else "no hay ejecuciones",
            },
            "proveedor_ia": ctx.ai_health.check(),
        }
        if not checks["modelo"]["ok"]:
            status, code = "error", 503
        elif all(check["ok"] for check in checks.values()):
            status, code = "ok", 200
        else:
            status, code = "degraded", 200
        return JSONResponse(
            {
                "status": status,
                "version": __version__,
                "modelo_version": ctx.service.model_version,
                "ai_provider": ctx.settings.ai_provider,
                "uptime_s": ctx.stats.snapshot()["uptime_s"],
                "checks": checks,
            },
            status_code=code,
        )

    def _predict_response(request: Request, listings: list) -> schemas.PredictResponse:
        ctx = _ctx(request)
        predictions = ctx.service.predict(listings)
        logger.info("prediccion n=%s request_id=%s", len(predictions), _request_id(request))
        return schemas.PredictResponse(
            request_id=_request_id(request),
            modelo_version=ctx.service.model_version,
            predicciones=[
                schemas.Prediction(id=id_, precio_estimado=price) for id_, price in predictions
            ],
        )

    @app.post("/predict", response_model=schemas.PredictResponse, tags=["producto"])
    def predict_price(payload: schemas.Listing, request: Request) -> schemas.PredictResponse:
        """Precio estimado por noche de un alojamiento."""
        return _predict_response(request, [payload])

    @app.post("/predict/batch", response_model=schemas.PredictResponse, tags=["producto"])
    def predict_batch(payload: schemas.ListingBatch, request: Request) -> schemas.PredictResponse:
        """Precio estimado de varios alojamientos (de 1 a 1.000) en una sola llamada."""
        return _predict_response(request, payload)

    @app.post("/explain", response_model=schemas.ExplainResponse, tags=["producto"])
    def explain_price(payload: schemas.ExplainRequest, request: Request) -> schemas.ExplainResponse:
        """Compara un precio anunciado con el estimado y lo explica con el proveedor de IA."""
        ctx = _ctx(request)
        result = ctx.service.explain(payload.alojamiento, payload.precio_anunciado, payload.resenas)
        logger.info(
            "explicacion provider=%s latency_ms=%s request_id=%s",
            result["provider"],
            result["latency_ms"],
            _request_id(request),
        )
        return schemas.ExplainResponse(request_id=_request_id(request), **result)

    @app.get("/market", response_model=schemas.MarketResponse, tags=["producto"])
    def market(request: Request) -> schemas.MarketResponse:
        """Todos los alojamientos de la última ejecución del pipeline (para el mapa)."""
        snapshot = _latest_run_or_404(_ctx(request))
        frame = snapshot.predictions
        return schemas.MarketResponse(
            ejecucion=schemas.RunInfo(**run_info(snapshot)),
            resumen=market_summary(frame),
            distritos=district_summary(frame),
            alojamientos=to_records(frame, POINT_COLUMNS),
        )

    @app.get("/outliers", response_model=schemas.OutliersResponse, tags=["producto"])
    def outliers(
        request: Request, top_n: int = Query(20, ge=1, le=100)
    ) -> schemas.OutliersResponse:
        """Los alojamientos con mayor desviación absoluta, con lo que añadió la IA."""
        snapshot = _latest_run_or_404(_ctx(request))
        frame = snapshot.predictions
        top = frame.loc[select_outliers(frame, top_n)]
        return schemas.OutliersResponse(
            ejecucion=schemas.RunInfo(**run_info(snapshot)),
            alojamientos=to_records(top, PREDICTION_COLUMNS),
        )

    @app.post(
        "/outliers/{listing_id}/explain",
        response_model=schemas.OutlierExplainResponse,
        tags=["producto"],
    )
    def explain_outlier(listing_id: str, request: Request) -> schemas.OutlierExplainResponse:
        """Vuelve a explicar en vivo un alojamiento de la última ejecución."""
        ctx = _ctx(request)
        snapshot = _latest_run_or_404(ctx)
        rows = snapshot.predictions[snapshot.predictions["id"] == listing_id]
        if rows.empty:
            raise HTTPException(404, f"El alojamiento {listing_id} no está en la última ejecución")
        row = to_records(rows, PREDICTION_COLUMNS)[0]
        result = ctx.service.explain_row(row, ctx.runs.reviews_for(snapshot, listing_id))
        logger.info(
            "explicacion_outlier provider=%s latency_ms=%s request_id=%s",
            result["provider"],
            result["latency_ms"],
            _request_id(request),
        )
        return schemas.OutlierExplainResponse(
            request_id=_request_id(request), id=listing_id, **result
        )

    @app.get("/catalog", tags=["producto"])
    def catalog(request: Request) -> dict:
        """Barrios (con coordenadas y precio mediano), tipos de inmueble y servicios."""
        ctx = _ctx(request)
        if ctx.catalog is None:
            raise HTTPException(503, "El catálogo de referencia no está disponible")
        return ctx.catalog

    @app.get("/metrics", tags=["operación"])
    def metrics(request: Request) -> dict:
        """Métricas de la API (peticiones, errores, latencias), del modelo y de la ejecución."""
        ctx = _ctx(request)
        snapshot = ctx.runs.latest()
        model_metrics_path = ctx.settings.models_dir / "model_metrics.json"
        return {
            "api": ctx.stats.snapshot(),
            "modelo": {
                "version": ctx.service.model_version,
                "entrenado_en": ctx.service.meta.get("entrenado_en"),
                "n_filas": ctx.service.meta.get("n_filas"),
                "sklearn_version": ctx.service.meta.get("sklearn_version"),
                "n_variables": len(ctx.service.meta.get("features", [])),
                "metricas": _read_json(model_metrics_path),
            },
            "ejecucion": ({**snapshot.metrics, "origen": snapshot.origin} if snapshot else None),
        }

    @app.get("/logs", tags=["operación"])
    def recent_logs(request: Request, limit: int = Query(50, ge=1, le=300)) -> dict:
        """Últimas líneas de log de la API, de la más reciente a la más antigua."""
        return {"lineas": _ctx(request).logs.recent(limit)}


def _short_date(iso: str | None) -> str:
    """``2026-12-01T19:01:23+00:00`` → ``2026-12-01 19:01 UTC``."""
    return f"{iso[:10]} {iso[11:16]} UTC" if iso else "sin fecha"


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
