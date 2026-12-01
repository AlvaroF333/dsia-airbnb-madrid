"""Observabilidad de la API en memoria: métricas por ruta y logs recientes.

Sin dependencias externas: basta para el panel de operación de una sola réplica.
Con varias réplicas habría que llevarlo a Prometheus y a un agregador de logs.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime

LATENCY_WINDOW = 500  # últimas latencias que se guardan por ruta para los percentiles
LOG_CAPACITY = 300  # últimas líneas de log que se guardan


def percentile(values: list[float], q: float) -> float | None:
    """Percentil ``q`` (0-100) por el método del rango más cercano; ``None`` si no hay datos."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(math.ceil(q / 100 * len(ordered)), 1)
    return round(ordered[rank - 1], 1)


@dataclass
class RouteStats:
    """Contadores de una ruta (por ejemplo, ``POST /predict``)."""

    requests: int = 0
    client_errors: int = 0
    server_errors: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=LATENCY_WINDOW))


class RequestStats:
    """Peticiones, errores y latencias por ruta desde que arrancó el proceso."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._routes: dict[str, RouteStats] = {}
        self.started_at = datetime.now(UTC)
        self._started = time.perf_counter()

    def record(self, route: str, status: int, latency_ms: float) -> None:
        with self._lock:
            stats = self._routes.setdefault(route, RouteStats())
            stats.requests += 1
            stats.client_errors += 400 <= status < 500
            stats.server_errors += status >= 500
            stats.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            routes = [
                {
                    "ruta": route,
                    "peticiones": stats.requests,
                    "errores_4xx": stats.client_errors,
                    "errores_5xx": stats.server_errors,
                    "p50_ms": percentile(list(stats.latencies_ms), 50),
                    "p95_ms": percentile(list(stats.latencies_ms), 95),
                }
                for route, stats in sorted(self._routes.items())
            ]
        return {
            "desde": self.started_at.isoformat(timespec="seconds"),
            "uptime_s": round(time.perf_counter() - self._started, 1),
            "peticiones": sum(r["peticiones"] for r in routes),
            "errores_5xx": sum(r["errores_5xx"] for r in routes),
            "rutas": routes,
        }


class LogBuffer(logging.Handler):
    """Handler de logging que guarda las últimas líneas para ``GET /logs``.

    El proyecto nunca registra textos de reseñas, prompts ni tokens, así que lo que
    se guarda aquí se puede mostrar en el panel.
    """

    def __init__(self, capacity: int = LOG_CAPACITY) -> None:
        super().__init__()
        self.records: deque[dict] = deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append(
                {
                    "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="seconds"),
                    "nivel": record.levelname,
                    "logger": record.name,
                    "mensaje": record.getMessage(),
                }
            )
        except Exception:  # pragma: no cover - lo exige el contrato de logging.Handler
            self.handleError(record)

    def recent(self, limit: int) -> list[dict]:
        """Las ``limit`` líneas más recientes, de la más nueva a la más antigua."""
        return list(self.records)[-limit:][::-1]


def install_log_buffer(logger_name: str = "airbnb_price") -> LogBuffer:
    """Engancha un :class:`LogBuffer` nuevo al logger del proyecto (y quita los anteriores)."""
    logger = logging.getLogger(logger_name)
    for handler in [h for h in logger.handlers if isinstance(h, LogBuffer)]:
        logger.removeHandler(handler)
    buffer = LogBuffer()
    logger.addHandler(buffer)
    return buffer
