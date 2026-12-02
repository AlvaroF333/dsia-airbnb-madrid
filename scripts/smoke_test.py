"""Prueba de humo de un despliegue: comprueba los endpoints críticos de una URL.

Solo usa la biblioteca estándar, así que sirve en local, en CI y contra producción::

    python scripts/smoke_test.py                                  # http://127.0.0.1:8000
    python scripts/smoke_test.py http://localhost:7860
    python scripts/smoke_test.py https://dsia-airbnb-madrid.onrender.com --retries 12

Termina con 0 si todo va bien y con 1 en cuanto falla una comprobación.
``--retries`` espera a que el servicio arranque (por ejemplo, tras un despliegue).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

LISTING = {
    "id": "smoke",
    "latitude": 40.4168,
    "longitude": -3.7038,
    "room_type": "Entire home/apt",
    "accommodates": 4,
    "bedrooms": 2,
    "bathrooms": 1,
    "n_amenities": 27,
    "neighbourhood_cleansed": "Sol",
}


def request(base: str, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "X-Request-ID": "smoke-test"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def wait_until_up(base: str, retries: int, delay: float) -> None:
    for attempt in range(1, retries + 1):
        try:
            status, _ = request(base, "GET", "/health")
            if status in (200, 503):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        print(f"  esperando al servicio ({attempt}/{retries})…")
        time.sleep(delay)
    raise SystemExit(f"FALLO: {base} no responde")


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"{'OK   ' if ok else 'FALLO'} {name}: {detail}")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    parser.add_argument("--retries", type=int, default=1, help="Intentos mientras arranca")
    parser.add_argument("--delay", type=float, default=10.0, help="Segundos entre intentos")
    args = parser.parse_args(argv)
    base = args.base_url.rstrip("/")
    print(f"Prueba de humo contra {base}")
    wait_until_up(base, args.retries, args.delay)

    results = []
    status, text = request(base, "GET", "/health")
    health = json.loads(text)
    results.append(
        check(
            "GET /health",
            status == 200 and health.get("status") in ("ok", "degraded"),
            f"{status} status={health.get('status')} modelo={health.get('modelo_version')} "
            f"ia={health.get('ai_provider')}",
        )
    )

    status, text = request(base, "POST", "/predict", LISTING)
    body = json.loads(text)
    price = (body.get("predicciones") or [{}])[0].get("precio_estimado")
    results.append(
        check("POST /predict", status == 200 and bool(price and price > 0), f"{status} {price} €")
    )

    status, text = request(base, "POST", "/predict", {**LISTING, "accommodates": 99})
    results.append(check("POST /predict inválido", status == 400, f"{status} (se espera 400)"))

    payload = {"alojamiento": LISTING, "precio_anunciado": 300, "resenas": ["Limpio y genial"]}
    status, text = request(base, "POST", "/explain", payload)
    body = json.loads(text)
    results.append(
        check(
            "POST /explain",
            status == 200 and bool(body.get("explicacion")),
            f"{status} provider={body.get('provider')}",
        )
    )

    status, text = request(base, "GET", "/outliers?top_n=3")
    body = json.loads(text)
    results.append(
        check(
            "GET /outliers",
            status == 200 and len(body.get("alojamientos", [])) == 3,
            f"{status} origen={body.get('ejecucion', {}).get('origen')}",
        )
    )

    status, text = request(base, "GET", "/")
    results.append(check("GET / (web)", status == 200 and "Estimador" in text, f"{status}"))

    ok = all(results)
    print("Todo correcto" if ok else "Hay fallos")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
