"""Genera ``data/reference/catalogo.json`` a partir de los alojamientos limpios completos.

Requisito: haber ejecutado la ingesta de los datos completos::

    python scripts/download_data.py --date 2026-09-17
    python -m airbnb_price ingest --input data/raw/listings.csv.gz
    python scripts/make_reference.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from airbnb_price.data.catalog import build_catalog
from airbnb_price.data.loader import load_listings

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "processed" / "listings_clean.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "reference" / "catalogo.json"
    )
    parser.add_argument(
        "--snapshot-file",
        type=Path,
        default=ROOT / "data" / "raw" / "SNAPSHOT",
        help="Fichero con la fecha de la instantánea de Inside Airbnb",
    )
    args = parser.parse_args(argv)

    snapshot = (
        args.snapshot_file.read_text(encoding="utf-8").strip()
        if args.snapshot_file.is_file()
        else "desconocida"
    )
    listings = load_listings(args.input)
    source = f"Inside Airbnb, Madrid, instantánea {snapshot} ({len(listings)} alojamientos limpios)"
    catalog = build_catalog(listings, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(catalog, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{args.output}: {len(catalog['barrios'])} barrios, "
        f"{len(catalog['tipos_inmueble'])} tipos, {len(catalog['servicios'])} servicios"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
