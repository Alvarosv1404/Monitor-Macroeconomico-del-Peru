"""Carga y valida el archivo estático de resultados web."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_JSON_PATH = ROOT_DIR / "exports" / "resultados_web.json"
EXPECTED_SERIES = {"inflacion", "tipo_cambio"}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Constante JSON no válida: {value}.")


def load_results(path: Path = RESULTS_JSON_PATH) -> dict[str, Any]:
    """Lee el JSON local y verifica que contenga las dos series del proyecto."""
    try:
        results = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError("No se pudo leer el archivo de resultados web.") from error

    if not isinstance(results, dict):
        raise ValueError("La raíz del archivo de resultados debe ser un objeto JSON.")
    if not isinstance(results.get("series"), list):
        raise ValueError("El archivo de resultados no contiene la lista de series.")

    series = results["series"]
    keys = [item.get("key") for item in series if isinstance(item, dict)]
    if len(keys) != len(series) or set(keys) != EXPECTED_SERIES:
        raise ValueError(
            "El archivo debe contener solo inflación y tipo de cambio, "
            "sin series duplicadas."
        )

    required_fields = {
        "name",
        "unit",
        "frequency",
        "code",
        "source",
        "history",
        "forecast",
        "walk_forward_24m",
        "limitations",
        "warnings",
    }
    for item in series:
        if not required_fields.issubset(item):
            raise ValueError(
                f"Faltan campos requeridos para la serie {item['key']}."
            )

    return results
