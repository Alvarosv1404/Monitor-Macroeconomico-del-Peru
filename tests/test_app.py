import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.data import EXPECTED_SERIES, load_results


ROOT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = ROOT_DIR / "app" / "main.py"
RESULTS_PATH = ROOT_DIR / "exports" / "resultados_web.json"


def test_load_results_retorna_solo_las_dos_series_publicadas():
    results = load_results(RESULTS_PATH)

    assert {series["key"] for series in results["series"]} == EXPECTED_SERIES
    assert results["data_cutoff"] == "2026-11"
    assert all(series["unit"] and series["frequency"] for series in results["series"])


def test_load_results_rechaza_json_con_series_inesperadas(tmp_path):
    results_path = tmp_path / "resultados.json"
    results_path.write_text(
        json.dumps({"series": [{"key": "inflacion"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="solo inflación y tipo de cambio"):
        load_results(results_path)


def test_streamlit_testing_arranca_la_app_sin_errores():
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    assert not app.exception
    assert app.title[0].value == "Monitor Macroeconómico del Perú"
    assert any(
        "no descarga ni actualiza datos automáticamente" in item.value.lower()
        for item in app.info
    )
