from datetime import datetime, timezone
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src import exportar


def _serie_sintetica() -> pd.Series:
    fechas = pd.date_range("2002-01-01", "2026-11-01", freq="MS")
    return pd.Series(
        100 + np.arange(len(fechas), dtype=float) / 10,
        index=fechas,
        name="serie",
    )


def _instalar_modelos_falsos(monkeypatch):
    def buscar_falso(serie, d, **kwargs):
        orden = (1, d, 2)
        orden_estacional = (0, 0, 1, 12)
        ajuste = SimpleNamespace(
            model=SimpleNamespace(
                order=orden,
                seasonal_order=orden_estacional,
            )
        )
        seleccion = pd.DataFrame(
            [
                {
                    "orden": orden,
                    "orden_estacional": orden_estacional,
                    "aic": 1.0,
                    "convergido": True,
                }
            ]
        )
        return ajuste, seleccion

    monkeypatch.setattr(exportar, "buscar_sarima", buscar_falso)
    monkeypatch.setattr(
        exportar,
        "pronosticar_sarima",
        lambda *args, **kwargs: pd.DataFrame(
            {
                "fecha": pd.date_range("2026-12-01", periods=12, freq="MS"),
                "pronostico": np.arange(12, dtype=float),
                "limite_inferior": np.arange(12, dtype=float) - 1,
                "limite_superior": np.arange(12, dtype=float) + 1,
            }
        ),
    )
    monkeypatch.setattr(
        exportar,
        "diagnosticar_ljung_box",
        lambda *args, **kwargs: pd.DataFrame(
            {"rezago": [12, 24], "lb_pvalue": [0.01, 0.02]}
        ),
    )

    def evaluar_adf(serie, nombre_serie, nombre_muestra):
        return pd.DataFrame(
            {
                "transformacion": ["nivel", "primera_diferencia"],
                "conclusion_5": [
                    "Evidencia compatible con no estacionariedad",
                    "Evidencia compatible con estacionariedad",
                ],
            }
        )

    monkeypatch.setattr(exportar, "evaluar_adf_kpss", evaluar_adf)

    def evaluar_walk_forward(serie, d, pasos_evaluacion, horizontes, maxiter):
        orden = (1, d, 2)
        orden_estacional = (0, 0, 1, 12)
        metricas = pd.DataFrame(
            [
                {
                    "horizonte": horizonte,
                    "modelo": modelo,
                    "n": 24,
                    "mape": 1.5,
                    "rmse": 0.25,
                }
                for horizonte in horizontes
                for modelo in ("sarima", "ingenuo")
            ]
        )
        pronosticos = pd.DataFrame(
            [
                {
                    "horizonte": horizonte,
                    "real": float(posicion + 1),
                    "sarima": float(posicion + 1.1),
                    "ingenuo": float(posicion + 1.2),
                    "advertencias": "",
                }
                for horizonte in horizontes
                for posicion in range(24)
            ]
        )
        seleccion = pd.DataFrame(
            [
                {
                    "orden": orden,
                    "orden_estacional": orden_estacional,
                    "aic": 1.0,
                    "convergido": True,
                }
            ]
        )
        return metricas, pronosticos, seleccion

    monkeypatch.setattr(
        exportar,
        "evaluar_walk_forward_horizontes",
        evaluar_walk_forward,
    )
    monkeypatch.setattr(
        exportar,
        "prueba_diebold_mariano",
        lambda *args, **kwargs: {"p_valor": 0.4},
    )


def test_construir_resultados_web_reutiliza_d_y_metricas(monkeypatch):
    _instalar_modelos_falsos(monkeypatch)
    serie = _serie_sintetica()
    monkeypatch.setattr(
        exportar,
        "_descargar_serie_en_memoria",
        lambda metadatos: serie.rename(metadatos.clave),
    )

    resultado = exportar.construir_resultados_web(
        datetime(2026, 12, 1, tzinfo=timezone.utc)
    )

    assert resultado["data_cutoff"] == "2026-11"
    assert [item["key"] for item in resultado["series"]] == [
        "inflacion",
        "tipo_cambio",
    ]
    for item in resultado["series"]:
        assert len(item["history"]) == 143
        assert item["forecast"]["confidence_level"] == 0.95
        assert item["forecast"]["model"]["d"] == (
            0 if item["key"] == "inflacion" else 1
        )
        assert item["walk_forward_24m"]["specification"]["d"] == 1
        assert item["walk_forward_24m"]["specification"]["order"] == [1, 1, 2]
        assert item["walk_forward_24m"]["horizons"][0]["n"] == 24
        assert item["walk_forward_24m"]["horizons"][0][
            "diebold_mariano_p_value"
        ] == 0.4
    json.dumps(resultado, allow_nan=False)


def test_mes_faltante_se_exporta_como_null_y_omite_modelos(monkeypatch):
    serie = _serie_sintetica()
    serie.loc[pd.Timestamp("2015-02-01")] = np.nan
    monkeypatch.setattr(
        exportar,
        "_descargar_serie_en_memoria",
        lambda metadatos: serie.rename(metadatos.clave),
    )
    monkeypatch.setattr(
        exportar,
        "buscar_sarima",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("No debe ajustarse una serie con meses faltantes.")
        ),
    )

    resultado = exportar.construir_resultados_web()
    inflacion = resultado["series"][0]
    registro_faltante = next(
        dato for dato in inflacion["history"] if dato["month"] == "2015-02"
    )

    assert registro_faltante["value"] is None
    assert inflacion["forecast"]["points"] == []
    assert inflacion["forecast"]["model"]["d"] is None
    assert inflacion["walk_forward_24m"]["specification"]["d"] is None
    assert any("2015-02" in aviso for aviso in inflacion["warnings"])
    json.dumps(resultado, allow_nan=False)


def test_no_fuerza_d_si_adf_kpss_no_permiten_elegirlo(monkeypatch):
    _instalar_modelos_falsos(monkeypatch)
    serie = _serie_sintetica()
    monkeypatch.setattr(
        exportar,
        "_descargar_serie_en_memoria",
        lambda metadatos: serie.rename(metadatos.clave),
    )
    monkeypatch.setattr(
        exportar,
        "evaluar_adf_kpss",
        lambda *args, **kwargs: pd.DataFrame(
            {
                "transformacion": ["nivel", "primera_diferencia"],
                "conclusion_5": [
                    "Pruebas mixtas; revisar quiebres y especificación",
                    "Evidencia compatible con no estacionariedad",
                ],
            }
        ),
    )

    resultado = exportar.construir_resultados_web()

    for item in resultado["series"]:
        assert item["walk_forward_24m"]["specification"]["d"] is None
        assert item["walk_forward_24m"]["horizons"][0]["sarima"]["rmse"] is None
        assert item["walk_forward_24m"]["horizons"][0][
            "diebold_mariano_p_value"
        ] is None
        assert any("no se calcula" in aviso for aviso in item["warnings"])
