from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluacion import (
    calcular_metricas,
    evaluar_walk_forward_horizontes,
    prueba_diebold_mariano,
)


def test_calcular_metricas_devuelve_mape_y_rmse():
    reales = pd.Series([1.0, 2.0, 4.0])
    pronosticados = pd.Series([1.0, 3.0, 2.0])

    resultado = calcular_metricas(reales, pronosticados)

    assert resultado["mape"] == pytest.approx(100 / 3)
    assert resultado["rmse"] == pytest.approx(np.sqrt(5 / 3))


def test_calcular_metricas_rechaza_reales_cero():
    with pytest.raises(ValueError, match="cero"):
        calcular_metricas(pd.Series([0.0, 1.0]), pd.Series([0.1, 1.1]))


def test_diebold_mariano_calcula_diferencia_de_perdida_con_signo():
    reales = np.arange(1.0, 13.0)
    errores_sarima = np.array(
        [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, 0.2, -0.1, 0.3, -0.2, 0.1]
    )
    errores_ingenuos = np.array(
        [0.8, -1.2, 0.7, -0.9, 1.1, -0.6, 0.9, -1.0, 0.6, -0.8, 1.2, -0.7]
    )
    sarima = reales + errores_sarima
    ingenuo = reales + errores_ingenuos

    resultado = prueba_diebold_mariano(
        pd.Series(reales),
        pd.Series(sarima),
        pd.Series(ingenuo),
        horizonte=2,
    )

    diferencia_esperada = np.mean(
        np.square(reales - sarima) - np.square(reales - ingenuo)
    )
    assert resultado["n"] == len(reales)
    assert resultado["horizonte"] == 2
    assert resultado["diferencia_media_perdida_cuadratica"] == pytest.approx(
        diferencia_esperada
    )
    assert resultado["diferencia_media_perdida_cuadratica"] < 0
    assert np.isfinite(resultado["estadistico_dm_hln"])
    assert 0 <= resultado["p_valor"] <= 1


def test_walk_forward_no_usa_datos_posteriores_al_origen(monkeypatch):
    fechas = pd.date_range("2000-01-01", periods=67, freq="MS")
    valores = pd.Series(np.linspace(10, 20, len(fechas)), index=fechas)
    muestras_seleccion = []
    ordenes_seleccionados = []

    class AjusteFalso:
        def __init__(self, ultimo_valor):
            self.mle_retvals = {"converged": True}
            self.params = np.array([0.0])
            self.ultimo_valor = ultimo_valor

        def get_forecast(self, steps):
            return SimpleNamespace(
                predicted_mean=pd.Series(np.repeat(self.ultimo_valor, steps))
            )

    class ModeloFalso:
        def __init__(self, endog, order, **kwargs):
            assert kwargs["trend"] == "c"
            self.endog = pd.Series(endog).copy()
            self.order = order

        def fit(self, **kwargs):
            assert kwargs["method"] == "lbfgs"
            return AjusteFalso(float(self.endog.iloc[-1]))

    def buscar_falso(serie, d, maxiter):
        assert maxiter == 100
        muestras_seleccion.append(serie.copy())
        orden = (0 if serie.mean() < 100 else 1, d, 0)
        ordenes_seleccionados.append(orden)
        ajuste = SimpleNamespace(
            model=SimpleNamespace(
                order=orden,
                seasonal_order=(0, 0, 0, 0),
            )
        )
        tabla = pd.DataFrame(
            [{"orden": orden, "orden_estacional": (0, 0, 0, 0), "aic": 0.0}]
        )
        return ajuste, tabla

    monkeypatch.setattr("src.evaluacion.buscar_sarima", buscar_falso)
    monkeypatch.setattr("src.evaluacion.SARIMAX", ModeloFalso)

    _, pronosticos_originales, _ = evaluar_walk_forward_horizontes(
        valores,
        d=0,
        pasos_evaluacion=6,
        horizontes=(1,),
    )
    seleccion_original = [muestra.copy() for muestra in muestras_seleccion]
    ordenes_originales = ordenes_seleccionados.copy()
    origen_intermedio = fechas[63]

    muestras_seleccion.clear()
    ordenes_seleccionados.clear()
    valores_modificados = valores.copy()
    valores_modificados.loc[valores_modificados.index > origen_intermedio] += 1000
    _, pronosticos_modificados, _ = evaluar_walk_forward_horizontes(
        valores_modificados,
        d=0,
        pasos_evaluacion=6,
        horizontes=(1,),
    )

    assert len(seleccion_original) == 1
    pd.testing.assert_series_equal(seleccion_original[0], muestras_seleccion[0])
    assert ordenes_originales == ordenes_seleccionados
    pronosticos_originales_hasta_origen = pronosticos_originales.loc[
        pronosticos_originales["origen"] <= origen_intermedio
    ]
    pronosticos_modificados_hasta_origen = pronosticos_modificados.loc[
        pronosticos_modificados["origen"] <= origen_intermedio
    ]
    assert len(pronosticos_originales_hasta_origen) == 4
    pd.testing.assert_series_equal(
        pronosticos_originales_hasta_origen["origen"],
        pronosticos_modificados_hasta_origen["origen"],
    )
    pd.testing.assert_series_equal(
        pronosticos_originales_hasta_origen["fecha"],
        pronosticos_modificados_hasta_origen["fecha"],
    )
    np.testing.assert_array_equal(
        pronosticos_originales_hasta_origen["sarima"],
        pronosticos_modificados_hasta_origen["sarima"],
    )
    assert pronosticos_originales_hasta_origen["real"].iloc[-1] != (
        pronosticos_modificados_hasta_origen["real"].iloc[-1]
    )
