"""Métricas y validación temporal walk-forward."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as distribucion_t
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.modelos import buscar_sarima


def calcular_metricas(
    valores_reales: pd.Series,
    valores_pronosticados: pd.Series,
) -> dict[str, float]:
    """Calcula MAPE y RMSE; MAPE requiere valores reales distintos de cero."""
    if len(valores_reales) == 0 or len(valores_reales) != len(valores_pronosticados):
        raise ValueError("Las series reales y pronosticadas deben tener igual largo no vacío.")

    reales = pd.to_numeric(valores_reales, errors="raise").to_numpy(dtype=float)
    pronosticados = pd.to_numeric(
        valores_pronosticados, errors="raise"
    ).to_numpy(dtype=float)
    if not np.isfinite(reales).all() or not np.isfinite(pronosticados).all():
        raise ValueError("Las métricas no admiten valores faltantes o no finitos.")
    if np.any(reales == 0):
        raise ValueError("MAPE no está definido cuando un valor real es cero.")

    errores = reales - pronosticados
    mape = np.mean(np.abs(errores / np.abs(reales))) * 100
    rmse = np.sqrt(np.mean(np.square(errores)))
    return {"mape": float(mape), "rmse": float(rmse)}


def _ajustar_con_reintento(
    modelo: SARIMAX,
    maxiter: int,
    etiqueta: str,
):
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        ajuste = modelo.fit(method="lbfgs", disp=False, maxiter=maxiter)
        metodo_ajuste = "lbfgs"
        if not ajuste.mle_retvals.get("converged", False):
            ajuste = modelo.fit(
                start_params=ajuste.params,
                method="powell",
                disp=False,
                maxiter=maxiter * 5,
            )
            metodo_ajuste = "powell"

    detalle = " | ".join(
        f"{aviso.category.__name__}: {aviso.message}"
        for aviso in capturadas
    )
    if not ajuste.mle_retvals.get("converged", False):
        raise RuntimeError(
            f"SARIMA no convergió al pronosticar {etiqueta}. "
            f"Advertencias: {detalle or 'ninguna'}"
        )
    return ajuste, metodo_ajuste, detalle


def evaluar_walk_forward_horizontes(
    serie: pd.Series,
    d: int,
    pasos_evaluacion: int = 24,
    horizontes: tuple[int, ...] = (1, 3, 6, 12),
    maxiter: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evalúa varios horizontes sobre los mismos meses de prueba con ventana expansiva."""
    if not isinstance(serie.index, pd.DatetimeIndex):
        raise ValueError("La serie debe tener un índice de fechas mensual.")
    if serie.index.has_duplicates:
        raise ValueError("La serie tiene fechas duplicadas.")
    if pasos_evaluacion < 1 or pasos_evaluacion >= len(serie):
        raise ValueError("El periodo de evaluación debe ser positivo y menor que la muestra.")
    if not horizontes or any(horizonte < 1 for horizonte in horizontes):
        raise ValueError("Indique horizontes positivos.")
    horizontes_ordenados = tuple(sorted(set(horizontes)))
    if len(horizontes_ordenados) != len(horizontes):
        raise ValueError("No repita horizontes.")

    fechas_esperadas = pd.date_range(
        serie.index.min(),
        serie.index.max(),
        freq="MS",
    )
    if not serie.index.equals(fechas_esperadas):
        raise ValueError("La serie debe estar ordenada, ser mensual y no tener meses faltantes.")

    inicio_prueba = len(serie) - pasos_evaluacion
    inicio_entrenamiento = inicio_prueba - max(horizontes_ordenados)
    if inicio_entrenamiento < 60:
        raise ValueError(
            "No quedan 60 observaciones para entrenamiento antes del primer origen."
        )

    valores = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError("La serie contiene valores faltantes o no finitos.")
    serie = pd.Series(valores, index=serie.index, name=serie.name)
    entrenamiento_inicial = serie.iloc[:inicio_entrenamiento]
    ajuste_inicial, tabla_aic = buscar_sarima(
        entrenamiento_inicial,
        d=d,
        maxiter=maxiter,
    )
    orden = ajuste_inicial.model.order
    orden_estacional = ajuste_inicial.model.seasonal_order

    filas_pronosticos = []
    for origen_posicion in range(inicio_entrenamiento, len(serie) - 1):
        entrenamiento = serie.iloc[: origen_posicion + 1]
        modelo = SARIMAX(
            entrenamiento,
            order=orden,
            seasonal_order=orden_estacional,
            trend="c",
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        ajuste, metodo_ajuste, detalle = _ajustar_con_reintento(
            modelo,
            maxiter,
            f"{serie.index[origen_posicion]:%Y-%m}",
        )
        medias_pronosticadas = ajuste.get_forecast(
            steps=max(horizontes_ordenados)
        ).predicted_mean

        for horizonte in horizontes_ordenados:
            posicion_objetivo = origen_posicion + horizonte
            if inicio_prueba <= posicion_objetivo < len(serie):
                filas_pronosticos.append(
                    {
                        "horizonte": horizonte,
                        "origen": serie.index[origen_posicion],
                        "fecha": serie.index[posicion_objetivo],
                        "real": float(serie.iloc[posicion_objetivo]),
                        "sarima": float(medias_pronosticadas.iloc[horizonte - 1]),
                        "ingenuo": float(entrenamiento.iloc[-1]),
                        "optimizador": metodo_ajuste,
                        "advertencias": detalle,
                    }
                )

    pronosticos = pd.DataFrame(filas_pronosticos)
    metricas = []
    for horizonte, grupo in pronosticos.groupby("horizonte", sort=True):
        for nombre_modelo in ("sarima", "ingenuo"):
            resultado = calcular_metricas(
                grupo["real"],
                grupo[nombre_modelo],
            )
            metricas.append(
                {
                    "horizonte": int(horizonte),
                    "modelo": nombre_modelo,
                    "n": len(grupo),
                    "mape": resultado["mape"],
                    "rmse": resultado["rmse"],
                }
            )

    return pd.DataFrame(metricas), pronosticos, tabla_aic


def evaluar_walk_forward(
    serie: pd.Series,
    d: int,
    pasos_evaluacion: int = 24,
    maxiter: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compatibilidad: ejecuta walk-forward para un solo paso adelante."""
    metricas, pronosticos, tabla_aic = evaluar_walk_forward_horizontes(
        serie,
        d=d,
        pasos_evaluacion=pasos_evaluacion,
        horizontes=(1,),
        maxiter=maxiter,
    )
    return (
        metricas.drop(columns="horizonte"),
        pronosticos.drop(columns="horizonte"),
        tabla_aic,
    )


def prueba_diebold_mariano(
    valores_reales: pd.Series,
    pronostico_sarima: pd.Series,
    pronostico_ingenuo: pd.Series,
    horizonte: int,
) -> dict[str, float | int]:
    """Compara errores cuadráticos con HAC hasta h-1 rezagos y corrección HLN."""
    if horizonte < 1:
        raise ValueError("El horizonte debe ser positivo.")
    if not (
        len(valores_reales)
        == len(pronostico_sarima)
        == len(pronostico_ingenuo)
    ):
        raise ValueError("Los tres vectores deben tener igual largo.")

    reales = pd.to_numeric(valores_reales, errors="raise").to_numpy(dtype=float)
    sarima = pd.to_numeric(pronostico_sarima, errors="raise").to_numpy(dtype=float)
    ingenuo = pd.to_numeric(pronostico_ingenuo, errors="raise").to_numpy(dtype=float)
    n = len(reales)
    if n <= horizonte:
        raise ValueError("Se requieren más observaciones que el horizonte evaluado.")
    if not (
        np.isfinite(reales).all()
        and np.isfinite(sarima).all()
        and np.isfinite(ingenuo).all()
    ):
        raise ValueError("Diebold–Mariano no admite valores faltantes o no finitos.")

    diferencias_perdida = np.square(reales - sarima) - np.square(reales - ingenuo)
    promedio = float(diferencias_perdida.mean())
    centradas = diferencias_perdida - promedio
    varianza_largo_plazo = float(np.dot(centradas, centradas) / n)
    for rezago in range(1, horizonte):
        covarianza = float(
            np.dot(centradas[rezago:], centradas[:-rezago]) / n
        )
        peso_bartlett = 1 - rezago / horizonte
        varianza_largo_plazo += 2 * peso_bartlett * covarianza

    if varianza_largo_plazo <= 0:
        raise ValueError("La varianza HAC de las diferencias de pérdida no es positiva.")
    factor_hln_cuadrado = (
        n + 1 - 2 * horizonte + horizonte * (horizonte - 1) / n
    ) / n
    if factor_hln_cuadrado <= 0:
        raise ValueError("La corrección HLN no es válida para este tamaño de muestra.")

    estadistico_sin_ajuste = promedio / np.sqrt(varianza_largo_plazo / n)
    estadistico = estadistico_sin_ajuste * np.sqrt(factor_hln_cuadrado)
    p_valor = 2 * distribucion_t.sf(abs(estadistico), df=n - 1)
    return {
        "n": n,
        "horizonte": horizonte,
        "diferencia_media_perdida_cuadratica": promedio,
        "estadistico_dm_hln": float(estadistico),
        "p_valor": float(p_valor),
    }
