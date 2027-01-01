"""Selección, pronóstico y diagnóstico de modelos SARIMA."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper


def _validar_serie_mensual(serie: pd.Series) -> pd.Series:
    if not isinstance(serie.index, pd.DatetimeIndex):
        raise ValueError("La serie debe tener un índice de fechas mensual.")
    if serie.index.has_duplicates:
        raise ValueError("La serie tiene fechas duplicadas.")
    if len(serie) < 60:
        raise ValueError("Se requieren al menos 60 observaciones mensuales.")

    fechas_esperadas = pd.date_range(
        serie.index.min(),
        serie.index.max(),
        freq="MS",
    )
    if not serie.index.equals(fechas_esperadas):
        raise ValueError("La serie debe ser mensual, ordenada y sin meses faltantes.")

    valores = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError("La serie contiene valores faltantes o no finitos.")
    return pd.Series(valores, index=serie.index, name=serie.name)


def buscar_sarima(
    serie: pd.Series,
    d: int,
    max_p: int = 2,
    max_q: int = 2,
    incluir_estacional: bool = True,
    maxiter: int = 100,
) -> tuple[SARIMAXResultsWrapper, pd.DataFrame]:
    """Busca órdenes acotados por AIC y devuelve el mejor ajuste convergido."""
    endog = _validar_serie_mensual(serie)
    if d not in (0, 1):
        raise ValueError("Para esta búsqueda didáctica, d debe ser 0 o 1.")
    if max_p < 0 or max_q < 0:
        raise ValueError("Los máximos de p y q no pueden ser negativos.")
    if maxiter < 1:
        raise ValueError("maxiter debe ser positivo.")

    ordenes_basicos = [
        (p, d, q)
        for p in range(max_p + 1)
        for q in range(max_q + 1)
    ]
    ordenes_estacionales = [(0, 0, 0, 0)]
    if incluir_estacional:
        ordenes_estacionales.extend(
            (p_estacional, 0, q_estacional, 12)
            for p_estacional in range(2)
            for q_estacional in range(2)
            if p_estacional or q_estacional
        )

    filas = []
    mejor_ajuste = None
    mejor_aic = np.inf
    for orden in ordenes_basicos:
        for orden_estacional in ordenes_estacionales:
            advertencias = []
            try:
                with warnings.catch_warnings(record=True) as capturadas:
                    warnings.simplefilter("always")
                    ajuste = SARIMAX(
                        endog,
                        order=orden,
                        seasonal_order=orden_estacional,
                        trend="c",
                        enforce_stationarity=True,
                        enforce_invertibility=True,
                    ).fit(disp=False, maxiter=maxiter)

                advertencias = [
                    f"{aviso.category.__name__}: {aviso.message}"
                    for aviso in capturadas
                ]
                aic = float(ajuste.aic)
                convergido = bool(ajuste.mle_retvals.get("converged", False))
                error = ""
                if convergido and np.isfinite(aic) and aic < mejor_aic:
                    mejor_aic = aic
                    mejor_ajuste = ajuste
            except (
                FloatingPointError,
                np.linalg.LinAlgError,
                ValueError,
                ZeroDivisionError,
            ) as error_modelo:
                aic = np.nan
                convergido = False
                error = f"{type(error_modelo).__name__}: {error_modelo}"

            filas.append(
                {
                    "orden": orden,
                    "orden_estacional": orden_estacional,
                    "aic": aic,
                    "convergido": convergido,
                    "advertencias": " | ".join(advertencias),
                    "error": error,
                }
            )

    if mejor_ajuste is None:
        raise RuntimeError(
            "Ningún candidato SARIMA convergió; revise los datos y la búsqueda."
        )

    tabla = pd.DataFrame(filas).sort_values(
        ["convergido", "aic"],
        ascending=[False, True],
        na_position="last",
    )
    return mejor_ajuste, tabla.reset_index(drop=True)


def pronosticar_sarima(
    ajuste: SARIMAXResultsWrapper,
    pasos: int = 12,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Genera pronósticos e intervalos simétricos del nivel del 1-alpha."""
    if pasos < 1:
        raise ValueError("El horizonte debe ser de al menos un periodo.")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1.")

    pronostico = ajuste.get_forecast(steps=pasos)
    intervalo = pronostico.conf_int(alpha=alpha)
    return pd.DataFrame(
        {
            "fecha": pronostico.predicted_mean.index,
            "pronostico": pronostico.predicted_mean.to_numpy(),
            "limite_inferior": intervalo.iloc[:, 0].to_numpy(),
            "limite_superior": intervalo.iloc[:, 1].to_numpy(),
        }
    )


def diagnosticar_ljung_box(
    ajuste: SARIMAXResultsWrapper,
    rezagos: tuple[int, ...] = (12, 24),
) -> pd.DataFrame:
    """Aplica Ljung-Box ajustado por parámetros ARMA y excluye el burn-in."""
    if not rezagos or any(rezago < 1 for rezago in rezagos):
        raise ValueError("Indique rezagos Ljung-Box positivos.")

    p, d, q = ajuste.model.order
    p_estacional, D, q_estacional, periodo_estacional = ajuste.model.seasonal_order
    grados_libertad = p + q + p_estacional + q_estacional
    rezagos_validos = tuple(
        sorted(set(rezago for rezago in rezagos if rezago > grados_libertad))
    )
    if not rezagos_validos:
        raise ValueError("Los rezagos deben ser mayores que los grados de libertad ARMA.")

    burn_loglikelihood = getattr(ajuste, "loglikelihood_burn", None)
    if burn_loglikelihood is None:
        burn_loglikelihood = getattr(ajuste.model, "loglikelihood_burn", 0)
    burn_in = max(
        int(burn_loglikelihood or 0),
        d + D * periodo_estacional,
    )
    residuos = pd.Series(ajuste.resid).iloc[burn_in:]
    residuos = residuos.replace([np.inf, -np.inf], np.nan).dropna()
    if max(rezagos_validos) >= len(residuos):
        raise ValueError("El mayor rezago debe ser menor que la cantidad de residuos.")

    resultado = acorr_ljungbox(
        residuos,
        lags=list(rezagos_validos),
        model_df=grados_libertad,
        return_df=True,
    )
    resultado.index.name = "rezago"
    resultado = resultado.reset_index()
    resultado["grados_libertad_modelo"] = grados_libertad
    return resultado
