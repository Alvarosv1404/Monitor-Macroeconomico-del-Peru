"""Pruebas ADF y KPSS para series macroeconómicas mensuales."""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def evaluar_adf_kpss(
    serie: pd.Series,
    nombre_serie: str,
    nombre_muestra: str,
    significancia: float = 0.05,
) -> pd.DataFrame:
    """Evalúa niveles y primeras diferencias con constante y rezagos automáticos."""
    valores = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    if len(valores) < 20:
        raise ValueError("Se requieren al menos 20 observaciones para estas pruebas.")
    if not np.isfinite(valores).all():
        raise ValueError("La serie contiene valores faltantes o no finitos.")
    if not 0 < significancia < 1:
        raise ValueError("La significancia debe estar entre 0 y 1.")

    filas = []
    transformaciones = (
        ("nivel", valores),
        ("primera_diferencia", np.diff(valores)),
    )
    for transformacion, datos in transformaciones:
        resultado_adf = adfuller(
            datos,
            regression="c",
            autolag="AIC",
            result_object=False,
        )
        resultado_kpss = kpss(
            datos,
            regression="c",
            nlags="auto",
            result_object=False,
        )

        p_adf = float(resultado_adf[1])
        p_kpss = float(resultado_kpss[1])
        rechaza_adf = p_adf < significancia
        rechaza_kpss = p_kpss < significancia
        if rechaza_adf and not rechaza_kpss:
            conclusion = "Evidencia compatible con estacionariedad"
        elif not rechaza_adf and rechaza_kpss:
            conclusion = "Evidencia compatible con no estacionariedad"
        else:
            conclusion = "Pruebas mixtas; revisar quiebres y especificación"

        filas.append(
            {
                "serie": nombre_serie,
                "muestra": nombre_muestra,
                "transformacion": transformacion,
                "n": len(datos),
                "adf_estadistico": float(resultado_adf[0]),
                "adf_pvalor": p_adf,
                "adf_rezagos": int(resultado_adf[2]),
                "adf_critico_5": float(resultado_adf[4]["5%"]),
                "kpss_estadistico": float(resultado_kpss[0]),
                "kpss_pvalor": p_kpss,
                "kpss_rezagos": int(resultado_kpss[2]),
                "kpss_critico_5": float(resultado_kpss[3]["5%"]),
                "conclusion_5": conclusion,
            }
        )

    return pd.DataFrame(filas)
