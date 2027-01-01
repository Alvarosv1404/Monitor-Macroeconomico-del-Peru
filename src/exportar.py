"""Exporta para la web los datos y resultados de las fases 4 y 5."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import requests

from src.datos import (
    INICIO_MUESTRA_MODELADO,
    SERIES_BCRP,
    URL_API_BCRP,
    SerieBCRP,
    crear_muestra_modelado,
    limpiar_respuesta_csv,
)
from src.estacionariedad import evaluar_adf_kpss
from src.evaluacion import (
    evaluar_walk_forward_horizontes,
    prueba_diebold_mariano,
)
from src.modelos import (
    buscar_sarima,
    diagnosticar_ljung_box,
    pronosticar_sarima,
)


FECHA_CORTE = pd.Timestamp("2026-11-01")
INICIO_HISTORIA = pd.Timestamp("2015-01-01")
PASOS_EVALUACION = 24
HORIZONTES = (1, 3, 6, 12)
NIVEL_CONFIANZA = 0.95
SERIES_PUBLICAR = tuple(
    serie for serie in SERIES_BCRP if serie.clave in {"inflacion", "tipo_cambio"}
)
ORDEN_D_PRONOSTICO = {"inflacion": 0, "tipo_cambio": 1}
RUTA_EXPORTACION = (
    Path(__file__).resolve().parents[1] / "exports" / "resultados_web.json"
)

LIMITACIONES_GENERALES = [
    "La regla de d del walk-forward se fijó después de revisar resultados "
    "del periodo de prueba.",
    "La revisión de fase 5 documentó autocorrelación residual de inflación; "
    "debe reevaluarse si BCRPData cambia la muestra.",
    "SARIMA no supera de forma consistente al modelo ingenuo; RMSE y MAPE "
    "no coinciden en inflación.",
    "Se realizaron múltiples pruebas Diebold-Mariano; un p-valor aislado "
    "menor que 0.05 no es evidencia fuerte.",
    "BCRPData puede revisar datos históricos; los resultados dependen de la "
    "fecha de descarga.",
]
NOTA_D_WALK_FORWARD = (
    "El d del SARIMA evaluado puede diferir del d del pronóstico de muestra "
    "completa de 04."
)


def _mes(fecha: object) -> str:
    return pd.Timestamp(fecha).strftime("%Y-%m")


def _numero_json(valor: object) -> float | None:
    if pd.isna(valor):
        return None
    numero = float(valor)
    return numero if math.isfinite(numero) else None


def _descargar_serie_en_memoria(
    metadatos: SerieBCRP,
    fecha_corte: pd.Timestamp = FECHA_CORTE,
) -> pd.Series:
    """Descarga una serie hasta el corte sin escribir datos intermedios."""
    periodo_fin = fecha_corte.strftime("%Y-%m")
    url = (
        f"{URL_API_BCRP}/{metadatos.codigo}/csv/"
        f"{metadatos.periodo_inicio}/{periodo_fin}"
    )
    respuesta = requests.get(url, timeout=60)
    respuesta.raise_for_status()
    datos = limpiar_respuesta_csv(respuesta.content)
    datos = datos.loc[pd.to_datetime(datos["fecha"]) <= fecha_corte]
    muestra = crear_muestra_modelado(datos, metadatos.clave)

    serie = muestra.set_index("fecha")["valor"].sort_index()
    if serie.index.has_duplicates:
        raise ValueError(f"BCRPData devolvió fechas duplicadas para {metadatos.clave}.")

    indice_esperado = pd.date_range(
        INICIO_MUESTRA_MODELADO[metadatos.clave],
        fecha_corte,
        freq="MS",
    )
    serie = serie.reindex(indice_esperado)
    serie.name = metadatos.clave
    return serie


def _serializar_historia(
    serie: pd.Series,
    inicio: pd.Timestamp = INICIO_HISTORIA,
    fecha_corte: pd.Timestamp = FECHA_CORTE,
) -> tuple[list[dict[str, str | float | None]], list[str]]:
    fechas = pd.date_range(inicio, fecha_corte, freq="MS")
    historia_alineada = serie.reindex(fechas)
    historia = []
    meses_faltantes = []

    for fecha, valor in historia_alineada.items():
        valor_json = _numero_json(valor)
        historia.append({"month": _mes(fecha), "value": valor_json})
        if valor_json is None:
            meses_faltantes.append(_mes(fecha))

    avisos = []
    if meses_faltantes:
        avisos.append(
            "Meses faltantes o no finitos exportados como null, sin imputar: "
            + ", ".join(meses_faltantes)
            + "."
        )
    return historia, avisos


def _datos_modelables(serie: pd.Series) -> bool:
    valores = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    return bool(np.isfinite(valores).all())


def _meses_no_finitos(serie: pd.Series) -> list[str]:
    valores = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    return [
        _mes(fecha)
        for fecha, valor in zip(serie.index, valores)
        if not math.isfinite(float(valor))
    ]


def _seleccionar_d_walk_forward(
    entrenamiento_inicial: pd.Series,
    clave: str,
) -> tuple[int | None, list[str]]:
    avisos = []
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        pruebas = evaluar_adf_kpss(
            entrenamiento_inicial,
            clave,
            "entrenamiento antes de la prueba",
        )
    avisos.extend(
        f"{aviso.category.__name__}: {aviso.message}"
        for aviso in capturadas
    )

    nivel = pruebas.loc[pruebas["transformacion"].eq("nivel")].iloc[0]
    diferencia = pruebas.loc[
        pruebas["transformacion"].eq("primera_diferencia")
    ].iloc[0]
    estacionaria = "Evidencia compatible con estacionariedad"
    if nivel["conclusion_5"] == estacionaria:
        return 0, avisos
    if diferencia["conclusion_5"] == estacionaria:
        return 1, avisos
    avisos.append(
        f"ADF/KPSS no permiten elegir d claramente para {clave}; "
        "no se calcula la evaluación walk-forward."
    )
    return None, avisos


def _periodo(serie: pd.Series) -> dict[str, str | int]:
    return {
        "start": _mes(serie.index.min()),
        "end": _mes(serie.index.max()),
        "months": len(serie),
    }


def _pronostico_vacio(serie: pd.Series) -> dict[str, object]:
    return {
        "training_period": _periodo(serie),
        "model": {
            "name": "SARIMA",
            "d": None,
            "order": None,
            "seasonal_order": None,
        },
        "confidence_level": NIVEL_CONFIANZA,
        "horizon_months": 12,
        "points": [],
    }


def _evaluacion_vacia(serie: pd.Series) -> dict[str, object]:
    fin_prueba = serie.index[-1]
    inicio_prueba = fin_prueba - pd.DateOffset(months=PASOS_EVALUACION - 1)
    inicio_entrenamiento = len(serie) - PASOS_EVALUACION - max(HORIZONTES)
    entrenamiento = serie.iloc[:inicio_entrenamiento]
    return {
        "test_period": {
            "start": _mes(inicio_prueba),
            "end": _mes(fin_prueba),
            "months": PASOS_EVALUACION,
        },
        "selection_training_period": _periodo(entrenamiento),
        "specification": {
            "model": "SARIMA",
            "d": None,
            "order": None,
            "seasonal_order": None,
            "selection": "AIC antes del primer origen; reestimación en cada origen",
        },
        "note": NOTA_D_WALK_FORWARD,
        "horizons": [
            {
                "horizon_months": horizonte,
                "n": None,
                "sarima": {"rmse": None, "mape": None},
                "naive": {"rmse": None, "mape": None},
                "diebold_mariano_p_value": None,
            }
            for horizonte in HORIZONTES
        ],
    }


def _pronosticar_muestra_completa(
    serie: pd.Series,
    clave: str,
    avisos: list[str],
    limitaciones: list[str],
) -> dict[str, object]:
    ajuste, seleccion = buscar_sarima(
        serie,
        d=ORDEN_D_PRONOSTICO[clave],
        max_p=2,
        max_q=2,
        incluir_estacional=True,
        maxiter=100,
    )
    no_convergidos = int((~seleccion["convergido"]).sum())
    if no_convergidos:
        avisos.append(
            f"Búsqueda SARIMA de pronóstico: {no_convergidos} de "
            f"{len(seleccion)} candidatos no convergieron."
        )

    pronosticos = pronosticar_sarima(ajuste, pasos=12, alpha=1 - NIVEL_CONFIANZA)
    puntos = [
        {
            "month": _mes(fila.fecha),
            "forecast": _numero_json(fila.pronostico),
            "lower": _numero_json(fila.limite_inferior),
            "upper": _numero_json(fila.limite_superior),
        }
        for fila in pronosticos.itertuples(index=False)
    ]

    if clave == "inflacion":
        diagnostico = diagnosticar_ljung_box(ajuste, rezagos=(12, 24))
        valores_p = diagnostico["lb_pvalue"].to_numpy(dtype=float)
        if np.any(valores_p < 0.05):
            detalle = ", ".join(
                f"lag {int(fila.rezago)}: p={float(fila.lb_pvalue):.4f}"
                for fila in diagnostico.itertuples(index=False)
            )
            limitaciones.append(
                "El Ljung-Box corregido del modelo de inflación de muestra "
                f"completa detecta autocorrelación residual ({detalle})."
            )
        else:
            limitaciones.append(
                "La revisión de fase 5 detectó autocorrelación residual de "
                "inflación; revisar el diagnóstico si BCRPData cambia la muestra."
            )

    return {
        "training_period": _periodo(serie),
        "model": {
            "name": "SARIMA",
            "d": int(ajuste.model.order[1]),
            "order": [int(valor) for valor in ajuste.model.order],
            "seasonal_order": [
                int(valor) for valor in ajuste.model.seasonal_order
            ],
        },
        "confidence_level": NIVEL_CONFIANZA,
        "horizon_months": 12,
        "points": puntos,
    }


def _evaluar_walk_forward(
    serie: pd.Series,
    clave: str,
    avisos: list[str],
) -> dict[str, object]:
    inicio_prueba = len(serie) - PASOS_EVALUACION
    fin_entrenamiento = inicio_prueba - max(HORIZONTES)
    entrenamiento_inicial = serie.iloc[:fin_entrenamiento]
    d, avisos_adf = _seleccionar_d_walk_forward(entrenamiento_inicial, clave)
    avisos.extend(avisos_adf)
    if d is None:
        return _evaluacion_vacia(serie)

    metricas, pronosticos, seleccion = evaluar_walk_forward_horizontes(
        serie,
        d=d,
        pasos_evaluacion=PASOS_EVALUACION,
        horizontes=HORIZONTES,
        maxiter=200,
    )
    ganador = seleccion.iloc[0]
    orden = [int(valor) for valor in ganador["orden"]]
    orden_estacional = [
        int(valor) for valor in ganador["orden_estacional"]
    ]
    filas_horizonte = []

    for horizonte, grupo in pronosticos.groupby("horizonte", sort=True):
        por_modelo = metricas.loc[metricas["horizonte"].eq(horizonte)].set_index(
            "modelo"
        )
        dm = prueba_diebold_mariano(
            grupo["real"],
            grupo["sarima"],
            grupo["ingenuo"],
            horizonte=int(horizonte),
        )
        filas_horizonte.append(
            {
                "horizon_months": int(horizonte),
                "n": int(por_modelo.loc["sarima", "n"]),
                "sarima": {
                    "rmse": _numero_json(por_modelo.loc["sarima", "rmse"]),
                    "mape": _numero_json(por_modelo.loc["sarima", "mape"]),
                },
                "naive": {
                    "rmse": _numero_json(por_modelo.loc["ingenuo", "rmse"]),
                    "mape": _numero_json(por_modelo.loc["ingenuo", "mape"]),
                },
                "diebold_mariano_p_value": _numero_json(dm["p_valor"]),
            }
        )

    no_convergidos = int((~seleccion["convergido"]).sum())
    if no_convergidos:
        avisos.append(
            f"Selección walk-forward de {clave}: {no_convergidos} de "
            f"{len(seleccion)} candidatos no convergieron."
        )
    if "advertencias" in pronosticos:
        for detalle in pronosticos["advertencias"].dropna().unique():
            if str(detalle).strip():
                avisos.append(f"Ajuste walk-forward: {detalle}")

    fecha_fin_prueba = serie.index[-1]
    fecha_inicio_prueba = serie.index[-PASOS_EVALUACION]
    return {
        "test_period": {
            "start": _mes(fecha_inicio_prueba),
            "end": _mes(fecha_fin_prueba),
            "months": PASOS_EVALUACION,
        },
        "selection_training_period": _periodo(entrenamiento_inicial),
        "specification": {
            "model": "SARIMA",
            "d": d,
            "order": orden,
            "seasonal_order": orden_estacional,
            "selection": "AIC antes del primer origen; reestimación en cada origen",
        },
        "note": NOTA_D_WALK_FORWARD,
        "horizons": filas_horizonte,
    }


def construir_resultados_web(
    fecha_generacion: datetime | None = None,
) -> dict[str, object]:
    generada = fecha_generacion or datetime.now(timezone.utc)
    if generada.tzinfo is None:
        generada = generada.replace(tzinfo=timezone.utc)
    series_salida = []

    for metadatos in SERIES_PUBLICAR:
        serie = _descargar_serie_en_memoria(metadatos)
        historia, avisos_historia = _serializar_historia(serie)
        avisos = list(avisos_historia)
        limitaciones = (
            [
                "La revisión de fase 5 documentó autocorrelación residual de "
                "inflación; reevaluar si BCRPData modifica la muestra."
            ]
            if metadatos.clave == "inflacion"
            else []
        )

        if _datos_modelables(serie):
            pronostico = _pronosticar_muestra_completa(
                serie,
                metadatos.clave,
                avisos,
                limitaciones,
            )
            walk_forward = _evaluar_walk_forward(serie, metadatos.clave, avisos)
        else:
            meses_no_finitos = _meses_no_finitos(serie)
            muestra = ", ".join(meses_no_finitos[:6])
            if len(meses_no_finitos) > 6:
                muestra += f", y {len(meses_no_finitos) - 6} más"
            avisos.append(
                f"No se calcularon pronósticos ni evaluación: faltan o no son "
                f"finitos {len(meses_no_finitos)} meses de la muestra de "
                f"modelado ({muestra}). No se imputaron datos."
            )
            pronostico = _pronostico_vacio(serie)
            walk_forward = _evaluacion_vacia(serie)

        series_salida.append(
            {
                "key": metadatos.clave,
                "name": metadatos.nombre,
                "unit": metadatos.unidad,
                "frequency": metadatos.frecuencia,
                "code": metadatos.codigo,
                "source": metadatos.enlace,
                "history": historia,
                "forecast": pronostico,
                "walk_forward_24m": walk_forward,
                "limitations": limitaciones,
                "warnings": list(dict.fromkeys(avisos)),
            }
        )

    resultado = {
        "schema_version": "1.0.0",
        "generated_at_utc": generada.astimezone(timezone.utc).isoformat(
            timespec="seconds"
        ).replace("+00:00", "Z"),
        "data_cutoff": _mes(FECHA_CORTE),
        "history_start": _mes(INICIO_HISTORIA),
        "global_limitations": LIMITACIONES_GENERALES,
        "series": series_salida,
    }
    json.dumps(resultado, ensure_ascii=False, allow_nan=False)
    return resultado


def exportar_resultados_web() -> Path:
    resultado = construir_resultados_web()
    RUTA_EXPORTACION.parent.mkdir(parents=True, exist_ok=True)
    with RUTA_EXPORTACION.open("w", encoding="utf-8", newline="\n") as archivo:
        json.dump(
            resultado,
            archivo,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        archivo.write("\n")
    return RUTA_EXPORTACION


if __name__ == "__main__":
    print(f"Resultados web exportados en {exportar_resultados_web()}")
