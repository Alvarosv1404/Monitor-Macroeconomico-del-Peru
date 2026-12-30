"""Descarga y limpieza de series mensuales de BCRPData."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import unescape
from io import BytesIO
from pathlib import Path
import re
import unicodedata

import pandas as pd
import requests


URL_API_BCRP = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api"
CARPETA_PROYECTO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SerieBCRP:
    """Metadatos verificados para una serie publicada por el BCRP."""

    clave: str
    codigo: str
    periodo_inicio: str
    nombre: str
    frecuencia: str
    unidad: str
    enlace: str


SERIES_BCRP = (
    SerieBCRP(
        clave="inflacion",
        codigo="PN01273PM",
        periodo_inicio="1950-1",
        nombre="IPC Lima Metropolitana, variación porcentual a 12 meses",
        frecuencia="Mensual",
        unidad="Porcentaje (%)",
        enlace=(
            "https://estadisticas.bcrp.gob.pe/estadisticas/series/"
            "mensuales/resultados/PN01273PM/html"
        ),
    ),
    SerieBCRP(
        clave="tipo_cambio",
        codigo="PN01207PM",
        periodo_inicio="1995-1",
        nombre="Tipo de cambio interbancario, promedio del periodo",
        frecuencia="Mensual",
        unidad="Soles por dólar estadounidense (S/ por US$)",
        enlace=(
            "https://estadisticas.bcrp.gob.pe/estadisticas/series/"
            "mensuales/resultados/PN01207PM/html"
        ),
    ),
    SerieBCRP(
        clave="tasa_referencia",
        codigo="PD04722MM",
        periodo_inicio="2003-9",
        nombre="Tasa de Referencia de la Política Monetaria",
        frecuencia="Mensual",
        unidad="Porcentaje (%) (unidad no rotulada en ficha)",
        enlace=(
            "https://estadisticas.bcrp.gob.pe/estadisticas/series/"
            "mensuales/resultados/PD04722MM/html"
        ),
    ),
    SerieBCRP(
        clave="pbi_indice",
        codigo="PN01770AM",
        periodo_inicio="1994-1",
        nombre="PBI, índice 2007 = 100",
        frecuencia="Mensual",
        unidad="Índice (2007 = 100)",
        enlace=(
            "https://estadisticas.bcrp.gob.pe/estadisticas/series/"
            "mensuales/resultados/PN01770AM/html"
        ),
    ),
    SerieBCRP(
        clave="terminos_intercambio",
        codigo="PN38923BM",
        periodo_inicio="1996-1",
        nombre="Términos de Intercambio, índice 2007 = 100",
        frecuencia="Mensual",
        unidad="Índice (2007 = 100)",
        enlace=(
            "https://estadisticas.bcrp.gob.pe/estadisticas/series/"
            "mensuales/resultados/PN38923BM/html"
        ),
    ),
)

INICIO_MUESTRA_MODELADO = {
    "inflacion": "2002-01-01",
    "tipo_cambio": "2002-01-01",
    "tasa_referencia": "2003-09-01",
    "pbi_indice": "2002-01-01",
    "terminos_intercambio": "2002-01-01",
}

INICIO_MUESTRA_EXTENDIDA = {
    "tipo_cambio": "1995-01-01",
    "terminos_intercambio": "1996-01-01",
}

MESES = {
    "ene": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "sep": 9,
    "set": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
}


def crear_muestra_modelado(
    datos: pd.DataFrame,
    clave_serie: str,
    sensibilidad_historial: bool = False,
) -> pd.DataFrame:
    """Devuelve una copia acotada para modelar sin modificar el historial."""
    inicios = INICIO_MUESTRA_MODELADO
    if sensibilidad_historial:
        if clave_serie not in INICIO_MUESTRA_EXTENDIDA:
            raise ValueError(
                f"No hay una muestra extendida configurada para {clave_serie!r}."
            )
        inicios = INICIO_MUESTRA_EXTENDIDA

    if clave_serie not in inicios:
        raise KeyError(f"No hay una fecha de inicio configurada para {clave_serie!r}.")
    if "fecha" not in datos.columns:
        raise ValueError("La tabla debe incluir una columna 'fecha'.")

    fechas = pd.to_datetime(datos["fecha"], errors="raise")
    inicio = pd.Timestamp(inicios[clave_serie])
    muestra = datos.loc[fechas >= inicio].copy()
    if muestra.empty:
        raise ValueError(
            f"No hay observaciones de {clave_serie!r} desde {inicio:%Y-%m}."
        )
    return muestra


def convertir_fecha_bcrp(etiqueta: str) -> pd.Timestamp:
    """Convierte una etiqueta mensual como ``Ene.2024`` al primer día del mes."""
    texto = unicodedata.normalize("NFKD", str(etiqueta))
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))
    coincidencia = re.fullmatch(r"\s*([A-Za-z]{3})[.\-\s]+(\d{4})\s*", texto)

    if coincidencia is None:
        raise ValueError(f"Formato de fecha BCRP no reconocido: {etiqueta!r}")

    mes_texto, anio_texto = coincidencia.groups()
    mes = MESES.get(mes_texto.lower())
    if mes is None:
        raise ValueError(f"Mes BCRP no reconocido: {mes_texto!r}")

    return pd.Timestamp(year=int(anio_texto), month=mes, day=1)


def limpiar_respuesta_csv(contenido: bytes) -> pd.DataFrame:
    """Interpreta el CSV del BCRP y devuelve las columnas fecha y valor."""
    if not contenido.strip():
        raise ValueError("La API del BCRP devolvió una respuesta vacía.")

    inicio = contenido.lstrip()[:100].lower()
    if inicio.startswith((b"<!doctype html", b"<html")):
        raise ValueError(
            "La API devolvió HTML en lugar de CSV; revise la disponibilidad "
            "de BCRPData y la URL solicitada."
        )

    texto = contenido.decode("utf-8-sig", errors="replace")
    texto = unescape(re.sub(r"<br\s*/?\s*>", "\n", texto, flags=re.IGNORECASE))
    tabla = pd.read_csv(
        BytesIO(texto.encode("utf-8")),
        dtype=str,
        keep_default_na=False,
    )
    if tabla.shape[1] != 2:
        raise ValueError(
            "Se esperaba un CSV de una serie con dos columnas "
            f"(fecha y valor); se recibieron {tabla.shape[1]}."
        )

    fechas = tabla.iloc[:, 0].map(convertir_fecha_bcrp)
    valores_texto = tabla.iloc[:, 1].str.strip().replace("", pd.NA)
    valores = pd.to_numeric(valores_texto, errors="coerce")

    if valores.notna().sum() == 0:
        raise ValueError("El CSV no contiene valores numéricos reconocibles.")

    return pd.DataFrame({"fecha": fechas, "valor": valores})


def descargar_serie(
    serie: SerieBCRP,
    fecha_descarga: str | None = None,
    carpeta_proyecto: Path = CARPETA_PROYECTO,
) -> pd.DataFrame:
    """Descarga una serie y guarda el contenido original y la tabla limpia."""
    fecha_archivo = fecha_descarga or datetime.now().strftime("%Y%m%d")
    ahora = datetime.now()
    periodo_fin = f"{ahora.year}-{ahora.month}"
    url = (
        f"{URL_API_BCRP}/{serie.codigo}/csv/"
        f"{serie.periodo_inicio}/{periodo_fin}"
    )
    respuesta = requests.get(url, timeout=30)
    respuesta.raise_for_status()

    carpeta_cruda = carpeta_proyecto / "data" / "raw"
    carpeta_limpia = carpeta_proyecto / "data" / "processed"
    carpeta_cruda.mkdir(parents=True, exist_ok=True)
    carpeta_limpia.mkdir(parents=True, exist_ok=True)

    ruta_cruda = carpeta_cruda / (
        f"bcrp_raw_{serie.clave}_{serie.codigo}_{fecha_archivo}.csv"
    )
    ruta_limpia = carpeta_limpia / (
        f"bcrp_limpio_{serie.clave}_{serie.codigo}_{fecha_archivo}.csv"
    )
    ruta_cruda.write_bytes(respuesta.content)

    datos_limpios = limpiar_respuesta_csv(respuesta.content)
    datos_limpios.to_csv(ruta_limpia, index=False, date_format="%Y-%m-%d")
    return datos_limpios


def descargar_todas_series(
    fecha_descarga: str | None = None,
    carpeta_proyecto: Path = CARPETA_PROYECTO,
) -> dict[str, pd.DataFrame]:
    """Descarga individualmente las series y devuelve sus tablas limpias."""
    fecha_archivo = fecha_descarga or datetime.now().strftime("%Y%m%d")
    return {
        serie.clave: descargar_serie(serie, fecha_archivo, carpeta_proyecto)
        for serie in SERIES_BCRP
    }
