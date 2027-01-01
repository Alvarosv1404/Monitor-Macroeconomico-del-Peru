# Monitor Macroeconómico del Perú

Análisis de la inflación y el tipo de cambio en el Perú, con pronósticos
SARIMA comparados con una referencia de persistencia que repite el último
valor observado. **Conclusión principal: SARIMA no supera de forma consistente
a esa referencia.**

## Enlace de demostración

La aplicación todavía no está publicada en internet. Puedes ejecutarla en tu
computadora siguiendo la sección [Configuración](#configuración).

## Índice

- [Comprensión del negocio](#comprensión-del-negocio)
- [Comprensión de los datos](#comprensión-de-los-datos)
- [Capturas de resultados](#capturas-de-resultados)
- [Tecnologías](#tecnologías)
- [Configuración](#configuración)
- [Enfoque](#enfoque)
- [Estado](#estado)
- [Créditos](#créditos)

## Comprensión del negocio

El proyecto estudia cómo evolucionan la inflación y el tipo de cambio del
Perú, y evalúa si un modelo SARIMA ofrece pronósticos más precisos que una
referencia sencilla basada en el último valor observado. La comparación
permite revisar el desempeño según la serie, el horizonte y la métrica.

Uno de los retos del análisis es que la especificación elegida para proyectar
con toda la muestra puede diferir de la seleccionada dentro de cada
entrenamiento del walk-forward. Además, los resultados de inflación no son
iguales al medirlos con RMSE y MAPE.

## Comprensión de los datos

Se usan dos series mensuales de BCRPData, desde **2002-01** hasta el corte
fijo **2026-11**:

| Variable | Serie y unidad | Código |
|---|---|---|
| Inflación | IPC de Lima Metropolitana, variación porcentual a 12 meses; porcentaje (%) | [`PN01273PM`](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01273PM/html) |
| Tipo de cambio | Tipo de cambio interbancario, promedio del periodo; soles por dólar (S/ por US$) | [`PN01207PM`](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01207PM/html) |

BCRPData puede revisar observaciones históricas. El archivo exportado conserva
el corte en 2026-11; ejecutar la exportación vuelve a descargar los datos, pero
no incorpora meses posteriores.

## Capturas de resultados

El repositorio todavía no incluye capturas de pantalla. Al ejecutar la
aplicación local se muestran los gráficos de historia, pronóstico e intervalos
de confianza, además de la comparación de errores.

## Tecnologías

- Python 3.10
- pandas y requests para manejo y obtención de datos
- statsmodels para pruebas estadísticas y modelos SARIMA
- Plotly y Streamlit para gráficos y aplicación
- pytest para las pruebas automatizadas
- Jupyter e ipykernel para los notebooks

## Configuración

Requiere Python 3.10 y PowerShell en Windows. Desde la raíz del repositorio:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
python -m streamlit run app\main.py
```

La aplicación lee `exports/resultados_web.json`; no descarga datos ni vuelve
a estimar modelos. Para regenerar ese archivo manualmente:

```powershell
python -m src.exportar
```

La exportación requiere conexión a BCRPData. Descarga los datos de nuevo, pero
mantiene fijo el corte en **2026-11**.

## Enfoque

1. Se descargan y revisan las dos series mensuales de BCRPData.
2. Las pruebas ADF y KPSS orientan la decisión sobre el grado de
   diferenciación `d`.
3. Se selecciona el orden SARIMA por AIC y se calculan pronósticos con toda la
   muestra.
4. En la evaluación walk-forward principal de 24 meses se compara SARIMA con
   la referencia de persistencia mediante RMSE, MAPE y pruebas
   Diebold–Mariano.
5. Se exportan los resultados a JSON para que la aplicación los presente sin
   recalcular los modelos.

La siguiente tabla resume los horizontes de 1 y 12 meses de la evaluación
principal. Las cifras se toman de `exports/resultados_web.json`; RMSE está en
las unidades de cada serie, MAPE en porcentaje y los valores se redondean a
cuatro decimales. En RMSE y MAPE un valor menor indica menor error.

| Serie | Horizonte | RMSE SARIMA | RMSE referencia | MAPE SARIMA (%) | MAPE referencia (%) | p DM |
|---|---:|---:|---:|---:|---:|---:|
| Inflación | 1 mes | 0.4192 | 0.4759 | 10.1906 | 12.4651 | 0.0867 |
| Inflación | 12 meses | 1.9862 | 2.0628 | 95.4365 | 58.8890 | 0.9513 |
| Tipo de cambio | 1 mes | 0.0411 | 0.0420 | 0.9409 | 0.9452 | 0.5627 |
| Tipo de cambio | 12 meses | 0.2293 | 0.2211 | 5.6075 | 5.3635 | 0.1335 |

En inflación a 12 meses, SARIMA tiene un RMSE algo menor, pero un MAPE mucho
mayor que la referencia: la conclusión depende de la métrica.

### Limitaciones

- Persiste autocorrelación residual en inflación.
- `d` puede diferir entre el pronóstico con toda la muestra y la evaluación
  walk-forward, que usa entrenamientos distintos.
- La regla de `d` del walk-forward se fijó después de revisar los resultados
  del periodo de prueba.
- Se realizaron muchas pruebas Diebold–Mariano; un p-valor aislado menor que
  0.05 no constituye evidencia fuerte.
- La ventana principal contiene 24 meses. MAPE puede ser sensible cuando el
  valor observado está cerca de cero.

## Estado

El repositorio contiene los notebooks de análisis y evaluación, módulos de
descarga, modelado y exportación, pruebas automatizadas y una aplicación
Streamlit para consulta local. La aplicación no se actualiza sola y no está
publicada en internet.

## Créditos

Las series utilizadas son del **Banco Central de Reserva del Perú (BCRP)** y
se consultan mediante BCRPData. Las fichas oficiales están enlazadas en la
sección [Comprensión de los datos](#comprensión-de-los-datos). Las herramientas
de software y sus dependencias se encuentran en `requirements.txt`.
