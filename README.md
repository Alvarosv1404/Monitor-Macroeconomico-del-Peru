# Monitor Macroeconómico del Perú

**Autor:** Alvaro Andres Salazar Valdez

Análisis de la inflación y el tipo de cambio del Perú con pronósticos SARIMA
comparados con una referencia de persistencia que repite el último valor
observado.

**Aplicación local:** ejecuta `python -m streamlit run app\main.py` desde la
raíz del repositorio. La aplicación todavía no está publicada en internet.

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)](https://streamlit.io/)
[![statsmodels](https://img.shields.io/badge/statsmodels-SARIMA-orange)](https://www.statsmodels.org/)
[![Plotly](https://img.shields.io/badge/Plotly-gráficos-3F4F75)](https://plotly.com/python/)
[![pytest](https://img.shields.io/badge/pytest-pruebas-0A9EDC)](https://docs.pytest.org/)

---

## 1. Descripción del problema

La inflación y el tipo de cambio son variables económicas importantes para
seguir la evolución de la economía peruana. El proyecto busca responder:

> ¿Cómo evolucionan la inflación y el tipo de cambio del Perú, y qué precisión
> ofrecen los pronósticos SARIMA frente a una referencia que mantiene el último
> valor observado?

**Objetivo:** comparar los pronósticos SARIMA con una referencia sencilla de
persistencia en los mismos meses de prueba.

**Cómo se usa el análisis:** el usuario abre la aplicación local, revisa la
historia observada, el pronóstico, el intervalo de confianza y la tabla de
comparación por horizonte.

**¿Por qué SARIMA?** SARIMA permite representar dinámica temporal,
autoregresión, promedios móviles y estacionalidad mensual. La comparación
permite revisar si esa estructura aporta una ventaja real frente a repetir el
último valor observado.

**Conclusión principal:** SARIMA no supera de forma consistente a la
referencia. En inflación, RMSE y MAPE tampoco llevan a la misma conclusión.

---

## 2. Dataset

**Fuente:** Banco Central de Reserva del Perú (BCRP), mediante BCRPData.

- Archivo exportado: [`exports/resultados_web.json`](exports/resultados_web.json)
- Frecuencia: mensual
- Modelado: desde 2002-01 hasta el corte fijo 2026-11
- Historia para la web: desde 2015-01 hasta 2026-11
- Series: 2
- Fecha de corte: 2026-11
- Fecha de generación del JSON: 2027-01-01T07:44:01Z

| Variable | Serie y unidad | Código BCRP |
|---|---|---|
| Inflación | IPC Lima Metropolitana, variación porcentual a 12 meses; porcentaje (%) | [`PN01273PM`](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01273PM/html) |
| Tipo de cambio | Tipo de cambio interbancario, promedio del periodo; soles por dólar estadounidense (S/ por US$) | [`PN01207PM`](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01207PM/html) |

> **Detalle importante:** BCRPData puede revisar observaciones históricas.
> Ejecutar `python -m src.exportar` vuelve a descargar los datos, pero mantiene
> fijo el corte en 2026-11 y no agrega meses nuevos.

---

## 3. Resultados

La evaluación principal usa una ventana walk-forward de 24 meses. SARIMA se
compara con la referencia de persistencia en los mismos meses de prueba.

| Serie | Horizonte | RMSE SARIMA | RMSE referencia | MAPE SARIMA (%) | MAPE referencia (%) | p DM |
|---|---:|---:|---:|---:|---:|---:|
| Inflación | 1 mes | 0.4192 | 0.4759 | 10.1906 | 12.4651 | 0.0867 |
| Inflación | 12 meses | 1.9862 | 2.0628 | 95.4365 | 58.8890 | 0.9513 |
| Tipo de cambio | 1 mes | 0.0411 | 0.0420 | 0.9409 | 0.9452 | 0.5627 |
| Tipo de cambio | 12 meses | 0.2293 | 0.2211 | 5.6075 | 5.3635 | 0.1335 |

RMSE está en las unidades de cada serie; MAPE está en porcentaje. En ambas,
menor es mejor. En inflación a 12 meses, SARIMA tiene un RMSE algo menor, pero
un MAPE mucho mayor que la referencia: la conclusión depende de la métrica.

> Los p-valores Diebold–Mariano provienen de muchas pruebas. Un p-valor
> aislado menor que 0.05 no constituye evidencia fuerte.

### Capturas de pantalla

| Vista de escritorio | Vista móvil |
|---|---|
| ![Vista de escritorio](docs/capturas/monitor-desktop.png) | ![Vista móvil](docs/capturas/monitor-mobile.png) |

Las capturas muestran el gráfico de inflación con historia observada,
pronóstico SARIMA e intervalo de confianza al 95%. La vista móvil adapta el
contenido al ancho del teléfono.

---

## 4. Estructura del proyecto

```text
monitor-macroeconomico-del-peru/
├── app/
│   ├── data.py              # Carga y valida el JSON
│   └── main.py              # Aplicación Streamlit
├── data/
│   ├── crudos/              # Datos crudos
│   └── procesados/          # Datos procesados
├── docs/
│   ├── capturas/            # Capturas de escritorio y móvil
│   ├── fase5_revision.md    # Revisión metodológica
│   └── series_bcrp.md       # Fuentes BCRP
├── exports/
│   └── resultados_web.json  # Resultados estáticos para la web
├── notebooks/
│   ├── 01_descarga_y_revision_datos.ipynb
│   ├── 02_exploracion.ipynb
│   ├── 03_pruebas_adf_kpss.ipynb
│   ├── 04_seleccion_sarima_aic.ipynb
│   ├── 05_evaluacion_walk_forward.ipynb
│   └── 06_revision_robustez.ipynb
├── src/
│   ├── datos.py
│   ├── estacionariedad.py
│   ├── evaluacion.py
│   ├── exportar.py
│   └── modelos.py
├── tests/
│   ├── test_app.py
│   ├── test_evaluacion.py
│   ├── test_exportar.py
│   └── test_modelos.py
├── requirements.txt
└── README.md
```

---

## 5. Cómo ejecutar el proyecto

### 5.1 Crear y activar un entorno virtual

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 5.2 Instalar las dependencias

```powershell
python -m pip install -r requirements.txt
```

### 5.3 Ejecutar las pruebas

```powershell
python -m pytest
```

### 5.4 Ejecutar la aplicación local

```powershell
python -m streamlit run app\main.py
```

Abre:

```text
http://localhost:8501
```

La aplicación lee `exports/resultados_web.json`; no descarga datos ni vuelve a
estimar modelos.

### 5.5 (Opcional) regenerar el JSON

```powershell
python -m src.exportar
```

La exportación requiere conexión a BCRPData. Vuelve a descargar los datos,
pero mantiene fijo el corte en 2026-11 y no agrega meses nuevos.

### 5.6 Explorar los notebooks

```powershell
jupyter notebook
```

Los notebooks contienen la descarga, exploración, pruebas ADF/KPSS,
selección SARIMA por AIC, evaluación walk-forward y revisión de robustez.

---

## 6. Aplicación local

La aplicación se ejecuta localmente con Streamlit y lee
`exports/resultados_web.json`. No descarga datos ni vuelve a estimar modelos.

Para abrirla:

```powershell
python -m streamlit run app\main.py
```

Luego abre:

```text
http://localhost:8501
```

La aplicación local funciona y el repositorio contiene resultados exportados.
No se actualiza sola.

---

## 7. Despliegue en la nube (pendiente)

La aplicación todavía **no está publicada en internet**. No hay una URL
pública ni un despliegue configurado en este repositorio.

Cuando se decida publicar la aplicación, el despliegue deberá mantener la
misma regla: leer `exports/resultados_web.json` sin descargar datos ni
recalcular modelos.

---

## 8. Cómo se construyó el proyecto (resumen)

1. **Descarga y revisión** — se obtienen las dos series mensuales desde
   BCRPData y se revisan fechas, unidades y datos faltantes.
2. **Estacionariedad** — ADF y KPSS orientan la elección de `d`.
3. **Selección SARIMA** — se comparan órdenes por AIC y se proyecta con toda
   la muestra.
4. **Evaluación walk-forward** — se reestiman parámetros en cada origen y se
   compara SARIMA con la referencia de persistencia.
5. **Errores predictivos** — RMSE, MAPE y Diebold–Mariano resumen la precisión
   y comparan los errores.
6. **Exportación** — los resultados se guardan en JSON para que la aplicación
   no recalcule modelos.
7. **Aplicación** — Streamlit presenta historia, pronóstico, intervalos,
   comparación, conclusión y limitaciones.

**Tecnologías:** Python 3.10.11, pandas, requests, statsmodels, Plotly,
Streamlit, pytest, Jupyter e ipykernel.

---

## 9. Limitaciones

- Persiste autocorrelación residual en inflación.
- `d` puede diferir entre el pronóstico con toda la muestra y la evaluación
  walk-forward.
- La regla de `d` del walk-forward se fijó después de revisar resultados del
  periodo de prueba.
- Se realizaron muchas pruebas Diebold–Mariano; un p-valor aislado menor que
  0.05 no constituye evidencia fuerte.
- MAPE puede ser sensible cuando el valor observado está cerca de cero.
- BCRPData puede revisar datos históricos.
- La aplicación local no se actualiza sola.
- La aplicación todavía no está publicada en internet.

---

## 10. Autor

**Alvaro Andres Salazar Valdez**

Proyecto de análisis económico sobre inflación, tipo de cambio y pronósticos
SARIMA en el Perú.
