# Monitor Macroeconómico del Perú

**Conclusión principal:** SARIMA no supera de forma consistente al modelo
ingenuo, que repite el último valor observado.

El proyecto pregunta cómo evolucionan la inflación y el tipo de cambio del
Perú, y si SARIMA puede pronosticarlos mejor que esa regla sencilla.

## Datos y método

Se usan dos series mensuales de BCRPData, con corte en **2026-11** y muestra
de modelado desde 2002-01:

- Inflación: IPC de Lima Metropolitana, variación porcentual a 12 meses,
  unidad **porcentaje (%)**, código `PN01273PM` ([ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01273PM/html)).
- Tipo de cambio: promedio interbancario, unidad **soles por dólar
  (S/ por US$)**, código `PN01207PM`
  ([ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01207PM/html)).

ADF y KPSS orientan la elección de `d`. El orden SARIMA se selecciona por AIC
con el entrenamiento inicial, antes del periodo de prueba; en el walk-forward
se reestiman los parámetros en cada origen y se compara con el ingenuo durante
24 meses. Diebold–Mariano contrasta sus errores predictivos. La app lee los
resultados exportados y no vuelve a estimar modelos.

La tabla muestra los horizontes de 1 y 12 meses. RMSE está en las unidades de
cada serie; MAPE es porcentaje. En ambos, menor es mejor. Cifras redondeadas a
cuatro decimales y tomadas de `exports/resultados_web.json`.

| Serie | Horizonte | RMSE SARIMA | RMSE ingenuo | MAPE SARIMA (%) | MAPE ingenuo (%) | p DM |
|---|---:|---:|---:|---:|---:|---:|
| Inflación | 1 mes | 0.4192 | 0.4759 | 10.1906 | 12.4651 | 0.0867 |
| Inflación | 12 meses | 1.9862 | 2.0628 | 95.4365 | 58.8890 | 0.9513 |
| Tipo de cambio | 1 mes | 0.0411 | 0.0420 | 0.9409 | 0.9452 | 0.5627 |
| Tipo de cambio | 12 meses | 0.2293 | 0.2211 | 5.6075 | 5.3635 | 0.1335 |

En inflación a 12 meses, SARIMA tiene un RMSE algo menor, pero un MAPE mucho
mayor que el ingenuo: la conclusión depende de la métrica.

## Limitaciones

- Persiste autocorrelación residual en el modelo de inflación.
- `d` puede diferir entre el pronóstico con toda la muestra y el modelo
  evaluado en walk-forward: son ejercicios con ventanas distintas.
- La regla de `d` se fijó después de revisar los resultados del periodo de
  prueba; por ello, la evaluación puede estar influida por esa decisión.
- La prueba principal contiene 24 meses. Se hicieron múltiples pruebas DM, así
  que un p-valor aislado menor que 0.05 no es evidencia fuerte.
- BCRPData puede revisar datos históricos. La app no se actualiza sola.

## Instalación y uso local

Requiere Python 3.10 y PowerShell en Windows:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
python -m streamlit run app\main.py
```

La app muestra el archivo estático `exports/resultados_web.json`. Para
regenerarlo manualmente, ejecuta `python -m src.exportar`; requiere conexión a
BCRPData y vuelve a descargar los datos, pero mantiene fijo el corte en
2026-11 y no agrega meses nuevos.

## Estructura

```text
app/         Aplicación Streamlit y lectura del JSON
data/        Directorios para datos crudos y procesados
docs/        Fuentes y revisiones metodológicas
exports/     Resultados estáticos para la web
notebooks/   Análisis y evaluación por fases
src/         Descarga, modelos, evaluación y exportación
tests/       Pruebas automatizadas
```
