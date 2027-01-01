# Fase 5: revisión de consistencia del modelado y la evaluación

## Alcance y reproducibilidad

Los notebooks 04 y 05 se ejecutaron completos, cada uno desde un kernel nuevo de Python 3.10.11. Las series se descargaron en memoria desde BCRPData, se cortaron en 2026-11 y no se guardaron como datos del proyecto. En ambas series quedaron 299 observaciones mensuales, de 2002-01 a 2026-11.

Versiones del kernel que ejecutó los notebooks:

| Componente | Versión |
|---|---:|
| Python | 3.10.11 |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| SciPy | 1.15.3 |
| statsmodels | 0.15.0 |
| requests | 2.34.2 |

La etapa 1 se había reproducido con Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, SciPy 1.18.1 y statsmodels 0.15.0. Además de las diferencias entre entornos, BCRPData puede revisar observaciones históricas; por ello, no se atribuyen eventuales diferencias numéricas exclusivamente a las versiones.

## Problemas confirmados y descartados

1. **Diferencia entre el modelo proyectado y el evaluado — confirmada y explicada.** El notebook 04 busca con toda la muestra y proyecta inflación con `d=0` y tipo de cambio con `d=1`. En la ventana principal del walk-forward, la regla aplicada al entrenamiento hasta 2023-11 eligió `d=1` para ambas series. Son ejercicios distintos: el pronóstico final usa toda la muestra, mientras que la evaluación fija la especificación sin usar datos posteriores al entrenamiento.
2. **Residuos iniciales en Ljung–Box — problema confirmado y corregido.** Antes se incluían en el diagnóstico; ahora `diagnosticar_ljung_box` excluye `max(loglikelihood_burn, d + D*s)` observaciones iniciales y los residuos no finitos. La tabla siguiente reconstruye ambas variantes sobre los mismos ajustes y datos de esta ejecución. Los p-valores se redondean a cuatro decimales.

| Muestra y serie | d | Burn-in excluido | p(12) sin excluir | p(12) corregido | p(24) sin excluir | p(24) corregido |
|---|---:|---:|---:|---:|---:|---:|
| Completa, inflación | 0 | 0 | 0.0178 | 0.0178 | 0.0254 | 0.0254 |
| Completa, tipo de cambio | 1 | 1 | 1.0000 | 0.3235 | 1.0000 | 0.7311 |
| Entrenamiento hasta 2023-11, inflación | 0 | 0 | 0.0014 | 0.0014 | 0.0005 | 0.0005 |
| Entrenamiento hasta 2023-11, inflación | 1 | 1 | 0.0140 | 0.0588 | 0.0007 | 0.0043 |
| Entrenamiento hasta 2023-11, tipo de cambio | 0 | 0 | 0.2628 | 0.2628 | 0.4256 | 0.4256 |
| Entrenamiento hasta 2023-11, tipo de cambio | 1 | 1 | 1.0000 | 0.3139 | 1.0000 | 0.4935 |

   En los ajustes con `d=0` no se excluyeron residuos por diferenciación ni por burn-in de verosimilitud en esta ejecución. Para los modelos con `d=1`, incluir el residuo inicial alteró sustancialmente la prueba; por ejemplo, produjo p=1.0000 para ambas series del entrenamiento, frente a p=0.0588/0.0043 para inflación y p=0.3139/0.4935 para tipo de cambio tras corregirla.
3. **Autocorrelación residual del ganador AIC de inflación — confirmada.** En la muestra completa el ganador `(2,0,2)(0,0,1,12)` obtuvo AIC 159.776, pero Ljung–Box corregido dio p=0.0178 en lag 12 y p=0.0254 en lag 24. No se interpreta el AIC como evidencia de residuos adecuados.
4. **Pruebas automáticas — añadidas en la etapa 2 y verificadas.** `python -m pytest` con Python 3.10.11 pasó: 6 pruebas en 5.03 segundos.
5. **Rutas personales en salidas — confirmadas en salidas anteriores y eliminadas de las actuales.** Se regeneraron las salidas de 04 y 05 y se inspeccionó el contenido completo de ambos notebooks: no quedan coincidencias con rutas `C:\Users`, el nombre de usuario ni el directorio `Python310`. La eliminación de salidas del archivo actual no elimina rutas que pudieran permanecer en versiones anteriores del historial de Git.

## Notebook 04: selección y proyección con muestra completa

La búsqueda comparó 36 combinaciones por serie. La salida ejecutada hasta 2026-11 dio:

| Serie | Orden ganador | AIC ganador | Mejor alternativa no estacional/estacional | Diferencia AIC |
|---|---|---:|---|---:|
| Inflación, `d=0` | `(2,0,2)(0,0,1,12)` | 159.776 | Mejor sin temporada: `(2,0,2)(0,0,0,0)`, AIC 297.336 | Mejor estacional menos mejor sin temporada: -137.559 |
| Tipo de cambio, `d=1` | `(1,1,0)(0,0,0,0)` | -1027.760 | Mejor estacional: `(1,1,0)(0,0,1,12)`, AIC -1026.070 | Estacional menos sin temporada: 1.690 |

En cada búsqueda, 1 de 36 candidatos no convergió. La tabla de diagnóstico corregido en la salida de 04 muestra que la autocorrelación residual persiste para inflación; para tipo de cambio, p=0.3235 en lag 12 y p=0.7311 en lag 24.

La sensibilidad de una dummy anual para 2022 convergió, pero el AIC subió de 159.776 a 186.241; el p-valor del coeficiente fue 0.6843. En ese ajuste el Ljung–Box corregido dio p=0.0030 en lag 12 y p=0.0083 en lag 24. No se incorpora la dummy al modelo principal.

## Notebook 05: evaluación principal de 24 meses

La prueba abarcó 2024-12 a 2026-11 (24 objetivos por serie). El entrenamiento común terminó en 2023-11. ADF/KPSS dieron resultados mixtos en el nivel de inflación (p=0.0051 y p=0.0442, respectivamente) y compatibles con no estacionariedad para el nivel del tipo de cambio (p=0.6815 y p=0.0100). En ambas series la primera diferencia fue compatible con estacionariedad. Por la regla aprobada se eligió `d=1`.

| Serie | d | Orden SARIMA elegido con entrenamiento hasta 2023-11 |
|---|---:|---|
| Inflación | 1 | `(1,1,2)(0,0,1,12)` |
| Tipo de cambio | 1 | `(0,1,1)(0,0,0,0)` |

Comparación de errores para la ventana principal. MAPE está en porcentaje; RMSE está en las unidades de cada serie. Menor es mejor.

| Serie | Horizonte | MAPE SARIMA | MAPE ingenuo | RMSE SARIMA | RMSE ingenuo | p DM |
|---|---:|---:|---:|---:|---:|---:|
| Inflación | 1 | 10.1906 | 12.4651 | 0.4192 | 0.4759 | 0.0867 |
| Inflación | 3 | 26.0291 | 25.4378 | 0.9272 | 0.9528 | 0.7736 |
| Inflación | 6 | 51.2327 | 32.5697 | 1.3879 | 1.3976 | 0.9633 |
| Inflación | 12 | 95.4365 | 58.8890 | 1.9862 | 2.0628 | 0.9513 |
| Tipo de cambio | 1 | 0.9409 | 0.9452 | 0.0411 | 0.0420 | 0.5627 |
| Tipo de cambio | 3 | 2.1060 | 2.1267 | 0.0851 | 0.0853 | 0.9156 |
| Tipo de cambio | 6 | 3.1614 | 3.0517 | 0.1389 | 0.1365 | 0.1863 |
| Tipo de cambio | 12 | 5.6075 | 5.3635 | 0.2293 | 0.2211 | 0.1335 |

Los p-valores DM de esta ventana principal no rechazan igualdad de precisión predictiva al 5%; con 24 observaciones, esto no demuestra que los modelos sean equivalentes. En inflación, RMSE favorece a SARIMA en los cuatro horizontes, mientras MAPE lo favorece solo en horizonte 1. Para tipo de cambio SARIMA es ligeramente mejor en 1 y 3 meses, y el ingenuo en 6 y 12 meses. Por tanto, SARIMA **no supera de forma consistente** al modelo ingenuo, y RMSE y MAPE **no coinciden** en inflación.

## Sensibilidad de 36 meses y variante de d

La revisión del notebook 06 conserva el periodo de prueba hasta 2026-11. Para la ventana de 36 meses, la prueba va de 2023-12 a 2026-11 y el entrenamiento inicial termina en 2022-11. La variante alternativa de `d` es exclusivamente exploratoria; la regla de `d` se fijó después de haber visto resultados del periodo de prueba, de modo que puede estar influida por ellos.

| Ventana | Serie | Variante | d | Orden SARIMA elegido por AIC | Entrenamiento hasta |
|---:|---|---|---:|---|---|
| 24 | Inflación | Principal | 1 | `(1,1,2)(0,0,1,12)` | 2023-11 |
| 24 | Inflación | Exploratoria | 0 | `(2,0,1)(0,0,1,12)` | 2023-11 |
| 36 | Inflación | Principal | 1 | `(1,1,2)(1,0,1,12)` | 2022-11 |
| 36 | Inflación | Exploratoria | 0 | `(2,0,1)(0,0,1,12)` | 2022-11 |
| 24 | Tipo de cambio | Principal | 1 | `(0,1,1)(0,0,0,0)` | 2023-11 |
| 24 | Tipo de cambio | Exploratoria | 0 | `(2,0,0)(0,0,0,0)` | 2023-11 |
| 36 | Tipo de cambio | Principal | 1 | `(2,1,2)(0,0,0,0)` | 2022-11 |
| 36 | Tipo de cambio | Exploratoria | 0 | `(2,0,1)(1,0,0,12)` | 2022-11 |

Con el Ljung–Box corregido, inflación principal mantiene p=0.0043 en lag 24 para 24 meses y p=0.0301 en lag 24 para 36 meses; persiste autocorrelación residual. En tipo de cambio principal, los p-valores de 24/36 meses no bajan de 0.05 en lags 12 y 24. La sensibilidad d=0 de tipo de cambio en 36 meses sí da p=0.0245 en lag 12.

Se calcularon 32 comparaciones DM entre series, ventanas, variantes y horizontes. Dos dieron p<0.05: inflación, ventana de 36 meses, principal `d=1`, horizonte 1 (p=0.0396); y tipo de cambio, ventana de 36 meses, variante exploratoria `d=0`, horizonte 1 (p=0.0483). Por el número de pruebas y por su naturaleza exploratoria, estos p-valores aislados **no son evidencia fuerte** ni justifican cambiar la especificación principal. Las tablas completas, métricas por variante, diagnósticos y advertencias permanecen en el notebook 06.

## Advertencias, decisiones y limitaciones

- En 04, cada búsqueda tuvo un candidato no convergente; estos candidatos no fueron los ganadores. El ajuste con dummy 2022 mostró una advertencia de inicialización no estacionaria, aunque el ajuste reportó convergencia.
- En 05 hubo advertencias `InterpolationWarning` al calcular ADF/KPSS y una advertencia de convergencia en el ajuste de inflación en el origen 2024-03. Se registraron 34 ajustes con L-BFGS y 1 con Powell para inflación; para tipo de cambio, 35 con L-BFGS.
- MAPE puede ser muy sensible cuando la inflación observada está cerca de cero. RMSE y MAPE responden a pérdidas distintas.
- La evaluación principal tiene 24 objetivos y la sensibilidad 36; los horizontes largos tienen menos potencia para identificar diferencias. DM usa corrección para solapamiento de horizontes, pero los múltiples contrastes no tienen ajuste por comparaciones múltiples.
- La fecha de corte y las series no cambian, pero BCRPData puede revisar datos. Los pronósticos de 04 usan toda la muestra y son distintos de la evaluación walk-forward.

## Pendientes

- Revisar estas conclusiones antes de publicar o enlazar el repositorio en la web. Las salidas actuales ya no exponen rutas personales, pero una ruta que se haya incluido en una versión histórica de Git continúa visible en ese historial.
- Documentar el proyecto para usuarios finales en la fase 8 mediante `README.md`; queda fuera del alcance de esta revisión.
- Si BCRPData revisa la historia, volver a ejecutar 04, 05 y 06 y actualizar las cifras de este informe con las nuevas salidas.
