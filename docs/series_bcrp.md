# Series verificadas de BCRPData

Los códigos y títulos se contrastaron con las categorías y fichas individuales
del portal oficial BCRPData. Todas las series seleccionadas son mensuales.

| Serie | Código | Frecuencia | Unidad | Ficha oficial |
|---|---|---|---|---|
| IPC Lima Metropolitana, variación porcentual a 12 meses | `PN01273PM` | Mensual | Porcentaje (%) | [Ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01273PM/html) |
| Tipo de cambio interbancario, promedio del periodo | `PN01207PM` | Mensual | S/ por US$ | [Ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01207PM/html) |
| Tasa de Referencia de la Política Monetaria | `PD04722MM` | Mensual | Porcentaje (%)¹ | [Ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PD04722MM/html) |
| PBI, índice 2007 = 100 | `PN01770AM` | Mensual | Índice (2007 = 100) | [Ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN01770AM/html) |
| Términos de Intercambio, índice 2007 = 100 | `PN38923BM` | Mensual | Índice (2007 = 100) | [Ficha BCRP](https://estadisticas.bcrp.gob.pe/estadisticas/series/mensuales/resultados/PN38923BM/html) |

Para el PBI se eligió el índice mensual, no la variación interanual, porque
permite derivar y comparar transformaciones en las siguientes fases. La
frecuencia y base del índice aparecen en la categoría oficial de PBI.

La frecuencia y los títulos son los publicados por BCRPData. Las unidades se
expresan como aparecen en las fichas. ¹ La ficha de la tasa de referencia no
rotula explícitamente su unidad; se representa como porcentaje por la escala de
los valores publicados (por ejemplo, 2.75), y conviene confirmarla en los
metadatos del BCRP si se requiere precisión documental adicional.

## Cómo se forma la URL

La [guía oficial de la API](https://estadisticas.bcrp.gob.pe/estadisticas/series/ayuda/api)
describe la estructura GET:

```text
https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{códigos}/{formato}/{periodo inicial}/{periodo final}/{idioma}
```

Los códigos son obligatorios; el formato, los periodos y el idioma pueden
omitirse cuando se desea la respuesta por defecto. El proyecto solicita una
serie por petición en formato CSV (`.../{código}/csv`), conservando el cuerpo
recibido como dato crudo antes de convertirlo.

La guía también indica que se pueden solicitar hasta diez series en una
petición, pero deben tener la misma frecuencia. Aquí se descargan por separado
para conservar claramente cada respuesta y su procedencia.

Al probar la consulta sin periodos, la API devolvió las 60 observaciones más
recientes. Por eso el descargador especifica el periodo inicial disponible de
cada serie y el mes de la descarga como periodo final. Los inicios configurados
son: inflación `1950-1`, tipo de cambio `1995-1`, tasa de referencia `2003-9`,
PBI `1994-1` y términos de intercambio `1996-1`.
