"""Interfaz Streamlit para explorar resultados ya exportados."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from app.data import load_results


st.set_page_config(
    page_title="Monitor Macroeconómico del Perú",
    page_icon="📊",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu {
        display: none;
    }
    .block-container {
        padding-top: 1.5rem;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        h1 {
            font-size: 1.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_order(model: dict[str, Any]) -> str:
    order = model.get("order")
    seasonal_order = model.get("seasonal_order")
    if order is None or seasonal_order is None or model.get("d") is None:
        return "No calculado por datos faltantes."
    order_text = "(" + ", ".join(str(value) for value in order) + ")"
    seasonal_text = "(" + ", ".join(str(value) for value in seasonal_order) + ")"
    return f"d={model['d']}, orden {order_text}, estacional {seasonal_text}"


def _make_forecast_chart(series: dict[str, Any], data_cutoff: str) -> go.Figure:
    history = pd.DataFrame(series["history"])
    forecast = series["forecast"]
    points = forecast["points"]
    confidence = forecast["confidence_level"]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=history["month"],
            y=history["value"],
            mode="lines",
            name="Historia",
            line={"color": "#24527a", "width": 2},
            connectgaps=False,
            hovertemplate="%{x}<br>Observado: %{y:.3f}<extra></extra>",
        )
    )

    if points:
        forecast_frame = pd.DataFrame(points)
        figure.add_trace(
            go.Scatter(
                x=forecast_frame["month"],
                y=forecast_frame["lower"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=forecast_frame["month"],
                y=forecast_frame["upper"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(230, 126, 34, 0.18)",
                name=f"Intervalo {confidence:.0%}",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=forecast_frame["month"],
                y=forecast_frame["forecast"],
                mode="lines+markers",
                name="Pronóstico SARIMA",
                line={"color": "#d97706", "width": 2, "dash": "dash"},
                marker={"size": 6},
                connectgaps=False,
                hovertemplate="%{x}<br>Pronóstico: %{y:.3f}<extra></extra>",
            )
        )
        forecast_start = forecast_frame["month"].iloc[0]
        figure.add_shape(
            type="line",
            x0=forecast_start,
            x1=forecast_start,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line={"dash": "dot", "color": "#666666"},
        )

    figure.update_layout(
        title=series["name"],
        xaxis_title="Mes",
        yaxis_title=series["unit"],
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0},
        margin={"l": 10, "r": 10, "t": 55, "b": 85},
        height=430,
    )
    figure.update_xaxes(type="date")
    return figure


def _comparison_rows(results: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for series in results["series"]:
        for horizon in series["walk_forward_24m"]["horizons"]:
            rows.append(
                {
                    "Serie": series["name"],
                    "Horizonte": f"{horizon['horizon_months']} meses",
                    "n": horizon["n"],
                    "RMSE SARIMA": horizon["sarima"]["rmse"],
                    "RMSE referencia": horizon["naive"]["rmse"],
                    "MAPE SARIMA (%)": horizon["sarima"]["mape"],
                    "MAPE referencia (%)": horizon["naive"]["mape"],
                    "p DM": horizon["diebold_mariano_p_value"],
                }
            )
    return pd.DataFrame(rows).round(4)


def main() -> None:
    try:
        results = load_results()
    except ValueError as error:
        st.error(f"No se pudieron cargar los resultados: {error}")
        st.stop()

    st.title("Monitor Macroeconómico del Perú")
    st.write(
        "Seguimiento de la inflación y el tipo de cambio del Perú, con "
        "resultados de pronóstico y evaluación."
    )
    st.info(
        "Datos con corte en "
        f"{results['data_cutoff']}. Los resultados se calcularon previamente; "
        "esta página no descarga ni actualiza datos automáticamente."
    )
    st.caption(
        f"Datos hasta **{results['data_cutoff']}** · "
        f"Generado: {results['generated_at_utc']}."
    )

    st.header("¿Qué pregunta responde?")
    st.write(
        "¿Cómo evolucionan la inflación y el tipo de cambio, y qué precisión "
        "ofrecen los pronósticos SARIMA frente a una referencia que mantiene "
        "el último valor observado?"
    )

    st.header("Historia y pronósticos")
    for series in results["series"]:
        forecast_model = series["forecast"]["model"]
        st.subheader(series["name"])
        st.caption(
            f"Unidad: {series['unit']} · Frecuencia: {series['frequency']} · "
            f"Código BCRP: {series['code']}"
        )
        st.plotly_chart(
            _make_forecast_chart(series, results["data_cutoff"]),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
        if series["forecast"]["points"]:
            st.caption(
                "La línea azul muestra la historia observada. La línea "
                "punteada naranja muestra el pronóstico; la banda naranja "
                f"es su intervalo al {series['forecast']['confidence_level']:.0%} "
                "de confianza. La línea vertical separa el corte del inicio "
                "del pronóstico."
            )
        else:
            st.warning(
                "No se calculó un pronóstico para esta serie; revisa las "
                "advertencias y no se imputaron datos faltantes."
            )
        st.caption(
            "Pronóstico estimado con la muestra completa: "
            f"{_format_order(forecast_model)}."
        )

    st.header("Evaluación de pronósticos")
    st.write(
        "La tabla compara SARIMA con una referencia de persistencia, que usa "
        "el último valor observado como pronóstico, en los mismos meses de "
        "prueba. Un error menor indica mayor precisión."
    )
    st.dataframe(
        _comparison_rows(results),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "**RMSE** mide el tamaño típico del error en las unidades de la serie "
        "y penaliza más los errores grandes. **MAPE** expresa el error "
        "porcentual medio. En ambos, menor es mejor. MAPE puede ser inestable "
        "cuando el valor observado está cerca de cero. El p DM compara los "
        "errores predictivos; un valor aislado no demuestra superioridad."
    )
    st.markdown("**Especificación SARIMA evaluada:**")
    for series in results["series"]:
        specification = series["walk_forward_24m"]["specification"]
        st.caption(f"{series['name']}: {_format_order(specification)}.")
    st.caption(
        "La referencia de persistencia no tiene órdenes SARIMA: en cada "
        "origen repite el último valor observado."
    )
    st.caption(
        "En la evaluación walk-forward, d y el orden se eligieron con datos "
        "anteriores a la prueba. Pueden diferir de los del pronóstico de "
        "muestra completa."
    )

    st.success(
        "**Conclusión:** SARIMA no supera de forma consistente a la referencia "
        "de persistencia. El resultado depende de la serie, el horizonte y la "
        "métrica."
    )

    st.header("Fuente y limitaciones")
    for series in results["series"]:
        with st.expander(series["name"]):
            st.write(
                f"Unidad: {series['unit']} · Frecuencia: {series['frequency']} · "
                f"Código: {series['code']}."
            )
            st.link_button("Consultar ficha oficial BCRP", series["source"])
            st.write("Limitaciones:")
            for limitation in series["limitations"]:
                st.markdown(f"- {limitation}")
            if series["warnings"]:
                st.write("Advertencias del análisis:")
                for warning in series["warnings"]:
                    st.markdown(f"- {warning}")

    for limitation in results["global_limitations"]:
        st.markdown(f"- {limitation}")
    st.warning(
        "Los datos no se actualizan automáticamente. Para incorporar nuevas "
        "observaciones, hay que volver a generar "
        "`exports/resultados_web.json`."
    )


main()
