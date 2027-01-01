from types import SimpleNamespace

import numpy as np
import pytest
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.modelos import diagnosticar_ljung_box


@pytest.mark.parametrize(
    ("orden", "orden_estacional", "loglikelihood_burn", "burn_esperado"),
    [
        ((0, 1, 0), (0, 1, 0, 12), 2, 13),
        ((0, 1, 0), (0, 0, 0, 12), 4, 4),
    ],
)
def test_ljung_box_excluye_residuos_de_inicializacion(
    orden,
    orden_estacional,
    loglikelihood_burn,
    burn_esperado,
):
    residuos = np.random.default_rng(42).normal(size=90)
    residuos[:burn_esperado] = 20
    ajuste = SimpleNamespace(
        resid=residuos,
        model=SimpleNamespace(
            order=orden,
            seasonal_order=orden_estacional,
        ),
        loglikelihood_burn=loglikelihood_burn,
    )

    resultado = diagnosticar_ljung_box(ajuste, rezagos=(12, 24))
    esperado = acorr_ljungbox(
        residuos[burn_esperado:],
        lags=[12, 24],
        model_df=0,
        return_df=True,
    )

    assert resultado["rezago"].tolist() == [12, 24]
    np.testing.assert_allclose(resultado["lb_stat"], esperado["lb_stat"])
    np.testing.assert_allclose(resultado["lb_pvalue"], esperado["lb_pvalue"])
