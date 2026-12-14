"""Pruebas unitarias del flujo analítico (pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import asrs_config as C  # noqa: E402
import asrs_lib as L  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    df = L.cargar()
    return df, L.tabla_analitica(df)


def test_separador_multivalor_conserva_la_barra():
    assert L.valores("Deviation / Discrepancy - Procedural Published Material / Policy; Confusion") == [
        "Deviation / Discrepancy - Procedural Published Material / Policy", "Confusion"]


def test_unidad_de_conteo_es_el_reporte(datos):
    df, _ = datos
    hf = L.frecuencias(df, "human factors")
    assert (hf.reportes <= len(df)).all()
    assert int(hf.set_index("categoria").loc["Fatigue", "reportes"]) == 44
    assert L.menciones(df, "human factors")["Fatigue"] == 62


def test_criterios_externos_no_entran_al_bloque_estructurado(datos):
    df, _ = datos
    _, cats = L.matriz_estructurada(df)
    assert not any(c.lower().startswith(("primary problem", "result")) for c in cats)
    assert len(cats) == 155


def test_corpus_excluye_sinopsis_y_marcadores(datos):
    df, _ = datos
    assert "Report 1.Synopsis" not in C.CAMPOS_TEXTO
    tokens = L.analizador("The ZZZ tower cleared ZZZZ1 XXX aircraft to taxi")
    assert not any(t.startswith(("zz", "xx")) for t in tokens)
    assert "taxi" in tokens and "aircraft" not in tokens


def test_negacion_ventana_tres_palabras():
    assert L.esta_negada("there was no smoke", "there was no smoke".index("smoke"))
    assert not L.esta_negada("we saw smoke", "we saw smoke".index("smoke"))


def test_indice_sin_factores_no_depende_de_ellos(datos):
    _, t = datos
    t2 = t.copy(); t2["n_factores"] = 0
    pd.testing.assert_series_equal(L.icr(t, False), L.icr(t2, False))
    assert abs(sum(C.PESOS_ICR_SIN_FH.values()) - 1) < 1e-12


def test_aiken_reproduce_tabla_28():
    assert round(L.aiken_ic(0.70, 5)[0], 3) == 0.481
    assert round(L.aiken_ic(0.70, 7)[0], 3) == 0.515
    w, chi2, gl, p = L.kendall_w(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]))
    assert round(w, 6) == 1.0
