import dataclasses

import numpy as np
import pytest

from simulador.catalogo import generar_catalogo
from simulador.motor import POLITICAS, ParametrosSim, comparar, simular

CHICO = ParametrosSim(n_agentes=80, semanas=4, semilla=5)


def test_las_tres_politicas_corren_y_devuelven_paneles():
    res = comparar(CHICO)
    assert set(res) == set(POLITICAS)
    for r in res.values():
        assert r.semanal["activos"].shape == (4,)
        assert r.paneles["autonomia"].shape == (4, 80)
        assert 0 <= r.semanal["activos"].min() <= r.semanal["activos"].max() <= 1


def test_simulacion_reproducible():
    cat = generar_catalogo()
    a = simular("HIBRIDA", CHICO, cat).semanal["minutos_totales"]
    b = simular("HIBRIDA", CHICO, cat).semanal["minutos_totales"]
    assert np.array_equal(a, b)


def test_hibrida_no_sirve_hostilidad_que_no_resuelve():
    r = simular("HIBRIDA", CHICO)
    assert sum(r.exposicion_objetivos.values()) <= 0.01 * CHICO.n_agentes * CHICO.semanas


def test_politica_desconocida():
    with pytest.raises(ValueError):
        simular("C", CHICO)


def test_sin_malestar_el_modelo_puede_refutar_la_hipotesis():
    """Si el arousal no se convierte en malestar, B no pierde personas por esa vía: el simulador
    no trae la conclusión escrita de antemano."""
    p = dataclasses.replace(CHICO, peso_malestar=0.0)
    r = simular("B", p)
    assert r.semanal["abandono"].max() < 0.2


def test_api_de_punta_a_punta():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from engagement.api import crear_app
    from engagement.ejemplos import ROSA_TEXTO, candidatos_rosa

    cli = TestClient(crear_app())
    cands = [{"id": c.id, "titulo": c.titulo, "prob_resuelve": {k.value: v for k, v in c.prob_resuelve.items()},
              "valor_percibido": c.valor_percibido, "arousal_esperado": c.arousal_esperado,
              "grupo_tema": c.grupo_tema, "nivel_desarrollo": c.nivel_desarrollo} for c in candidatos_rosa()]
    r = cli.post("/feed", json={"usuario_id": "rosa", "texto": ROSA_TEXTO, "candidatos": cands}).json()
    assert r["emocion"] is None and r["consentimiento"] is False
    cli.post("/consentimiento", json={"usuario_id": "rosa", "otorga": True})
    r = cli.post("/feed", json={"usuario_id": "rosa", "texto": ROSA_TEXTO, "candidatos": cands}).json()
    assert r["necesidades"][0] == "accion"
    assert r["elementos"][0]["candidato_id"] == "guia-reclamo"
    assert cli.post("/accion", json={"usuario_id": "rosa", "candidato": cands[0]}).json()["avance_desarrollo"] > 0
