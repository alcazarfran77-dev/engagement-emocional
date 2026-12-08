import math
from dataclasses import replace

import numpy as np
import pytest

from engagement.deteccion import DetectorEmocional
from engagement.deteccion.texto import DetectorLexico, escalar_temperatura
from engagement.desarrollo import PerfilDesarrollo, ajuste_desarrollo, zona_proxima
from engagement.ejemplos import ROSA_CONDUCTA, ROSA_TEXTO, candidatos_rosa
from engagement.esquemas import Candidato, Emocion, Necesidad
from engagement.necesidad import necesidades
from engagement.presupuesto import PresupuestoArousal, calibrar_tope, rerank
from engagement.ranking import PesosRanking, puntuar, puntuar_todas

A, C, K = Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO
SIN_DESARROLLO = PesosRanking(desarrollo=0.0)


# --- detección ---------------------------------------------------------------
def test_rosa_tres_emociones_en_orden():
    e = DetectorEmocional().detectar(ROSA_TEXTO, ROSA_CONDUCTA)
    assert e.furia > e.miedo > e.antipatia >= 0.5
    assert e.confianza >= 0.6
    assert "organismo" in e.objetivos
    assert any(o.startswith("vecinos que no cooperan") for o in e.objetivos)


def test_negacion_en_la_misma_clausula():
    d = DetectorLexico()
    assert d.detectar("No me da miedo, solo quiero saber cuándo llega la pipa").probs["miedo"] < 0.1
    # la negación de una oración anterior no alcanza a la siguiente
    assert d.detectar("El organismo ni contesta. Me da miedo el agua.").probs["miedo"] > 0.5


def test_texto_corto_sin_senales_tiene_confianza_baja():
    assert DetectorEmocional().detectar("hola").confianza < 0.6


def test_temperatura_es_monotona_y_suaviza():
    assert escalar_temperatura(0.9, 2.0) < 0.9
    assert escalar_temperatura(0.9, 0.5) > 0.9
    assert math.isclose(escalar_temperatura(0.5, 3.0), 0.5)


# --- necesidad ---------------------------------------------------------------
def test_necesidades_de_rosa():
    e = DetectorEmocional().detectar(ROSA_TEXTO, ROSA_CONDUCTA)
    assert necesidades(e) == [A, C, K]
    assert necesidades(e, n=2) == [A, C]


def test_confianza_baja_actua_como_si_no_detectara():
    assert necesidades(Emocion(0.9, 0.9, 0.9, confianza=0.59)) == []


# --- ranking: la tabla del documento -----------------------------------------
def test_puntajes_de_la_tabla_del_documento():
    esperados = {"guia-reclamo": 0.565, "hilo-pipa": 0.530, "nota-cloro": 0.385,
                 "post-aprovechados": -0.080, "rumor-envenenada": -0.110}
    for c in candidatos_rosa():
        if c.id in esperados:
            assert puntuar(c, A, 1.0, SIN_DESARROLLO) == pytest.approx(esperados[c.id], abs=1e-9)


def test_desarrollo_nunca_premia_lo_que_no_resuelve():
    c = Candidato("x", "x", {A: 0.0}, 0.5, 0.2, "t", nivel_desarrollo=1)
    perfil = PerfilDesarrollo()
    assert puntuar(c, A, perfil=perfil) == pytest.approx(puntuar(c, A, pesos=SIN_DESARROLLO))


# --- presupuesto y re-ranker -------------------------------------------------
def _cinco_del_documento():
    return [c for c in candidatos_rosa() if c.id in
            {"guia-reclamo", "hilo-pipa", "nota-cloro", "post-aprovechados", "rumor-envenenada"}]


def test_feed_de_rosa_como_en_el_documento():
    cands = _cinco_del_documento()
    puntuar_todas(cands, [A, C], 1.0, SIN_DESARROLLO)
    pres = PresupuestoArousal()
    sel = rerank(cands, [A, C], pres, k=10)
    assert [c.id for c in sel.elegidos] == ["guia-reclamo", "hilo-pipa", "nota-cloro"]
    assert pres.gastado == pytest.approx(0.85)
    assert pres.restante() == pytest.approx(0.15)
    assert {c.id for c, _ in sel.excluidos} == {"post-aprovechados", "rumor-envenenada"}


def test_presupuesto_agotado_solo_deja_pasar_lo_que_resuelve():
    pres = PresupuestoArousal(tope=0.3)
    cands = [Candidato("a", "a", {A: 0.9}, 0.7, 0.25, "t1"),
             Candidato("b", "b", {A: 0.1}, 0.9, 0.40, "t2"),   # no resuelve, arousal > restante
             Candidato("c", "c", {A: 0.8}, 0.6, 0.40, "t3")]   # resuelve: pasa aunque no haya presupuesto
    puntuar_todas(cands, [A], 1.0, SIN_DESARROLLO)
    sel = rerank(cands, [A], pres)
    assert [c.id for c in sel.elegidos] == ["a", "c"]
    assert ("b", "presupuesto de arousal agotado") in [(c.id, m) for c, m in sel.excluidos]


def test_diversidad_voraz_cambia_el_orden():
    cands = [Candidato("a1", "", {A: 0.8}, 0.6, 0.2, "mismo"),
             Candidato("a2", "", {A: 0.78}, 0.6, 0.2, "mismo"),
             Candidato("b1", "", {A: 0.6}, 0.6, 0.2, "otro")]
    puntuar_todas(cands, [A], 1.0, SIN_DESARROLLO)
    sel = rerank(cands, [A], None, lambda_div=0.3)
    assert [c.id for c in sel.elegidos] == ["a1", "b1", "a2"]


def test_lugar_reservado_para_la_secundaria():
    cands = [Candidato(f"acc{i}", "", {A: 0.9 - i * 0.01}, 0.7, 0.1, f"t{i}") for i in range(4)]
    cands.append(Candidato("cert", "", {A: 0.0, C: 0.9}, 0.6, 0.1, "tc"))
    puntuar_todas(cands, [A, C], 1.0, SIN_DESARROLLO)
    sel = rerank(cands, [A, C], None, k=4)
    assert [c.id for c in sel.elegidos][2] == "cert"
    assert len(sel.elegidos) == 4


def test_un_elemento_para_la_terciaria_si_hay_espacio():
    cands = [Candidato("acc", "", {A: 0.9}, 0.7, 0.1, "a"),
             Candidato("cert", "", {C: 0.9}, 0.7, 0.1, "c"),
             Candidato("cont1", "", {K: 0.9}, 0.7, 0.1, "k"),
             Candidato("cont2", "", {K: 0.8}, 0.7, 0.1, "k")]
    puntuar_todas(cands, [A, C, K], 1.0, SIN_DESARROLLO)
    sel = rerank(cands, [A, C, K], None, k=3)
    ids = [c.id for c in sel.elegidos]
    assert "cert" in ids and ids.count("cont1") + ids.count("cont2") <= 1


def test_feed_de_rosa_con_escalera():
    e = DetectorEmocional().detectar(ROSA_TEXTO, ROSA_CONDUCTA)
    cands = candidatos_rosa()
    puntuar_todas(cands, necesidades(e), 1.0, PesosRanking(), PerfilDesarrollo(),
                  {A: e.furia, C: e.miedo, K: e.antipatia})
    sel = rerank(cands, necesidades(e), PresupuestoArousal(), k=5)
    ids = [c.id for c in sel.elegidos]
    assert ids[:3] == ["guia-reclamo", "hilo-pipa", "nota-cloro"]
    assert "rumor-envenenada" not in ids and "post-aprovechados" not in ids


def test_calibrar_tope_encuentra_el_codo():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 2, 5000)
    s = np.minimum(a, 0.9) * 0.5 + rng.normal(0, 0.01, a.size)  # satisfacción deja de subir en 0.9
    tope = calibrar_tope(a, s, bins=20)
    assert 0.7 < tope < 1.1


# --- escalera de desarrollo --------------------------------------------------
def test_ajuste_maximo_en_la_zona_proxima():
    assert ajuste_desarrollo(0.5, 0.0) == pytest.approx(1.0)
    assert ajuste_desarrollo(3, 0.0) < 0.01
    # en plena angustia la zona baja: primero se resuelve, después se enseña
    assert zona_proxima(1.0, intensidad=0.95) < zona_proxima(1.0, intensidad=0.3)


def test_avanzar_crece_mas_en_la_zona_y_nunca_pasa_de_tres():
    cerca, lejos = PerfilDesarrollo(), PerfilDesarrollo()
    cerca.niveles[A] = lejos.niveles[A] = 1.0
    assert cerca.avanzar(A, 2, True) > lejos.avanzar(A, 0, True)
    p = PerfilDesarrollo()
    for _ in range(500):
        p.avanzar(A, min(3, int(p.nivel(A)) + 1), True)
    assert p.nivel(A) <= 3.0
    assert p.avanzar(A, 1, accion_util=False) == 0.0
