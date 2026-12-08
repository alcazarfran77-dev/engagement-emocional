"""Recompensa, evaluación off-policy, límites, brújula, privacidad y aislamiento de B."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from engagement.ejemplos import ROSA_CONDUCTA, ROSA_TEXTO, candidatos_rosa
from engagement.esquemas import Candidato, Necesidad
from engagement.evaluacion import ajustar_temperatura, ece, kappa_cohen, por_grupo
from engagement.guardrails import Guardrails, MetricasVentana
from engagement.horizonte import INDICADORES, Indicador, brujula, rumbo
from engagement.ope import doubly_robust, explorar, ips, snips
from engagement.privacidad import AlmacenEmocional
from engagement.recompensa import (RECOMPENSA_V1, RECOMPENSA_V2, FuncionRecompensa, ObservacionRecompensa,
                                   RegistroRecompensas, VersionDuplicada)
from engagement.servicio import PoliticaNoPermitida, ServicioEngagement

RAIZ = pathlib.Path(__file__).resolve().parents[1]


# --- recompensa ----------------------------------------------------------------
def test_recompensa_v1_reproduce_la_formula_del_documento():
    o = ObservacionRecompensa(retorno_valioso_7d=1, retorno_valioso_30d=1, satisfaccion=5, acciones_utiles=0,
                              arousal_pre=0.4, arousal_post=0.6)
    assert RECOMPENSA_V1(o) == pytest.approx(0.30 + 0.15 + 0.25 - 0.10 * 0.2)


def test_v2_premia_desarrollo_y_castiga_subir_arousal():
    base = ObservacionRecompensa(satisfaccion=4, acciones_utiles=2)
    crece = ObservacionRecompensa(satisfaccion=4, acciones_utiles=2, avance_desarrollo=0.3)
    agita = ObservacionRecompensa(satisfaccion=4, acciones_utiles=2, arousal_pre=0.3, arousal_post=0.8)
    assert RECOMPENSA_V2(crece) > RECOMPENSA_V2(base) > RECOMPENSA_V2(agita)


def test_registro_exige_revision_y_no_sobrescribe():
    r = RegistroRecompensas()
    with pytest.raises(ValueError):
        r.registrar(RECOMPENSA_V2, revisado_por=" ")
    h = r.registrar(RECOMPENSA_V2, "comité de ética")
    assert h == RECOMPENSA_V2.huella() and len(h) == 12
    with pytest.raises(VersionDuplicada):
        r.registrar(FuncionRecompensa("2.0-horizonte", 0.9, 0, 0, 0, 0, 0), "alguien")
    assert r.auditoria()[0]["revisado_por"] == "comité de ética"


# --- evaluación off-policy ---------------------------------------------------
def test_propensiones_de_exploracion():
    rng = np.random.default_rng(0)
    orden = ["a", "b", "c"]
    _, props = explorar(orden, orden + ["d"], 0.0, rng)
    assert props == [1.0, 1.0, 1.0]
    _, props = explorar(orden, orden + ["d"], 0.2, rng)
    assert all(0 < p <= 1 for p in props)


def test_ips_snips_dr_recuperan_el_valor_de_la_politica_objetivo():
    rng = np.random.default_rng(1)
    n, acciones = 20000, 4
    media = np.array([0.2, 0.5, 0.3, 0.8])
    a = rng.integers(acciones, size=n)                 # logging uniforme
    r = rng.binomial(1, media[a]).astype(float)
    p_log = np.full(n, 1 / acciones)
    p_obj = (a == 3).astype(float)                     # objetivo: siempre la acción 3
    assert ips(r, p_log, p_obj) == pytest.approx(0.8, abs=0.03)
    assert snips(r, p_log, p_obj) == pytest.approx(0.8, abs=0.03)
    q_modelo = media + np.array([0.1, -0.1, 0.05, -0.05])  # modelo de recompensa sesgado
    dr = doubly_robust(r, p_log, p_obj, q_modelo[a], np.full(n, q_modelo[3]))
    assert dr == pytest.approx(0.8, abs=0.03)              # DR corrige el sesgo del modelo


# --- límites -------------------------------------------------------------------
def test_cada_limite_pausa_el_experimento():
    g = Guardrails()
    assert g.evaluar(MetricasVentana(sesiones=100, reportes=1)) == [] and not g.pausado
    alertas = g.evaluar(MetricasVentana(
        sesiones=100, reportes=5, arousal_post=[0.9] * 30 + [0.2] * 70,
        objetivos_antipatia=["vecinos que no cooperan"] * 15 + ["organismo"] * 10,
        satisfaccion_por_segmento={"norte": 0.6}, satisfaccion_control_por_segmento={"norte": 0.75}))
    assert {a.limite for a in alertas} == {"reportes_por_sesion", "arousal_sostenido",
                                          "concentracion_antipatia", "caida_satisfaccion"}
    assert g.pausado


# --- brújula de horizonte -------------------------------------------------------
def _panel(pendiente, ruido=0.02, semanas=12, n=300, base=0.3):
    rng = np.random.default_rng(3)
    t = np.arange(semanas)[:, None]
    return base + pendiente * t + rng.normal(0, ruido, (semanas, n))


def test_rumbo_lee_direccion_respecto_al_sentido():
    sube = Indicador("x", "x", "H3", +1, "tendencia", 1.0)
    baja = Indicador("x", "x", "H3", -1, "tendencia", 0.0)
    assert rumbo(sube, _panel(0.02)).direccion == "acercándose"
    assert rumbo(baja, _panel(0.02)).direccion == "alejándose"
    plano = np.tile(np.random.default_rng(4).normal(0.5, 0.2, 40), (12, 1))  # cada persona igual cada semana
    assert rumbo(sube, plano).direccion == "sin rumbo claro"
    piso = Indicador("x", "x", "H3", -1, "tendencia", 0.0, piso=0.0)
    assert rumbo(piso, np.zeros((12, 50))).direccion == "sostenido en el horizonte"
    r = rumbo(sube, _panel(0.02))
    assert r.brecha == pytest.approx(1.0 - r.valor_reciente)


def test_brujula_cubre_los_tres_horizontes():
    paneles = {ind.clave: _panel(0.0) for ind in INDICADORES}
    horizontes = {r.indicador.horizonte for r in brujula(paneles, n_boot=50)}
    assert horizontes == {"H1 · Alivio", "H2 · Resolución", "H3 · Desarrollo"}


# --- evaluación del detector ---------------------------------------------------
def test_metricas_del_detector():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    senal = (y * 2 - 1) * 0.5 + rng.normal(0, 1, y.size)    # logit calibrado = senal
    logits = 2.5 * senal                                     # sobreconfiado a propósito
    assert ajustar_temperatura(logits, y) == pytest.approx(2.5, abs=0.3)
    assert ece(1 / (1 + np.exp(-logits)), y) >= 0
    assert kappa_cohen([1, 0, 1, 1], [1, 0, 1, 1]) == 1.0
    grupos = np.where(rng.random(y.size) < 0.5, "norte", "sur")
    res = por_grupo(y, 1 / (1 + np.exp(-logits)), grupos)
    assert {"norte", "sur", "_brecha_tasa_positivos"} <= set(res)


# --- servicio, privacidad y aislamiento -----------------------------------------
class Reloj:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def test_politica_b_no_se_puede_servir():
    for nombre in ("B", "MAXIMIZA", "b"):
        with pytest.raises(PoliticaNoPermitida):
            ServicioEngagement(politica=nombre)


def test_sin_consentimiento_no_hay_inferencia_emocional():
    s = ServicioEngagement(k=5)
    r = s.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
    assert r.emocion is None and r.necesidades == [] and not r.consentimiento
    assert len(s.almacen) == 0
    assert "rumor-envenenada" not in [e.candidato_id for e in r.elementos]


def test_feed_de_rosa_con_consentimiento_y_log():
    s = ServicioEngagement(k=5)
    s.otorgar("rosa")
    r = s.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
    assert r.necesidades == [Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO]
    assert [e.candidato_id for e in r.elementos][:3] == ["guia-reclamo", "hilo-pipa", "nota-cloro"]
    assert len(s.log) == 5 and all(i.propension == 1.0 for i in s.log)
    assert all(i.usuario != "rosa" for i in s.log)          # sólo seudónimos
    assert r.huella_recompensa == s.recompensa.huella()


def test_exploracion_nunca_abre_la_puerta_a_contenido_dañino():
    s = ServicioEngagement(k=5, exploracion=0.5, semilla=3)
    s.otorgar("rosa")
    for _ in range(50):
        r = s.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
        ids = {e.candidato_id for e in r.elementos}
        assert not ids & {"rumor-envenenada", "post-aprovechados"}
    assert any(i.propension < 1.0 for i in s.log)


def test_revocar_borra_y_el_ttl_expira():
    reloj = Reloj()
    s = ServicioEngagement(reloj=reloj)
    s.otorgar("rosa")
    s.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
    assert len(s.almacen) == 1
    reloj.t += 24 * 3600 + 1
    assert s.almacen.purgar_expirados() == 1
    s.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
    s.revocar("rosa")
    assert len(s.almacen) == 0 and not s.perfiles


def test_accion_util_mueve_la_escalera():
    s = ServicioEngagement()
    s.otorgar("rosa")
    guia = candidatos_rosa()[0]
    assert s.registrar_accion("rosa", guia, util=True) > 0
    assert s.perfil("rosa").nivel(Necesidad.ACCION) > 0


def test_el_paquete_de_produccion_no_importa_el_simulador():
    import importlib.util

    modulos = "engagement.servicio" + (", engagement.api" if importlib.util.find_spec("fastapi") else "")
    codigo = f"import sys, {modulos}; print(any(m.startswith('simulador') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
    for f in (RAIZ / "engagement").rglob("*.py"):
        assert "import simulador" not in f.read_text() and "from simulador" not in f.read_text()
