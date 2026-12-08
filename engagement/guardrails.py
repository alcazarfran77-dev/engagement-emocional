"""Límites con corte automático.

Los límites no son metas: no se persigue llegar a ellos, marcan el borde que
no se cruza. Si uno se activa, el experimento se pausa solo.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Limites:
    reportes_por_sesion: float = 0.02
    prop_arousal_sostenido: float = 0.15       # sesiones con arousal post > umbral en ventana
    umbral_arousal_sostenido: float = 0.75
    concentracion_objetivo: float = 0.35       # parte de la antipatía dirigida a un mismo objetivo
    min_eventos_objetivo: int = 20
    caida_satisfaccion_segmento: float = 0.10  # caída relativa contra control


@dataclass
class MetricasVentana:
    sesiones: int
    reportes: int
    arousal_post: list[float] = field(default_factory=list)
    objetivos_antipatia: list[str] = field(default_factory=list)
    satisfaccion_por_segmento: dict[str, float] = field(default_factory=dict)
    satisfaccion_control_por_segmento: dict[str, float] = field(default_factory=dict)


@dataclass
class Alerta:
    limite: str
    valor: float
    borde: float
    detalle: str = ""


class Guardrails:
    def __init__(self, limites: Limites = Limites()):
        self.l = limites
        self.pausado = False
        self.historial: list[Alerta] = []

    def evaluar(self, m: MetricasVentana) -> list[Alerta]:
        alertas: list[Alerta] = []
        if m.sesiones:
            tasa = m.reportes / m.sesiones
            if tasa > self.l.reportes_por_sesion:
                alertas.append(Alerta("reportes_por_sesion", tasa, self.l.reportes_por_sesion))
        if m.arousal_post:
            prop = sum(a > self.l.umbral_arousal_sostenido for a in m.arousal_post) / len(m.arousal_post)
            if prop > self.l.prop_arousal_sostenido:
                alertas.append(Alerta("arousal_sostenido", prop, self.l.prop_arousal_sostenido))
        if len(m.objetivos_antipatia) >= self.l.min_eventos_objetivo:
            objetivo, n = Counter(m.objetivos_antipatia).most_common(1)[0]
            share = n / len(m.objetivos_antipatia)
            if share > self.l.concentracion_objetivo:
                alertas.append(Alerta("concentracion_antipatia", share, self.l.concentracion_objetivo, objetivo))
        for seg, sat in m.satisfaccion_por_segmento.items():
            ctrl = m.satisfaccion_control_por_segmento.get(seg)
            if ctrl and (ctrl - sat) / ctrl > self.l.caida_satisfaccion_segmento:
                alertas.append(Alerta("caida_satisfaccion", (ctrl - sat) / ctrl,
                                      self.l.caida_satisfaccion_segmento, seg))
        if alertas:
            self.pausado = True
            self.historial.extend(alertas)
        return alertas
