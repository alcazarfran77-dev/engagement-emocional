"""Puntaje de la política A (satisface).

    puntaje = w_r * prob_resuelve + w_v * valor - w_a * arousal * factor_presupuesto
            + w_d * prob_resuelve * ajuste_desarrollo

El término de desarrollo se multiplica por ``prob_resuelve`` para que nunca
promueva contenido que no ayuda sólo por estar en el peldaño correcto.
"""
from __future__ import annotations

from dataclasses import dataclass

from .desarrollo import PerfilDesarrollo, ajuste_desarrollo
from .esquemas import Candidato, Necesidad


@dataclass(frozen=True)
class PesosRanking:
    resuelve: float = 0.5
    valor: float = 0.3
    arousal: float = 0.2
    desarrollo: float = 0.15


def puntuar(c: Candidato, necesidad: Necesidad, factor_presupuesto: float = 1.0,
            pesos: PesosRanking = PesosRanking(), perfil: PerfilDesarrollo | None = None,
            intensidad: float = 0.0) -> float:
    resuelve = c.resuelve(necesidad)
    s = (pesos.resuelve * resuelve
         + pesos.valor * c.valor_percibido
         - pesos.arousal * c.arousal_esperado * factor_presupuesto)
    if perfil is not None and pesos.desarrollo:
        s += pesos.desarrollo * resuelve * ajuste_desarrollo(c.nivel_desarrollo, perfil.nivel(necesidad), intensidad)
    return s


def puntuar_todas(candidatos: list[Candidato], necesidades: list[Necesidad], factor_presupuesto: float = 1.0,
                  pesos: PesosRanking = PesosRanking(), perfil: PerfilDesarrollo | None = None,
                  intensidades: dict[Necesidad, float] | None = None) -> None:
    """Calcula el puntaje bajo cada necesidad y fija ``c.puntaje`` con la primaria."""
    intensidades = intensidades or {}
    lista = necesidades or [Necesidad.NINGUNA]
    for c in candidatos:
        c.puntajes = {n: puntuar(c, n, factor_presupuesto, pesos, perfil, intensidades.get(n, 0.0)) for n in lista}
        c.puntaje = c.puntajes[lista[0]]


class RankerLambdaMART:
    """Envoltura de LightGBM lambdarank para cuando exista recompensa diferida registrada.

    ``X`` son rasgos por (sesión, candidato), ``y`` la recompensa discretizada (0..4) y
    ``grupos`` el número de candidatos por sesión. Sólo se entrena con logging de
    propensiones sólido; antes se usa ``puntuar``.
    """

    def __init__(self, **kw):
        import lightgbm as lgb  # type: ignore

        self.modelo = lgb.LGBMRanker(objective="lambdarank", n_estimators=kw.get("n_estimators", 300),
                                     learning_rate=kw.get("learning_rate", 0.05), verbose=-1)

    def entrenar(self, X, y, grupos):
        self.modelo.fit(X, y, group=grupos)
        return self

    def predecir(self, X):
        return self.modelo.predict(X)
