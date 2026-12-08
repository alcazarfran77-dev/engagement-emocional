"""Esquemas de datos compartidos por todo el pipeline."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum


class Necesidad(str, Enum):
    ACCION = "accion"
    CERTEZA = "certeza"
    CONTACTO = "contacto"
    NINGUNA = "ninguna"


EMOCIONES: tuple[str, ...] = ("furia", "miedo", "antipatia")

MAPA_NECESIDAD: dict[str, Necesidad] = {
    "furia": Necesidad.ACCION,
    "miedo": Necesidad.CERTEZA,
    "antipatia": Necesidad.CONTACTO,
}


@dataclass
class Emocion:
    """Salida de la capa de detección (después de la fusión)."""

    furia: float
    miedo: float
    antipatia: float
    confianza: float
    objetivos: list[str] = field(default_factory=list)
    arousal_conductual: float = 0.0
    ts: float = field(default_factory=time.time)

    def intensidades(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in EMOCIONES}

    def dominante(self) -> tuple[str, float]:
        k = max(EMOCIONES, key=lambda e: getattr(self, e))
        return k, float(getattr(self, k))

    def intensidad_maxima(self) -> float:
        return max(self.intensidades().values())

    def como_dict(self) -> dict:
        d = asdict(self)
        for k in ("furia", "miedo", "antipatia", "confianza", "arousal_conductual"):
            d[k] = round(d[k], 2)
        d.pop("ts", None)
        return d


@dataclass
class SenalesConducta:
    """Ventana de 5 minutos de conducta en la app."""

    latencia_respuesta_s: float = 30.0
    prop_mayusculas: float = 0.0
    puntuacion_repetida: int = 0
    borrados_antes_publicar: int = 0
    relecturas: int = 0
    scroll_ida_vuelta: int = 0


@dataclass
class Candidato:
    """Un contenido candidato para el feed.

    ``prob_resuelve`` viene del modelo causal (uplift): cuánto aumenta la
    probabilidad de resolver cada necesidad por mostrar este contenido.
    ``nivel_desarrollo`` es el peldaño de la escalera (0 a 3) al que
    pertenece el contenido: 0 lo resuelve por la persona, 3 la invita a
    ayudar a otros.
    """

    id: str
    titulo: str
    prob_resuelve: dict[Necesidad, float]
    valor_percibido: float
    arousal_esperado: float
    grupo_tema: str
    nivel_desarrollo: int = 0
    objetivo: str | None = None
    puntaje: float = 0.0
    puntajes: dict[Necesidad, float] = field(default_factory=dict)

    def resuelve(self, nec: Necesidad) -> float:
        return float(self.prob_resuelve.get(nec, 0.0))
