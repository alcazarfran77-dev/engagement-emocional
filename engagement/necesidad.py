"""De la emoción a lo que la persona necesita.

Furia -> Acción, Miedo -> Certeza, Antipatía -> Contacto.
Se devuelven las necesidades ordenadas: la primera guía el ranking, la
segunda tiene un lugar reservado y la tercera recibe un elemento si hay
espacio.
"""
from __future__ import annotations

from .esquemas import EMOCIONES, MAPA_NECESIDAD, Emocion, Necesidad


def necesidades(e: Emocion, umbral: float = 0.5, conf_min: float = 0.6, n: int = 3) -> list[Necesidad]:
    if e.confianza < conf_min:
        return []  # por debajo de la confianza mínima, el sistema actúa como si no detectara nada
    ordenadas = sorted(EMOCIONES, key=lambda k: getattr(e, k), reverse=True)
    return [MAPA_NECESIDAD[k] for k in ordenadas if getattr(e, k) >= umbral][:n]


def intensidad_de(e: Emocion, nec: Necesidad) -> float:
    for k, v in MAPA_NECESIDAD.items():
        if v == nec:
            return float(getattr(e, k))
    return 0.0
