"""Escalera de desarrollo: satisfacer una necesidad de forma que la persona crezca.

Cada necesidad tiene cuatro peldaños. No hay un peldaño que alcanzar: el
sistema ofrece contenido en la zona próxima (un poco más allá de donde está
la persona) y observa hacia dónde se mueve. Cuando la emoción es muy intensa
la zona baja: en plena angustia primero se resuelve, después se enseña.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .esquemas import Necesidad

PELDANOS: dict[Necesidad, list[str]] = {
    Necesidad.ACCION: [
        "Lo resolvemos contigo por delante",
        "Lo resuelves acompañada",
        "Lo resuelves por tu cuenta",
        "Ayudas a otros a resolverlo",
    ],
    Necesidad.CERTEZA: [
        "Respuesta verificada",
        "Aprendes a verificar",
        "Criterio propio ante rumores",
        "Compartes verificación con otros",
    ],
    Necesidad.CONTACTO: [
        "Conocer la otra perspectiva",
        "Historias del otro lado",
        "Diálogo directo",
        "Acuerdos en común",
    ],
}

NIVEL_MAX = 3.0


def zona_proxima(nivel_persona: float, intensidad: float = 0.0) -> float:
    return max(0.0, nivel_persona + 0.5 - max(0.0, intensidad - 0.7))


def ajuste_desarrollo(nivel_contenido: float, nivel_persona: float, intensidad: float = 0.0,
                      ancho: float = 0.75) -> float:
    """1.0 cuando el contenido cae en la zona próxima; decae al alejarse."""
    z = zona_proxima(nivel_persona, intensidad)
    return math.exp(-((nivel_contenido - z) ** 2) / (2 * ancho ** 2))


@dataclass
class PerfilDesarrollo:
    niveles: dict[Necesidad, float] = field(
        default_factory=lambda: {Necesidad.ACCION: 0.0, Necesidad.CERTEZA: 0.0, Necesidad.CONTACTO: 0.0}
    )

    def nivel(self, nec: Necesidad) -> float:
        return float(self.niveles.get(nec, 0.0))

    def peldano(self, nec: Necesidad) -> str:
        if nec not in PELDANOS:
            return ""
        return PELDANOS[nec][min(3, int(self.nivel(nec)))]

    def avanzar(self, nec: Necesidad, nivel_contenido: int, accion_util: bool, tasa: float = 0.15) -> float:
        """Se aprende en la zona próxima. Una acción útil con contenido muy por debajo del peldaño
        actual resuelve pero no desarrolla (crea dependencia); muy por encima, abruma. El avance
        se frena al acercarse al último peldaño: el horizonte no se alcanza, se camina hacia él."""
        if not accion_util or nec not in self.niveles:
            return 0.0
        n = self.niveles[nec]
        efecto = ajuste_desarrollo(nivel_contenido, n)
        delta = tasa * efecto * (1.0 - n / NIVEL_MAX)
        self.niveles[nec] = min(NIVEL_MAX, n + delta)
        return delta

    def autonomia(self) -> float:
        """Nivel medio normalizado a [0, 1]."""
        return sum(self.niveles.values()) / (NIVEL_MAX * len(self.niveles))
