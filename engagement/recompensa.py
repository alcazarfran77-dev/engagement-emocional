"""Función de recompensa versionada y auditada.

Toda la ética del sistema vive aquí: el detector es el mismo para cualquier
política, lo que cambia es qué se recompensa. Por eso cada versión tiene una
huella (hash de sus pesos), se registra con quién la revisó y no se puede
sobrescribir.

v2 ("horizonte") cambia el retorno bruto por **retorno valioso**: volver
porque hay una necesidad nueva o para ayudar a alguien, no volver al mismo
malestar sin resolver. Y agrega **desarrollo**: el avance de la persona en la
escalera. Con esta recompensa, una persona que ya no necesita la app para el
mismo problema no es una pérdida.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass


@dataclass
class ObservacionRecompensa:
    retorno_valioso_7d: float = 0.0     # fracción de días con retorno valioso (0..1)
    retorno_valioso_30d: float = 0.0
    satisfaccion: float = 3.0           # microencuesta 1..5
    acciones_utiles: int = 0
    avance_desarrollo: float = 0.0      # cambio de nivel en la escalera (0..3)
    arousal_pre: float = 0.0
    arousal_post: float = 0.0
    reportes: int = 0
    bloqueos: int = 0
    silenciados: int = 0


@dataclass(frozen=True)
class FuncionRecompensa:
    version: str
    w_retorno_30: float
    w_retorno_7: float
    w_satisfaccion: float
    w_acciones: float
    w_desarrollo: float
    w_arousal: float
    w_reporte: float = 0.3
    w_bloqueo: float = 0.2
    w_silenciado: float = 0.1

    def huella(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

    def __call__(self, o: ObservacionRecompensa) -> float:
        sat = (min(max(o.satisfaccion, 1.0), 5.0) - 1.0) / 4.0
        acciones = 1.0 - math.exp(-o.acciones_utiles / 2.0)
        desarrollo = max(0.0, o.avance_desarrollo) / 0.5  # 0.5 peldaños ya es mucho en un mes
        penal = self.w_reporte * o.reportes + self.w_bloqueo * o.bloqueos + self.w_silenciado * o.silenciados
        return (self.w_retorno_30 * o.retorno_valioso_30d
                + self.w_retorno_7 * o.retorno_valioso_7d
                + self.w_satisfaccion * sat
                + self.w_acciones * acciones
                + self.w_desarrollo * min(1.0, desarrollo)
                - self.w_arousal * max(0.0, o.arousal_post - o.arousal_pre)
                - penal)


RECOMPENSA_V1 = FuncionRecompensa("1.0", 0.30, 0.15, 0.25, 0.20, 0.0, 0.10)
RECOMPENSA_V2 = FuncionRecompensa("2.0-horizonte", 0.25, 0.10, 0.20, 0.20, 0.15, 0.10)


class VersionDuplicada(Exception):
    pass


class RegistroRecompensas:
    def __init__(self):
        self._versiones: dict[str, tuple[FuncionRecompensa, str]] = {}

    def registrar(self, f: FuncionRecompensa, revisado_por: str) -> str:
        if not revisado_por or not revisado_por.strip():
            raise ValueError("Toda versión de la recompensa requiere revisión nombrada.")
        if f.version in self._versiones and self._versiones[f.version][0].huella() != f.huella():
            raise VersionDuplicada(f"La versión {f.version} ya existe con otros pesos; crea una versión nueva.")
        self._versiones[f.version] = (f, revisado_por)
        return f.huella()

    def obtener(self, version: str) -> FuncionRecompensa:
        return self._versiones[version][0]

    def auditoria(self) -> list[dict]:
        return [{"version": v, "huella": f.huella(), "revisado_por": r, "pesos": asdict(f)}
                for v, (f, r) in self._versiones.items()]
