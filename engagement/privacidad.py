"""Consentimiento, seudónimos y almacenamiento emocional con TTL de 24 horas."""
from __future__ import annotations

import hashlib
import time
from typing import Callable

from .esquemas import Emocion

TTL_EMOCION_S = 24 * 3600


def seudonimo(usuario_id: str, sal: str) -> str:
    return hashlib.sha256(f"{sal}:{usuario_id}".encode()).hexdigest()[:16]


class RegistroConsentimiento:
    """Opt-in explícito. Revocar no penaliza: la persona sigue recibiendo un feed normal."""

    def __init__(self):
        self._opt_in: set[str] = set()

    def otorgar(self, uid: str) -> None:
        self._opt_in.add(uid)

    def revocar(self, uid: str) -> None:
        self._opt_in.discard(uid)

    def tiene(self, uid: str) -> bool:
        return uid in self._opt_in


class AlmacenEmocional:
    def __init__(self, ttl_s: float = TTL_EMOCION_S, reloj: Callable[[], float] = time.time):
        self.ttl, self.reloj = ttl_s, reloj
        self._datos: dict[str, tuple[float, Emocion]] = {}

    def guardar(self, clave: str, e: Emocion) -> None:
        self._datos[clave] = (self.reloj(), e)

    def obtener(self, clave: str) -> Emocion | None:
        x = self._datos.get(clave)
        if x is None:
            return None
        if self.reloj() - x[0] > self.ttl:
            del self._datos[clave]
            return None
        return x[1]

    def olvidar(self, clave: str) -> None:
        self._datos.pop(clave, None)

    def purgar_expirados(self) -> int:
        ahora = self.reloj()
        viejos = [k for k, (t, _) in self._datos.items() if ahora - t > self.ttl]
        for k in viejos:
            del self._datos[k]
        return len(viejos)

    def __len__(self) -> int:
        return len(self._datos)
