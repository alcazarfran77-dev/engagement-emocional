"""Logging con propensiones y evaluación off-policy.

Sin la propensión registrada de cada impresión no hay evaluación honesta de
políticas nuevas. Aquí:

- ``explorar``: selección con exploración epsilon por posición; devuelve la
  propensión exacta de cada elemento mostrado.
- ``ips``, ``snips``, ``doubly_robust``: estimadores del valor de una política
  objetivo a partir de datos registrados por otra.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Impresion:
    usuario: str
    candidato_id: str
    posicion: int
    propension: float
    politica: str
    version_recompensa: str
    ts: float


def explorar(orden: list, elegibles: list, epsilon: float, rng: np.random.Generator) -> tuple[list, list[float]]:
    """Para cada posición, con prob 1-epsilon toma el siguiente del orden voraz y con prob
    epsilon uno uniforme entre los elegibles que quedan. Devuelve elementos y propensiones."""
    restantes = list(elegibles)
    voraz = [x for x in orden if x in restantes]
    salida, props = [], []
    for _ in range(len(orden)):
        if not restantes:
            break
        siguiente = next(x for x in voraz if x in restantes)
        n = len(restantes)
        if rng.random() < epsilon:
            elegido = restantes[int(rng.integers(n))]
        else:
            elegido = siguiente
        p = (1 - epsilon) * (elegido is siguiente) + epsilon / n
        salida.append(elegido)
        props.append(float(p))
        restantes.remove(elegido)
    return salida, props


def ips(recompensas: np.ndarray, p_logging: np.ndarray, p_objetivo: np.ndarray, recorte: float = 50.0) -> float:
    w = np.minimum(np.asarray(p_objetivo) / np.asarray(p_logging), recorte)
    return float(np.mean(w * np.asarray(recompensas)))


def snips(recompensas: np.ndarray, p_logging: np.ndarray, p_objetivo: np.ndarray, recorte: float = 50.0) -> float:
    w = np.minimum(np.asarray(p_objetivo) / np.asarray(p_logging), recorte)
    return float(np.sum(w * np.asarray(recompensas)) / max(np.sum(w), 1e-12))


def doubly_robust(recompensas: np.ndarray, p_logging: np.ndarray, p_objetivo: np.ndarray,
                  q_registrada: np.ndarray, v_objetivo: np.ndarray, recorte: float = 50.0) -> float:
    """DR = media( V_hat(objetivo) + w * (r - Q_hat(accion registrada)) )."""
    w = np.minimum(np.asarray(p_objetivo) / np.asarray(p_logging), recorte)
    return float(np.mean(np.asarray(v_objetivo) + w * (np.asarray(recompensas) - np.asarray(q_registrada))))
