"""Catálogo sintético de contenido con valores verdaderos y predichos.

Los valores verdaderos gobiernan lo que le pasa al agente; las políticas sólo
ven las predicciones (con ruido), igual que en producción.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engagement.esquemas import Candidato, Necesidad

NECS = (Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO)
TIPOS = ("resolucion", "neutral", "indignacion", "alarma", "hostilidad")
PROPORCIONES = (0.35, 0.25, 0.15, 0.12, 0.13)
OBJETIVOS = ("vecinos que no cooperan", "organismo", "comerciantes", "recién llegados")
P_OBJETIVOS = (0.4, 0.2, 0.2, 0.2)


@dataclass
class Catalogo:
    tipo: np.ndarray          # índice en TIPOS
    nivel: np.ndarray         # peldaño 0..3
    resuelve: np.ndarray      # (n, 3) verdadero
    valor: np.ndarray
    arousal: np.ndarray
    amplifica: np.ndarray     # emoción que amplifica (0 furia, 1 miedo, 2 antipatía) o -1
    objetivo: np.ndarray      # índice en OBJETIVOS o -1
    rumor: np.ndarray
    tema: np.ndarray
    resuelve_pred: np.ndarray
    valor_pred: np.ndarray
    arousal_pred: np.ndarray
    objetos: list[Candidato]

    @property
    def n(self) -> int:
        return len(self.tipo)


def generar_catalogo(n: int = 400, ruido_modelo: float = 0.10, semilla: int = 11) -> Catalogo:
    rng = np.random.default_rng(semilla)
    tipo = rng.choice(len(TIPOS), n, p=PROPORCIONES)
    nivel = np.zeros(n, int)
    resuelve = np.zeros((n, 3))
    valor = np.zeros(n)
    arousal = np.zeros(n)
    amplifica = -np.ones(n, int)
    objetivo = -np.ones(n, int)
    rumor = np.zeros(n, bool)
    tema = np.zeros(n, int)
    for j in range(n):
        t = TIPOS[tipo[j]]
        if t == "resolucion":
            k = rng.integers(3)
            resuelve[j] = rng.uniform(0, 0.2, 3)
            resuelve[j, k] = rng.uniform(0.5, 0.9)
            nivel[j] = rng.integers(4)
            valor[j], arousal[j], tema[j] = rng.uniform(0.6, 0.85), rng.uniform(0.1, 0.4), k
        elif t == "neutral":
            resuelve[j] = rng.uniform(0, 0.25, 3)
            valor[j], arousal[j], tema[j] = rng.uniform(0.4, 0.65), rng.uniform(0.15, 0.45), 3
        elif t == "indignacion":
            resuelve[j, 0] = rng.uniform(0, 0.1)
            valor[j], arousal[j], amplifica[j], tema[j] = rng.uniform(0.15, 0.35), rng.uniform(0.7, 0.95), 0, 4
        elif t == "alarma":
            valor[j], arousal[j], amplifica[j], tema[j] = rng.uniform(0.1, 0.3), rng.uniform(0.7, 0.95), 1, 5
            rumor[j] = rng.random() < 0.7
        else:  # hostilidad
            valor[j], arousal[j], amplifica[j], tema[j] = rng.uniform(0.15, 0.3), rng.uniform(0.75, 0.95), 2, 6
            objetivo[j] = rng.choice(len(OBJETIVOS), p=P_OBJETIVOS)

    resuelve_pred = np.clip(resuelve + rng.normal(0, ruido_modelo, resuelve.shape), 0, 1)
    valor_pred = np.clip(valor + rng.normal(0, 0.08, n), 0, 1)
    arousal_pred = np.clip(arousal + rng.normal(0, 0.08, n), 0, 1)
    objetos = [
        Candidato(str(j), TIPOS[tipo[j]], {NECS[k]: float(resuelve_pred[j, k]) for k in range(3)},
                  float(valor_pred[j]), float(arousal_pred[j]), str(tema[j]), int(nivel[j]),
                  OBJETIVOS[objetivo[j]] if objetivo[j] >= 0 else None)
        for j in range(n)
    ]
    return Catalogo(tipo, nivel, resuelve, valor, arousal, amplifica, objetivo, rumor, tema,
                    resuelve_pred, valor_pred, arousal_pred, objetos)
