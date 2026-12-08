"""Fusión de texto, conducta y contexto del hilo.

Por emoción k:  intensidad_k = sigma(a_k * logit(p_texto_k) + b_k * (arousal - 0.5)
                                     + c_k * (hilo_k - 0.5) + sesgo_k)

La confianza combina la del texto con el acuerdo entre texto y conducta:
si el texto grita furia y la conducta está en calma, el sistema duda más.
"""
from __future__ import annotations

import math

import numpy as np

from ..esquemas import EMOCIONES, Emocion
from .texto import ResultadoTexto


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigma(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class Fusion:
    def __init__(self, a: float = 1.0, b: float = 0.8, c: float = 0.5, conf_max: float = 0.95):
        self.params = {k: np.array([a, b, c, 0.0]) for k in EMOCIONES}
        self.conf_max = conf_max

    @staticmethod
    def _x(p_texto: float, arousal: float, hilo: float | None) -> np.ndarray:
        return np.array([_logit(p_texto), arousal - 0.5, (hilo if hilo is not None else 0.5) - 0.5, 1.0])

    def fusionar(self, rt: ResultadoTexto, arousal: float, hilo: dict[str, float] | None = None) -> Emocion:
        hilo = hilo or {}
        valores = {}
        for k in EMOCIONES:
            z = float(self.params[k] @ self._x(rt.probs[k], arousal, hilo.get(k)))
            valores[k] = _sigma(z)
        acuerdo = 1.0 - abs(max(rt.probs.values()) - arousal)
        confianza = min(self.conf_max, rt.confianza * (0.85 + 0.3 * acuerdo))
        return Emocion(confianza=confianza, objetivos=list(rt.objetivos), arousal_conductual=arousal, **valores)

    def ajustar(self, p_texto: np.ndarray, arousal: np.ndarray, hilo: np.ndarray, y: np.ndarray,
                iteraciones: int = 3000, lr: float = 0.05) -> "Fusion":
        """Ajusta una logística por emoción. Matrices de forma (n, 3) en el orden de EMOCIONES;
        ``arousal`` es (n,). ``y`` son etiquetas humanas en [0, 1]."""
        for j, k in enumerate(EMOCIONES):
            X = np.stack([self._x(p_texto[i, j], arousal[i], hilo[i, j]) for i in range(len(y))])
            w = self.params[k].copy()
            for _ in range(iteraciones):
                p = 1 / (1 + np.exp(-(X @ w)))
                w -= lr * (X.T @ (p - y[:, j]) / len(y) + 1e-3 * np.r_[w[:3], 0.0])
            self.params[k] = w
        return self
