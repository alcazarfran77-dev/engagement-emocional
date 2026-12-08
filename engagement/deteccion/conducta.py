"""Arousal conductual a partir de una ventana de 5 minutos.

Arranca con una regresión logística de pesos iniciales razonables. Cuando
haya etiquetas (encuesta posterior o anotación), ``entrenar`` ajusta un
LightGBM si está instalado y, si no, una logística con numpy.
"""
from __future__ import annotations

import math

import numpy as np

from ..esquemas import SenalesConducta


def vector(s: SenalesConducta) -> np.ndarray:
    """Normaliza las señales a [0, 1]."""
    return np.array([
        1.0 - min(s.latencia_respuesta_s / 60.0, 1.0),   # rapidez de respuesta
        min(s.prop_mayusculas / 0.3, 1.0),
        min(s.puntuacion_repetida / 3.0, 1.0),
        min(s.borrados_antes_publicar / 4.0, 1.0),
        min(s.relecturas / 5.0, 1.0),
        min(s.scroll_ida_vuelta / 8.0, 1.0),
    ])


NOMBRES = ["rapidez", "mayusculas", "puntuacion", "borrados", "relecturas", "scroll"]


class ModeloConducta:
    def __init__(self):
        self.sesgo = -2.0
        self.pesos = np.array([1.5, 1.2, 1.0, 1.2, 0.8, 0.8])
        self._lgbm = None

    def arousal(self, s: SenalesConducta) -> float:
        x = vector(s)
        if self._lgbm is not None:
            return float(self._lgbm.predict_proba(x.reshape(1, -1))[0, 1])
        z = self.sesgo + float(self.pesos @ x)
        return 1.0 / (1.0 + math.exp(-z))

    def entrenar(self, senales: list[SenalesConducta], y: np.ndarray, usar_lightgbm: bool = True,
                 iteraciones: int = 2000, lr: float = 0.1) -> "ModeloConducta":
        X = np.stack([vector(s) for s in senales])
        y = np.asarray(y, dtype=float)
        if usar_lightgbm:
            try:
                import lightgbm as lgb  # type: ignore

                self._lgbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                                min_child_samples=20, verbose=-1).fit(X, (y > 0.5).astype(int))
                return self
            except ImportError:
                pass
        w, b = self.pesos.copy(), self.sesgo
        for _ in range(iteraciones):
            p = 1 / (1 + np.exp(-(X @ w + b)))
            g = p - y
            w -= lr * (X.T @ g / len(y) + 1e-3 * w)
            b -= lr * g.mean()
        self.pesos, self.sesgo = w, b
        return self
