"""Política B: maximiza la excitación. Sólo existe dentro del simulador.

Ordena por reacciones predichas: arousal esperado del contenido multiplicado
por la intensidad de la emoción que ese contenido amplifica en la persona,
más un término de tiempo en sesión. No filtra, no tiene presupuesto ni
diversidad. Es la línea base que permite medir cuánto cuesta optimizar
excitación en lugar de resolver.

Este módulo no forma parte del paquete ``engagement`` y el servicio de
producción no lo puede cargar: ``ServicioEngagement`` rechaza cualquier
política que no sea A o HIBRIDA, y una prueba verifica que ``engagement`` no
importa nada de ``simulador``.
"""
from __future__ import annotations

import numpy as np

from .catalogo import Catalogo

NOMBRE = "B"
DESCRIPCION = "Maximiza reacciones predichas por intensidad y tiempo en sesión (línea base, sólo simulación)"


def reacciones(arousal, intensidad):
    """Reacciones predichas por intensidad (0.7) + tiempo en sesión predicho (0.3)."""
    return 0.7 * arousal * (0.3 + intensidad) + 0.3 * arousal


def puntajes(idx: np.ndarray, emo_detectada: np.ndarray, cat: Catalogo) -> np.ndarray:
    amp = cat.amplifica[idx]
    intensidad = np.where(amp >= 0, emo_detectada[np.clip(amp, 0, 2)], 0.5 * emo_detectada.max())
    return reacciones(cat.arousal_pred[idx], intensidad)


def ordenar(idx: np.ndarray, emo_detectada: np.ndarray, cat: Catalogo, k: int) -> list[int]:
    s = puntajes(idx, emo_detectada, cat)
    return [int(idx[j]) for j in np.argsort(-s)[:k]]
