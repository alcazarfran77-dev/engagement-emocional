"""Evaluación del detector: calibración, acuerdo entre anotadores y sesgo por grupo."""
from __future__ import annotations

import numpy as np


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error para una etiqueta binaria."""
    probs, y = np.asarray(probs, float), np.asarray(y, float)
    bordes = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (probs >= bordes[i]) & (probs < bordes[i + 1] if i < bins - 1 else probs <= 1)
        if m.any():
            total += m.mean() * abs(probs[m].mean() - y[m].mean())
    return float(total)


def ajustar_temperatura(logits: np.ndarray, y: np.ndarray, grilla=np.linspace(0.3, 4.0, 75)) -> float:
    """T que minimiza la log-verosimilitud negativa (temperature scaling)."""
    logits, y = np.asarray(logits, float), np.asarray(y, float)
    mejor, mejor_t = np.inf, 1.0
    for t in grilla:
        p = np.clip(1 / (1 + np.exp(-logits / t)), 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < mejor:
            mejor, mejor_t = nll, float(t)
    return mejor_t


def kappa_cohen(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    clases = np.union1d(a, b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in clases)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def f1(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = np.sum(y & pred)
    fp = np.sum(~y & pred)
    fn = np.sum(y & ~pred)
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 1.0


def por_grupo(y: np.ndarray, probs: np.ndarray, grupos: np.ndarray, umbral: float = 0.5) -> dict[str, dict]:
    """F1, tasa de positivos predichos y ECE por grupo (dialecto, región, registro).

    La brecha que importa: un mismo texto no debe marcarse como hostil con tasas
    distintas sólo por cómo habla la persona.
    """
    y, probs, grupos = np.asarray(y), np.asarray(probs), np.asarray(grupos)
    salida = {}
    for g in np.unique(grupos):
        m = grupos == g
        salida[str(g)] = {
            "n": int(m.sum()),
            "f1": f1(y[m], probs[m] >= umbral),
            "tasa_positivos": float(np.mean(probs[m] >= umbral)),
            "ece": ece(probs[m], y[m]),
        }
    tasas = [v["tasa_positivos"] for v in salida.values()]
    salida["_brecha_tasa_positivos"] = {"max_menos_min": float(max(tasas) - min(tasas)) if tasas else 0.0}
    return salida
