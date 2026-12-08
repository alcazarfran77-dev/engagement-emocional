"""Detección de emoción en texto.

``DetectorLexico`` funciona sin dependencias y es el arranque en frío.
``DetectorPysentimiento`` (en ``transformers_adapter``) es el reemplazo
preentrenado. Ambos devuelven ``ResultadoTexto`` con la misma forma, así que
el resto del pipeline no cambia al sustituir uno por otro.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from ..esquemas import EMOCIONES
from . import lexico
from .idioma import detectar_idioma

# Recursos por idioma: patrones, escala, negadores, autoridades, determinantes, cópulas.
RECURSOS = {
    "es": (lexico.PATRONES, lexico.ESCALA, lexico.NEGADORES, lexico.AUTORIDADES, lexico.DETERMINANTES),
    "en": (lexico.PATRONES_EN, lexico.ESCALA, lexico.NEGADORES_EN, lexico.AUTORIDADES_EN, lexico.DETERMINANTES_EN),
}


def normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


@dataclass
class ResultadoTexto:
    probs: dict[str, float]
    confianza: float
    objetivos: list[str] = field(default_factory=list)
    evidencia: dict[str, list[str]] = field(default_factory=dict)
    prop_mayusculas: float = 0.0
    puntuacion_repetida: int = 0
    idioma: str = "es"
    objetivos_antipatia: list[str] = field(default_factory=list)


def escalar_temperatura(p: float, t: float) -> float:
    """Temperature scaling: p' = sigma(logit(p) / T)."""
    p = min(max(p, 1e-4), 1 - 1e-4)
    z = math.log(p / (1 - p)) / t
    return 1.0 / (1.0 + math.exp(-z))


class DetectorLexico:
    """``idioma``: "es", "en" o "auto" (decide por texto)."""

    def __init__(self, temperaturas: dict[str, float] | None = None, conf_max: float = 0.85, idioma: str = "es"):
        self.temperaturas = temperaturas or {k: 1.0 for k in EMOCIONES}
        self.conf_max = conf_max
        self.idioma = idioma
        self._compilados = {
            lang: {emo: [(re.compile(p), w) for p, w in pats] for emo, pats in rec[0].items()}
            for lang, rec in RECURSOS.items()
        }
        self._lang = "es"

    # -- puntuación ---------------------------------------------------------
    def _evidencia(self, norm: str) -> tuple[dict[str, float], dict[str, list[str]]]:
        puntajes: dict[str, float] = {}
        rastro: dict[str, list[str]] = {}
        negadores = RECURSOS[self._lang][2]
        for emo, pats in self._compilados[self._lang].items():
            usados: list[tuple[int, int]] = []
            s = 0.0
            rastro[emo] = []
            # Patrones de mayor peso primero; un tramo de texto cuenta una sola vez.
            for rx, w in sorted(pats, key=lambda x: -x[1]):
                for m in rx.finditer(norm):
                    a, b = m.span()
                    if any(a < y and x < b for x, y in usados):
                        continue
                    usados.append((a, b))
                    peso = w
                    primera = m.group(0).split()[0]
                    # La negación sólo alcanza a la misma cláusula.
                    previas = re.split(r"[.,;:!?\n]", norm[:a])[-1].split()[-2:]
                    if primera not in negadores and any(p in negadores for p in previas):
                        peso = -0.6 * w  # "no me da miedo" resta en lugar de sumar
                    s += peso
                    rastro[emo].append(m.group(0) if peso > 0 else f"(negado) {m.group(0)}")
            puntajes[emo] = max(0.0, s)
        return puntajes, rastro

    def _objetivos(self, norm: str, rastro: dict[str, list[str]]) -> list[str]:
        objetivos: list[str] = []
        self._grupos: list[str] = []
        patrones, _, _, autoridades, determinantes = RECURSOS[self._lang]
        copula = lexico.COPULAS[self._lang]
        no_copula = "|".join(rf"{x}\b" for x in copula[3:-1].split("|"))
        oraciones = re.split(r"[.!?;\n]+", norm)
        for o in oraciones:
            o = o.strip()
            if not o:
                continue
            # Antipatía: frase nominal que precede al verbo copulativo o a la acusación.
            if any(re.search(p, o) for p, _ in patrones["antipatia"]):
                m = re.search(
                    rf"\b{determinantes}\s+([a-z]+(?:\s+(?!{no_copula})[a-z]+){{0,6}}?)\s+{copula}\b",
                    o,
                )
                if m:
                    objetivos.append(m.group(1).strip())
                    self._grupos.append(m.group(1).strip())
            # Furia: autoridad mencionada en la misma oración que una señal de furia.
            if any(re.search(p, o) for p, _ in patrones["furia"]):
                for a in autoridades:
                    if re.search(rf"\b{a}\b", o):
                        objetivos.append(a)
                        break
        vistos: list[str] = []
        for x in objetivos:
            if x not in vistos:
                vistos.append(x)
        return vistos

    nombre = "lexico"

    def detectar_lote(self, textos: list[str], idioma: str) -> list[ResultadoTexto]:
        return [self.detectar(t, idioma) for t in textos]

    def detectar(self, texto: str, idioma: str | None = None) -> ResultadoTexto:
        idioma = idioma or self.idioma
        self._lang = detectar_idioma(texto) if idioma == "auto" else idioma
        norm = normalizar(texto)
        puntajes, rastro = self._evidencia(norm)
        probs = {}
        for emo in EMOCIONES:
            p = 1.0 - math.exp(-lexico.ESCALA[emo] * puntajes.get(emo, 0.0))
            probs[emo] = escalar_temperatura(max(p, 0.02), self.temperaturas.get(emo, 1.0))
        evidencia_total = sum(puntajes.values())
        n_palabras = max(1, len(norm.split()))
        factor_largo = min(1.0, n_palabras / 8)  # textos muy cortos, poca confianza
        confianza = self.conf_max * (1 - math.exp(-0.35 * evidencia_total)) * factor_largo
        letras = [c for c in texto if c.isalpha()]
        mayus = sum(c.isupper() for c in letras) / max(1, len(letras))
        punt = len(re.findall(r"[!?]{2,}", texto))
        objetivos = self._objetivos(norm, rastro)
        return ResultadoTexto(
            probs=probs,
            confianza=confianza,
            objetivos=objetivos,
            objetivos_antipatia=list(dict.fromkeys(self._grupos)),
            evidencia={k: v for k, v in rastro.items() if v},
            prop_mayusculas=mayus,
            puntuacion_repetida=punt,
            idioma=self._lang,
        )
