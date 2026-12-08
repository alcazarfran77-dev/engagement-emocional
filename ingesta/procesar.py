"""Análisis de un texto: emociones y, para cada emoción, su tema y subtema.

Un mismo texto puede tener emociones sobre cosas distintas. En el mensaje de
Rosa la furia es por el agua, el miedo por la calidad del agua y la antipatía
por los vecinos. Por eso cada emoción se categoriza con las oraciones donde
aparece, y sólo si esas oraciones no bastan se usa el tema del texto completo.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from engagement.deteccion.idioma import detectar_idioma
from engagement.deteccion.texto import DetectorLexico, normalizar
from engagement.esquemas import EMOCIONES, MAPA_NECESIDAD

from .taxonomia import SIN_SUBTEMA, Categorizador

UMBRAL_EMOCION = 0.5


@dataclass
class Registro:
    """Una emoción detectada, ya categorizada."""

    emocion: str
    intensidad: float
    necesidad: str
    tema: str
    subtema: str
    conf_tema: float


@dataclass
class Analisis:
    idioma: str
    emociones: dict[str, float]
    confianza: float
    tema: str
    subtema: str
    conf_tema: float
    registros: list[Registro] = field(default_factory=list)
    objetivos: list[str] = field(default_factory=list)

    def como_dict(self) -> dict:
        d = asdict(self)
        d["emociones"] = {k: round(v, 3) for k, v in self.emociones.items()}
        d["confianza"] = round(self.confianza, 3)
        for r in d["registros"]:
            r["intensidad"] = round(r["intensidad"], 3)
        return d


def oraciones(texto: str) -> list[str]:
    partes = re.split(r"(?<=[.!?;])\s+|\n+|\s+[-–|]\s+", texto.strip())
    return [p.strip() for p in partes if len(p.strip()) > 2]


class Analizador:
    """Analiza textos en lote con el detector principal (léxico o preentrenado)."""

    def __init__(self, detector=None, categorizador: Categorizador | None = None, umbral: float = UMBRAL_EMOCION):
        self.detector = detector or DetectorLexico(idioma="auto")
        self.cat = categorizador or Categorizador()
        self.umbral = umbral

    @property
    def nombre(self) -> str:
        return getattr(self.detector, "nombre", "lexico")

    def analizar(self, texto: str, idioma: str | None = None) -> Analisis:
        return self.analizar_lote([(texto, idioma or detectar_idioma(texto))])[0]

    def analizar_lote(self, entradas: list[tuple[str, str]], max_oraciones: int = 8) -> list[Analisis]:
        """``entradas``: (texto, idioma). Agrupa por idioma y corre el detector en dos pasadas:
        primero sobre los textos completos y después, sólo para los que traen alguna emoción y
        tienen varias oraciones, sobre sus oraciones (para saber de qué habla cada emoción).
        Así el costo del modelo no se multiplica por el número de oraciones de cada texto."""
        resultados: list[Analisis | None] = [None] * len(entradas)
        por_idioma: dict[str, list[int]] = {}
        for i, (_, idioma) in enumerate(entradas):
            por_idioma.setdefault(idioma, []).append(i)
        for idioma, indices in por_idioma.items():
            globales = self.detector.detectar_lote([entradas[i][0] for i in indices], idioma)
            partes = {i: oraciones(entradas[i][0])[:max_oraciones] for i in indices}
            con_emocion = [i for i, rt in zip(indices, globales)
                           if len(partes[i]) > 1 and max(rt.probs.values()) >= self.umbral]
            lote = [o for i in con_emocion for o in partes[i]]
            dets = self.detector.detectar_lote(lote, idioma) if lote else []
            por_oracion: dict[int, list] = {}
            pos = 0
            for i in con_emocion:
                n = len(partes[i])
                por_oracion[i] = list(zip(partes[i], dets[pos:pos + n]))
                pos += n
            for i, rt in zip(indices, globales):
                resultados[i] = self._armar(entradas[i][0], idioma, rt, por_oracion.get(i, []))
        return resultados  # type: ignore[return-value]

    def _armar(self, texto, idioma, rt, por_oracion) -> Analisis:
        global_ = self.cat.categorizar(texto, idioma)
        registros = []
        for emo in EMOCIONES:
            intensidad = rt.probs[emo]
            if intensidad < self.umbral:
                continue
            cat = global_
            grupos = rt.objetivos_antipatia
            if por_oracion:
                # oraciones donde esta emoción tiene alguna señal; con el modelo, la más alta
                tope = max(r.probs[emo] for _, r in por_oracion)
                donde = [(o, r) for o, r in por_oracion if r.probs[emo] > 0.05 and r.probs[emo] >= 0.5 * tope]
                if donde:
                    local = self.cat.categorizar(" ".join(o for o, _ in donde), idioma)
                    if local.subtema != SIN_SUBTEMA:
                        cat = local
                    grupos = [g for _, r in donde for g in r.objetivos_antipatia] or grupos
            if emo == "antipatia" and grupos:
                # la antipatía se dirige a un grupo: su tema manda
                por_grupo = self.cat.categorizar_objetivo(grupos[0], idioma)
                if por_grupo.subtema != SIN_SUBTEMA:
                    cat = por_grupo
            registros.append(Registro(emo, intensidad, MAPA_NECESIDAD[emo].value, cat.tema, cat.subtema, cat.confianza))
        return Analisis(idioma, dict(rt.probs), rt.confianza, global_.tema, global_.subtema, global_.confianza,
                        registros, rt.objetivos)


# --- Proxy léxico de "contenido que resuelve" (hasta que exista el modelo de uplift) ----------
RESOLUTIVO = {
    # en español se busca sobre el texto con acentos: "cómo" interrogativo no es "como" comparativo
    "es": re.compile(r"(?:¿\s*como\b|\bcómo\b|\bguía\b|\bqué hacer\b|\bpasos\b|\brequisitos\b|\bcalendario\b|"
                     r"\bhorarios?\b|\bdónde\b|\bapoyos?\b|\baviso\b|\brecomendaciones\b|\bconsejos\b|"
                     r"\bverific\w+|\bdesmient\w+|\baclara\w*|\bte decimos\b|\blo que debes saber\b)"),
    "en": re.compile(r"\b(how to|what to know|guide|tips|where to|steps|resources|explainer|fact check\w*|"
                     r"clarif\w*|recommend\w*|what you need)\b"),
}


def resolutivo(texto: str, idioma: str) -> float:
    """0..0.9: cuánto se parece el texto a un contenido que ayuda a actuar o a verificar."""
    n = len(RESOLUTIVO.get(idioma, RESOLUTIVO["es"]).findall(texto.lower()))
    return round(min(0.9, 1 - pow(2.718281828, -0.9 * n)), 3)
