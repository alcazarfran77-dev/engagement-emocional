"""Detector preentrenado con pysentimiento (RoBERTuito en español, BERTweet en inglés).

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install pysentimiento

Modelos que carga ``create_analyzer`` (pysentimiento 0.7.3):
- emoción  es: pysentimiento/robertuito-emotion-analysis
           en: finiteautomata/bertweet-base-emotion-analysis
           etiquetas: anger, fear, disgust, joy, sadness, surprise, others (softmax)
- odio     es: pysentimiento/robertuito-hate-speech
           en: pysentimiento/bertweet-hate-speech
           etiquetas: hateful, targeted, aggressive (multietiqueta)

Mapeo a las tres cabezas: furia = anger, miedo = fear, antipatía = max(disgust,
hateful). La confianza es la probabilidad de la clase más probable del modelo de
emoción. Los objetivos ("¿contra quién?") siguen saliendo de las reglas del
léxico, porque los modelos no los extraen.

Licencia: pysentimiento es abierto, pero sus modelos se entrenaron con datasets
de terceros, muchos de uso no comercial. Revisa cada licencia antes de usarlo
en un producto.
"""
from __future__ import annotations

from typing import Callable

from .idioma import detectar_idioma
from .texto import DetectorLexico, ResultadoTexto

Fabrica = Callable[[str, str], object]   # (task, lang) -> objeto con .predict(list[str])


class DetectorPysentimiento:
    nombre = "pysentimiento"

    def __init__(self, lexico: DetectorLexico | None = None, batch_size: int = 32, fabrica: Fabrica | None = None):
        self.lexico = lexico or DetectorLexico(idioma="auto")
        self.batch_size = batch_size
        self._fabrica = fabrica
        self._cache: dict[tuple[str, str], object] = {}

    def _analizador(self, task: str, lang: str):
        clave = (task, lang)
        if clave not in self._cache:
            if self._fabrica is not None:
                self._cache[clave] = self._fabrica(task, lang)
            else:
                from pysentimiento import create_analyzer  # type: ignore

                self._cache[clave] = create_analyzer(task=task, lang=lang, batch_size=self.batch_size)
        return self._cache[clave]

    def precargar(self, idiomas=("es", "en")) -> None:
        """Carga los modelos de antemano; falla aquí (y no a media corrida) si no hay pysentimiento."""
        for lang in idiomas:
            self._analizador("emotion", lang)
            self._analizador("hate_speech", lang)

    @staticmethod
    def _lista(salida, n: int) -> list:
        return salida if isinstance(salida, list) else [salida] * n

    def detectar_lote(self, textos: list[str], idioma: str) -> list[ResultadoTexto]:
        if not textos:
            return []
        textos = [t if t.strip() else "." for t in textos]
        emo = self._lista(self._analizador("emotion", idioma).predict(list(textos)), len(textos))
        odio = self._lista(self._analizador("hate_speech", idioma).predict(list(textos)), len(textos))
        salida = []
        for t, e, h in zip(textos, emo, odio):
            pe, ph = dict(e.probas), dict(h.probas)
            base = self.lexico.detectar(t, idioma)
            probs = {
                "furia": float(pe.get("anger", 0.0)),
                "miedo": float(pe.get("fear", 0.0)),
                "antipatia": max(float(pe.get("disgust", 0.0)), float(ph.get("hateful", 0.0))),
            }
            top = max(pe, key=pe.get) if pe else "others"
            salida.append(ResultadoTexto(
                probs=probs,
                confianza=float(max(pe.values())) if pe else 0.0,
                objetivos=base.objetivos,
                evidencia={"modelo": [f"{top} {pe.get(top, 0):.2f}", f"hateful {ph.get('hateful', 0):.2f}"]},
                prop_mayusculas=base.prop_mayusculas,
                puntuacion_repetida=base.puntuacion_repetida,
                idioma=idioma,
                objetivos_antipatia=base.objetivos_antipatia,
            ))
        return salida

    def detectar(self, texto: str, idioma: str | None = None) -> ResultadoTexto:
        return self.detectar_lote([texto], idioma or detectar_idioma(texto))[0]
