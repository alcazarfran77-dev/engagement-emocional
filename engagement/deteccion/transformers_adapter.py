"""Adaptador a modelos preentrenados (no se ejecuta en las pruebas).

Requiere ``pip install pysentimiento`` y acceso a Hugging Face. Verifica el
nombre exacto, la licencia y las etiquetas de cada modelo antes de adoptarlo:
los repositorios cambian. El mapeo a las tres cabezas es el punto de partida
para afinar; la antipatía usa el detector de discurso de odio sólo como
señal auxiliar, nunca como sustituto de la etiqueta propia.
"""
from __future__ import annotations

from .texto import DetectorLexico, ResultadoTexto


class DetectorPysentimiento:
    def __init__(self, respaldo_objetivos: DetectorLexico | None = None):
        from pysentimiento import create_analyzer  # type: ignore

        self.emocion = create_analyzer(task="emotion", lang="es")
        self.odio = create_analyzer(task="hate_speech", lang="es")
        # La extracción de objetivo sigue con reglas (o spaCy / MarIA-NER).
        self.lexico = respaldo_objetivos or DetectorLexico()

    def detectar(self, texto: str) -> ResultadoTexto:
        e = self.emocion.predict(texto).probas      # anger, fear, disgust, joy, sadness, ...
        h = self.odio.predict(texto).probas         # hateful, targeted, aggressive
        base = self.lexico.detectar(texto)
        furia = float(e.get("anger", 0.0))
        miedo = float(e.get("fear", 0.0))
        dirigido = float(h.get("targeted", 0.0)) * float(h.get("hateful", 0.0))
        antipatia = max(float(e.get("disgust", 0.0)), dirigido, base.probs["antipatia"] * 0.5)
        top = max(e.values()) if e else 0.0
        return ResultadoTexto(
            probs={"furia": furia, "miedo": miedo, "antipatia": antipatia},
            confianza=min(0.95, 0.5 + 0.5 * top),
            objetivos=base.objetivos,
            evidencia={"modelo": ["pysentimiento emotion + hate_speech"]},
            prop_mayusculas=base.prop_mayusculas,
            puntuacion_repetida=base.puntuacion_repetida,
        )
