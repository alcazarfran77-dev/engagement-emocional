"""Capa de detección: texto + conducta + hilo -> Emocion con confianza explícita."""
from __future__ import annotations

from dataclasses import replace

from ..esquemas import Emocion, SenalesConducta
from .conducta import ModeloConducta
from .fusion import Fusion
from .texto import DetectorLexico, ResultadoTexto


class DetectorEmocional:
    def __init__(self, texto=None, conducta: ModeloConducta | None = None, fusion: Fusion | None = None):
        self.texto = texto or DetectorLexico()
        self.conducta = conducta or ModeloConducta()
        self.fusion = fusion or Fusion()

    def detectar(self, texto: str, senales: SenalesConducta | None = None,
                 hilo: dict[str, float] | None = None) -> Emocion:
        rt = self.texto.detectar(texto)
        if senales is None:
            # Sin ventana de conducta sólo se usan los marcadores visibles en el texto.
            senales = SenalesConducta(prop_mayusculas=rt.prop_mayusculas,
                                      puntuacion_repetida=rt.puntuacion_repetida)
        else:
            senales = replace(senales,
                              prop_mayusculas=max(senales.prop_mayusculas, rt.prop_mayusculas),
                              puntuacion_repetida=max(senales.puntuacion_repetida, rt.puntuacion_repetida))
        arousal = self.conducta.arousal(senales)
        return self.fusion.fusionar(rt, arousal, hilo)


__all__ = ["DetectorEmocional", "DetectorLexico", "ResultadoTexto", "ModeloConducta", "Fusion"]
