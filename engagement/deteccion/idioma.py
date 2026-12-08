"""Detección de idioma mínima (español / inglés) por palabras vacías."""
from __future__ import annotations

import re

_ES = set("de la que el en los se del las por un para con una su al es lo como mas pero sus le ya o este si porque esta entre cuando muy sin sobre tambien me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos esto mi antes algunos que unos yo otro otras otra tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros".split())
_EN = set("the and of to in is for on that with as at by from it are was this be have has not but they an or will his her their we you its were been more after over into than about who what which when there would can new said says among amid against how why could may should what".split())


def detectar_idioma(texto: str, por_defecto: str = "es") -> str:
    palabras = re.findall(r"[a-záéíóúñü']+", texto.lower())
    es = sum(p in _ES for p in palabras)
    en = sum(p in _EN for p in palabras)
    if es == en:
        return por_defecto
    return "es" if es > en else "en"
