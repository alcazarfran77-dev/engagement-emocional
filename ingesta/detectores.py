"""Construye los detectores que pide la configuración.

    "detector": {"principal": "pysentimiento", "registrar": ["lexico", "pysentimiento"], "batch_size": 32}

El principal decide qué emociones se registran y categorizan; todos los de
``registrar`` guardan su puntaje por texto para poder compararlos después. Si el
preentrenado no se puede cargar (no está instalado, no hay red para bajar los
modelos), el job sigue con el léxico y lo anota en el estado de la corrida.
"""
from __future__ import annotations

from engagement.deteccion.texto import DetectorLexico
from engagement.deteccion.transformers_adapter import DetectorPysentimiento

DISPONIBLES = ("lexico", "pysentimiento")


def construir(config: dict, fabrica=None) -> tuple[str, dict, list[dict]]:
    """Devuelve (nombre del principal, {nombre: detector}, estado)."""
    cfg = config.get("detector", {})
    principal = cfg.get("principal", "lexico")
    nombres = list(dict.fromkeys([principal] + list(cfg.get("registrar", []))))
    lexico = DetectorLexico(idioma="auto")
    detectores: dict = {}
    estado: list[dict] = []
    for n in nombres:
        if n == "lexico":
            detectores[n] = lexico
        elif n == "pysentimiento":
            d = DetectorPysentimiento(lexico=lexico, batch_size=cfg.get("batch_size", 32), fabrica=fabrica)
            try:
                d.precargar()
                detectores[n] = d
                estado.append({"fuente": "detector pysentimiento", "ok": True, "items": 0})
            except Exception as e:  # noqa: BLE001
                estado.append({"fuente": "detector pysentimiento", "ok": False, "items": 0,
                               "error": f"{type(e).__name__}: {str(e)[:160]}"})
        else:
            raise ValueError(f"Detector desconocido: {n}. Disponibles: {DISPONIBLES}")
    if principal not in detectores:
        principal = "lexico"
        detectores.setdefault("lexico", lexico)
    return principal, detectores, estado
