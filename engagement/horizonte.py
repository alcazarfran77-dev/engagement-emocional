"""Brújula de horizonte: evaluación por rumbo, no por metas.

No hay un número que alcanzar. Cada indicador pertenece a un horizonte y
tiene un sentido (qué dirección acerca a ese horizonte). La brújula responde
una sola pregunta por indicador: ¿nos estamos moviendo hacia allá?

    H1 · Alivio       (la sesión)   ¿la persona sale más tranquila de lo que entró?
    H2 · Resolución   (semanas)     ¿lo que la trajo se va resolviendo? ¿vuelve con propósito?
    H3 · Desarrollo   (meses)       ¿crece su autonomía? ¿ayuda a otros? ¿la comunidad se sana?

La lectura usa un intervalo bootstrap sobre personas: "acercándose" o
"alejándose" sólo cuando el intervalo completo está de un lado.

Cada indicador tiene además su límite: el valor natural hacia el que se
camina y que nunca se alcanza del todo (hostilidad cero, autonomía plena).
No es una meta con fecha; sirve para leer la brecha junto con el rumbo, porque
un indicador puede ir en la dirección correcta y seguir muy lejos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Indicador:
    clave: str
    nombre: str
    horizonte: str
    sentido: int            # +1: subir acerca al horizonte; -1: bajar acerca
    lectura: str            # "tendencia" (pendiente semanal) o "nivel" (signo del valor)
    limite: float | None = None     # límite natural hacia el que se camina
    piso: float | None = None       # si el valor ya está en su piso natural, se lee como sostenido


INDICADORES: list[Indicador] = [
    Indicador("delta_arousal", "Cambio de arousal en la sesión", "H1 · Alivio", -1, "nivel", 0.0),
    Indicador("satisfaccion", "Satisfacción por sesión", "H1 · Alivio", +1, "tendencia", 1.0),
    Indicador("carga", "Necesidad pendiente", "H2 · Resolución", -1, "tendencia", 0.0),
    Indicador("retorno_valioso", "Retorno con propósito", "H2 · Resolución", +1, "tendencia", 1.0),
    Indicador("abandono", "Abandono por malestar (semanal)", "H2 · Resolución", -1, "tendencia", 0.0, piso=0.0),
    Indicador("autonomia", "Autonomía (escalera)", "H3 · Desarrollo", +1, "tendencia", 1.0),
    Indicador("contribuciones", "Ayuda a otros", "H3 · Desarrollo", +1, "tendencia"),
    Indicador("hostilidad", "Hostilidad dirigida", "H3 · Desarrollo", -1, "tendencia", 0.0, piso=0.0),
]


@dataclass
class Rumbo:
    indicador: Indicador
    valor_reciente: float
    pendiente: float
    ic: tuple[float, float]
    direccion: str
    brecha: float | None = None   # distancia al horizonte (None si no tiene límite natural)


def _serie(panel: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
    p = panel if cols is None else panel[:, cols]
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(p, axis=1)


def _pendiente(y: np.ndarray) -> float:
    x = np.arange(len(y), dtype=float)
    m = ~np.isnan(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.polyfit(x[m], y[m], 1)[0])


def rumbo(ind: Indicador, panel: np.ndarray, n_boot: int = 200, nivel_ic: float = 0.90,
          rng: np.random.Generator | None = None, eps_piso: float = 1e-3, ventana: int | None = None) -> Rumbo:
    """``panel``: matriz semanas x personas (NaN donde no aplica).

    ``ventana``: últimas semanas que se leen. El rumbo es hacia dónde vamos ahora, no el
    promedio de todo el recorrido; por omisión, la segunda mitad del periodo."""
    rng = rng or np.random.default_rng(0)
    ventana = ventana or max(4, panel.shape[0] // 2)
    panel = panel[-ventana:]
    n = panel.shape[1]
    base = _serie(panel)
    reciente = float(np.nanmean(base[-min(3, len(base)):]))

    def estad(serie):
        return _pendiente(serie) if ind.lectura == "tendencia" else float(np.nanmean(serie))

    puntual = estad(base)
    boots = np.array([estad(_serie(panel, rng.integers(0, n, n))) for _ in range(n_boot)])
    boots = boots[~np.isnan(boots)]
    a = (1 - nivel_ic) / 2
    lo, hi = (np.quantile(boots, [a, 1 - a]) if len(boots) else (np.nan, np.nan))

    if ind.piso is not None and abs(reciente - ind.piso) < eps_piso and abs(puntual) < eps_piso:
        direccion = "sostenido en el horizonte"
    else:
        lo_s, hi_s = sorted((ind.sentido * lo, ind.sentido * hi))
        if lo_s > 0:
            direccion = "acercándose"
        elif hi_s < 0:
            direccion = "alejándose"
        else:
            direccion = "sin rumbo claro"
    brecha = None if ind.limite is None else max(0.0, ind.sentido * (ind.limite - reciente))
    return Rumbo(ind, reciente, puntual, (float(lo), float(hi)), direccion, brecha)


def brujula(paneles: dict[str, np.ndarray], indicadores: list[Indicador] = INDICADORES,
            n_boot: int = 200, semilla: int = 0, ventana: int | None = None) -> list[Rumbo]:
    rng = np.random.default_rng(semilla)
    return [rumbo(ind, paneles[ind.clave], n_boot=n_boot, rng=rng, ventana=ventana)
            for ind in indicadores if ind.clave in paneles]


SIMBOLO = {"acercándose": "↗", "alejándose": "↘", "sin rumbo claro": "→", "sostenido en el horizonte": "●"}


def como_texto(nombre_politica: str, rumbos: list[Rumbo]) -> str:
    lineas = [f"Brújula · {nombre_politica}"]
    actual = None
    for r in rumbos:
        if r.indicador.horizonte != actual:
            actual = r.indicador.horizonte
            lineas.append(f"  {actual}")
        unidad = "por semana" if r.indicador.lectura == "tendencia" else "media"
        lineas.append(f"    {SIMBOLO[r.direccion]} {r.indicador.nombre:<34} {r.direccion:<26} "
                      f"reciente {r.valor_reciente:7.3f} · {unidad} {r.pendiente:+.4f} "
                      f"[{r.ic[0]:+.4f}, {r.ic[1]:+.4f}]"
                      + (f" · brecha {r.brecha:.3f}" if r.brecha is not None else ""))
    return "\n".join(lineas)
