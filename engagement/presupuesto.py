"""Presupuesto de arousal y re-ranker (diversidad + presupuesto + lugar reservado).

Cada sesión arranca con un presupuesto que se gasta con el arousal esperado de
lo servido y se recupera con el tiempo. Cuando se agota, sólo pasa contenido que
resuelve alguna de las necesidades de la persona.

Cambios respecto al borrador v1:
- La diversidad se aplica de forma voraz (se re-evalúa en cada paso). En v1 la
  penalización se restaba después de ordenar y no cambiaba el orden.
- El contenido con puntaje no positivo nunca entra, aunque sobre presupuesto.
- El lugar reservado para la necesidad secundaria está implementado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .esquemas import Candidato, Necesidad


class PresupuestoArousal:
    def __init__(self, tope: float = 1.0, recuperacion_por_min: float = 0.02):
        self.tope, self.gastado, self.rec = tope, 0.0, recuperacion_por_min

    def restante(self) -> float:
        return max(0.0, self.tope - self.gastado)

    def gastar(self, a: float) -> None:
        self.gastado += a

    def devolver(self, a: float) -> None:
        self.gastado = max(0.0, self.gastado - a)

    def recuperar(self, minutos: float) -> None:
        self.gastado = max(0.0, self.gastado - self.rec * minutos)

    def factor(self) -> float:
        """1.0 con el presupuesto intacto; crece conforme se gasta."""
        return 1.0 + self.gastado / self.tope


@dataclass
class Seleccion:
    elegidos: list[Candidato]
    excluidos: list[tuple[Candidato, str]] = field(default_factory=list)
    motivos: dict[str, str] = field(default_factory=dict)


def rerank(candidatos: list[Candidato], necesidades: list[Necesidad],
           presupuesto: PresupuestoArousal | None, k: int = 10, lambda_div: float = 0.3,
           umbral_resuelve: float = 0.5, puntaje_min: float = 0.0, posicion_reservada: int = 3) -> Seleccion:
    sel = Seleccion(elegidos=[])

    def resuelve_alguna(c: Candidato) -> bool:
        return any(c.resuelve(n) > umbral_resuelve for n in necesidades)

    pool = []
    for c in sorted(candidatos, key=lambda c: c.puntaje, reverse=True):
        if c.puntaje <= puntaje_min:
            sel.excluidos.append((c, "puntaje no positivo: no ayuda a la necesidad"))
        else:
            pool.append(c)

    temas: dict[str, int] = {}
    while pool and len(sel.elegidos) < k:
        mejor = max(pool, key=lambda c: c.puntaje - lambda_div * temas.get(c.grupo_tema, 0))
        pool.remove(mejor)
        if presupuesto is not None and mejor.arousal_esperado > presupuesto.restante() and not resuelve_alguna(mejor):
            sel.excluidos.append((mejor, "presupuesto de arousal agotado"))
            continue
        sel.elegidos.append(mejor)
        temas[mejor.grupo_tema] = temas.get(mejor.grupo_tema, 0) + 1
        if presupuesto is not None:
            presupuesto.gastar(mejor.arousal_esperado)
        sel.motivos.setdefault(mejor.id, "ranking por necesidad primaria")

    # Lugar reservado para la necesidad secundaria.
    if len(necesidades) >= 2:
        sec = necesidades[1]
        tope_pos = min(posicion_reservada, len(sel.elegidos) + 1)
        if not any(c.resuelve(sec) > umbral_resuelve for c in sel.elegidos[:tope_pos]):
            opciones = [c for c in candidatos if c.resuelve(sec) > umbral_resuelve
                        and c.puntajes.get(sec, c.puntaje) > puntaje_min and c not in sel.elegidos[:tope_pos]]
            if opciones:
                mejor = max(opciones, key=lambda c: c.puntajes.get(sec, c.puntaje))
                if mejor in sel.elegidos:
                    sel.elegidos.remove(mejor)
                elif presupuesto is not None:
                    presupuesto.gastar(mejor.arousal_esperado)
                sel.elegidos.insert(tope_pos - 1, mejor)
                sel.excluidos = [(c, m) for c, m in sel.excluidos if c is not mejor]
                sel.motivos[mejor.id] = f"lugar reservado para la necesidad secundaria ({sec.value})"
                if len(sel.elegidos) > k:
                    sale = sel.elegidos.pop()
                    if presupuesto is not None:
                        presupuesto.devolver(sale.arousal_esperado)
                    sel.excluidos.append((sale, "desplazado por el lugar reservado"))

    # Un solo elemento para la terciaria, si hay espacio.
    if len(necesidades) >= 3 and len(sel.elegidos) < k:
        ter = necesidades[2]
        if not any(c.resuelve(ter) > umbral_resuelve for c in sel.elegidos):
            opciones = [c for c in candidatos if c.resuelve(ter) > umbral_resuelve
                        and c.puntajes.get(ter, c.puntaje) > puntaje_min and c not in sel.elegidos]
            if opciones:
                mejor = max(opciones, key=lambda c: c.puntajes.get(ter, c.puntaje))
                sel.elegidos.append(mejor)
                sel.excluidos = [(c, m) for c, m in sel.excluidos if c is not mejor]
                if presupuesto is not None:
                    presupuesto.gastar(mejor.arousal_esperado)
                sel.motivos[mejor.id] = f"un elemento para la necesidad terciaria ({ter.value})"
    return sel


def calibrar_tope(arousal_sesion: np.ndarray, satisfaccion: np.ndarray, bins: int = 10,
                  min_por_bin: int = 30, tolerancia: float = 0.1) -> float | None:
    """Tope = arousal acumulado a partir del cual la satisfacción deja de subir.

    Agrupa sesiones por arousal acumulado, suaviza la curva de satisfacción media y
    devuelve el menor arousal que ya alcanza (casi) la satisfacción máxima: más
    activación después de ese punto no compra más satisfacción. ``tolerancia`` es la
    fracción del rango de la curva que se considera "casi". ``None`` si no hay datos
    suficientes para decirlo.
    """
    a = np.asarray(arousal_sesion, float)
    s = np.asarray(satisfaccion, float)
    if len(a) < bins * min_por_bin:
        return None
    bordes = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    centros, medias = [], []
    for i in range(len(bordes) - 1):
        ultimo = i == len(bordes) - 2
        m = (a >= bordes[i]) & ((a <= bordes[i + 1]) if ultimo else (a < bordes[i + 1]))
        if m.sum() >= min_por_bin:
            centros.append(float(a[m].mean()))
            medias.append(float(s[m].mean()))
    if len(medias) < 3:
        return None
    suave = np.convolve(np.pad(medias, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    umbral = suave.max() - tolerancia * (suave.max() - suave.min())
    return centros[int(np.argmax(suave >= umbral))]
