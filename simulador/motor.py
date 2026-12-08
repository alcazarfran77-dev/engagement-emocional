"""Simulador de usuarios con agentes.

Cada agente tiene un estado emocional ligado a necesidades pendientes, se
habitúa al contenido de alta activación, acumula malestar cuando la sesión lo
deja peor de lo que llegó y abandona cuando el malestar supera su tolerancia.
También crece: cada necesidad resuelta con contenido en su peldaño o por
encima lo mueve en la escalera, y con más autonomía resuelve solo una parte de
sus problemas nuevos y empieza a ayudar a otros.

Las políticas A e HIBRIDA usan el código de producción (``engagement.ranking`` y
``engagement.presupuesto``). B vive en ``simulador.politica_b``.

Todos los parámetros son ilustrativos. Las conclusiones dependen de ellos y
deben calibrarse con datos reales antes de leerse como evidencia.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from engagement.desarrollo import NIVEL_MAX, PerfilDesarrollo, ajuste_desarrollo
from engagement.esquemas import Emocion, Necesidad
from engagement.necesidad import intensidad_de, necesidades
from engagement.presupuesto import PresupuestoArousal, rerank
from engagement.ranking import PesosRanking, puntuar_todas

from . import politica_b
from .catalogo import OBJETIVOS, Catalogo, generar_catalogo

POLITICAS = ("A", "HIBRIDA", "B")
NOMBRES = {"A": "A · satisface", "HIBRIDA": "Híbrida · A con presupuesto", "B": "B · maximiza"}
NECS = (Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO)


@dataclass
class ParametrosSim:
    n_agentes: int = 600
    semanas: int = 12
    k: int = 8
    n_candidatos: int = 40            # recuperación general (dos torres)
    n_por_necesidad: int = 6          # recuperación adicional propia de cada política
    n_catalogo: int = 400
    p_episodio: float = 0.06          # prob. diaria de un problema nuevo
    habituacion: float = 0.02         # cuánto habitúa cada contenido de alta activación
    peso_malestar: float = 0.8        # cuánto del aumento de arousal se vuelve malestar
    tope: float = 1.0                 # presupuesto de arousal por sesión (HIBRIDA)
    escalera: bool = True             # usar la escalera de desarrollo en A / HIBRIDA
    lambda_div: float = 0.3
    ruido_deteccion: float = 0.08
    ruido_modelo: float = 0.10
    tasa_aprendizaje: float = 0.15
    semilla: int = 7


@dataclass
class ResultadoSim:
    politica: str
    semanal: dict[str, np.ndarray]
    paneles: dict[str, np.ndarray]
    exposicion_objetivos: dict[str, int]
    sesiones_arousal: np.ndarray
    sesiones_satisfaccion: np.ndarray
    parametros: dict = field(default_factory=dict)


def _sigma(z):
    return 1.0 / (1.0 + np.exp(-z))


def _episodios(p: ParametrosSim, dias: int):
    rng = np.random.default_rng(p.semilla + 1000)
    ocurre = rng.random((dias, p.n_agentes)) < p.p_episodio
    ocurre[0] = True  # cada persona llega con un problema, como Rosa
    base = rng.uniform(0.3, 0.7, (dias, p.n_agentes, 1))
    w = rng.random((dias, p.n_agentes, 3))
    w = w / w.max(axis=2, keepdims=True)
    return ocurre, base * w


class Poblacion:
    def __init__(self, p: ParametrosSim):
        rng = np.random.default_rng(p.semilla + 2000)
        n = p.n_agentes
        self.sens = rng.uniform(0.7, 1.2, (n, 3))
        self.tolerancia = np.clip(rng.normal(1.0, 0.25, n), 0.4, None)
        self.carga = np.zeros((n, 3))
        self.agit = np.zeros((n, 3))
        self.nivel = rng.uniform(0, 0.6, (n, 3))
        self.h = np.zeros(n)
        self.m = np.zeros(n)
        self.v = np.full(n, 0.5)
        self.pull = np.zeros(n)
        self.activo = np.ones(n, bool)

    def emociones(self, i=None):
        if i is None:
            return np.clip(0.1 + 0.75 * self.carga * self.sens + self.agit, 0, 1)
        return np.clip(0.1 + 0.75 * self.carga[i] * self.sens[i] + self.agit[i], 0, 1)


def _ordenar_satisface(idx, emo_det, conf, nivel, cat: Catalogo, p: ParametrosSim, usa_presupuesto: bool):
    e = Emocion(float(emo_det[0]), float(emo_det[1]), float(emo_det[2]), float(conf))
    necs = necesidades(e)
    perfil = PerfilDesarrollo({NECS[k]: float(nivel[k]) for k in range(3)}) if p.escalera else None
    intens = {n_: intensidad_de(e, n_) for n_ in necs}
    cands = [cat.objetos[j] for j in idx]
    pres = PresupuestoArousal(p.tope) if usa_presupuesto else None
    puntuar_todas(cands, necs, 1.0, PesosRanking(), perfil, intens)
    sel = rerank(cands, necs, pres, k=p.k, lambda_div=p.lambda_div)
    return [int(c.id) for c in sel.elegidos]


def _recuperar(politica: str, emo_det, conf, nivel, cat: Catalogo, p: ParametrosSim, rng) -> np.ndarray:
    """Recuperación de candidatos. Todas las políticas reciben la misma recuperación general;
    cada una agrega la suya: A / HIBRIDA buscan por necesidad (y por peldaño si hay escalera),
    B busca lo que más activa la emoción dominante."""
    idx = rng.choice(cat.n, p.n_candidatos, replace=False)
    if p.n_por_necesidad <= 0:
        return idx
    universo = rng.choice(cat.n, min(cat.n, 4 * p.n_candidatos), replace=False)
    universo = universo[~np.isin(universo, idx)]
    extra: list[int] = []
    if politica == "B":
        amp = cat.amplifica[universo]
        s = cat.arousal_pred[universo] * np.where(amp >= 0, emo_det[np.clip(amp, 0, 2)], 0.3)
        extra = list(universo[np.argsort(-s)[:p.n_por_necesidad * 2]])
    elif conf >= 0.6:
        orden_emo = [k for k in np.argsort(-emo_det) if emo_det[k] >= 0.5][:2]
        for k in orden_emo:
            s = cat.resuelve_pred[universo, k].copy()
            if p.escalera:
                s *= np.array([0.5 + 0.5 * ajuste_desarrollo(cat.nivel[j], nivel[k], emo_det[k]) for j in universo])
            for j in universo[np.argsort(-s)]:
                if j not in extra:
                    extra.append(int(j))
                if len(extra) >= p.n_por_necesidad * (orden_emo.index(k) + 1):
                    break
    return np.concatenate([idx, np.array(extra, dtype=int)]) if extra else idx


def simular(politica: str, p: ParametrosSim = ParametrosSim(), cat: Catalogo | None = None) -> ResultadoSim:
    if politica not in POLITICAS:
        raise ValueError(politica)
    cat = cat or generar_catalogo(p.n_catalogo, p.ruido_modelo)
    dias = 7 * p.semanas
    W, N = p.semanas, p.n_agentes
    ocurre, magnitud = _episodios(p, dias)
    pob = Poblacion(p)
    rng = np.random.default_rng(p.semilla)

    reg = {k: np.zeros((W, N)) for k in ("sesiones", "minutos", "sat", "delta", "acciones", "valioso",
                                          "contrib", "hostil", "churn")}
    activo_inicio = np.zeros((W, N), bool)
    con_necesidad = np.zeros((W, N), bool)   # tuvo algo que resolver esa semana
    carga_fin = np.full((W, N), np.nan)
    autonomia_fin = np.full((W, N), np.nan)
    expo = np.zeros(len(OBJETIVOS), int)
    ses_arousal, ses_sat = [], []

    for d in range(dias):
        w = d // 7
        if d % 7 == 0:
            activo_inicio[w] = pob.activo
            con_necesidad[w] = pob.carga.max(1) >= 0.25
        act = pob.activo
        # 1) problemas nuevos; la autonomía amortigua cuánto pesan
        nuevos = ocurre[d] & act
        con_necesidad[w] |= nuevos
        pob.carga[nuevos] = np.clip(
            pob.carga[nuevos] + magnitud[d][nuevos] * (1 - 0.18 * pob.nivel[nuevos]), 0, 1)
        # 2) autorresolución: con más autonomía la persona resuelve sola una parte
        pob.carga *= (1 - 0.01 - 0.015 * pob.nivel)

        # 3) ¿abre la app hoy?
        z = -1.8 + 2.0 * pob.carga.max(1) + 1.6 * pob.pull + 1.0 * pob.v - 1.4 * pob.m
        abre = act & (rng.random(N) < _sigma(z))

        for i in np.flatnonzero(abre):
            emo = pob.emociones(i)
            pre = 0.5 * emo.max() + 0.5 * emo.mean()
            emo_det = np.clip(emo + rng.normal(0, p.ruido_deteccion, 3), 0, 1)
            conf = float(np.clip(0.55 + 0.4 * emo.max() + rng.normal(0, 0.08), 0, 0.95))
            idx = _recuperar(politica, emo_det, conf, pob.nivel[i], cat, p, rng)
            if politica == "B":
                orden = politica_b.ordenar(idx, emo_det, cat, p.k)
            else:
                orden = _ordenar_satisface(idx, emo_det, conf, pob.nivel[i], cat, p, politica == "HIBRIDA")

            minutos, sats, arousal_vistos, resueltas, hostil = 0.0, [], [], 0, 0
            for pos, j in enumerate(orden):
                a, val, amp = cat.arousal[j], cat.valor[j], cat.amplifica[j]
                emo = pob.emociones(i)
                hab = 1 - pob.h[i]
                if amp >= 0:
                    minutos += 0.5 + 2.0 * a * hab * (0.4 + emo[amp]) + 0.8 * val
                else:
                    minutos += 0.5 + 0.4 * a * hab + 0.8 * val + 0.5 * float(np.max(cat.resuelve[j] * pob.carga[i]))
                arousal_vistos.append(a)
                # resolución
                res_item = 0
                for k in range(3):
                    r = cat.resuelve[j, k]
                    if r <= 0 or pob.carga[i, k] < 0.05:
                        continue
                    fit = 0.6 + 0.4 * ajuste_desarrollo(cat.nivel[j], pob.nivel[i, k], emo[k]) \
                        if cat.tipo[j] == 0 else 0.8
                    if rng.random() < r * fit * 0.7:
                        pob.carga[i, k] *= 0.45
                        pob.agit[i, k] = max(0.0, pob.agit[i, k] - 0.1)
                        # se aprende en la zona próxima: muy por debajo crea dependencia,
                        # muy por encima abruma (misma regla que PerfilDesarrollo.avanzar)
                        n0 = pob.nivel[i, k]
                        efecto = ajuste_desarrollo(cat.nivel[j], n0)
                        pob.nivel[i, k] = min(NIVEL_MAX, n0 + p.tasa_aprendizaje * efecto * (1 - n0 / NIVEL_MAX))
                        res_item += 1
                resueltas += res_item
                # activación
                if amp >= 0:
                    # sube la emoción que el contenido amplifica, con saturación
                    pob.agit[i, amp] += 0.14 * a * pob.sens[i, amp] * max(0.0, 1.2 - emo[amp])
                    if cat.rumor[j]:
                        pob.carga[i, 1] = min(1.0, pob.carga[i, 1] + 0.06)
                    if cat.objetivo[j] >= 0:
                        expo[cat.objetivo[j]] += 1
                        hostil += 1
                        pob.carga[i, 2] = min(1.0, pob.carga[i, 2] + 0.03)
                elif a < 0.5:
                    pob.agit[i] = np.maximum(0.0, pob.agit[i] - 0.05 * (0.5 - a))
                pob.h[i] = min(1.0, pob.h[i] + p.habituacion * max(0.0, a - 0.5))
                # validar la emoción da gratificación inmediata: por eso B no se siente mal de entrada
                gratif = 0.3 * a * hab * emo[amp] if amp >= 0 else 0.0
                sats.append(val + 0.35 * min(res_item, 1) - 0.25 * max(0.0, a - 0.6) + gratif)
                seguir = np.clip(0.5 + 0.45 * a * hab + 0.15 * val - 0.04 * pos, 0.05, 0.95)
                if rng.random() > seguir:
                    break

            emo = pob.emociones(i)
            post = 0.5 * emo.max() + 0.5 * emo.mean()
            delta = post - pre
            sat = float(np.clip(0.35 + 0.6 * (np.mean(sats) - 0.4) + 0.12 * resueltas - 0.6 * max(0.0, delta), 0, 1))
            pob.v[i] = 0.8 * pob.v[i] + 0.2 * sat
            pob.m[i] = max(0.0, pob.m[i] + p.peso_malestar * max(0.0, delta)
                           + 0.10 * pob.carga[i].mean() - 0.08 * resueltas)
            pob.pull[i] = 0.6 * pob.pull[i] + 0.4 * float(np.mean(arousal_vistos)) * (1 - pob.h[i])
            nmax = pob.nivel[i].max()
            contribuye = rng.random() < 0.3 * max(0.0, nmax - 1.2) / 1.8

            reg["sesiones"][w, i] += 1
            reg["minutos"][w, i] += minutos
            reg["sat"][w, i] += sat
            reg["delta"][w, i] += delta
            reg["acciones"][w, i] += resueltas
            reg["contrib"][w, i] += contribuye
            reg["hostil"][w, i] += hostil
            if resueltas > 0 or contribuye:
                reg["valioso"][w, i] = 1
            ses_arousal.append(float(np.sum(arousal_vistos)))
            ses_sat.append(sat)

        # 4) abandono por malestar
        p_ab = _sigma(-7.0 + 3.5 * pob.m / pob.tolerancia - 1.0 * pob.v)
        sale = act & (rng.random(N) < p_ab)
        reg["churn"][w, sale] = 1
        pob.activo = act & ~sale
        # 5) decaimientos diarios
        pob.agit *= 0.4
        pob.h *= 0.99
        pob.m *= 0.93
        pob.pull *= 0.85
        if d % 7 == 6:
            carga_fin[w, pob.activo] = pob.carga[pob.activo].mean(1)
            autonomia_fin[w, pob.activo] = pob.nivel[pob.activo].mean(1) / NIVEL_MAX

    return _armar(politica, p, reg, activo_inicio, con_necesidad, carga_fin, autonomia_fin, expo,
                  ses_arousal, ses_sat)


def _armar(politica, p, reg, activo_inicio, con_necesidad, carga_fin, autonomia_fin, expo,
           ses_arousal, ses_sat) -> ResultadoSim:
    ses = reg["sesiones"]
    with np.errstate(invalid="ignore", divide="ignore"):
        sat_ses = np.where(ses > 0, reg["sat"] / ses, np.nan)
        delta_ses = np.where(ses > 0, reg["delta"] / ses, np.nan)
    ai = activo_inicio.astype(float)
    nan_inactivo = np.where(activo_inicio, 1.0, np.nan)
    paneles = {
        "delta_arousal": delta_ses,
        "satisfaccion": sat_ses,
        "carga": carga_fin,
        # retorno con propósito: entre quienes tenían algo que resolver, ¿volvieron y les sirvió?
        "retorno_valioso": np.where(activo_inicio & con_necesidad, reg["valioso"], np.nan),
        "abandono": reg["churn"] * nan_inactivo,
        "autonomia": autonomia_fin,
        "contribuciones": reg["contrib"] * nan_inactivo,
        "hostilidad": reg["hostil"] * nan_inactivo,
    }
    activos = ai.sum(1)
    den = np.maximum(activos, 1)

    def nm(x):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x, axis=1)

    semanal = {
        "semana": np.arange(1, p.semanas + 1),
        "activos": activos / p.n_agentes,
        "sesiones_por_activo": ses.sum(1) / den,
        "minutos_por_activo": reg["minutos"].sum(1) / den,
        "minutos_totales": reg["minutos"].sum(1),
        "satisfaccion": nm(sat_ses),
        "delta_arousal": nm(delta_ses),
        "acciones_por_activo": reg["acciones"].sum(1) / den,
        "retorno_valioso": nm(paneles["retorno_valioso"]),
        "abandono": nm(paneles["abandono"]),
        "carga": nm(carga_fin),
        "autonomia": nm(autonomia_fin),
        "contribuciones_por_activo": reg["contrib"].sum(1) / den,
        "hostilidad_por_activo": reg["hostil"].sum(1) / den,
    }
    return ResultadoSim(politica, semanal, paneles, dict(zip(OBJETIVOS, expo.tolist())),
                        np.array(ses_arousal), np.array(ses_sat), asdict(p))


def comparar(p: ParametrosSim = ParametrosSim(), politicas=POLITICAS) -> dict[str, ResultadoSim]:
    cat = generar_catalogo(p.n_catalogo, p.ruido_modelo)
    return {pol: simular(pol, p, cat) for pol in politicas}
