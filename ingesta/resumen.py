"""Agregados para el panel: emoción × tema × subtema × país, serie diaria y titulares.

Incluye, por subtema, lo que serviría cada política con los titulares reales:
A con el puntaje de producción (``engagement.ranking.puntuar``) y B con su
fórmula de reacciones. Como todavía no hay modelo de uplift, ``prob_resuelve``
se aproxima con un léxico de contenido que ayuda a actuar o verificar; el panel
lo dice.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone

from engagement.esquemas import EMOCIONES, Candidato, Necesidad
from engagement.ranking import PesosRanking, puntuar
from simulador.politica_b import reacciones

from .taxonomia import SIN_SUBTEMA, SIN_TEMA, TAXONOMIA

try:
    from zoneinfo import ZoneInfo

    ZONA = ZoneInfo("America/Mexico_City")
except Exception:  # noqa: BLE001
    ZONA = timezone.utc

NEC = {"furia": Necesidad.ACCION, "miedo": Necesidad.CERTEZA, "antipatia": Necesidad.CONTACTO}


def _dia(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(ZONA).date().isoformat()


def _vacio():
    return {"items": 0, **{e: 0 for e in EMOCIONES}, **{f"peso_{e}": 0.0 for e in EMOCIONES}}


def _titular(o: dict) -> dict:
    return {"titulo": o["titulo"], "url": o.get("url"), "fuente": o["fuente"], "pais": o["pais"], "fecha": _dia(o["fecha_pub"]),
            "emociones": {r["emocion"]: r["intensidad"] for r in o["registros"]}}


def generar_resumen(obs: list[dict], ahora: datetime, dias: int, corrida: dict) -> dict:
    orden_temas = list(TAXONOMIA) + [SIN_TEMA]
    sub: dict[tuple[str, str], dict] = {}

    def celda(t, s):
        if (t, s) not in sub:
            sub[(t, s)] = {"tema": t, "subtema": s, "por_pais": defaultdict(_vacio), "intensidades": defaultdict(list),
                           "noticias": []}
        return sub[(t, s)]

    serie: dict[tuple[str, str], dict] = defaultdict(_vacio)
    objetivos = Counter()
    for o in obs:
        c = celda(o["tema"], o["subtema"])
        c["por_pais"][o["pais"]]["items"] += 1
        d = serie[(_dia(o["fecha_pub"]), o["pais"])]
        d["items"] += 1
        for r in o["registros"]:
            cr = celda(r["tema"], r["subtema"])
            pp = cr["por_pais"][o["pais"]]
            pp[r["emocion"]] += 1
            pp[f"peso_{r['emocion']}"] += round(r["intensidad"] * o["confianza"], 4)
            cr["intensidades"][r["emocion"]].append(r["intensidad"])
            d[r["emocion"]] += 1
        if o["fuente_tipo"] == "noticia":
            c["noticias"].append(o)
            for x in o.get("objetivos", []):
                objetivos[x] += 1

    temas_out = []
    for t in orden_temas:
        subs = [v for (tt, _), v in sub.items() if tt == t]
        if not subs:
            continue
        orden_sub = list(TAXONOMIA.get(t, {SIN_SUBTEMA: None}))
        subs.sort(key=lambda v: orden_sub.index(v["subtema"]) if v["subtema"] in orden_sub else 99)
        lista = []
        for v in subs:
            noticias = v["noticias"]
            conteo = Counter()
            for p in v["por_pais"].values():
                for e in EMOCIONES:
                    conteo[e] += p[e]
            emo_dom = max(EMOCIONES, key=lambda e: conteo[e]) if sum(conteo.values()) else None
            emocionales = sorted([o for o in noticias if o["registros"]],
                                 key=lambda o: -max(r["intensidad"] for r in o["registros"]))
            a_sirve, b_sirve = [], []
            if emo_dom and noticias:
                nec = NEC[emo_dom]
                puntajes_a, puntajes_b = [], []
                for o in noticias:
                    if not o.get("url"):
                        continue  # sólo titulares que se pueden enlazar
                    activacion = max(o["emociones"].values())
                    cand = Candidato(o["id"], o["titulo"], {nec: o.get("resolutivo", 0.0)}, 0.5, activacion, o["subtema"])
                    puntajes_a.append((puntuar(cand, nec, 1.0, PesosRanking(desarrollo=0.0)), o))
                    puntajes_b.append((reacciones(activacion, activacion), o))
                # A sólo muestra lo que tiene alguna evidencia de ayudar a actuar o verificar
                a_sirve = [dict(_titular(o), puntaje=round(s, 3)) for s, o in sorted(puntajes_a, key=lambda x: -x[0])
                           if s > 0 and o.get("resolutivo", 0) > 0][:3]
                b_sirve = [dict(_titular(o), puntaje=round(s, 3)) for s, o in sorted(puntajes_b, key=lambda x: -x[0])[:3]]
            lista.append({
                "subtema": v["subtema"],
                "por_pais": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in p.items()}
                             for k, p in sorted(v["por_pais"].items())},
                "intensidad_media": {e: round(sum(x) / len(x), 3) for e, x in v["intensidades"].items() if x},
                "emocion_dominante": emo_dom,
                "titulares": [_titular(o) for o in emocionales[:6]],
                "a_serviria": a_sirve,
                "b_serviria": b_sirve,
            })
        temas_out.append({"tema": t, "subtemas": lista})

    # léxico vs modelo sobre todo lo de la ventana (sin etiqueta humana: sólo cuánto marca cada uno y si coinciden)
    detectores: dict = {}
    nombres = sorted({d for o in obs for d in o.get("detectores", {})})
    for d in nombres:
        con = [o for o in obs if d in o.get("detectores", {})]
        detectores[d] = {"n": len(con), **{e: sum(1 for o in con if o["detectores"][d].get(e, 0) >= 0.5) for e in EMOCIONES},
                         "alguna": sum(1 for o in con if any(o["detectores"][d].get(e, 0) >= 0.5 for e in EMOCIONES))}
    acuerdo = None
    if len(nombres) >= 2:
        a, b = nombres[0], nombres[1]
        ambos = [o for o in obs if a in o.get("detectores", {}) and b in o.get("detectores", {})]
        pos = lambda o, d: any(o["detectores"][d].get(e, 0) >= 0.5 for e in EMOCIONES)  # noqa: E731
        acuerdo = {"detectores": [a, b], "n": len(ambos),
                   "ambos": sum(1 for o in ambos if pos(o, a) and pos(o, b)),
                   f"solo_{a}": sum(1 for o in ambos if pos(o, a) and not pos(o, b)),
                   f"solo_{b}": sum(1 for o in ambos if pos(o, b) and not pos(o, a)),
                   "ninguno": sum(1 for o in ambos if not pos(o, a) and not pos(o, b))}

    paises = Counter(o["pais"] for o in obs)
    return {
        "generado": ahora.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
        "ventana_dias": dias,
        "emociones": list(EMOCIONES),
        "totales": {
            "items": len(obs),
            "con_emocion": sum(1 for o in obs if o["registros"]),
            "registros": sum(len(o["registros"]) for o in obs),
            "por_pais": dict(paises),
            "por_tipo": dict(Counter(o["fuente_tipo"] for o in obs)),
            "por_idioma": dict(Counter(o["idioma"] for o in obs)),
        },
        "temas": temas_out,
        "serie_diaria": [{"fecha": f, "pais": p, **v} for (f, p), v in sorted(serie.items())],
        "objetivos": [{"objetivo": k, "n": n} for k, n in objetivos.most_common(15)],
        "detectores": detectores,
        "acuerdo_detectores": acuerdo,
        "detector_principal": corrida.get("detector"),
        "corrida": {k: corrida[k] for k in ("fecha", "detector", "recolectados", "nuevos", "fuentes_ok", "fuentes_error")
                    if k in corrida},
        "nota": ("Detector principal: " + str(corrida.get("detector", "lexico")) + ". 'A serviría' usa un proxy léxico de "
                 "contenido resolutivo, no un modelo de uplift. Foros: sólo agregados, sin texto ni usuarios."),
    }
