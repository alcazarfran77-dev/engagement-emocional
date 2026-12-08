"""Compara los detectores contra la muestra anotada a mano.

    python -m ingesta.comparar --datos data

Lee ``anotacion/muestra.json``, las etiquetas ``anotacion/etiquetas_*.json``
(una por anotador) y el puntaje que cada detector guardó para esos titulares.
Escribe ``anotacion/comparacion.json`` y ``anotacion/comparacion.md``.

Formato de etiquetas:
    {"anotador": "Fran", "etiquetas": {"<id>": {"e": ["furia"], "omitido": false}, ...}}

Métricas por detector y emoción (y "alguna"): precisión, recall y F1
ponderados con los pesos de la muestra (estiman el desempeño sobre todos los
titulares), kappa de Cohen contra la etiqueta humana (sin ponderar), y el umbral
que maximiza F1. Con dos o más anotadores, kappa entre anotadores: si es bajo,
el problema está en la definición de la etiqueta, no en el detector.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from .almacen import Almacen

EMOS = ("furia", "miedo", "antipatia")
CLASES = EMOS + ("alguna",)


def cargar_etiquetas(raiz: Path) -> dict[str, dict]:
    salida = {}
    for f in sorted((raiz / "anotacion").glob("etiquetas_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        salida[d.get("anotador") or f.stem.removeprefix("etiquetas_")] = d.get("etiquetas", {})
    return salida


def _y(etq: dict, clase: str) -> bool:
    e = set(etq.get("e", []))
    return bool(e & set(EMOS)) if clase == "alguna" else clase in e


def _p(puntajes: dict, clase: str, umbral: float) -> bool:
    if clase == "alguna":
        return any(puntajes.get(k, 0) >= umbral for k in EMOS)
    return puntajes.get(clase, 0) >= umbral


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def metricas(y: list[bool], p: list[bool], w: list[float]) -> dict:
    tp = sum(wi for yi, pi, wi in zip(y, p, w) if yi and pi)
    fp = sum(wi for yi, pi, wi in zip(y, p, w) if not yi and pi)
    fn = sum(wi for yi, pi, wi in zip(y, p, w) if yi and not pi)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    r = lambda x: None if x is None else round(x, 3)  # noqa: E731
    return {"precision": r(prec), "recall": r(rec), "f1": r(f1), "kappa": kappa(y, p),
            "positivos_humano": sum(y), "positivos_detector": sum(p), "n": len(y)}


def consenso(etiquetas: dict[str, dict], item_id: str) -> dict | None:
    """Mayoría entre anotadores que no omitieron el titular; empate cuenta como positivo."""
    votos = [e[item_id] for e in etiquetas.values() if item_id in e and not e[item_id].get("omitido")]
    if not votos:
        return None
    marcadas = [k for k in EMOS if 2 * sum(k in v.get("e", []) for v in votos) >= len(votos)]
    return {"e": marcadas, "votos": len(votos)}


def comparar(raiz: str | Path, umbral: float = 0.5) -> dict:
    raiz = Path(raiz)
    muestra = json.loads((raiz / "anotacion" / "muestra.json").read_text(encoding="utf-8"))
    etiquetas = cargar_etiquetas(raiz)
    al = Almacen(raiz)
    por_id = {r["id"]: r for f in al._archivos() for r in al.leer_archivo(f)}
    detectores = muestra.get("detectores", ["lexico", "pysentimiento"])

    filas = []
    for it in muestra["items"]:
        c = consenso(etiquetas, it["id"])
        r = por_id.get(it["id"])
        if c is None or r is None or not all(d in r.get("detectores", {}) for d in detectores):
            continue
        filas.append((it, c, r))

    res: dict = {"anotadores": list(etiquetas), "anotados": len(filas), "muestra": muestra["n"],
                 "umbral": umbral, "detectores": {}, "por_idioma": {}, "umbral_optimo": {}}
    w = [it["peso"] for it, _, _ in filas]
    for d in detectores:
        res["detectores"][d] = {}
        for clase in CLASES:
            y = [_y(c, clase) for _, c, _ in filas]
            p = [_p(r["detectores"][d], clase, umbral) for _, _, r in filas]
            res["detectores"][d][clase] = metricas(y, p, w)
            mejor = None
            for t in [x / 20 for x in range(2, 19)]:
                m = metricas(y, [_p(r["detectores"][d], clase, t) for _, _, r in filas], w)
                if m["f1"] is not None and (mejor is None or m["f1"] > mejor["f1"]):
                    mejor = {"umbral": t, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"]}
            res["umbral_optimo"].setdefault(d, {})[clase] = mejor
        for idioma in sorted({it["idioma"] for it, _, _ in filas}):
            sub = [(it, c, r) for it, c, r in filas if it["idioma"] == idioma]
            y = [_y(c, "alguna") for _, c, _ in sub]
            p = [_p(r["detectores"][d], "alguna", umbral) for _, _, r in sub]
            res["por_idioma"].setdefault(idioma, {})[d] = metricas(y, p, [it["peso"] for it, _, _ in sub])

    # prevalencia estimada (ponderada) según las personas
    tw = sum(w) or 1
    res["prevalencia_humana"] = {clase: round(sum(wi for (it, c, _), wi in zip(filas, w) if _y(c, clase)) / tw, 4)
                                 for clase in CLASES}
    # acuerdo entre anotadores
    acuerdo = {}
    for a, b in combinations(etiquetas, 2):
        comunes = [i for i in etiquetas[a] if i in etiquetas[b]
                   and not etiquetas[a][i].get("omitido") and not etiquetas[b][i].get("omitido")]
        acuerdo[f"{a} · {b}"] = {"n": len(comunes), **{clase: kappa([_y(etiquetas[a][i], clase) for i in comunes],
                                                                     [_y(etiquetas[b][i], clase) for i in comunes])
                                                        for clase in CLASES}}
    res["acuerdo_anotadores"] = acuerdo
    return res


def como_markdown(c: dict) -> str:
    nombres = {"furia": "Furia", "miedo": "Miedo", "antipatia": "Antipatía", "alguna": "Alguna emoción"}
    f = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    lineas = [f"# Léxico vs modelo contra anotación humana", "",
              f"{c['anotados']} de {c['muestra']} titulares anotados por {', '.join(c['anotadores'])}. "
              f"Umbral {c['umbral']}. Precisión, recall y F1 ponderados por estrato (estiman el desempeño sobre "
              f"todos los titulares); kappa sin ponderar.", "",
              "| Emoción | Detector | Precisión | Recall | F1 | Kappa | Positivos (humano / detector) | Mejor umbral (F1) |",
              "|---|---|---|---|---|---|---|---|"]
    for clase in CLASES:
        for d, m in c["detectores"].items():
            mm, u = m[clase], c["umbral_optimo"][d][clase]
            mejor = "–" if not u else "{:.2f} → F1 {:.2f}".format(u["umbral"], u["f1"])
            lineas.append(f"| {nombres[clase]} | {d} | {f(mm['precision'])} | {f(mm['recall'])} | {f(mm['f1'])} | "
                          f"{f(mm['kappa'])} | {mm['positivos_humano']} / {mm['positivos_detector']} | {mejor} |")
    lineas += ["", "Prevalencia estimada según las personas: " +
               ", ".join(f"{nombres[k]} {v:.1%}" for k, v in c["prevalencia_humana"].items())]
    if c["acuerdo_anotadores"]:
        lineas += ["", "Acuerdo entre anotadores (kappa): " + "; ".join(
            f"{par} (n={v['n']}): " + ", ".join(f"{nombres[k]} {f(v[k])}" for k in CLASES)
            for par, v in c["acuerdo_anotadores"].items())]
    return "\n".join(lineas) + "\n"


def si_hay_etiquetas(raiz: str | Path) -> str | None:
    raiz = Path(raiz)
    if not (raiz / "anotacion" / "muestra.json").exists() or not cargar_etiquetas(raiz):
        return None
    c = comparar(raiz)
    (raiz / "anotacion" / "comparacion.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    (raiz / "anotacion" / "comparacion.md").write_text(como_markdown(c), encoding="utf-8")
    return f"{c['anotados']} titulares anotados comparados"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", default="data")
    a = ap.parse_args(argv)
    r = si_hay_etiquetas(a.datos)
    print(r or "Sin muestra o sin etiquetas todavía.")
    if r:
        print((Path(a.datos) / "anotacion" / "comparacion.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
