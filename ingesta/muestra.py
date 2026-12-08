"""Muestra estratificada de titulares para anotar a mano.

La emoción es rara en titulares (unos pocos por ciento), así que una muestra
puramente aleatoria de 300 traería muy pocos positivos para medir el recall.
Por eso se estratifica por idioma y por lo que dicen los dos detectores
(ambos positivos, sólo el léxico, sólo el modelo, ninguno) y cada titular lleva
un peso = tamaño del estrato / titulares tomados del estrato. Con esos pesos
las métricas de ``comparar`` estiman lo que pasaría sobre todos los titulares
(estimador de Horvitz-Thompson), no sólo sobre la muestra.

La muestra no incluye lo que dijo cada detector: quien anota no debe verlo.
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

ESTRATOS = ("L+M+", "L+M-", "L-M+", "L-M-")
FRACCION = {"L+M+": 0.2, "L+M-": 0.2, "L-M+": 0.2, "L-M-": 0.4}
ORDEN_SOBRANTE = ("L-M-", "L-M+", "L+M-", "L+M+")


def positivo(puntajes: dict, umbral: float = 0.5) -> bool:
    return any(puntajes.get(k, 0) >= umbral for k in ("furia", "miedo", "antipatia"))


def estrato(r: dict, detectores=("lexico", "pysentimiento"), umbral: float = 0.5) -> str:
    a, b = (positivo(r["detectores"][d], umbral) for d in detectores)
    return f"L{'+' if a else '-'}M{'+' if b else '-'}"


def elegibles(obs: list[dict], detectores=("lexico", "pysentimiento")) -> list[dict]:
    return [r for r in obs if r["fuente_tipo"] == "noticia" and r.get("titulo")
            and all(d in r.get("detectores", {}) for d in detectores)]


def crear(obs: list[dict], n: int = 300, semilla: int = 7, umbral: float = 0.5,
          detectores=("lexico", "pysentimiento")) -> dict:
    rng = random.Random(semilla)
    pool = elegibles(obs, detectores)
    idiomas = sorted({r["idioma"] for r in pool})
    grupos: dict[tuple[str, str], list[dict]] = {}
    for r in pool:
        grupos.setdefault((r["idioma"], estrato(r, detectores, umbral)), []).append(r)
    elegidos, resumen = [], []
    for idioma in idiomas:
        n_i = n // len(idiomas)
        tam = {e: len(grupos.get((idioma, e), [])) for e in ESTRATOS}
        toma = {e: min(tam[e], round(n_i * FRACCION[e])) for e in ESTRATOS}
        sobra = n_i - sum(toma.values())
        for e in ORDEN_SOBRANTE:
            extra = min(sobra, tam[e] - toma[e])
            toma[e] += extra
            sobra -= extra
        for e in ESTRATOS:
            if not toma[e]:
                continue
            sel = rng.sample(grupos[(idioma, e)], toma[e])
            peso = tam[e] / toma[e]
            resumen.append({"idioma": idioma, "estrato": e, "N": tam[e], "n": toma[e], "peso": round(peso, 4)})
            for r in sel:
                elegidos.append({"id": r["id"], "titulo": r["titulo"], "idioma": r["idioma"], "pais": r["pais"],
                                 "fuente": r["fuente"], "peso": round(peso, 4)})
    rng.shuffle(elegidos)
    return {"n": len(elegidos), "umbral_estratos": umbral, "detectores": list(detectores),
            "estratos": resumen, "items": elegidos}


def asegurar(raiz: str | Path, obs: list[dict], cfg: dict, ahora: datetime) -> str:
    """Crea data/anotacion/muestra.json si no existe y ya hay puntajes de ambos detectores."""
    destino = Path(raiz) / "anotacion" / "muestra.json"
    if destino.exists():
        return "existente"
    n = cfg.get("n_muestra", 300)
    pool = elegibles(obs)
    if len(pool) < n:
        return f"pendiente: {len(pool)} titulares con ambos detectores, se necesitan {n}"
    m = crear(obs, n, cfg.get("semilla", 7))
    m["creada"] = ahora.isoformat()
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"creada ({m['n']} titulares)"
