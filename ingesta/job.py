"""Job diario: recolecta, analiza, categoriza, guarda, resume y compara detectores.

    python -m ingesta.job --config config/fuentes.json --datos data

Pasos:
1. Recolecta noticias y foros (``recolector``).
2. Analiza en lote con el detector principal y guarda también el puntaje de los
   demás detectores configurados, para poder compararlos.
3. Rellena los registros de la ventana a los que les falte el puntaje de algún
   detector (por ejemplo, los que se guardaron antes de agregar el modelo).
4. Regenera ``resumen.json``.
5. Si no existe, crea la muestra para anotación a mano; si ya hay etiquetas,
   calcula la comparación contra ellas.

Credenciales opcionales de Reddit por variables de entorno
(REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET).

Privacidad: de las noticias se guarda el titular, el medio y lo derivado; la
liga sólo si el titular se muestra. De los foros sólo lo derivado (emociones,
tema, subtema, subreddit, fecha): ni texto, ni título, ni liga, ni usuario.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from engagement.deteccion.idioma import detectar_idioma

from . import comparar as comparar_mod
from . import muestra as muestra_mod
from .almacen import Almacen
from .detectores import construir
from .procesar import Analisis, Analizador, resolutivo
from .recolector import Item, obtener_http, recolectar
from .resumen import generar_resumen

IDIOMAS = ("es", "en")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def puntajes_lote(detector, entradas: list[tuple[str, str]]) -> list[dict]:
    """Puntaje global por texto (sin categorizar) de un detector, agrupando por idioma."""
    salida: list[dict | None] = [None] * len(entradas)
    por_idioma: dict[str, list[int]] = {}
    for i, (_, idioma) in enumerate(entradas):
        por_idioma.setdefault(idioma, []).append(i)
    for idioma, indices in por_idioma.items():
        for i, rt in zip(indices, detector.detectar_lote([entradas[i][0] for i in indices], idioma)):
            salida[i] = {**{k: round(v, 3) for k, v in rt.probs.items()}, "conf": round(rt.confianza, 3)}
    return salida  # type: ignore[return-value]


def construir_registro(it: Item, idioma: str, a: Analisis, otros: dict[str, dict], principal: str,
                       fecha_ingesta: str) -> dict:
    d = a.como_dict()
    detectores = {principal: {**d["emociones"], "conf": d["confianza"]}, **otros}
    r = {
        "id": it.id,
        "fecha_pub": it.fecha_pub,
        "fecha_ingesta": fecha_ingesta,
        "pais": it.pais,
        "idioma": idioma,
        "fuente_tipo": it.fuente_tipo,
        "fuente": it.fuente,
        "detector": principal,
        "emociones": d["emociones"],
        "confianza": d["confianza"],
        "detectores": detectores,
        "tema": d["tema"],
        "subtema": d["subtema"],
        "conf_tema": d["conf_tema"],
        "registros": d["registros"],
    }
    if it.fuente_tipo == "noticia":
        # El titular se guarda siempre (permite reprocesar). La liga, los objetivos y la consulta
        # sólo cuando el titular se va a mostrar: con emoción o con contenido resolutivo.
        res = resolutivo(it.titulo, idioma)
        r["titulo"] = it.titulo
        if d["registros"] or res > 0:
            r.update(objetivos=d["objetivos"], consulta=it.consulta, resolutivo=res)
            if it.url:
                r["url"] = it.url
    return r


def analizar_items(items: list[Item], analizador: Analizador, detectores: dict, principal: str,
                   fechas_ingesta: list[str]) -> list[dict]:
    if not items:
        return []
    # sólo español e inglés: es lo que cubren el léxico, la taxonomía y los modelos
    entradas = [(it.texto, detectar_idioma(it.texto, por_defecto=it.idioma if it.idioma in IDIOMAS else "es"))
                for it in items]
    analisis = analizador.analizar_lote(entradas)
    otros = {n: puntajes_lote(d, entradas) for n, d in detectores.items() if n != principal}
    return [construir_registro(it, entradas[i][1], analisis[i], {n: otros[n][i] for n in otros}, principal,
                               fechas_ingesta[i]) for i, it in enumerate(items)]


def a_registro(it: Item, analizador: Analizador, ahora: datetime, detectores: dict | None = None,
               principal: str | None = None) -> dict:
    principal = principal or analizador.nombre
    detectores = detectores or {principal: analizador.detector}
    return analizar_items([it], analizador, detectores, principal, [_iso(ahora)])[0]


def item_de_registro(r: dict) -> Item:
    return Item(r["id"], "noticia", r["fuente"], r["pais"], r["idioma"], r["titulo"], r["titulo"], r.get("url"),
                r["fecha_pub"], r.get("consulta"))


def rellenar(almacen: Almacen, analizador: Analizador, detectores: dict, principal: str, desde: datetime) -> int:
    """Re-analiza las noticias de la ventana que no tengan el puntaje de todos los detectores o
    que se hayan registrado con otro detector principal. Los foros no se pueden (no guardan texto)."""
    total = 0
    corte = desde.date().isoformat()
    for f in almacen._archivos():
        if almacen._dia(f) < corte:
            continue
        regs = almacen.leer_archivo(f)
        pendientes = [i for i, r in enumerate(regs) if r["fuente_tipo"] == "noticia" and r.get("titulo") and (
            r.get("detector") != principal or not set(detectores) <= set(r.get("detectores", {})))]
        if not pendientes:
            continue
        nuevos = analizar_items([item_de_registro(regs[i]) for i in pendientes], analizador, detectores, principal,
                                [regs[i]["fecha_ingesta"] for i in pendientes])
        for i, n in zip(pendientes, nuevos):
            regs[i] = n
        almacen.reescribir(f, regs)
        total += len(pendientes)
    return total


def correr(config: dict, datos: str | Path, obtener=obtener_http, ahora: datetime | None = None,
           credenciales: dict | None = None, pausa: float | None = None, fabrica=None) -> dict:
    ahora = ahora or datetime.now(timezone.utc)
    principal, detectores, estado_det = construir(config, fabrica)
    analizador = Analizador(detectores[principal])
    items, estado = recolectar(config, obtener, credenciales if credenciales is not None else dict(os.environ), pausa)
    almacen = Almacen(datos)
    vistos = almacen.ids_existentes()
    unicos = []
    for it in items:
        if it.id not in vistos:
            vistos.add(it.id)
            unicos.append(it)
    nuevos = analizar_items(unicos, analizador, detectores, principal, [_iso(ahora)] * len(unicos))
    almacen.agregar(nuevos)
    dias = config.get("dias_resumen", 30)
    rellenados = rellenar(almacen, analizador, detectores, principal, ahora - timedelta(days=dias))
    purgados = almacen.purgar(config.get("retencion_meses", 12), ahora)
    estado_total = estado_det + estado
    corrida = {
        "fecha": _iso(ahora),
        "detector": principal,
        "detectores": list(detectores),
        "recolectados": len(items),
        "nuevos": len(nuevos),
        "con_emocion": sum(1 for r in nuevos if r["registros"]),
        "rellenados": rellenados,
        "fuentes_ok": sum(1 for e in estado if e["ok"]),
        "fuentes_error": sum(1 for e in estado if not e["ok"]),
        "purgados": purgados,
        "estado": estado_total,
    }
    obs = almacen.leer_desde(ahora - timedelta(days=dias))
    almacen.guardar_json("resumen.json", generar_resumen(obs, ahora, dias, corrida))
    anot = config.get("anotacion", {})
    if anot.get("activa", True):
        corrida["muestra"] = muestra_mod.asegurar(almacen.raiz, obs, anot, ahora)
        corrida["comparacion"] = comparar_mod.si_hay_etiquetas(almacen.raiz)
    almacen.guardar_json("ultima_corrida.json", corrida)
    return corrida


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingesta diaria del observatorio emocional")
    ap.add_argument("--config", default="config/fuentes.json")
    ap.add_argument("--datos", default="data")
    a = ap.parse_args(argv)
    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    c = correr(config, a.datos)
    print(f"Detector {c['detector']} · recolectados {c['recolectados']} · nuevos {c['nuevos']} · "
          f"con emoción {c['con_emocion']} · rellenados {c['rellenados']} · fuentes ok {c['fuentes_ok']} · "
          f"con error {c['fuentes_error']} · muestra {c.get('muestra')} · comparación {c.get('comparacion')}")
    for e in c["estado"]:
        if not e["ok"]:
            print(f"  ✕ {e['fuente']}: {e.get('error', '')}")
    return 1 if c["fuentes_ok"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
