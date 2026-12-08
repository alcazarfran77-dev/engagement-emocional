"""Job diario: recolecta, analiza, categoriza, guarda y resume.

    python -m ingesta.job --config config/fuentes.json --datos data

Credenciales opcionales de Reddit por variables de entorno
(REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET). Sin ellas se intenta el feed Atom
público, que Reddit puede bloquear desde servidores en la nube.

Privacidad: de las noticias se guarda titular, medio, liga y lo derivado. De
los foros sólo lo derivado (emociones, tema, subtema, subreddit, fecha): ni
texto, ni título, ni liga, ni usuario.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from engagement.deteccion.idioma import detectar_idioma

from .almacen import Almacen
from .procesar import Analizador, resolutivo
from .recolector import Item, obtener_http, recolectar
from .resumen import generar_resumen


def a_registro(it: Item, analizador: Analizador, ahora: datetime) -> dict:
    idioma = detectar_idioma(it.texto, por_defecto=it.idioma)
    a = analizador.analizar(it.texto, idioma).como_dict()
    r = {
        "id": it.id,
        "fecha_pub": it.fecha_pub,
        "fecha_ingesta": ahora.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
        "pais": it.pais,
        "idioma": idioma,
        "fuente_tipo": it.fuente_tipo,
        "fuente": it.fuente,
        "emociones": a["emociones"],
        "confianza": a["confianza"],
        "tema": a["tema"],
        "subtema": a["subtema"],
        "conf_tema": a["conf_tema"],
        "registros": a["registros"],
    }
    if it.fuente_tipo == "noticia":
        # El titular se guarda siempre (permite reprocesar cuando mejore el léxico). La liga, los
        # objetivos y la consulta sólo cuando el titular se va a mostrar: con emoción o resolutivo.
        res = resolutivo(it.titulo, idioma)
        r["titulo"] = it.titulo
        if a["registros"] or res > 0:
            r.update(url=it.url, objetivos=a["objetivos"], consulta=it.consulta, resolutivo=res)
    return r


def correr(config: dict, datos: str | Path, obtener=obtener_http, ahora: datetime | None = None,
           credenciales: dict | None = None, pausa: float | None = None) -> dict:
    ahora = ahora or datetime.now(timezone.utc)
    items, estado = recolectar(config, obtener, credenciales if credenciales is not None else dict(os.environ), pausa)
    almacen = Almacen(datos)
    vistos = almacen.ids_existentes()
    analizador = Analizador()
    nuevos = []
    for it in items:
        if it.id in vistos:
            continue
        vistos.add(it.id)
        nuevos.append(a_registro(it, analizador, ahora))
    almacen.agregar(nuevos)
    purgados = almacen.purgar(config.get("retencion_meses", 12), ahora)
    dias = config.get("dias_resumen", 30)
    corrida = {
        "fecha": ahora.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
        "recolectados": len(items),
        "nuevos": len(nuevos),
        "con_emocion": sum(1 for r in nuevos if r["registros"]),
        "fuentes_ok": sum(1 for e in estado if e["ok"]),
        "fuentes_error": sum(1 for e in estado if not e["ok"]),
        "purgados": purgados,
        "estado": estado,
    }
    obs = almacen.leer_desde(ahora - timedelta(days=dias))
    almacen.guardar_json("resumen.json", generar_resumen(obs, ahora, dias, corrida))
    almacen.guardar_json("ultima_corrida.json", corrida)
    return corrida


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingesta diaria del observatorio emocional")
    ap.add_argument("--config", default="config/fuentes.json")
    ap.add_argument("--datos", default="data")
    a = ap.parse_args(argv)
    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    c = correr(config, a.datos)
    print(f"Recolectados {c['recolectados']} · nuevos {c['nuevos']} · con emoción {c['con_emocion']} · "
          f"fuentes ok {c['fuentes_ok']} · con error {c['fuentes_error']}")
    for e in c["estado"]:
        if not e["ok"]:
            print(f"  ✕ {e['fuente']}: {e.get('error', '')}")
    return 1 if c["fuentes_ok"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
