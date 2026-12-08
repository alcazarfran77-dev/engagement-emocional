"""Reprocesa lo ya guardado con el detector y la taxonomía actuales.

    python -m ingesta.reprocesar --datos data [--migrar-mensual]

Útil cuando mejora el léxico o cambia la taxonomía: re-analiza cada noticia
desde su titular y regenera ``resumen.json``. Los registros de foros no se
pueden reprocesar porque de ellos nunca se guarda el texto. ``--migrar-mensual``
convierte el formato antiguo (``AAAA-MM.jsonl``) al diario comprimido.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .almacen import Almacen
from .detectores import construir
from .job import analizar_items, item_de_registro
from .procesar import Analizador
from .resumen import generar_resumen


def reanalizar_lote(regs: list[dict], analizador: Analizador, detectores: dict, principal: str) -> list[dict]:
    idx = [i for i, r in enumerate(regs) if r["fuente_tipo"] == "noticia" and r.get("titulo")]
    nuevos = analizar_items([item_de_registro(regs[i]) for i in idx], analizador, detectores, principal,
                            [regs[i]["fecha_ingesta"] for i in idx])
    salida = list(regs)
    for i, n in zip(idx, nuevos):
        salida[i] = n
    return salida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", default="data")
    ap.add_argument("--config", default="config/fuentes.json")
    ap.add_argument("--migrar-mensual", action="store_true")
    a = ap.parse_args(argv)
    al = Almacen(a.datos)
    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    principal, detectores, estado = construir(config)
    for e in estado:
        if not e["ok"]:
            print(f"aviso: {e['fuente']}: {e.get('error')}")
    an = Analizador(detectores[principal])
    if a.migrar_mensual:
        for f in sorted(al.dir_obs.glob("????-??.jsonl")):
            registros = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
            por_dia: dict[str, list[dict]] = {}
            for r in registros:
                por_dia.setdefault(r["fecha_ingesta"][:10], []).append(r)
            for dia, rs in por_dia.items():
                al.reescribir(al.archivo(dia), reanalizar_lote(rs, an, detectores, principal))
            f.unlink()
            print(f"migrado {f.name} -> {len(por_dia)} día(s)")
    for f in al._archivos():
        al.reescribir(f, reanalizar_lote(al.leer_archivo(f), an, detectores, principal))
    ahora = datetime.now(timezone.utc)
    dias = config.get("dias_resumen", 30)
    corrida_p = Path(a.datos) / "ultima_corrida.json"
    corrida = json.loads(corrida_p.read_text(encoding="utf-8")) if corrida_p.exists() else {}
    obs = al.leer_desde(ahora - timedelta(days=dias))
    al.guardar_json("resumen.json", generar_resumen(obs, ahora, dias, corrida))
    print(f"reprocesados {len(obs)} registros en la ventana; con emoción {sum(1 for o in obs if o['registros'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
