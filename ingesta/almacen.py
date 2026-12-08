"""Almacenamiento en el repositorio: un archivo JSONL comprimido por día de ingesta.

Cada archivo diario se escribe una vez y no se vuelve a tocar, así la historia de
git guarda cada día una sola vez (unos cientos de KB comprimidos). El panel sólo
lee ``resumen.json``; los archivos diarios sirven para recalcular y reprocesar.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path

PATRON = "????-??-??.jsonl.gz"


class Almacen:
    def __init__(self, raiz: str | Path):
        self.raiz = Path(raiz)
        self.dir_obs = self.raiz / "observaciones"
        self.dir_obs.mkdir(parents=True, exist_ok=True)

    def _archivos(self) -> list[Path]:
        return sorted(self.dir_obs.glob(PATRON))

    @staticmethod
    def _dia(f: Path) -> str:
        return f.name[:10]

    def archivo(self, fecha_iso: str) -> Path:
        return self.dir_obs / f"{fecha_iso[:10]}.jsonl.gz"

    @staticmethod
    def leer_archivo(f: Path) -> list[dict]:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def ids_existentes(self, dias: int = 45) -> set[str]:
        return {r["id"] for f in self._archivos()[-dias:] for r in self.leer_archivo(f)}

    def agregar(self, registros: list[dict]) -> int:
        por_archivo: dict[Path, list[str]] = {}
        for r in registros:
            por_archivo.setdefault(self.archivo(r["fecha_ingesta"]), []).append(json.dumps(r, ensure_ascii=False))
        for f, lineas in por_archivo.items():
            with gzip.open(f, "at", encoding="utf-8") as fh:  # una segunda corrida el mismo día agrega un miembro gzip
                fh.write("\n".join(lineas) + "\n")
        return len(registros)

    def reescribir(self, f: Path, registros: list[dict]) -> None:
        with gzip.open(f, "wt", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registros))

    def leer_desde(self, desde: datetime) -> list[dict]:
        corte = desde.date().isoformat()
        limite = desde.isoformat()
        salida = []
        for f in self._archivos():
            if self._dia(f) < corte:
                continue
            salida.extend(r for r in self.leer_archivo(f) if r.get("fecha_pub", r["fecha_ingesta"]) >= limite)
        return salida

    def purgar(self, retencion_meses: int, ahora: datetime) -> list[str]:
        """Borra los días fuera de la retención (los datos no se guardan para siempre)."""
        y, m = ahora.year, ahora.month - retencion_meses
        while m <= 0:
            y, m = y - 1, m + 12
        corte = f"{y:04d}-{m:02d}"
        borrados = []
        for f in self._archivos():
            if self._dia(f)[:7] < corte:
                f.unlink()
                borrados.append(f.name)
        return borrados

    def guardar_json(self, nombre: str, obj) -> Path:
        p = self.raiz / nombre
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        return p
