"""Almacenamiento en archivos del repositorio: JSONL por mes de ingesta + JSON de resumen."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class Almacen:
    def __init__(self, raiz: str | Path):
        self.raiz = Path(raiz)
        self.dir_obs = self.raiz / "observaciones"
        self.dir_obs.mkdir(parents=True, exist_ok=True)

    def _archivos(self) -> list[Path]:
        return sorted(self.dir_obs.glob("*.jsonl"))

    def archivo(self, fecha_iso: str) -> Path:
        return self.dir_obs / f"{fecha_iso[:7]}.jsonl"

    def ids_existentes(self, meses: int = 3) -> set[str]:
        ids: set[str] = set()
        for f in self._archivos()[-meses:]:
            for linea in f.read_text(encoding="utf-8").splitlines():
                if linea.strip():
                    ids.add(json.loads(linea)["id"])
        return ids

    def agregar(self, registros: list[dict]) -> int:
        por_archivo: dict[Path, list[str]] = {}
        for r in registros:
            por_archivo.setdefault(self.archivo(r["fecha_ingesta"]), []).append(json.dumps(r, ensure_ascii=False))
        for f, lineas in por_archivo.items():
            with f.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lineas) + "\n")
        return len(registros)

    def leer_desde(self, desde: datetime, meses: int = 3) -> list[dict]:
        limite = desde.isoformat()
        salida = []
        for f in self._archivos()[-meses:]:
            for linea in f.read_text(encoding="utf-8").splitlines():
                if linea.strip():
                    r = json.loads(linea)
                    if r.get("fecha_pub", r["fecha_ingesta"]) >= limite:
                        salida.append(r)
        return salida

    def purgar(self, retencion_meses: int, ahora: datetime) -> list[str]:
        """Borra los meses fuera de la retención (los datos no se guardan para siempre)."""
        y, m = ahora.year, ahora.month - retencion_meses
        while m <= 0:
            y, m = y - 1, m + 12
        corte = f"{y:04d}-{m:02d}"
        borrados = []
        for f in self._archivos():
            if f.stem < corte:
                f.unlink()
                borrados.append(f.name)
        return borrados

    def guardar_json(self, nombre: str, obj) -> Path:
        p = self.raiz / nombre
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        return p
