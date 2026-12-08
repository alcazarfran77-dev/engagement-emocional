"""Corre el simulador con las tres políticas y escribe resultados y brújula.

    python simular.py                       # 600 agentes, 12 semanas
    python simular.py --agentes 1000 --semanas 26 --peso-malestar 0.3 --salida resultados/
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import pathlib
import time

import numpy as np

from engagement.guardrails import Guardrails, MetricasVentana
from engagement.horizonte import brujula, como_texto
from engagement.presupuesto import calibrar_tope
from simulador.motor import NOMBRES, POLITICAS, ParametrosSim, comparar

COLUMNAS = ["semana", "activos", "sesiones_por_activo", "minutos_por_activo", "minutos_totales", "satisfaccion",
            "delta_arousal", "acciones_por_activo", "retorno_valioso", "abandono", "carga", "autonomia",
            "contribuciones_por_activo", "hostilidad_por_activo"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agentes", type=int, default=600)
    ap.add_argument("--semanas", type=int, default=12)
    ap.add_argument("--tope", type=float, default=1.0)
    ap.add_argument("--peso-malestar", type=float, default=0.8)
    ap.add_argument("--habituacion", type=float, default=0.02)
    ap.add_argument("--sin-escalera", action="store_true")
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    p = ParametrosSim(n_agentes=a.agentes, semanas=a.semanas, tope=a.tope, peso_malestar=a.peso_malestar,
                      habituacion=a.habituacion, escalera=not a.sin_escalera, semilla=a.semilla)
    t0 = time.time()
    res = comparar(p)
    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    with open(salida / "resultados_semanales.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["politica"] + COLUMNAS)
        for pol, r in res.items():
            for i in range(p.semanas):
                w.writerow([pol, i + 1] + [round(float(r.semanal[c][i]), 5) for c in COLUMNAS[1:]])

    reporte = [f"# Simulación · {p.n_agentes} agentes · {p.semanas} semanas · {time.time() - t0:.1f} s", "",
               "Parámetros: " + ", ".join(f"{k}={v}" for k, v in dataclasses.asdict(p).items()), "",
               "Los parámetros son ilustrativos. Lo que sigue es lo que el modelo implica bajo ellos, "
               "no evidencia sobre personas reales.", ""]

    A, B = res["A"].semanal, res["B"].semanal
    cruce = next((i + 1 for i in range(p.semanas) if B["minutos_totales"][i] < A["minutos_totales"][i]), None)
    reporte += ["## El costo de maximizar", "",
                f"- Minutos por persona activa, semana 1: A {A['minutos_por_activo'][0]:.1f} · "
                f"B {B['minutos_por_activo'][0]:.1f} ({B['minutos_por_activo'][0] / A['minutos_por_activo'][0]:.1f}×).",
                f"- Personas activas en la semana {p.semanas}: A {A['activos'][-1]:.0%} · B {B['activos'][-1]:.0%}.",
                f"- Tiempo total de B por debajo de A desde la semana: {cruce or 'no cruza en el periodo'}.",
                f"- Satisfacción media por sesión: A {np.nanmean(A['satisfaccion']):.2f} · "
                f"B {np.nanmean(B['satisfaccion']):.2f}.",
                f"- Autonomía al final (0 a 1): A {A['autonomia'][-1]:.2f} · B {B['autonomia'][-1]:.2f}.", ""]

    reporte += ["## Brújula de horizonte (segunda mitad del periodo)", "", "```"]
    for pol, r in res.items():
        reporte.append(como_texto(NOMBRES[pol], brujula(r.paneles)))
        reporte.append("")
    reporte.append("```")

    reporte += ["", "## Límites", ""]
    for pol, r in res.items():
        objetivos = [o for o, n in r.exposicion_objetivos.items() for _ in range(n)]
        alertas = Guardrails().evaluar(MetricasVentana(sesiones=1, reportes=0, objetivos_antipatia=objetivos))
        txt = "; ".join(f"{x.limite} {x.valor:.0%} sobre «{x.detalle}»" for x in alertas) or "sin alertas"
        reporte.append(f"- {NOMBRES[pol]}: exposición a hostilidad dirigida {sum(r.exposicion_objetivos.values())} · {txt}")

    tope = calibrar_tope(res["A"].sesiones_arousal, res["A"].sesiones_satisfaccion)
    if tope:
        reporte += ["", f"Tope sugerido por las sesiones de A (arousal acumulado a partir del cual la "
                        f"satisfacción deja de subir): {tope:.2f}. Ojo: el arousal acumulado crece con el número "
                        f"de elementos vistos; con datos reales, controla por largo de sesión antes de fijar el tope.", ""]
    texto = "\n".join(reporte)
    (salida / "reporte_horizonte.md").write_text(texto, encoding="utf-8")
    print(texto)
    print(f"\nArchivos en {salida.resolve()}")


if __name__ == "__main__":
    main()
