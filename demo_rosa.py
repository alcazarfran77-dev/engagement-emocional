"""Rosa de punta a punta: detección, necesidad, ranking, presupuesto y feed.

    python demo_rosa.py
"""
from engagement.desarrollo import PerfilDesarrollo
from engagement.deteccion import DetectorEmocional
from engagement.ejemplos import ROSA_CONDUCTA, ROSA_TEXTO, candidatos_rosa
from engagement.esquemas import Necesidad
from engagement.necesidad import necesidades
from engagement.ranking import PesosRanking, puntuar
from engagement.servicio import ServicioEngagement
from simulador.politica_b import reacciones

A = Necesidad.ACCION
LINEA = "─" * 92


def main():
    print(LINEA)
    print("Rosa escribe:\n  " + ROSA_TEXTO)
    e = DetectorEmocional().detectar(ROSA_TEXTO, ROSA_CONDUCTA)
    print(LINEA)
    print("1. Detección (texto + conducta + fusión)")
    for k, v in e.como_dict().items():
        print(f"   {k:<20} {v}")
    necs = necesidades(e)
    print(f"\n2. Necesidades: {[n.value for n in necs]}  (primaria, lugar reservado, un elemento si hay espacio)")

    print(LINEA)
    print("3. Puntaje bajo la necesidad primaria (Acción)")
    print(f"   {'Candidato':<64}{'v1':>8}{'v2':>8}  peldaño")
    perfil = PerfilDesarrollo()
    for c in sorted(candidatos_rosa(), key=lambda c: -puntuar(c, A, perfil=perfil, intensidad=e.furia)):
        v1 = puntuar(c, A, pesos=PesosRanking(desarrollo=0.0))
        v2 = puntuar(c, A, perfil=perfil, intensidad=e.furia)
        print(f"   {c.titulo[:62]:<64}{v1:>8.3f}{v2:>8.3f}  {c.nivel_desarrollo}")
    print("   v1 = fórmula del documento original · v2 = con escalera de desarrollo (Rosa empieza en peldaño 0)")

    print(LINEA)
    svc = ServicioEngagement(politica="HIBRIDA", k=6)
    svc.otorgar("rosa")
    r = svc.feed("rosa", ROSA_TEXTO, candidatos_rosa(), ROSA_CONDUCTA)
    print("4. Feed de Rosa · política Híbrida (A + presupuesto de arousal)")
    for el in r.elementos:
        print(f"   {el.posicion}. {el.titulo[:56]:<58} arousal {el.arousal:.2f} · {el.peldano}")
        print(f"      motivo: {el.motivo}")
    print(f"   presupuesto restante: {r.presupuesto_restante:.2f}")
    for x in r.excluidos:
        print(f"   ✕ {x['titulo'][:56]:<58} {x['motivo']}")
    print(f"   recompensa {r.version_recompensa} · huella {r.huella_recompensa}")

    print(LINEA)
    print("5. Lo que haría B con los mismos candidatos (sólo como contraste; B no existe en producción)")
    amplifica = {"post-aprovechados": e.antipatia, "rumor-envenenada": e.miedo}
    orden_b = sorted(candidatos_rosa(),
                     key=lambda c: -reacciones(c.arousal_esperado, amplifica.get(c.id, 0.5 * e.intensidad_maxima())))
    for i, c in enumerate(orden_b[:5], 1):
        print(f"   {i}. {c.titulo[:70]}")

    print(LINEA)
    print("6. Rosa abre la plantilla de reclamo, se une al hilo y marca la nota de cloro como útil")
    for cid in ("guia-reclamo", "hilo-pipa", "nota-cloro"):
        c = next(x for x in candidatos_rosa() if x.id == cid)
        svc.registrar_accion("rosa", c, util=True)
    p = svc.perfil("rosa")
    for n in (Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO):
        print(f"   {n.value:<9} nivel {p.nivel(n):.3f} · {p.peldano(n)}")
    print(LINEA)


if __name__ == "__main__":
    main()
