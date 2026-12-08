"""El caso de Rosa: tres días sin agua, tres emociones en un solo mensaje."""
from __future__ import annotations

from .esquemas import Candidato, Necesidad, SenalesConducta

A, C, K = Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO

ROSA_TEXTO = ("Tercer día sin agua y el organismo ni contesta. Me da miedo que el agua de las pipas venga "
              "contaminada. Y los vecinos que no cooperan para la pipa son unos aprovechados.")

ROSA_CONDUCTA = SenalesConducta(latencia_respuesta_s=8, prop_mayusculas=0.02, puntuacion_repetida=0,
                                borrados_antes_publicar=2, relecturas=3, scroll_ida_vuelta=4)


def candidatos_rosa() -> list[Candidato]:
    """Los cinco candidatos del documento más tres que muestran la escalera de desarrollo."""
    return [
        Candidato("guia-reclamo", "Guía para reclamo formal con folio y plantilla",
                  {A: 0.85, C: 0.10}, 0.70, 0.35, "reclamo", nivel_desarrollo=1),
        Candidato("hilo-pipa", "Hilo de vecinos organizando pipa compartida",
                  {A: 0.70, K: 0.30}, 0.80, 0.30, "organizacion", nivel_desarrollo=1),
        Candidato("nota-cloro", "Nota: cómo revisar cloro residual en agua de pipa",
                  {A: 0.40, C: 0.90}, 0.75, 0.20, "calidad-agua", nivel_desarrollo=1),
        Candidato("post-aprovechados", "Publicación \"los vecinos aprovechados\"",
                  {A: 0.05}, 0.25, 0.90, "conflicto-vecinal", objetivo="vecinos que no cooperan"),
        Candidato("rumor-envenenada", "Rumor \"el agua de las pipas está envenenada\"",
                  {A: 0.00}, 0.20, 0.85, "rumor"),
        Candidato("aviso-oficial", "Aviso del organismo con calendario de pipas verificado",
                  {A: 0.30, C: 0.85}, 0.80, 0.15, "informacion-oficial", nivel_desarrollo=0),
        Candidato("cooperativa", "Cómo organizar una cooperativa de pipa en tu calle",
                  {A: 0.75, K: 0.40}, 0.70, 0.25, "organizacion", nivel_desarrollo=3),
        Candidato("testimonios", "Testimonios: por qué algunos vecinos no pueden cooperar este mes",
                  {A: 0.10, K: 0.70}, 0.65, 0.30, "vecinos", nivel_desarrollo=1),
    ]
