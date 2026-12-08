"""Servicio de producción: detección -> necesidad -> ranking A -> re-ranker -> log.

Sólo acepta las políticas que satisfacen. La política B (maximiza) vive en el
paquete ``simulador`` y este módulo no la importa ni la puede registrar.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from .desarrollo import PELDANOS, PerfilDesarrollo
from .deteccion import DetectorEmocional
from .esquemas import Candidato, Emocion, Necesidad, SenalesConducta
from .necesidad import intensidad_de, necesidades as calcular_necesidades
from .ope import Impresion, explorar
from .presupuesto import PresupuestoArousal, rerank
from .privacidad import AlmacenEmocional, RegistroConsentimiento, seudonimo
from .ranking import PesosRanking, puntuar_todas
from .recompensa import RECOMPENSA_V2, FuncionRecompensa

POLITICAS_SERVICIO = {"A": False, "HIBRIDA": True}  # nombre -> usa presupuesto de arousal
MINUTOS_NUEVA_SESION = 30.0
AROUSAL_MAX_EXPLORACION = 0.5


class PoliticaNoPermitida(ValueError):
    pass


@dataclass
class ElementoFeed:
    candidato_id: str
    titulo: str
    posicion: int
    puntaje: float
    propension: float
    arousal: float
    motivo: str
    peldano: str = ""


@dataclass
class RespuestaFeed:
    emocion: Emocion | None
    necesidades: list[Necesidad]
    elementos: list[ElementoFeed]
    excluidos: list[dict] = field(default_factory=list)
    presupuesto_restante: float | None = None
    politica: str = ""
    version_recompensa: str = ""
    huella_recompensa: str = ""
    consentimiento: bool = False


class ServicioEngagement:
    def __init__(self, politica: str = "HIBRIDA", detector: DetectorEmocional | None = None,
                 recompensa: FuncionRecompensa = RECOMPENSA_V2, pesos: PesosRanking = PesosRanking(),
                 k: int = 10, tope: float = 1.0, recuperacion_por_min: float = 0.02, lambda_div: float = 0.3,
                 exploracion: float = 0.0, sal: str = "cambia-esta-sal", semilla: int | None = None,
                 reloj=time.time):
        if politica not in POLITICAS_SERVICIO:
            raise PoliticaNoPermitida(
                f"'{politica}' no es una política de servicio. Permitidas: {sorted(POLITICAS_SERVICIO)}. "
                "La política que maximiza sólo existe dentro del simulador.")
        self.politica = politica
        self.usa_presupuesto = POLITICAS_SERVICIO[politica]
        self.detector = detector or DetectorEmocional()
        self.recompensa, self.pesos = recompensa, pesos
        self.k, self.tope, self.rec, self.lambda_div = k, tope, recuperacion_por_min, lambda_div
        self.exploracion = exploracion
        self.sal, self.reloj = sal, reloj
        self.rng = np.random.default_rng(semilla)
        self.consentimiento = RegistroConsentimiento()
        self.almacen = AlmacenEmocional(reloj=reloj)
        self._sesiones: dict[str, tuple[PresupuestoArousal, float]] = {}
        self.perfiles: dict[str, PerfilDesarrollo] = {}
        self.log: list[Impresion] = []

    # -- estado por persona (siempre bajo seudónimo) -----------------------------
    def _clave(self, uid: str) -> str:
        return seudonimo(uid, self.sal)

    def _presupuesto(self, clave: str) -> PresupuestoArousal:
        ahora = self.reloj()
        if clave in self._sesiones:
            p, t = self._sesiones[clave]
            minutos = (ahora - t) / 60.0
            if minutos > MINUTOS_NUEVA_SESION:
                p = PresupuestoArousal(self.tope, self.rec)
            else:
                p.recuperar(minutos)
        else:
            p = PresupuestoArousal(self.tope, self.rec)
        self._sesiones[clave] = (p, ahora)
        return p

    def perfil(self, uid: str) -> PerfilDesarrollo:
        return self.perfiles.setdefault(self._clave(uid), PerfilDesarrollo())

    def revocar(self, uid: str) -> None:
        clave = self._clave(uid)
        self.consentimiento.revocar(clave)
        self.almacen.olvidar(clave)
        self.perfiles.pop(clave, None)

    def otorgar(self, uid: str) -> None:
        self.consentimiento.otorgar(self._clave(uid))

    # -- feed -------------------------------------------------------------------
    def feed(self, usuario_id: str, texto: str, candidatos: list[Candidato],
             senales: SenalesConducta | None = None, hilo: dict[str, float] | None = None) -> RespuestaFeed:
        clave = self._clave(usuario_id)
        consiente = self.consentimiento.tiene(clave)
        copia = [replace(c) for c in candidatos]

        emocion, necs, perfil, intens = None, [], None, {}
        if consiente:
            emocion = self.detector.detectar(texto, senales, hilo)
            self.almacen.guardar(clave, emocion)
            necs = calcular_necesidades(emocion)
            perfil = self.perfiles.setdefault(clave, PerfilDesarrollo())
            intens = {n: intensidad_de(emocion, n) for n in necs}

        presupuesto = self._presupuesto(clave) if self.usa_presupuesto else None
        factor = presupuesto.factor() if presupuesto else 1.0
        puntuar_todas(copia, necs, factor, self.pesos, perfil, intens)
        sel = rerank(copia, necs, presupuesto, k=self.k, lambda_div=self.lambda_div)

        elegidos, props = sel.elegidos, [1.0] * len(sel.elegidos)
        if self.exploracion > 0:
            extra = [c for c in copia if c not in elegidos and c.puntaje > 0
                     and c.arousal_esperado <= AROUSAL_MAX_EXPLORACION]
            elegidos, props = explorar(elegidos, elegidos + extra, self.exploracion, self.rng)

        ahora = self.reloj()
        elementos = []
        for pos, (c, p) in enumerate(zip(elegidos, props), start=1):
            nec_c = max(necs, key=c.resuelve) if necs else None
            peldano = PELDANOS[nec_c][c.nivel_desarrollo] if nec_c in PELDANOS else ""
            elementos.append(ElementoFeed(c.id, c.titulo, pos, round(c.puntaje, 4), p, c.arousal_esperado,
                                          sel.motivos.get(c.id, "exploración"), peldano))
            self.log.append(Impresion(clave, c.id, pos, p, self.politica, self.recompensa.version, ahora))

        return RespuestaFeed(
            emocion=emocion, necesidades=necs, elementos=elementos,
            excluidos=[{"id": c.id, "titulo": c.titulo, "motivo": m} for c, m in sel.excluidos],
            presupuesto_restante=presupuesto.restante() if presupuesto else None,
            politica=self.politica, version_recompensa=self.recompensa.version,
            huella_recompensa=self.recompensa.huella(), consentimiento=consiente,
        )

    def registrar_accion(self, usuario_id: str, candidato: Candidato, util: bool) -> float:
        """Una acción útil (abrir la plantilla, unirse al hilo, marcar 'me sirvió') mueve a la
        persona en la escalera de la necesidad que ese contenido resuelve."""
        if not self.consentimiento.tiene(self._clave(usuario_id)):
            return 0.0
        nec = max((Necesidad.ACCION, Necesidad.CERTEZA, Necesidad.CONTACTO), key=candidato.resuelve)
        return self.perfil(usuario_id).avanzar(nec, candidato.nivel_desarrollo, util)
