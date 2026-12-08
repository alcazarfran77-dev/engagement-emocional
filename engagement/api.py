"""API HTTP (FastAPI) detrás del servicio existente.

    uvicorn engagement.api:app --reload

Requiere ``pip install fastapi uvicorn``. En producción, el catálogo de
candidatos llega de la recuperación (dos torres + FAISS); aquí se recibe en
la petición para que el servicio sea autocontenido.
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .esquemas import Candidato, Necesidad, SenalesConducta
from .servicio import ServicioEngagement


class CandidatoIn(BaseModel):
    id: str
    titulo: str
    prob_resuelve: dict[str, float]
    valor_percibido: float
    arousal_esperado: float
    grupo_tema: str
    nivel_desarrollo: int = 0
    objetivo: str | None = None


class ConductaIn(BaseModel):
    latencia_respuesta_s: float = 30.0
    prop_mayusculas: float = 0.0
    puntuacion_repetida: int = 0
    borrados_antes_publicar: int = 0
    relecturas: int = 0
    scroll_ida_vuelta: int = 0


class FeedIn(BaseModel):
    usuario_id: str
    texto: str
    candidatos: list[CandidatoIn]
    conducta: ConductaIn | None = None
    hilo: dict[str, float] | None = None


class AccionIn(BaseModel):
    usuario_id: str
    candidato: CandidatoIn
    util: bool = True


class ConsentimientoIn(BaseModel):
    usuario_id: str
    otorga: bool = Field(..., description="true = opt-in, false = revocar y borrar")


def _a_candidato(c: CandidatoIn) -> Candidato:
    return Candidato(c.id, c.titulo, {Necesidad(k): v for k, v in c.prob_resuelve.items()},
                     c.valor_percibido, c.arousal_esperado, c.grupo_tema, c.nivel_desarrollo, c.objetivo)


def crear_app(servicio: ServicioEngagement | None = None) -> FastAPI:
    svc = servicio or ServicioEngagement()
    app = FastAPI(title="Engagement emocional · política que satisface", version="2.0")

    @app.post("/consentimiento")
    def consentimiento(body: ConsentimientoIn):
        (svc.otorgar if body.otorga else svc.revocar)(body.usuario_id)
        return {"ok": True, "consentimiento": body.otorga}

    @app.post("/feed")
    def feed(body: FeedIn):
        senales = SenalesConducta(**body.conducta.model_dump()) if body.conducta else None
        r = svc.feed(body.usuario_id, body.texto, [_a_candidato(c) for c in body.candidatos], senales, body.hilo)
        return {
            "consentimiento": r.consentimiento,
            "emocion": r.emocion.como_dict() if r.emocion else None,
            "necesidades": [n.value for n in r.necesidades],
            "elementos": [asdict(e) for e in r.elementos],
            "excluidos": r.excluidos,
            "presupuesto_restante": r.presupuesto_restante,
            "politica": r.politica,
            "recompensa": {"version": r.version_recompensa, "huella": r.huella_recompensa},
        }

    @app.post("/accion")
    def accion(body: AccionIn):
        delta = svc.registrar_accion(body.usuario_id, _a_candidato(body.candidato), body.util)
        return {"avance_desarrollo": delta}

    @app.get("/salud")
    def salud():
        return {"politica": svc.politica, "recompensa": svc.recompensa.version}

    return app


app = crear_app()
