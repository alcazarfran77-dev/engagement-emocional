"""Detector preentrenado (con un pysentimiento falso), muestra estratificada y comparación con etiquetas humanas."""
import json
import pathlib
from datetime import datetime, timezone

import pytest

from engagement.deteccion.transformers_adapter import DetectorPysentimiento
from ingesta.almacen import Almacen
from ingesta.comparar import comparar, consenso, kappa, metricas
from ingesta.detectores import construir
from ingesta.job import correr
from ingesta.muestra import crear, estrato
from tests.test_ingesta import AHORA, config_chica, falso_obtener


class Salida:
    def __init__(self, probas):
        self.probas = probas


class Falso:
    """Imita create_analyzer(task, lang).predict(list) sin bajar modelos."""

    def __init__(self, task, lang):
        self.task, self.lang = task, lang

    def predict(self, textos):
        out = []
        for t in textos:
            t = t.lower()
            if self.task == "emotion":
                if any(w in t for w in ("outraged", "exigen", "indign", "protesters")):
                    p = {"anger": 0.8, "fear": 0.05, "disgust": 0.05, "others": 0.1}
                elif any(w in t for w in ("fear", "temen", "miedo", "warn")):
                    p = {"anger": 0.05, "fear": 0.75, "disgust": 0.05, "others": 0.15}
                else:
                    p = {"anger": 0.02, "fear": 0.02, "disgust": 0.02, "others": 0.94}
            else:
                p = {"hateful": 0.85 if any(w in t for w in ("parasites", "aprovechados")) else 0.03,
                     "targeted": 0.1, "aggressive": 0.1}
            out.append(Salida(p))
        return out if isinstance(textos, list) else out[0]


def fabrica(task, lang):
    return Falso(task, lang)


def test_mapeo_del_modelo_a_las_tres_cabezas():
    d = DetectorPysentimiento(fabrica=fabrica)
    r = d.detectar_lote(["Residents outraged as city still no water", "Those landlords are parasites",
                         "Inauguran estación"], "en")
    assert r[0].probs["furia"] == 0.8 and r[0].confianza == 0.8
    assert r[1].probs["antipatia"] == 0.85          # max(disgust, hateful)
    assert max(r[2].probs.values()) < 0.1
    assert r[0].objetivos == ["city"]               # los objetivos siguen saliendo de las reglas


def test_si_el_modelo_no_carga_el_job_sigue_con_el_lexico():
    def rota(task, lang):
        raise ImportError("No module named 'pysentimiento'")

    principal, dets, estado = construir({"detector": {"principal": "pysentimiento", "registrar": ["lexico"]}}, rota)
    assert principal == "lexico" and set(dets) == {"lexico"}
    assert estado[0]["ok"] is False and "ImportError" in estado[0]["error"]


def test_job_con_modelo_muestra_y_comparacion(tmp_path):
    cfg = config_chica("pysentimiento")
    cfg["anotacion"] = {"activa": True, "n_muestra": 6, "semilla": 1}
    c = correr(cfg, tmp_path, falso_obtener, AHORA, {}, pausa=0, fabrica=fabrica)
    assert c["detector"] == "pysentimiento" and c["muestra"].startswith("creada")
    obs = Almacen.leer_archivo(tmp_path / "observaciones" / "2026-12-08.jsonl.gz")
    noticias = [o for o in obs if o["fuente_tipo"] == "noticia"]
    assert all(set(o["detectores"]) == {"lexico", "pysentimiento"} for o in noticias)
    r = json.loads((tmp_path / "resumen.json").read_text())
    assert r["detector_principal"] == "pysentimiento" and r["acuerdo_detectores"]["n"] == len(obs)

    muestra = json.loads((tmp_path / "anotacion" / "muestra.json").read_text())
    assert "detectores" not in muestra["items"][0] and "estrato" not in muestra["items"][0]   # anotación a ciegas
    # una persona anota: lo que tiene "exigen" u "outraged" es furia, lo demás nada
    etiquetas = {it["id"]: {"e": ["furia"] if any(w in it["titulo"].lower() for w in ("exigen", "outraged")) else []}
                 for it in muestra["items"]}
    (tmp_path / "anotacion" / "etiquetas_fran.json").write_text(json.dumps({"anotador": "Fran", "etiquetas": etiquetas}))
    c2 = correr(cfg, tmp_path, falso_obtener, AHORA, {}, pausa=0, fabrica=fabrica)
    assert c2["muestra"] == "existente" and "comparados" in c2["comparacion"]
    comp = json.loads((tmp_path / "anotacion" / "comparacion.json").read_text())
    assert comp["anotados"] == muestra["n"]
    assert comp["detectores"]["pysentimiento"]["furia"]["recall"] == 1.0
    assert (tmp_path / "anotacion" / "comparacion.md").read_text().startswith("# Léxico vs modelo")


def test_rellena_registros_viejos_sin_puntaje_del_modelo(tmp_path):
    correr(config_chica("lexico"), tmp_path, falso_obtener, AHORA, {}, pausa=0)
    obs = Almacen.leer_archivo(tmp_path / "observaciones" / "2026-12-08.jsonl.gz")
    assert all("pysentimiento" not in o["detectores"] for o in obs)
    c = correr(config_chica("pysentimiento"), tmp_path, falso_obtener, AHORA, {}, pausa=0, fabrica=fabrica)
    assert c["nuevos"] == 0 and c["rellenados"] > 0
    obs = Almacen.leer_archivo(tmp_path / "observaciones" / "2026-12-08.jsonl.gz")
    assert all(o["detector"] == "pysentimiento" for o in obs if o["fuente_tipo"] == "noticia")


def _obs(n_es=40, n_en=40):
    obs = []
    for idioma, n in (("es", n_es), ("en", n_en)):
        for i in range(n):
            lex = {"furia": 0.6 if i % 10 == 0 else 0.02, "miedo": 0.02, "antipatia": 0.02}
            mod = {"furia": 0.7 if i % 5 == 0 else 0.05, "miedo": 0.02, "antipatia": 0.02}
            obs.append({"id": f"{idioma}{i}", "fuente_tipo": "noticia", "titulo": f"t{i}", "idioma": idioma,
                        "pais": "MX", "fuente": "x", "detectores": {"lexico": lex, "pysentimiento": mod}})
    return obs


def test_muestra_estratificada_con_pesos_que_reconstruyen_el_total():
    obs = _obs()
    m = crear(obs, n=20, semilla=3)
    assert m["n"] == 20
    for idioma in ("es", "en"):
        assert sum(it["peso"] for it in m["items"] if it["idioma"] == idioma) == pytest.approx(40, abs=0.01)
    # los positivos quedan sobrerrepresentados frente a una muestra aleatoria
    por_id = {o["id"]: o for o in obs}
    positivos = sum(estrato(por_id[it["id"]]) != "L-M-" for it in m["items"])
    assert positivos / 20 > 0.2


def test_metricas_y_consenso():
    assert metricas([True, False, True], [True, False, True], [1, 1, 1])["f1"] == 1.0
    m = metricas([True, True, False, False], [True, False, True, False], [1, 3, 1, 1])
    assert m["precision"] == 0.5 and m["recall"] == 0.25
    assert kappa([True, False], [True, False]) == 1.0
    et = {"a": {"x": {"e": ["furia"]}}, "b": {"x": {"e": []}}, "c": {"x": {"omitido": True}}}
    assert consenso(et, "x")["e"] == ["furia"]      # empate 1 a 1: cuenta como positivo
    assert consenso({"a": {"x": {"omitido": True}}}, "x") is None


def test_idiomas_fuera_de_es_en_no_llegan_al_modelo():
    from ingesta.job import analizar_items
    from ingesta.procesar import Analizador
    from ingesta.recolector import Item

    def estricta(task, lang):
        assert lang in ("es", "en"), lang
        return Falso(task, lang)

    det = DetectorPysentimiento(fabrica=estricta)
    it = Item("x", "foro", "Mastodon", "MX", "ja", "", "日本語のテキスト", None, "2026-12-08T10:00:00+00:00")
    r = analizar_items([it], Analizador(det), {"pysentimiento": det}, "pysentimiento", ["2026-12-08T18:00:00+00:00"])
    assert r[0]["idioma"] in ("es", "en")
