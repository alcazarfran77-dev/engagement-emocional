"""Ingesta automática: recolección, análisis por emoción, temas y subtemas, privacidad y resumen."""
import json
import pathlib
from datetime import datetime, timezone

import pytest

from engagement.deteccion.idioma import detectar_idioma
from ingesta.almacen import Almacen
from ingesta.job import correr, main
from ingesta.procesar import Analizador, resolutivo
from ingesta.recolector import parsear_google_news, parsear_reddit_atom, parsear_reddit_json, url_google_news
from ingesta.taxonomia import SIN_SUBTEMA, TAXONOMIA, Categorizador

FIX = pathlib.Path(__file__).parent / "fixtures"
RAIZ = pathlib.Path(__file__).resolve().parents[1]
AHORA = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)
CONFIG = json.loads((RAIZ / "config" / "fuentes.json").read_text(encoding="utf-8"))


def falso_obtener(url, ua, datos=None, cabeceras=None, **kw):
    if "access_token" in url:
        return b'{"access_token": "tok"}'
    if "oauth.reddit.com" in url:
        assert cabeceras["Authorization"] == "bearer tok"
        return (FIX / "reddit_news.json").read_bytes()
    if "reddit.com/r/mexico" in url:
        return (FIX / "reddit_mexico.atom").read_bytes()
    if "reddit.com" in url:
        raise RuntimeError("403 Blocked")
    if "app.bsky.feed.searchPosts" in url:
        if "lang=es" in url:
            return (FIX / "bluesky_es.json").read_bytes()
        raise RuntimeError("HTTP Error 403: Forbidden")
    if "/api/v1/timelines/tag/mexico" in url:
        return (FIX / "mastodon_mexico.json").read_bytes()
    if "/api/v1/timelines/tag/" in url:
        raise RuntimeError("HTTP Error 404: Not Found")
    if "ceid=MX" in url:
        return (FIX / "gn_mx.xml").read_bytes()
    if "ceid=US%3Aen" in url:
        return (FIX / "gn_us.xml").read_bytes()
    raise RuntimeError("timeout simulado")


def config_chica(detector="lexico"):
    c = json.loads(json.dumps(CONFIG))
    c["noticias"]["consultas"] = {"es": ["falta de agua"], "en": ["water outage"]}
    c["foros"]["bluesky"]["consultas"] = [dict(g, terminos=g["terminos"][:1]) for g in c["foros"]["bluesky"]["consultas"]]
    c["foros"]["mastodon"]["hashtags"] = [dict(g, tags=g["tags"][:1]) for g in c["foros"]["mastodon"]["hashtags"]]
    c["detector"] = {"principal": detector, "registrar": ["lexico", detector]}
    return c


# --- recolección -----------------------------------------------------------------
def test_url_google_news_por_edicion_y_ventana():
    ed = CONFIG["noticias"]["ediciones"][0]
    assert url_google_news(ed, None).startswith("https://news.google.com/rss?hl=es-419&gl=MX")
    u = url_google_news(ed, "falta de agua", "1d")
    assert "q=falta%20de%20agua%20when%3A1d" in u and "ceid=MX%3Aes-419" in u


def test_parsea_google_news_y_quita_el_medio_del_titular():
    items = parsear_google_news((FIX / "gn_mx.xml").read_bytes(), "MX", "es", None)
    assert len(items) == 5
    assert items[0].titulo == "Vecinos exigen agua tras cinco días sin servicio en Iztapalapa"
    assert items[0].fuente == "Diario Ejemplo" and items[0].fecha_pub == "2026-12-08T14:00:00+00:00"


def test_parsea_bluesky_y_mastodon_sin_autores_ni_contenido_sensible():
    from ingesta.recolector import parsear_bluesky, parsear_mastodon, url_bluesky

    b = parsear_bluesky((FIX / "bluesky_es.json").read_bytes(), "MX", "es")
    assert len(b) == 1 and b[0].fuente == "Bluesky" and "ficticio" not in b[0].texto   # el etiquetado adulto se descarta
    m = parsear_mastodon((FIX / "mastodon_mexico.json").read_bytes(), "MX", "es", "mastodon.social")
    assert len(m) == 1 and m[0].texto.startswith("Los vecinos que no cooperan")         # el sensible se descarta
    assert parsear_mastodon((FIX / "mastodon_mexico.json").read_bytes(), "US", "en", "mastodon.social") == []
    u = url_bluesky("agua CDMX", "es", "2026-12-07T18:00:00Z", 100)
    assert u.startswith("https://api.bsky.app/xrpc/app.bsky.feed.searchPosts?") and "lang=es" in u


def test_parsea_reddit_sin_firma_de_autor():
    atom = parsear_reddit_atom((FIX / "reddit_mexico.atom").read_bytes(), "MX", "es", "mexico")
    assert "usuario_ficticio" not in atom[0].texto and "submitted by" not in atom[0].texto
    js = parsear_reddit_json((FIX / "reddit_news.json").read_bytes(), "US", "en")
    assert len(js) == 1 and js[0].fuente == "r/news"   # el fijado se descarta


# --- idioma, temas y emociones -------------------------------------------------------
def test_idioma():
    assert detectar_idioma("ICE raids spark fear among immigrants in Los Angeles") == "en"
    assert detectar_idioma("Temen brote de dengue en Veracruz") == "es"


def test_rosa_cada_emocion_con_su_propio_subtema():
    a = Analizador().analizar("Tercer día sin agua y el organismo ni contesta. Me da miedo que el agua de las pipas "
                              "venga contaminada. Y los vecinos que no cooperan para la pipa son unos aprovechados.")
    por_emocion = {r.emocion: (r.tema, r.subtema) for r in a.registros}
    assert por_emocion == {"furia": ("Servicios públicos", "Agua"),
                           "miedo": ("Salud", "Calidad del agua y alimentos"),
                           "antipatia": ("Convivencia y comunidad", "Conflictos vecinales")}


@pytest.mark.parametrize("texto,idioma,emocion,subtema", [
    ("Vecinos exigen agua tras cinco días sin servicio en Iztapalapa", "es", "furia", "Agua"),
    ("Temen brote de dengue en Veracruz; alertan por lluvias", "es", "miedo", "Enfermedades y brotes"),
    ("Indignación por aumento al precio de la tortilla", "es", "furia", "Precios e inflación"),
    ("ICE raids spark fear among immigrants in Los Angeles", "en", "miedo", "Deportaciones y redadas"),
    ("Protesters slam rent hikes as evictions rise in Houston", "en", "furia", "Vivienda y rentas"),
    ("Those landlords are greedy parasites, I hate them", "en", "antipatia", "Vivienda y rentas"),
])
def test_titulares_bilingues(texto, idioma, emocion, subtema):
    a = Analizador().analizar(texto, idioma)
    assert (emocion, subtema) in {(r.emocion, r.subtema) for r in a.registros}


def test_sin_senal_no_hay_registro_y_sin_tema_queda_sin_clasificar():
    a = Analizador().analizar("Inauguran nueva estación del Metrobús", "es")
    assert a.registros == [] and a.subtema == "Transporte público"
    assert Categorizador().categorizar("hola a todos", "es").subtema == SIN_SUBTEMA


def test_cada_subtema_tiene_claves_en_ambos_idiomas():
    for tema, subs in TAXONOMIA.items():
        for sub, claves in subs.items():
            assert claves["es"] and claves["en"], (tema, sub)


def test_proxy_resolutivo():
    assert resolutivo("Cómo verificar si el agua de pipa tiene cloro: guía paso a paso", "es") > 0.5
    assert resolutivo("Indignación por aumento al precio de la tortilla", "es") == 0


# --- job de punta a punta ---------------------------------------------------------------
def test_reddit_con_oauth():
    from ingesta.recolector import recolectar

    cfg = {"user_agent": "t", "foros": {"reddit": {"subreddits": [{"pais": "US", "idioma": "en", "subs": ["news"]}]}}}
    items, estado = recolectar(cfg, falso_obtener, {"REDDIT_CLIENT_ID": "x", "REDDIT_CLIENT_SECRET": "y"}, pausa=0)
    assert [i.fuente for i in items] == ["r/news"] and estado[0]["ok"]


def test_job_de_punta_a_punta(tmp_path):
    cred = {}   # sin credenciales: Bluesky en español responde, en inglés 403; Mastodon #mexico responde
    c = correr(config_chica(), tmp_path, falso_obtener, AHORA, cred, pausa=0)
    assert c["fuentes_error"] >= 1 and c["fuentes_ok"] >= 3     # una edición falla y el job sigue
    assert c["nuevos"] < c["recolectados"]                       # el titular repetido entre ediciones no se duplica

    obs = Almacen.leer_archivo(tmp_path / "observaciones" / "2026-12-08.jsonl.gz")
    foros = [o for o in obs if o["fuente_tipo"] == "foro"]
    noticias = [o for o in obs if o["fuente_tipo"] == "noticia"]
    assert foros and noticias
    for o in foros:   # de los foros sólo queda lo derivado
        assert not {"url", "texto", "objetivos", "autor"} & set(o) and not o.get("titulo")
        assert "ficticio" not in json.dumps(o)
    assert all(o["titulo"] for o in noticias)
    assert all(o["url"] for o in noticias if o["registros"] or o.get("resolutivo"))   # liga sólo si se muestra
    assert any("url" not in o for o in noticias if not o["registros"])

    r = json.loads((tmp_path / "resumen.json").read_text())
    agua = next(s for t in r["temas"] if t["tema"] == "Servicios públicos" for s in t["subtemas"] if s["subtema"] == "Agua")
    assert agua["por_pais"]["MX"]["furia"] >= 2 and agua["por_pais"]["US"]["furia"] >= 1
    assert agua["b_serviria"] and agua["titulares"]
    assert {d["pais"] for d in r["serie_diaria"]} == {"MX", "US"}
    assert r["totales"]["por_tipo"]["foro"] == len(foros)

    c2 = correr(config_chica(), tmp_path, falso_obtener, AHORA, cred, pausa=0)
    assert c2["nuevos"] == 0                                    # segunda corrida: nada repetido


def test_retencion_borra_dias_viejos(tmp_path):
    al = Almacen(tmp_path)
    for dia in ("2025-10-31", "2025-12-01", "2026-11-15"):
        al.reescribir(al.archivo(dia), [])
    assert al.purgar(12, AHORA) == ["2025-10-31.jsonl.gz"]


def test_reprocesar_migra_el_formato_mensual(tmp_path):
    from ingesta.reprocesar import main as reprocesar

    viejo = {"id": "a1", "fecha_pub": "2026-12-08T10:00:00+00:00", "fecha_ingesta": "2026-12-08T18:00:00+00:00",
             "pais": "MX", "idioma": "es", "fuente_tipo": "noticia", "fuente": "Diario Ejemplo",
             "titulo": "Vecinos viven con preocupación por la inseguridad", "url": "https://example.org/a1",
             "emociones": {"furia": 0.02, "miedo": 0.02, "antipatia": 0.02}, "confianza": 0, "tema": "Otros",
             "subtema": "Sin clasificar", "conf_tema": 0, "registros": []}
    (tmp_path / "observaciones").mkdir()
    (tmp_path / "observaciones" / "2026-12.jsonl").write_text(json.dumps(viejo) + "\n")
    cfg = tmp_path / "f.json"
    cfg.write_text(json.dumps(config_chica("lexico")))
    assert reprocesar(["--datos", str(tmp_path), "--config", str(cfg), "--migrar-mensual"]) == 0
    nuevo = Almacen.leer_archivo(tmp_path / "observaciones" / "2026-12-08.jsonl.gz")[0]
    assert nuevo["subtema"] == "Robos y delitos" and nuevo["registros"][0]["emocion"] == "miedo"
    assert not (tmp_path / "observaciones" / "2026-12.jsonl").exists()


def test_si_fallan_todas_las_fuentes_el_job_lo_dice(tmp_path, monkeypatch):
    cfg = tmp_path / "f.json"
    cfg.write_text(json.dumps({"user_agent": "t", "pausa_segundos": 0,
                               "noticias": {"ediciones": [{"pais": "MX", "idioma": "es", "hl": "x", "gl": "x", "ceid": "ZZ"}]}}))
    import ingesta.job as job

    monkeypatch.setattr(job, "obtener_http", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sin red")))
    monkeypatch.setattr(job, "correr", lambda config, datos: job.__dict__["_correr_real"](config, datos, job.obtener_http))
    job.__dict__["_correr_real"] = correr
    assert main(["--config", str(cfg), "--datos", str(tmp_path / "d")]) == 1
