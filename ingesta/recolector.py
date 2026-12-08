"""Recolección de textos públicos: Google News (RSS), Bluesky y Mastodon.

Reddit queda implementado pero fuera de la configuración: desde noviembre de 2025
su API exige aprobación manual y el acceso sin credenciales responde 429.

Sólo biblioteca estándar. ``obtener`` se inyecta para poder probar sin red.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable

Obtener = Callable[..., bytes]
ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass
class Item:
    id: str
    fuente_tipo: str      # "noticia" | "foro"
    fuente: str           # medio o subreddit
    pais: str             # "MX" | "US"
    idioma: str           # idioma esperado de la fuente ("es" | "en")
    titulo: str
    texto: str
    url: str | None
    fecha_pub: str        # ISO 8601 UTC
    consulta: str | None = None


def _id(*partes: str) -> str:
    return hashlib.sha1("|".join(partes).encode()).hexdigest()[:16]


def _limpiar(t: str) -> str:
    t = re.sub(r"<[^>]+>", " ", html.unescape(t or ""))
    return re.sub(r"\s+", " ", t).strip()


def _iso(dt: datetime | None) -> str:
    dt = dt or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def obtener_http(url: str, user_agent: str, timeout: int = 25, reintentos: int = 2, datos: bytes | None = None,
                 cabeceras: dict | None = None) -> bytes:
    h = {"User-Agent": user_agent, "Accept": "application/rss+xml, application/atom+xml, application/json, */*"}
    h.update(cabeceras or {})
    ultimo = None
    for intento in range(reintentos + 1):
        try:
            req = urllib.request.Request(url, data=datos, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - se reporta en el resumen de la corrida
            ultimo = e
            time.sleep(2 * (intento + 1))
    raise RuntimeError(f"{url}: {ultimo}")


# --- Google News ----------------------------------------------------------------------------
def url_google_news(edicion: dict, consulta: str | None, ventana: str = "1d") -> str:
    params = f"hl={edicion['hl']}&gl={edicion['gl']}&ceid={urllib.parse.quote(edicion['ceid'])}"
    if consulta is None:
        return f"https://news.google.com/rss?{params}"
    q = urllib.parse.quote(f"{consulta} when:{ventana}")
    return f"https://news.google.com/rss/search?q={q}&{params}"


def parsear_google_news(xml_bytes: bytes, pais: str, idioma: str, consulta: str | None) -> list[Item]:
    raiz = ET.fromstring(xml_bytes)
    items = []
    for it in raiz.iter("item"):
        titulo = _limpiar(it.findtext("title", ""))
        enlace = (it.findtext("link") or "").strip()
        fuente_el = it.find("source")
        fuente = _limpiar(fuente_el.text if fuente_el is not None and fuente_el.text else "")
        if fuente and titulo.endswith(" - " + fuente):
            titulo = titulo[: -len(" - " + fuente)].strip()
        try:
            fecha = parsedate_to_datetime(it.findtext("pubDate", ""))
        except (TypeError, ValueError):
            fecha = None
        if not titulo or not enlace:
            continue
        items.append(Item(_id(enlace), "noticia", fuente or "Google News", pais, idioma, titulo, titulo, enlace,
                          _iso(fecha), consulta))
    return items


# --- Reddit ----------------------------------------------------------------------------------
def token_reddit(client_id: str, secret: str, user_agent: str, obtener: Obtener = obtener_http) -> str:
    auth = base64.b64encode(f"{client_id}:{secret}".encode()).decode()
    cuerpo = obtener("https://www.reddit.com/api/v1/access_token", user_agent,
                     datos=b"grant_type=client_credentials", cabeceras={"Authorization": f"Basic {auth}"})
    return json.loads(cuerpo)["access_token"]


def parsear_reddit_json(cuerpo: bytes, pais: str, idioma: str) -> list[Item]:
    items = []
    for hijo in json.loads(cuerpo).get("data", {}).get("children", []):
        d = hijo.get("data", {})
        if d.get("stickied") or d.get("over_18"):
            continue
        titulo = _limpiar(d.get("title", ""))
        texto = (titulo + ". " + _limpiar(d.get("selftext", "")))[:2000].strip(". ")
        fecha = datetime.fromtimestamp(float(d.get("created_utc", 0)), tz=timezone.utc)
        items.append(Item(_id("reddit", d.get("name") or d.get("id", "")), "foro", "r/" + d.get("subreddit", ""),
                          pais, idioma, titulo, texto, None, _iso(fecha)))
    return items


def parsear_reddit_atom(xml_bytes: bytes, pais: str, idioma: str, sub: str) -> list[Item]:
    raiz = ET.fromstring(xml_bytes)
    items = []
    for e in raiz.iter(ATOM + "entry"):
        titulo = _limpiar(e.findtext(ATOM + "title", ""))
        contenido = _limpiar(e.findtext(ATOM + "content", ""))
        contenido = re.sub(r"submitted by /u/\S+.*$", "", contenido).strip()  # firma del autor: fuera
        texto = (titulo + ". " + contenido)[:2000].strip(". ")
        fecha_txt = e.findtext(ATOM + "published") or e.findtext(ATOM + "updated") or ""
        try:
            fecha = datetime.fromisoformat(fecha_txt.replace("Z", "+00:00"))
        except ValueError:
            fecha = None
        items.append(Item(_id("reddit", e.findtext(ATOM + "id", "")), "foro", "r/" + sub, pais, idioma, titulo,
                          texto, None, _iso(fecha)))
    return items


# --- Bluesky ---------------------------------------------------------------------------------
BSKY_PUBLICO = "https://api.bsky.app"          # public.api.bsky.app responde 403 a búsquedas
BSKY_PDS = "https://bsky.social"
ETIQUETAS_ADULTAS = {"porn", "sexual", "nudity", "graphic-media", "gore"}


def sesion_bluesky(handle: str, app_password: str, user_agent: str, obtener: Obtener = obtener_http) -> str:
    cuerpo = obtener(f"{BSKY_PDS}/xrpc/com.atproto.server.createSession", user_agent,
                     datos=json.dumps({"identifier": handle, "password": app_password}).encode(),
                     cabeceras={"Content-Type": "application/json"})
    return json.loads(cuerpo)["accessJwt"]


def url_bluesky(termino: str, idioma: str, desde: str, limite: int, base: str = BSKY_PUBLICO) -> str:
    q = urllib.parse.urlencode({"q": termino, "lang": idioma, "sort": "latest", "since": desde, "limit": limite})
    return f"{base}/xrpc/app.bsky.feed.searchPosts?{q}"


def parsear_bluesky(cuerpo: bytes, pais: str, idioma: str) -> list[Item]:
    items = []
    for p in json.loads(cuerpo).get("posts", []):
        if {l.get("val") for l in p.get("labels", [])} & ETIQUETAS_ADULTAS:
            continue
        rec = p.get("record", {})
        texto = _limpiar(rec.get("text", ""))[:2000]
        if not texto:
            continue
        try:
            fecha = datetime.fromisoformat(rec.get("createdAt", "").replace("Z", "+00:00"))
        except ValueError:
            fecha = None
        items.append(Item(_id("bluesky", p.get("uri", "")), "foro", "Bluesky", pais, idioma, "", texto, None, _iso(fecha)))
    return items


# --- Mastodon --------------------------------------------------------------------------------
def parsear_mastodon(cuerpo: bytes, pais: str, idioma: str, instancia: str) -> list[Item]:
    items = []
    for st in json.loads(cuerpo):
        st = st.get("reblog") or st
        if st.get("sensitive") or st.get("visibility") not in (None, "public"):
            continue
        if st.get("language") and st["language"] != idioma:
            continue  # los hashtags son internacionales: sólo el idioma de la consulta
        texto = _limpiar(st.get("content", ""))[:2000]
        if not texto:
            continue
        try:
            fecha = datetime.fromisoformat(st.get("created_at", "").replace("Z", "+00:00"))
        except ValueError:
            fecha = None
        items.append(Item(_id("mastodon", st.get("uri") or st.get("id", "")), "foro", "Mastodon", pais,
                          idioma, "", texto, None, _iso(fecha)))
    return items


def recolectar(config: dict, obtener: Obtener = obtener_http, credenciales: dict | None = None,
               pausa: float | None = None) -> tuple[list[Item], list[dict]]:
    """Devuelve (items, estado por fuente). Una fuente que falla no detiene a las demás."""
    ua = config["user_agent"]
    pausa = config.get("pausa_segundos", 1.0) if pausa is None else pausa
    items: list[Item] = []
    estado: list[dict] = []
    fallos: dict[str, int] = {}

    def registrar(nombre, f):
        # Si una familia de fuentes (google-news, bluesky, mastodon, reddit) falla dos veces seguidas,
        # se omite el resto en esta corrida: evita minutos de reintentos contra un servicio caído.
        familia = nombre.split()[0]
        if fallos.get(familia, 0) >= 2:
            estado.append({"fuente": nombre, "ok": False, "items": 0, "error": "omitida: la fuente falló dos veces seguidas"})
            return
        try:
            nuevos = f()
            items.extend(nuevos)
            fallos[familia] = 0
            estado.append({"fuente": nombre, "ok": True, "items": len(nuevos)})
        except Exception as e:  # noqa: BLE001
            fallos[familia] = fallos.get(familia, 0) + 1
            estado.append({"fuente": nombre, "ok": False, "items": 0, "error": str(e)[:200]})
        if pausa:
            time.sleep(pausa)

    noticias = config.get("noticias", {})
    for ed in noticias.get("ediciones", []):
        consultas = ([None] if noticias.get("portada", True) else []) + noticias.get("consultas", {}).get(ed["idioma"], [])
        for q in consultas:
            url = url_google_news(ed, q, noticias.get("ventana", "1d"))
            nombre = f"google-news {ed['pais']}-{ed['idioma']} · {q or 'portada'}"
            registrar(nombre, lambda url=url, ed=ed, q=q: parsear_google_news(obtener(url, ua), ed["pais"], ed["idioma"], q))

    foros = config.get("foros", {})
    credenciales = credenciales or {}

    bsky = foros.get("bluesky", {})
    if bsky:
        desde = _iso(datetime.now(timezone.utc) - timedelta(days=1)).replace("+00:00", "Z")
        base, cab = BSKY_PUBLICO, None
        if credenciales.get("BLUESKY_HANDLE") and credenciales.get("BLUESKY_APP_PASSWORD"):
            try:
                jwt = sesion_bluesky(credenciales["BLUESKY_HANDLE"], credenciales["BLUESKY_APP_PASSWORD"], ua, obtener)
                base, cab = BSKY_PDS, {"Authorization": f"Bearer {jwt}"}
            except Exception as e:  # noqa: BLE001
                estado.append({"fuente": "bluesky sesión", "ok": False, "items": 0, "error": str(e)[:200]})
        for grupo in bsky.get("consultas", []):
            for t in grupo["terminos"]:
                url = url_bluesky(t, grupo["idioma"], desde, bsky.get("limite", 100), base)
                registrar(f"bluesky {grupo['pais']}-{grupo['idioma']} · {t}",
                          lambda url=url, g=grupo: parsear_bluesky(obtener(url, ua, cabeceras=cab), g["pais"], g["idioma"]))

    masto = foros.get("mastodon", {})
    if masto:
        inst = masto.get("instancia", "mastodon.social")
        for grupo in masto.get("hashtags", []):
            for tag in grupo["tags"]:
                url = f"https://{inst}/api/v1/timelines/tag/{urllib.parse.quote(tag)}?limit={masto.get('limite', 40)}"
                registrar(f"mastodon {grupo['pais']} · #{tag}",
                          lambda url=url, g=grupo: parsear_mastodon(obtener(url, ua), g["pais"], g["idioma"], inst))

    reddit = foros.get("reddit", {})
    token = None
    if reddit and credenciales.get("REDDIT_CLIENT_ID") and credenciales.get("REDDIT_CLIENT_SECRET"):
        try:
            token = token_reddit(credenciales["REDDIT_CLIENT_ID"], credenciales["REDDIT_CLIENT_SECRET"], ua, obtener)
        except Exception as e:  # noqa: BLE001
            estado.append({"fuente": "reddit oauth", "ok": False, "items": 0, "error": str(e)[:200]})
    limite = reddit.get("limite", 100)
    for grupo in reddit.get("subreddits", []):
        for sub in grupo["subs"]:
            nombre = f"reddit {grupo['pais']} · r/{sub}"
            if token:
                url = f"https://oauth.reddit.com/r/{sub}/new?limit={limite}&raw_json=1"
                registrar(nombre, lambda url=url, g=grupo: parsear_reddit_json(
                    obtener(url, ua, cabeceras={"Authorization": f"bearer {token}"}), g["pais"], g["idioma"]))
            else:
                url = f"https://www.reddit.com/r/{sub}/new/.rss?limit={limite}"
                registrar(nombre, lambda url=url, g=grupo, sub=sub: parsear_reddit_atom(obtener(url, ua), g["pais"], g["idioma"], sub))
    return items, estado
