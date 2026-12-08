"""Taxonomía de temas y subtemas (español / inglés) y categorizador.

Cada subtema tiene palabras clave por idioma, escritas sobre texto normalizado
(minúsculas, sin acentos). Una clave es una expresión regular que se busca con
límite de palabra al inicio; ``\\w*`` permite variantes (``robo\\w*`` cubre robo,
robos, robaron no). Peso por omisión 1.0; frases de varias palabras 1.5; las
palabras muy genéricas llevan menos peso.

El categorizador léxico es el arranque. ``CategorizadorEmbeddings`` hace lo
mismo por similitud semántica con sentence-transformers cuando esté instalado.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from engagement.deteccion.texto import normalizar

SIN_TEMA, SIN_SUBTEMA = "Otros", "Sin clasificar"

K = str | tuple[str, float]

TAXONOMIA: dict[str, dict[str, dict[str, list[K]]]] = {
    "Servicios públicos": {
        "Agua": {
            "es": ["sin agua", "falta de agua", "escasez de agua", "desabasto de agua", "corte de agua", "pipas?",
                   "tandeo", r"fugas? de agua", "suministro de agua", "agua potable", "conagua", "sacmex",
                   r"(exigen|piden|reclaman) agua", "servicio de agua", ("agua", 0.75)],
            "en": ["water outage", "water shortage", "water main", "no water", "boil water", "water supply",
                   "drinking water", ("water", 0.75)],
        },
        "Electricidad": {
            "es": [r"apagon\w*", "sin luz", "cfe", r"cortes? de (luz|energia)", "electricidad", "energia electrica",
                   "tarifas? de luz"],
            "en": ["power outages?", "blackouts?", "without power", "electricity", "power grid", "utility bills?",
                   r"power (cuts|lines?|bills?)"],
        },
        "Gas": {
            "es": ["gas lp", "gas natural", r"cilindros? de gas", "fugas? de gas", "precio del gas"],
            "en": ["gas leak", "natural gas", "propane"],
        },
        "Basura y limpieza": {
            "es": ["basura", "recoleccion", "relleno sanitario", "residuos"],
            "en": ["trash", "garbage", "waste collection", "landfill"],
        },
        "Calles y drenaje": {
            "es": ["baches?", "alumbrado", "pavimento", "drenaje", r"socavon\w*", "banquetas?", "encharcamientos?"],
            "en": ["potholes?", "streetlights?", "sewer", "sinkholes?", "road repairs?"],
        },
    },
    "Seguridad": {
        "Robos y delitos": {
            "es": ["inseguridad", r"delitos?", r"robo\w*", r"asalt\w*", r"extorsion\w*", r"delincuen\w*",
                   r"secuestr\w*", "fraudes?", r"estafas?"],
            "en": [r"crimes?", "insecurity", r"robber\w*", "theft", r"burglar\w*", r"carjack\w*", "fraud", r"scams?",
                   r"kidnap\w*"],
        },
        "Violencia": {
            "es": [r"homicidios?", r"asesina\w*", r"balacera\w*", "violencia", "ataque armado", r"enfrentamientos?",
                   r"feminicidios?", r"cartel\w*", r"narco\w*"],
            "en": [r"shootings?", r"homicides?", r"murder\w*", "violence", "gunman", "killed", r"stabbing\w*", r"cartels?"],
        },
        "Desaparecidos": {
            "es": [r"desaparecid\w*", "busqueda de personas", "fosas?"],
            "en": [r"missing (person|people|child|children|girl|boy|woman|man)\w*", "disappeared"],
        },
        "Policía y justicia": {
            "es": [r"policias?", "fiscalia", r"detenid\w*", "impunidad", r"juez\w*", "guardia nacional", "justicia"],
            "en": ["police", "officers?", r"arrest\w*", "court", "judge", r"prosecutors?", "sheriff", "justice"],
        },
    },
    "Salud": {
        "Hospitales y medicinas": {
            "es": [r"hospital\w*", "imss", "issste", r"medicamentos?", r"clinicas?", "urgencias"],
            "en": [r"hospitals?", "medicaid", "medicare", r"medications?", "drug prices", "emergency room",
                   "health insurance"],
        },
        "Enfermedades y brotes": {
            "es": ["dengue", r"covid\w*", r"brotes?", "sarampion", "influenza", "epidemia", "virus", r"contagios?",
                   "gusano barrenador"],
            "en": [r"outbreaks?", "measles", r"covid\w*", "flu", "virus", r"infections?", "bird flu", "epidemic"],
        },
        "Calidad del agua y alimentos": {
            "es": [(r"contaminad\w*", 2.0), r"intoxica\w*", "salmonela", "plomo", "arsenico"],
            "en": [("contaminated", 2.0), "contamination", "lead pipes?", "food poisoning", r"recalls?", "e coli",
                   "salmonella"],
        },
    },
    "Economía y precios": {
        "Precios e inflación": {
            "es": ["inflacion", "precios?", "carestia", "gasolinas?", "tortillas?", "canasta basica"],
            "en": ["inflation", "prices?", "groceries", "grocery", "gas prices", "cost of living", "eggs"],
        },
        "Empleo y salarios": {
            "es": ["desempleo", r"despid\w*", r"salari\w*", r"empleos?", r"huelgas?", "trabajadores"],
            "en": [r"layoffs?", "unemployment", "jobs report", "wages?", r"strikes?", "workers"],
        },
        "Vivienda y rentas": {
            "es": ["rentas?", r"alquiler\w*", "arrendamiento", "vivienda", r"desalojos?", "gentrificacion", r"hipotecas?",
                   "infonavit"],
            "en": ["rent", "rents", r"renters?", r"rentals?", r"apartments?", "housing", r"evictions?", r"mortgages?",
                   r"homeless\w*", "landlords?"],
        },
        "Impuestos y aranceles": {
            "es": [r"impuestos?", "sat", r"arancel\w*", "iva"],
            "en": ["taxes", "tax", "tariffs?", "irs"],
        },
    },
    "Gobierno y política": {
        "Corrupción": {
            "es": ["corrupcion", r"corrupt[oa]s?", "desvio de recursos", r"sobornos?", "moches"],
            "en": ["corruption", r"bribe\w*", r"embezzl\w*"],
        },
        "Elecciones y partidos": {
            "es": [r"eleccion\w*", "morena", r"candidat\w*", r"votacion\w*", "reforma judicial", "congreso", "senado"],
            "en": [r"elections?", r"democrats?", r"republicans?", r"ballots?", r"voters?", "congress", "senate",
                   r"campaigns?"],
        },
        "Programas y políticas públicas": {
            "es": [r"programas? sociales?", "becas?", r"pension\w*", r"reformas?", r"decretos?", "presupuesto"],
            "en": ["policy", r"executive orders?", "social security", "snap benefits", r"funding cuts?", "budget"],
        },
        "Protestas y marchas": {
            "es": [r"marchas?", r"protest\w*", r"manifestacion\w*", r"bloqueos?", r"planton\w*"],
            "en": [r"protest\w*", r"rally", r"rallies", r"marche[sd]", r"demonstrat\w*"],
        },
    },
    "Migración y frontera": {
        "Deportaciones y redadas": {
            "es": [r"deporta\w*", r"redadas?", "ice", "detencion de migrantes"],
            "en": [r"deport\w*", r"raids?", "ice", "ice agents?", "immigration enforcement", r"detention centers?"],
        },
        "Cruce y frontera": {
            "es": ["frontera", "migrantes?", r"caravanas?", "asilo", "cruce fronterizo"],
            "en": ["border", r"migrants?", "asylum", r"border crossings?", r"immigrants?", "immigration"],
        },
        "Remesas y comercio binacional": {
            "es": [r"remesas?", "t-mec", "tmec", r"exportacion\w*"],
            "en": [r"remittances?", "usmca", "trade deal", r"exports?"],
        },
    },
    "Movilidad": {
        "Transporte público": {
            "es": ["metro", "metrobus", "transporte publico", "transporte", r"microbus\w*", r"autobus\w*", "tren",
                   "pasaje", "camiones", "movilidad"],
            "en": ["subway", "transit", "bus", "buses", r"trains?", "amtrak", r"fares?", "public transportation"],
        },
        "Tráfico y vialidades": {
            "es": ["trafico", r"congestion\w*", r"vialidad\w*", "obras viales", r"carreteras?", r"casetas?"],
            "en": ["traffic", r"highways?", r"road closures?", "congestion"],
        },
        "Accidentes": {
            "es": [r"accidentes?", r"choques?", r"volcadura\w*", r"atropell\w*"],
            "en": [r"crash\w*", r"collisions?", r"accidents?"],
        },
    },
    "Medio ambiente y desastres": {
        "Clima extremo y desastres": {
            "es": [r"huracan\w*", r"inundacion\w*", r"lluvias?", r"sismos?", r"terremotos?", r"incendios?",
                   "ola de calor", r"tormentas?", "granizo"],
            "en": [r"hurricanes?", r"flood\w*", r"earthquakes?", r"wildfires?", "heat wave", r"storms?", r"tornado\w*",
                   "ice storm", "winter storm"],
        },
        "Sequía": {
            "es": ["sequia", "presas?", "estiaje"],
            "en": ["drought", r"reservoirs?"],
        },
        "Contaminación": {
            "es": ["contaminacion del aire", "contingencia ambiental", "smog", r"derrames?"],
            "en": ["air quality", "pollution", "smog", "oil spill", "chemical spill"],
        },
    },
    "Educación": {
        "Escuelas y maestros": {
            "es": [r"escuelas?", r"maestr[oa]s?", "sep", "alumnos", "clases"],
            "en": [r"schools?", r"teachers?", "students", "school board", r"classrooms?"],
        },
        "Universidades": {
            "es": [r"universidad\w*", "unam", "ipn"],
            "en": [r"universit\w*", r"colleges?", "student loans?"],
        },
    },
    "Convivencia y comunidad": {
        "Conflictos vecinales": {
            "es": [(r"vecin[oa]s?", 0.5), "conflicto vecinal", r"pleitos? (entre|de) vecinos", r"rinas?",
                   r"condomin\w*", r"cuotas?", "ruido", ("colonias?", 0.5)],
            "en": [(r"neighbou?rs?", 0.5), r"neighbou?r disputes?", "feud", "hoa", "homeowners association", "noise"],
        },
        "Discriminación": {
            "es": [r"discrimina\w*", "racismo", "xenofobia", "clasismo", "homofobia"],
            "en": ["discrimination", "racism", "racist", r"xenophob\w*", r"hate crimes?"],
        },
        "Animales y espacios públicos": {
            "es": ["perros?", "parques?", "mascotas?"],
            "en": ["dogs?", "parks?", "pets?"],
        },
    },
}


@dataclass(frozen=True)
class Categoria:
    tema: str
    subtema: str
    confianza: float
    puntaje: float


def _compilar():
    salida = []
    for tema, subs in TAXONOMIA.items():
        for sub, por_idioma in subs.items():
            for idioma, claves in por_idioma.items():
                for k in claves:
                    patron, peso = (k if isinstance(k, tuple) else (k, None))
                    if peso is None:
                        peso = 1.5 if " " in patron else 1.0
                    salida.append((tema, sub, idioma, re.compile(rf"\b(?:{patron})\b"), peso))
    return salida


class Categorizador:
    """Elige el subtema con más evidencia léxica; el tema es su padre."""

    def __init__(self, minimo: float = 0.75):
        self.minimo = minimo
        self._reglas = _compilar()

    def puntajes(self, texto: str, idioma: str) -> dict[tuple[str, str], float]:
        norm = normalizar(texto)
        out: dict[tuple[str, str], float] = {}
        for tema, sub, lang, rx, peso in self._reglas:
            if lang == idioma and rx.search(norm):
                out[(tema, sub)] = out.get((tema, sub), 0.0) + peso
        return out

    def categorizar_objetivo(self, objetivo: str, idioma: str = "es") -> Categoria:
        """Tema del grupo al que se dirige la antipatía, por su sustantivo núcleo
        ("vecinos que no cooperan para la pipa" -> vecinos -> Conflictos vecinales)."""
        nucleo = objetivo.split()[0] if objetivo.split() else ""
        return self.categorizar(nucleo, idioma, minimo=0.5)

    def categorizar(self, texto: str, idioma: str = "es", minimo: float | None = None) -> Categoria:
        minimo = self.minimo if minimo is None else minimo
        p = self.puntajes(texto, idioma)
        if not p:
            return Categoria(SIN_TEMA, SIN_SUBTEMA, 0.0, 0.0)
        orden = sorted(p.items(), key=lambda x: (-x[1], x[0]))
        (tema, sub), mejor = orden[0]
        if mejor < minimo:
            return Categoria(SIN_TEMA, SIN_SUBTEMA, 0.0, mejor)
        segundo = orden[1][1] if len(orden) > 1 else 0.0
        confianza = round(mejor / (mejor + segundo + 0.5), 3)
        return Categoria(tema, sub, confianza, mejor)


class CategorizadorEmbeddings:
    """Alternativa semántica (no se ejecuta en las pruebas). Requiere sentence-transformers.

    Representa cada subtema por su nombre y sus claves en ambos idiomas, y asigna el
    subtema más parecido si la similitud coseno supera ``minimo``.
    """

    def __init__(self, modelo: str = "paraphrase-multilingual-mpnet-base-v2", minimo: float = 0.3):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.m = SentenceTransformer(modelo)
        self.minimo = minimo
        self.etiquetas = [(t, s) for t, subs in TAXONOMIA.items() for s in subs]
        descripciones = []
        for t, s in self.etiquetas:
            claves = TAXONOMIA[t][s]["es"] + TAXONOMIA[t][s]["en"]
            palabras = [k[0] if isinstance(k, tuple) else k for k in claves]
            descripciones.append(f"{t}: {s}. " + ", ".join(re.sub(r"[\\\\?*w()]", "", w) for w in palabras))
        self.E = self.m.encode(descripciones, normalize_embeddings=True)

    def categorizar(self, texto: str, idioma: str = "es") -> Categoria:
        v = self.m.encode([texto], normalize_embeddings=True)[0]
        sims = self.E @ v
        i = int(sims.argmax())
        orden = sorted(sims, reverse=True)
        if orden[0] < self.minimo:
            return Categoria(SIN_TEMA, SIN_SUBTEMA, 0.0, float(orden[0]))
        conf = 1 / (1 + math.exp(-20 * (orden[0] - orden[1])))
        return Categoria(self.etiquetas[i][0], self.etiquetas[i][1], round(conf, 3), float(orden[0]))
