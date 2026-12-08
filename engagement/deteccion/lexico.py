"""Léxico de arranque en frío para español de México.

Sirve como línea base mientras no exista el modelo afinado (BETO / MarIA /
RoBERTuito). Cada patrón se escribe sobre texto normalizado: minúsculas y
sin acentos. Los pesos son iniciales y se reemplazan al calibrar con datos
anotados; no son una afirmación sobre el idioma.
"""
from __future__ import annotations

PATRONES: dict[str, list[tuple[str, float]]] = {
    "furia": [
        (r"\bni (contesta|responde|hace caso)\w*", 1.2),
        (r"\bno (contesta|responde|hace caso)\w*", 1.0),
        (r"\bnadie (hace|responde|contesta|resuelve)\b", 1.0),
        (r"\b(hart[oa]s?|encabronad[oa]s?|furios[oa]s?|indignad[oa]s?|enojad[oa]s?)\b", 1.1),
        (r"\b(coraje|rabia|furia|ira|enojo)\b", 1.1),
        (r"\b(indignante|inaceptable|inadmisible|vergonzoso|es el colmo|una burla)\b", 1.0),
        (r"\b(exijo|exigimos|ya basta|basta)\b", 0.9),
        (r"\b(incompetentes?|inutiles?|corruptos?|ineptos?)\b", 0.9),
        (r"\b(abuso|abusivos?)\b", 0.7),
        (r"\b(segundo|tercer|tercero|cuarto|quinto) dia\b", 0.6),
        (r"\b(otra vez|de nuevo|siempre lo mismo|como siempre)\b", 0.5),
        (r"\bsin (agua|luz|gas|respuesta|servicio)\b", 0.4),
        (r"\b(\d+|dos|tres|cuatro|cinco|seis|siete|ocho|varios|varias) (dias|semanas|meses) sin\b", 0.6),
        (r"\b(indignacion|hartazgo)\b", 1.0),
        (r"\b(exig\w+|reclam\w+|piden) (justicia|respuestas?|seguridad|agua|luz|servicios?|atencion|soluciones?)\b", 1.0),
        (r"\b(exigen|reclaman|denuncian|protestan|bloquean|molestia)\b", 0.8),
    ],
    "miedo": [
        (r"\b(me|nos|les) (da|dan) miedo\b", 1.2),
        (r"\b(me|nos) (asusta|asustan|aterra)\b", 1.1),
        (r"\b(miedo|temor|panico|terror|susto)\b", 1.0),
        (r"\b(temo|tememos)\b", 1.0),
        (r"\b(me|nos) preocupa\w*", 0.9),
        (r"\b(preocupad[oa]s?|angustiad[oa]s?|asustad[oa]s?)\b", 0.9),
        (r"\b(angustia|ansiedad)\b", 0.8),
        (r"\b(contaminad[oa]s?|envenenad[oa]s?|toxic[oa]s?|infectad[oa]s?)\b", 0.6),
        (r"\b(peligros[oa]s?|peligro|riesgos[oa]s?)\b", 0.6),
        (r"\b(enfermar\w*|enfermedad)\b", 0.5),
        (r"\b(insegur[oa]s?|inseguridad)\b", 0.5),
        (r"\b(y si|que tal si)\b", 0.3),
        (r"\b(temen|alerta|alertan|emergencia|evacuan|amenaza\w*)\b", 0.6),
        (r"\b(preocupacion|inquietud|zozobra)\b", 1.0),
    ],
    "antipatia": [
        (r"\b(no los soporto|no las soporto|los odio|las odio|odio a)\b", 1.3),
        (r"\b(aprovechad[oa]s?|gandallas?|lacras?|parasitos?|sinverguenzas?|egoistas?)\b", 1.0),
        (r"\b(flojos?|huevones?|mugrosos?|cinicos?|abusones?)\b", 0.9),
        (r"\b(por culpa de|la culpa es de)\b", 0.6),
        (r"\b(no cooperan|no ayudan|no pagan|no hacen nada)\b", 0.3),
        (r"\b(esa gente|ese tipo de gente|siempre ellos)\b", 0.5),
        (r"\bson un[oa]s\b", 0.3),
        (r"\b(culpan a|xenofob\w*|racis\w*|discrimina\w*)\b", 0.6),
    ],
}

# Escala por emoción: convierte evidencia en probabilidad, p = 1 - exp(-k * s).
# La antipatía usa una escala más conservadora porque es la etiqueta que primero
# se confunde con crítica legítima.
ESCALA: dict[str, float] = {"furia": 0.75, "miedo": 0.75, "antipatia": 0.6}

NEGADORES = {"no", "sin", "nunca", "tampoco", "jamas", "ni"}

# Sustantivos que señalan a una autoridad o institución (objetivo de furia).
AUTORIDADES = [
    "organismo", "gobierno", "municipio", "ayuntamiento", "alcaldia", "alcalde",
    "presidencia municipal", "delegacion", "comision", "autoridad", "autoridades",
    "policia", "empresa", "proveedor", "conagua", "cfe", "sapal", "sacmex",
]

DETERMINANTES = r"(?:los|las|esos|esas|estos|estas|unos|unas|el|la|ese|esa)"


# --- Inglés (Estados Unidos) ------------------------------------------------
PATRONES_EN: dict[str, list[tuple[str, float]]] = {
    "furia": [
        (r"\b(furious|outraged|outrage|enraged|livid|fed up|sick and tired)\b", 1.1),
        (r"\b(angry|anger|(?<!road )rage|fury|mad at)\b", 1.0),
        (r"\b(unacceptable|disgraceful|shameful|ridiculous|a joke)\b", 1.0),
        (r"\bdemand(s|ing)? (answers|action|justice|accountability)\b", 1.0),
        (r"\benough is enough\b", 0.9),
        (r"\b(incompetent|corrupt|useless)\b", 0.9),
        (r"\b(still no|no response|nobody (cares|answers|responds)|ignored)\b", 0.8),
        (r"\b(slams?|blasts?|lashes out|backlash|protests?|protesters)\b", 0.8),
        (r"\b(once again|for days|third day|again)\b", 0.4),
    ],
    "miedo": [
        (r"\b(afraid|scared|terrified|frightened|fearful|fears?|panic|dread)\b", 1.1),
        (r"\b(worried|worry|worries|anxious|anxiety|alarm(ed|ing)?)\b", 0.8),
        (r"\b(dangerous|danger|threat(s|ens?)?|unsafe|risky)\b", 0.6),
        (r"\b(contaminated|toxic|poison(ed|ing)?|outbreak|deadly)\b", 0.6),
        (r"\b(warn|warns|warned|warning|emergency|evacuat\w*)\b", 0.5),
        (r"\bwhat if\b", 0.3),
    ],
    "antipatia": [
        (r"\b(hate|hates|hatred|can't stand|cant stand)\b", 1.2),
        (r"\b(freeloaders?|parasites?|scum|thugs?|leeches|lazy)\b", 1.0),
        (r"\b(selfish|greedy|shameless)\b", 0.8),
        (r"\b(blamed? (on|the)|blames|fault of)\b", 0.6),
        (r"\b(those people|these people|them all)\b", 0.5),
        (r"\b(xenophob\w*|racist|racism|bigot\w*)\b", 0.6),
        (r"\bare (a bunch of|all)\b", 0.3),
    ],
}
NEGADORES_EN = {"not", "no", "never", "without", "dont", "don't", "isnt", "isn't", "nor", "wasn't", "wasnt"}
AUTORIDADES_EN = [
    "city", "government", "utility", "governor", "mayor", "police", "council", "congress",
    "agency", "ice", "fema", "administration", "landlord", "company", "state",
]
DETERMINANTES_EN = r"(?:the|those|these|some|all)"
COPULAS = {"es": r"(?:son|es|siempre|nunca)", "en": r"(?:are|is|always|never|keep)"}
