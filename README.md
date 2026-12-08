# Engagement emocional · v2 (horizonte)

Sistema que detecta **furia, miedo y antipatía** y decide qué contenido mostrar. Tiene dos políticas sobre el mismo detector:

- **A, la que satisface.** Atiende la necesidad detrás de cada emoción (furia → acción, miedo → certeza, antipatía → contacto) y lo hace de forma que la persona crezca: cada respuesta se elige en su *zona próxima* de una escalera de desarrollo. Es la única que el servicio acepta.
- **B, la que maximiza.** Ordena por reacciones predichas y tiempo en sesión. Está construida y funciona, pero vive sólo en el simulador, aislada, como línea base para medir cuánto cuesta optimizar excitación.

La evaluación no usa metas. Usa una **brújula de horizonte**: tres horizontes (alivio, resolución, desarrollo), cada indicador con su sentido, y una lectura de rumbo con intervalo bootstrap: *acercándose*, *alejándose*, *sin rumbo claro* o *sostenido en el horizonte*.

El diseño completo está en [`docs/diseno-sistema-engagement-emocional-v2.md`](docs/diseno-sistema-engagement-emocional-v2.md).

## Correr sin instalar nada en tu computadora

El núcleo sólo necesita Python 3.10+ y numpy. Funciona en GitHub Codespaces o en Google Colab:

```bash
pip install numpy pytest          # fastapi httpx si quieres la API
python demo_rosa.py               # Rosa de punta a punta
python simular.py                 # A, Híbrida y B · 600 agentes · 12 semanas
python -m pytest                  # 65 pruebas
uvicorn engagement.api:app        # API (requiere fastapi y uvicorn)
```

`simular.py` acepta `--agentes`, `--semanas`, `--tope`, `--peso-malestar`, `--habituacion`, `--sin-escalera` y `--salida`. Escribe `resultados_semanales.csv` y `reporte_horizonte.md`.

## Ingesta automática y observatorio

Un job de GitHub Actions (`.github/workflows/ingesta.yml`) corre todos los días a las 6:47 a.m. de Ciudad de México:

1. Recolecta titulares de Google News (México en español; Estados Unidos en inglés y en español), la portada y 12 consultas temáticas por edición, más publicaciones públicas de Bluesky (búsqueda por tema, último día) y de Mastodon (hashtags).
2. Detecta furia, miedo y antipatía con el modelo preentrenado (pysentimiento: RoBERTuito en español, BERTweet en inglés) y guarda también el puntaje del léxico; categoriza **cada emoción** por tema y subtema con las oraciones donde aparece. En el mensaje de Rosa: furia → Servicios públicos / Agua; miedo → Salud / Calidad del agua; antipatía → Convivencia / Conflictos vecinales.
3. Guarda un archivo comprimido por día en `data/observaciones/` y regenera `data/resumen.json` (últimos 30 días) y `data/ultima_corrida.json`.
4. Hace commit de los datos al repositorio.

El panel `index.html` lee `data/resumen.json`. Con GitHub Pages activado queda en `https://alcazarfran77-dev.github.io/engagement-emocional/`.

| Para | Haz esto |
|---|---|
| Activar el panel | Settings → Pages → Build and deployment → Deploy from a branch → `main` / `(root)` |
| Correrlo a mano | Actions → Ingesta diaria → Run workflow |
| Si Bluesky deja de responder sin sesión | Crea una *app password* en Bluesky (Settings → Privacy and security → App passwords) y agrega los secretos `BLUESKY_HANDLE` y `BLUESKY_APP_PASSWORD` en Settings → Secrets and variables → Actions |
| Anotar la muestra a mano | Abre `anotar.html` (en Pages o en el artefacto), anota los 300 titulares y guarda las etiquetas como `data/anotacion/etiquetas_<nombre>.json`; el job calcula la comparación sola |
| Cambiar fuentes o consultas | Edita `config/fuentes.json` |
| Cambiar temas y subtemas | Edita `ingesta/taxonomia.py` (claves en español e inglés por subtema) |
| Re-analizar lo guardado tras mejorar el léxico | `python -m ingesta.reprocesar --datos data` |

**Privacidad.** De las noticias se guarda el titular, el medio y lo derivado; la liga sólo si el titular se muestra (tiene emoción o es contenido que ayuda). De los foros sólo lo derivado (emociones, tema, subtema, subreddit, fecha): ni texto, ni título, ni liga, ni usuario. Los días fuera de la retención (12 meses) se borran.

**Primera corrida (8 dic 2026), con el léxico.** 3 069 titulares recolectados, 2 408 nuevos, 58 con alguna emoción (2.4%). Por eso el job ahora usa el modelo preentrenado como detector principal y conserva el léxico como línea base.

**Reddit.** Quedó fuera: desde noviembre de 2025 su API exige aprobación manual y el acceso sin credenciales responde 429. El código sigue en `ingesta/recolector.py` por si algún día hay acceso aprobado.

## Léxico contra modelo, medido contra personas

Cada texto guarda el puntaje de los dos detectores. Cuando ya hay puntajes del modelo, el job crea `data/anotacion/muestra.json`: 300 titulares estratificados por idioma y por lo que dicen los detectores (ambos marcan, sólo uno, ninguno), con un peso por titular para que las métricas estimen el desempeño sobre todos los titulares. La muestra no dice qué marcó cada detector: se anota a ciegas.

Con `anotar.html` una o más personas etiquetan furia, miedo, antipatía o ninguna (atajos 1, 2, 3, 0). Al subir `data/anotacion/etiquetas_<nombre>.json`, el job escribe `comparacion.json` y `comparacion.md`: precisión, recall y F1 ponderados, kappa de Cohen, el umbral que maximiza F1 por detector y emoción, y el acuerdo entre anotadores si hay más de uno.

**Licencia.** pysentimiento es abierto, pero sus modelos se entrenaron con datasets de terceros, muchos de uso no comercial. Sirve para investigación y la maestría; para un producto hay que revisar cada licencia.

## Laboratorio en el navegador

`laboratorio/index.html` es una página autocontenida que corre el mismo pipeline en JavaScript (`laboratorio/motor.js`): el caso de Rosa con los dos feeds y el simulador con la brújula. Se abre con doble clic, sin instalar nada.

## Estructura

```
engagement/                 paquete de producción (lo único que se empaqueta)
  esquemas.py               Necesidad, Emocion, SenalesConducta, Candidato
  deteccion/                texto (léxico de arranque) · conducta · fusión · adaptador pysentimiento
  necesidad.py              emoción -> necesidades ordenadas
  desarrollo.py             escalera de desarrollo, zona próxima, perfil por persona
  ranking.py                puntaje de A (+ envoltura LambdaMART para cuando haya datos)
  presupuesto.py            presupuesto de arousal, re-ranker, calibración del tope
  recompensa.py             recompensa versionada con huella y registro auditado
  ope.py                    exploración con propensiones, IPS, SNIPS, doubly robust
  guardrails.py             límites con corte automático
  horizonte.py              brújula de horizonte
  evaluacion.py             ECE, temperatura, kappa, métricas por dialecto
  privacidad.py             consentimiento, seudónimos, TTL de 24 h
  servicio.py               orquestación; rechaza cualquier política que no sea A o HIBRIDA
  api.py                    FastAPI: /consentimiento /feed /accion /salud
  ejemplos.py               el caso de Rosa
simulador/                  fuera del paquete de producción
  catalogo.py               contenido sintético con valores verdaderos y predichos
  politica_b.py             la política que maximiza
  motor.py                  agentes con habituación, malestar, abandono y desarrollo
ingesta/                    recolector, taxonomía, análisis por emoción, almacén, resumen, job
config/fuentes.json         fuentes y consultas del job
data/                       lo escribe el job (no se edita a mano)
index.html                  panel del observatorio
anotar.html                 herramienta de anotación de la muestra
requirements-job.txt        dependencias del job (pysentimiento)
tests/                      65 pruebas
demo_rosa.py · simular.py
```

## Qué es real y qué es arranque

| Pieza | Estado |
|---|---|
| Pipeline A completo, re-ranker, recompensa, OPE, límites, brújula, privacidad, API | Implementado y probado |
| Detector de texto | Léxico de arranque en frío. Se reemplaza por `DetectorPysentimiento` o un BETO/MarIA afinado sin tocar el resto |
| `DetectorPysentimiento`, `RankerLambdaMART`, LightGBM de conducta | Escritos, no ejecutados aquí (requieren modelos y datos) |
| Parámetros del simulador | Ilustrativos. Calibrar con datos reales antes de leer resultados como evidencia |

## Lo que muestra el simulador con los parámetros por defecto

| | A | Híbrida | B |
|---|---|---|---|
| Minutos por persona activa, semana 1 | 10.6 | 10.3 | 41.1 |
| Personas activas, semana 12 | 97% | 97% | 44% |
| Satisfacción por sesión (media) | 0.72 | 0.71 | 0.23 |
| Autonomía, semana 12 (0 a 1) | 0.32 | 0.32 | 0.10 |
| Exposición a hostilidad dirigida | 314 | 3 | 25 251 |

B multiplica el tiempo de la primera semana y pierde a más de la mitad de las personas en doce. El tiempo total de B cae por debajo del de A en la semana 8. Con `--peso-malestar 0` la pérdida se reduce mucho: la conclusión depende de ese supuesto y hay que medirlo.

La exposición a hostilidad de A viene de errores del modelo que dejan pasar contenido hostil; el límite de concentración lo detecta y el presupuesto de la Híbrida lo frena.
