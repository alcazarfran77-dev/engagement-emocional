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
python -m pytest                  # 39 pruebas
uvicorn engagement.api:app        # API (requiere fastapi y uvicorn)
```

`simular.py` acepta `--agentes`, `--semanas`, `--tope`, `--peso-malestar`, `--habituacion`, `--sin-escalera` y `--salida`. Escribe `resultados_semanales.csv` y `reporte_horizonte.md`.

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
tests/                      39 pruebas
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
