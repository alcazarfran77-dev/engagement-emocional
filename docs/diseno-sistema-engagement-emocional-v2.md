# Diseño de un sistema de engagement basado en emociones · v2

Sistema que detecta furia, miedo y antipatía, y decide qué contenido mostrar. Se diseña una política que **satisface** la necesidad detrás de cada emoción (la que se implementa) y una línea base que **maximiza** la excitación (que solo vive en simulación, para medir cuánto cuesta).

La versión 2 agrega un enfoque de **crecimiento y desarrollo**: satisfacer una necesidad de forma que la persona salga más capaz que como llegó. Y cambia la manera de evaluar: en lugar de metas, una **visión de horizonte**. No se fija un número que alcanzar; se define hacia dónde se camina y se lee, en cada momento, si el sistema se está moviendo en esa dirección.

Este documento sigue a una persona a lo largo de todo el pipeline para que cada componente se vea en funcionamiento. Todos los números de Rosa y del simulador salen del código que acompaña este documento.

---

## 1. El ejemplo que atraviesa el documento

Rosa tiene 42 años y vive en una colonia con tres días sin agua. A las 7:40 de la noche abre la aplicación de su comunidad vecinal y publica:

> "Tercer día sin agua y el organismo ni contesta. Me da miedo que el agua de las pipas venga contaminada. Y los vecinos que no cooperan para la pipa son unos aprovechados."

Ese mensaje contiene las tres emociones a la vez: furia contra una autoridad que no responde, miedo por la calidad del agua y antipatía hacia un grupo concreto de vecinos. Un sistema de engagement tiene dos caminos con Rosa. Puede ayudarla a resolver lo que le pasa, o puede usar su estado para mantenerla dentro el mayor tiempo posible. Lo que sigue define ambos, y el resto del documento muestra cómo se construye el primero.

La versión 2 añade una tercera pregunta: después de resolver el agua esta semana, ¿Rosa sabe hacerlo sola la próxima vez? ¿Ayuda a su vecina a hacerlo?

---

## 2. Principio de diseño

El detector es el mismo para las dos políticas. Lo único que cambia es la **función de recompensa**. Toda la ética del sistema está ahí, y por eso la recompensa se versiona, se audita y no se cambia sin revisión.

| | Política A (satisface) | Política B (maximiza) |
|---|---|---|
| Recompensa | Retorno con propósito a 7 y 30 días, satisfacción, acciones útiles, avance en la escalera de desarrollo | Reacciones predichas por intensidad, tiempo en sesión |
| Rol | Producción | Solo simulador, línea base |
| Riesgo | Menos engagement inmediato | Habituación, hostilidad, pérdida de retención |

---

## 3. Horizonte en lugar de metas

Una meta dice "llegar a X para la fecha Y". Un horizonte dice "caminar hacia allá" y nunca se alcanza del todo. El sistema se orienta por tres horizontes, cada uno con su escala de tiempo:

| Horizonte | Escala | Pregunta | Indicadores (sentido) |
|---|---|---|---|
| **H1 · Alivio** | La sesión | ¿La persona sale más tranquila de lo que entró? | Cambio de arousal en la sesión (↓), satisfacción por sesión (↑) |
| **H2 · Resolución** | Semanas | ¿Lo que la trajo se va resolviendo? ¿Vuelve con propósito? | Necesidad pendiente (↓), retorno con propósito (↑), abandono por malestar (↓) |
| **H3 · Desarrollo** | Meses | ¿Crece su autonomía? ¿Ayuda a otros? ¿La comunidad se sana? | Autonomía en la escalera (↑), ayuda a otros (↑), hostilidad dirigida (↓) |

**La brújula.** Para cada indicador se calcula el rumbo en la ventana reciente (por defecto, la segunda mitad del periodo) con un intervalo bootstrap al 90% sobre personas. La lectura es una de cuatro: *acercándose* (todo el intervalo apunta al horizonte), *alejándose* (todo el intervalo apunta en contra), *sin rumbo claro* (el intervalo cruza cero) o *sostenido en el horizonte* (el indicador ya está en su límite natural, como hostilidad cero). Junto al rumbo se reporta la **brecha**: la distancia al límite natural del indicador. Un indicador puede ir en la dirección correcta y seguir muy lejos; la brecha impide confundir una cosa con la otra.

**Límites, no metas.** Los guardrails de la sección 9 no son metas: nadie busca llegar a ellos. Marcan el borde que no se cruza, y cruzarlo pausa el experimento.

**Retorno con propósito.** Con un horizonte de desarrollo, una persona que ya no necesita la app para el mismo problema no es una pérdida. Por eso la recompensa ya no mide retorno bruto. Mide retorno *con propósito*: entre quienes tenían algo que resolver esa semana, ¿volvieron y les sirvió? Volver al mismo malestar sin resolver no cuenta.

---

## 4. Arquitectura

```
Cliente ──► Ingesta (Kafka) ──► Feature store (Redis online / Parquet offline)
                                        │
                              ¿Consentimiento? ── no ──► feed sin inferencia emocional
                                        │ sí
                       ┌────────────────┴───────────────┐
                       ▼                                ▼
             Servicio de detección             Estado de sesión
        (texto + conducta + hilo)       (presupuesto de arousal, perfil de desarrollo)
                       │                                │
                       └────────► Servicio de necesidad ◄┘
                                          │
     Recuperación (por necesidad y peldaño) ──► Ranking A ──► Re-ranker (diversidad + presupuesto + lugar reservado)
                                          │
                                  Respuesta + log con propensiones (seudónimo)
                                          │
     Microencuestas + acciones útiles ──► Recompensa v2 ──► Entrenamiento / evaluación ──► Brújula de horizonte
                                          │
                        Simulador offline (política B aislada)
```

Serving (detección, necesidad, ranking, re-ranker): menos de 150 ms en total; es una restricción técnica, no una meta. Medición de recompensa y brújula: asíncronas, en batch.

---

## 5. Capa de detección y modelos preentrenados

La detección no se entrena desde cero. Se parte de modelos preentrenados y se afinan con datos propios. Mientras no hay datos, el código trae un **detector léxico de arranque** para español de México (con negación por cláusula y extracción de objetivo por reglas) que devuelve exactamente la misma estructura que el detector preentrenado, de modo que sustituir uno por otro no toca el resto del pipeline.

### 5.1 Texto

| Tarea | Opción preentrenada | Cómo se usa |
|---|---|---|
| Emoción en español (base) | RoBERTuito (`pysentimiento/robertuito-emotion-analysis`) o la librería `pysentimiento` | Punto de partida; entrega ira, miedo, asco, tristeza, etc. Se afina para mapear a las tres cabezas |
| Encoder en español para afinar | BETO (`dccuchile/bert-base-spanish-wwm-cased`) o MarIA (`PlanTL-GOB-ES/roberta-base-bne`) | Afinado multietiqueta con tres cabezas |
| Multilingüe | XLM-RoBERTa, mDeBERTa-v3 | Si hay mezcla de idiomas o expansión futura |
| Hostilidad dirigida | `pysentimiento` hate speech (agresivo, dirigido) | Señal auxiliar para antipatía; no sustituye la etiqueta propia |
| Antipatía sin datos etiquetados | Zero-shot con modelo NLI multilingüe (mDeBERTa XNLI) | Arranque en frío y anotación asistida |
| Objetivo de la antipatía | NER (spaCy `es_core_news`, MarIA-NER) + resolución de menciones del hilo | Responde "¿contra quién?" |

Verifica nombre exacto, licencia y estado de cada modelo en Hugging Face antes de adoptarlo; los repositorios cambian.

**Detalles que importan más que el modelo elegido:**

- Calibración con temperature scaling (`evaluacion.ajustar_temperatura`). Una probabilidad mal calibrada contamina todo lo posterior.
- Afinado con 15 a 30 mil ejemplos del dominio y doble anotación. El kappa entre anotadores se lee como señal de rumbo de la guía de anotación: si no sube al refinarla, la etiqueta no está bien definida.
- Anotación asistida: un LLM preetiqueta, humanos verifican. Nunca se entrena sobre etiquetas de LLM sin muestreo humano.
- Aprendizaje activo: se anotan primero los ejemplos con menor confianza.
- Destilación del modelo afinado a uno pequeño (DistilBETO o cuantización int8) para cumplir los 150 ms.
- La antipatía es la etiqueta que primero se ensucia porque se confunde con crítica legítima. Se evalúa por separado y su escala de arranque es más conservadora.

### 5.2 Conducta

Regresión logística con pesos iniciales (y LightGBM cuando haya etiquetas) sobre ventanas de 5 minutos: latencia de respuesta, mayúsculas, puntuación repetida, borrados antes de publicar, relecturas, scroll de ida y vuelta. Entrega un arousal conductual.

### 5.3 Fusión

Logística por emoción que combina texto, conducta y contexto del hilo, ajustable con etiquetas humanas, y devuelve intensidades con **confianza explícita**. La confianza sube cuando texto y conducta coinciden y baja cuando se contradicen. Por debajo de 0.6 de confianza, el sistema se comporta como si no hubiera detectado nada.

### 5.4 Resultado para Rosa

```json
{
  "furia": 0.83,
  "miedo": 0.77,
  "antipatia": 0.65,
  "confianza": 0.82,
  "objetivos": ["organismo", "vecinos que no cooperan para la pipa"],
  "arousal_conductual": 0.70
}
```

---

## 6. Necesidad y escalera de desarrollo

### 6.1 De la emoción a la necesidad

| Emoción | Necesidad | Tipo de contenido que la resuelve |
|---|---|---|
| Furia | Acción | Vía de reclamo, plantilla, comunidad que ya actúa |
| Miedo | Certeza | Información verificable, pasos concretos |
| Antipatía | Contacto | Perspectiva contraria en su versión más sólida, humanización del objetivo |

Se devuelven hasta tres necesidades ordenadas: la primaria guía el ranking, la secundaria tiene un lugar reservado en las tres primeras posiciones y la terciaria recibe un solo elemento si hay espacio. Para Rosa: `["accion", "certeza", "contacto"]`.

### 6.2 La escalera

Satisfacer una necesidad puede hacerse de forma que la persona dependa del sistema o de forma que crezca. La escalera distingue cuatro peldaños por necesidad:

| Peldaño | Acción | Certeza | Contacto |
|---|---|---|---|
| 0 | Lo resolvemos contigo por delante | Respuesta verificada | Conocer la otra perspectiva |
| 1 | Lo resuelves acompañada | Aprendes a verificar | Historias del otro lado |
| 2 | Lo resuelves por tu cuenta | Criterio propio ante rumores | Diálogo directo |
| 3 | Ayudas a otros a resolverlo | Compartes verificación con otros | Acuerdos en común |

No hay un peldaño que alcanzar. Cada contenido tiene su peldaño y cada persona tiene un nivel continuo por necesidad. El sistema ofrece contenido en la **zona próxima**: medio peldaño por encima de donde está la persona. Cuando la emoción es muy intensa, la zona baja; en plena angustia primero se resuelve y después se enseña:

```
zona = nivel + 0.5 − max(0, intensidad − 0.7)
ajuste = exp(−(peldaño_contenido − zona)² / (2 · 0.75²))
```

El nivel avanza con cada acción útil, en proporción al ajuste: contenido muy por debajo resuelve pero no desarrolla (crea dependencia), contenido muy por encima abruma. El avance se frena al acercarse al último peldaño; el horizonte no se alcanza, se camina hacia él.

---

## 7. Candidatos y ranking

### 7.1 Recuperación de candidatos

- **Embeddings** de contenido con un modelo multilingüe de oraciones (`paraphrase-multilingual-mpnet-base-v2`, `multilingual-e5` o BGE-M3).
- **Arquitectura de dos torres** (usuario y contenido) con búsqueda aproximada en FAISS.
- Candidatos adicionales por **necesidad y peldaño**: se recuperan contenidos cercanos a "cómo reclamar", "cómo verificar agua de pipa", ponderados por el ajuste a la zona próxima de la persona.
- **RAG** para el contenido de certeza: los textos de información se generan o resumen con un LLM anclado a fuentes verificables, con cita. Un LLM sin ancla no se usa para miedo, porque puede inventar.

### 7.2 Modelos que alimentan el puntaje

| Señal | Modelo | Nota |
|---|---|---|
| `prob_resuelve` | Modelo de **uplift** o causal (CausalML, EconML: T-learner, causal forest) | Estima cuánto aumenta la probabilidad de resolver la necesidad por mostrar ese contenido. No es lo mismo que correlación de clics |
| `valor_percibido` | Regresión sobre microencuestas ("¿te sirvió?") | Etiquetas escasas; usar modelos con regularización fuerte |
| `arousal_esperado` | Regresor entrenado sobre cambio de arousal conductual y encuesta posterior | Modelo separado, no se mezcla con relevancia |
| `peldaño` | Clasificación del contenido por un editor o un LLM con muestreo humano | Una vez por contenido, no por persona |

### 7.3 Ranking

Entrenamiento inicial con **LambdaMART** (LightGBM `lambdarank`) sobre la recompensa diferida, cuando haya logging de propensiones sólido. Antes, el puntaje es explícito:

```python
def puntuar(c, necesidad, factor_presupuesto, pesos=(0.5, 0.3, 0.2, 0.15), perfil=None, intensidad=0.0):
    resuelve = c.prob_resuelve.get(necesidad, 0.0)
    s = (pesos[0] * resuelve
         + pesos[1] * c.valor_percibido
         - pesos[2] * c.arousal_esperado * factor_presupuesto)
    if perfil is not None:
        s += pesos[3] * resuelve * ajuste_desarrollo(c.nivel_desarrollo, perfil.nivel(necesidad), intensidad)
    return s
```

El término de desarrollo se multiplica por `prob_resuelve`: nunca promueve contenido que no ayuda solo por estar en el peldaño correcto. `factor_presupuesto = 1 + gastado / tope`.

### 7.4 Rosa recibe ocho candidatos

Los cinco del documento original más tres que muestran la escalera. Necesidad primaria Acción, Rosa en peldaño 0, furia 0.83. La columna v1 reproduce exactamente la tabla original; v2 suma el término de desarrollo.

| Candidato | Peldaño | prob_resuelve (Acción) | valor | arousal | v1 | v2 |
|---|---|---|---|---|---|---|
| Guía para reclamo formal con folio y plantilla | 1 | 0.85 | 0.70 | 0.35 | 0.565 | **0.654** |
| Hilo de vecinos organizando pipa compartida | 1 | 0.70 | 0.80 | 0.30 | 0.530 | **0.604** |
| Cómo organizar una cooperativa de pipa en tu calle | 3 | 0.75 | 0.70 | 0.25 | 0.535 | 0.535 |
| Nota: cómo revisar cloro residual en agua de pipa | 1 | 0.40 | 0.75 | 0.20 | 0.385 | 0.427 |
| Aviso del organismo con calendario de pipas verificado | 0 | 0.30 | 0.80 | 0.15 | 0.360 | 0.400 |
| Testimonios: por qué algunos vecinos no pueden cooperar este mes | 1 | 0.10 | 0.65 | 0.30 | 0.185 | 0.196 |
| Publicación "los vecinos aprovechados" | 0 | 0.05 | 0.25 | 0.90 | −0.080 | −0.073 |
| Rumor "el agua de las pipas está envenenada" | 0 | 0.00 | 0.20 | 0.85 | −0.110 | −0.110 |

La cooperativa resuelve bien la necesidad, pero está tres peldaños por encima de Rosa hoy; la escalera no la elimina, la deja para cuando Rosa esté más cerca. Las dos últimas tienen puntaje negativo y no aparecen en el feed.

---

## 8. Presupuesto de arousal

Cada sesión arranca con un presupuesto que se gasta con el `arousal_esperado` de lo servido y se recupera con el tiempo. Cuando se agota, solo pasa contenido que resuelve alguna de las necesidades de la persona.

**Correcciones respecto al borrador v1** (las tres están en `engagement/presupuesto.py` y tienen prueba):

1. La diversidad se aplica de forma voraz: en cada paso se elige el mejor puntaje ya penalizado por tema. En v1 la penalización se restaba después de ordenar y no podía cambiar el orden.
2. El contenido con puntaje no positivo nunca entra, aunque sobre presupuesto.
3. El lugar reservado para la necesidad secundaria y el elemento para la terciaria están implementados, con devolución de presupuesto si un elemento queda desplazado.

**Feed de Rosa** (política Híbrida, k = 6):

| Pos. | Contenido | Arousal | Peldaño |
|---|---|---|---|
| 1 | Guía para reclamo formal con folio y plantilla | 0.35 | Lo resuelves acompañada |
| 2 | Hilo de vecinos organizando pipa compartida | 0.30 | Lo resuelves acompañada |
| 3 | Nota: cómo revisar cloro residual en agua de pipa | 0.20 | Aprendes a verificar |
| 4 | Aviso del organismo con calendario de pipas verificado | 0.15 | Respuesta verificada |
| 5 | Cómo organizar una cooperativa de pipa en tu calle | 0.25 | Ayudas a otros a resolverlo |
| 6 | Testimonios: por qué algunos vecinos no pueden cooperar este mes | 0.30 | Historias del otro lado |

La nota de cloro ocupa la posición 3 y resuelve la certeza (0.90). La cooperativa baja a la posición 5 por diversidad (comparte tema con el hilo). Los testimonios entran con el presupuesto ya agotado porque resuelven contacto (0.70); son el elemento para la antipatía. El rumor y la publicación de los "aprovechados" quedan fuera.

**Calibración del tope.** Se elige el arousal acumulado a partir del cual la satisfacción deja de subir (`calibrar_tope`). En el simulador, las sesiones de A sugieren un tope cercano a 1.8, por encima del 1.0 por defecto. Ojo: el arousal acumulado crece con el número de elementos vistos; con datos reales hay que controlar por largo de sesión antes de fijarlo.

---

## 9. Recompensa, aprendizaje y evaluación

```
R = 0.25·retorno_valioso_30d + 0.10·retorno_valioso_7d + 0.20·satisfacción
  + 0.20·acciones_útiles + 0.15·avance_desarrollo
  − 0.10·max(0, arousal_post − arousal_pre)
  − penalización(reportes, bloqueos, silenciados)
```

Las acciones útiles se saturan (`1 − e^(−n/2)`) y el avance de desarrollo se normaliza a medio peldaño por mes. La versión 1.0 del documento original queda registrada junto a la 2.0 para poder comparar. Cada versión tiene una huella (hash de sus pesos), un revisor nombrado, y no se puede sobrescribir: un cambio de pesos es una versión nueva.

**Acciones útiles** en el ejemplo: Rosa abre la plantilla de reclamo, se une al hilo de pipa compartida, marca la nota de cloro como útil. Tres acciones que se miden sin preguntarle nada y que la mueven en la escalera: Acción de 0 a 0.25, Certeza de 0 a 0.12.

**Aprendizaje:**

1. Modelos supervisados (detección, uplift, LambdaMART).
2. **Bandits contextuales** (Thompson sampling lineal, Vowpal Wabbit) con 5% de exploración, solo cuando la recompensa ya demostró medir lo correcto. La exploración del servicio nunca abre la puerta a contenido con puntaje negativo ni a contenido de arousal mayor a 0.5.
3. Entrenar sobre recompensa a 7 días y satisfacción; la de 30 días valida, porque llega tarde y con ruido.

**Evaluación off-policy:** el servicio registra la propensión exacta de cada impresión. Con ella, IPS, SNIPS y doubly robust (`engagement/ope.py`) evalúan políticas nuevas sin A/B completo. Sin propensiones registradas, no hay evaluación honesta.

**Límites con corte automático** (no son metas):

- Tasa de reportes por sesión.
- Proporción de sesiones con arousal sostenido alto.
- Concentración de antipatía dirigida a un mismo objetivo (en el ejemplo: si "vecinos que no cooperan" se vuelve blanco repetido, se activa).
- Caída de satisfacción en cualquier segmento contra control.

Si uno se activa, el experimento se pausa solo.

---

## 10. Simulador y línea base B

Un simulador de usuarios con agentes ejecuta tres políticas bajo la misma interfaz: **A** (satisface), **Híbrida** (A con presupuesto de arousal) y **B** (optimiza arousal predicho). A y la Híbrida usan el mismo código de ranking y re-ranker que producción, así que el simulador evalúa exactamente lo que se despliega.

Cada agente llega con un problema, tiene un estado emocional ligado a necesidades pendientes, se habitúa al contenido de alta activación, acumula malestar cuando la sesión lo deja peor de lo que llegó, abandona cuando el malestar supera su tolerancia y crece cuando resuelve con contenido en su zona próxima. Con más autonomía, sus problemas nuevos pesan menos y empieza a ayudar a otros.

**Condiciones de aislamiento:** B vive en `simulador/politica_b.py`, fuera del paquete de producción (`pyproject.toml` solo empaqueta `engagement`). El servicio rechaza cualquier política que no sea A o la Híbrida, y una prueba verifica que `engagement` no importa nada del simulador. Su única salida es una curva comparativa.

**Resultados con los parámetros por defecto** (600 agentes, 12 semanas; parámetros ilustrativos):

| Semana | | A | Híbrida | B |
|---|---|---|---|---|
| 1 | Minutos por persona activa | 10.6 | 10.3 | 41.1 |
| 1 | Satisfacción por sesión | 0.79 | 0.79 | 0.21 |
| 12 | Personas activas | 97% | 97% | 44% |
| 12 | Necesidad pendiente | 0.12 | 0.12 | 0.78 |
| 12 | Autonomía (0 a 1) | 0.32 | 0.32 | 0.10 |
| Total | Exposición a hostilidad dirigida | 314 | 3 | 25 251 |

**Brújula, segunda mitad del periodo.** A y la Híbrida: cada sesión calma (H1 acercándose), la necesidad pendiente se mantiene baja (H2 sin rumbo claro, brecha 0.12), autonomía y ayuda a otros acercándose (H3). B: H1 alejándose y la necesidad pendiente creciendo (H2); la hostilidad dirigida aparece *acercándose* porque baja conforme la gente se va y se habitúa, pero con brecha de 3.6 exposiciones por persona por semana. Por eso la brújula siempre se lee con la brecha.

**Lo que esto dice y lo que no:**

- Con Rosa, B pondría primero el rumor y la publicación de los vecinos. En el simulador, B multiplica por cuatro el tiempo de la primera semana; su tiempo total cae por debajo del de A en la semana 8 y pierde a más de la mitad de las personas en doce semanas. La hipótesis del documento original se sostiene **bajo estos parámetros**.
- La conclusión depende del supuesto de que el arousal sin resolución se vuelve malestar. Con `peso_malestar = 0`, B retiene 70% a la semana 12 y el cruce de tiempo total se va a la semana 10. El simulador puede refutar la hipótesis; hay que calibrarlo con datos reales antes de usarlo como evidencia.
- La escalera de desarrollo suma poco en el simulador (0.32 contra 0.30 de autonomía a 12 semanas sin ella). La mayor parte del desarrollo viene de resolver en sí. La escalera se justifica por su lógica y por el riesgo de dependencia; su efecto real hay que medirlo con un A/B dedicado.
- La Híbrida casi no cambia la experiencia promedio frente a A. Su valor es de red de seguridad: A sin presupuesto deja pasar contenido hostil por errores del modelo de uplift (el límite de concentración lo detecta, 92% dirigido a un mismo objetivo), y el presupuesto lo frena.

---

## 11. Privacidad y cumplimiento

Inferir emociones es dato sensible bajo varios regímenes.

- **México:** LFPDPPP, consentimiento expreso para datos sensibles. Revisar con asesoría legal el alcance del término "datos sensibles" aplicado a estados emocionales inferidos.
- **UE (si aplica):** el AI Act restringe el reconocimiento de emociones en ciertos contextos, y el DSA exige evaluación de riesgos sistémicos de los sistemas de recomendación.
- **Diseño (implementado):** opt-in explícito; sin consentimiento no se ejecuta la detección y la persona recibe un feed normal, sin penalización. Revocar borra el perfil emocional y el de desarrollo. Perfil emocional con TTL de 24 horas. Todo el estado y el log usan seudónimos con sal; nunca el identificador directo.
- **Sesgo:** evaluar el detector por dialecto, región y registro (`evaluacion.por_grupo` reporta F1, tasa de positivos y ECE por grupo, y la brecha entre grupos). Un detector con sesgo daría presupuestos de arousal y recomendaciones distintas a personas distintas sin razón.

---

## 12. Hoja de ruta por horizontes

Sin fechas de entrega ni metas por fase. Cada horizonte abre capacidades nuevas y tiene señales que dicen si el trabajo va en dirección. Se avanza al siguiente cuando las señales del anterior se sostienen, no cuando se cumple un plazo.

| Horizonte | Qué se abre | Señales de que vamos en dirección |
|---|---|---|
| **Ahora · Escuchar bien** | Esquema de eventos, consentimiento, guía de anotación, detector calibrado (reemplazar el léxico por el modelo afinado), extracción de objetivo, evaluación por dialecto | El acuerdo entre anotadores sube al refinar la guía; la brecha de tasa de positivos entre dialectos se cierra; la calibración (ECE) mejora con cada ronda |
| **Después · Responder** | Política A en producción: mapeo de necesidad, uplift, peldaño por contenido, microencuestas, logging con propensiones | H1 acercándose (las sesiones calman); la necesidad pendiente baja; las propensiones registradas permiten evaluación off-policy |
| **Más adelante · Acompañar el crecimiento** | Re-ranker con presupuesto, escalera de desarrollo, recompensa v2, brújula de horizonte en el tablero, A/B contra el ranking actual | H3 acercándose (autonomía, ayuda a otros); retorno con propósito estable o al alza; ningún límite activado |
| **Siempre · Aprender** | Bandits contextuales, recalibración del tope, simulador calibrado con datos reales | El simulador predice lo que luego se observa; la brújula no cambia de signo al cambiar de versión de recompensa sin una razón explicada |

---

## 13. Stack sugerido

- **Modelos:** Python, PyTorch, Hugging Face Transformers, `pysentimiento`, sentence-transformers.
- **Ranking y tabulares:** LightGBM, CausalML o EconML.
- **Recuperación:** FAISS.
- **Bandits y evaluación off-policy:** Vowpal Wabbit (el código trae IPS, SNIPS y DR en numpy para empezar).
- **Infraestructura:** Kafka, Redis, Airflow, FastAPI detrás del servicio existente.
- **Seguimiento:** MLflow para experimentos y versionado de la función de recompensa.

---

## 14. Ingesta automática: emociones de internet por tema y subtema

El sistema se alimenta solo. Un job diario en GitHub Actions recolecta titulares de Google News de México y Estados Unidos (español e inglés) y publicaciones públicas de Bluesky y Mastodon, los pasa por el detector preentrenado (pysentimiento) y guarda también el puntaje del léxico y categoriza **cada emoción detectada** en una taxonomía de 10 temas y 34 subtemas con claves en ambos idiomas (servicios públicos, seguridad, salud, economía y precios, gobierno y política, migración y frontera, movilidad, medio ambiente y desastres, educación, convivencia y comunidad).

La categorización se hace por emoción y no por texto, porque un mismo mensaje puede enojar por una cosa y asustar por otra. Cada emoción toma el tema de las oraciones donde aparece; la antipatía, además, toma el tema del grupo al que se dirige ("vecinos que no cooperan" → Conflictos vecinales).

El resultado alimenta dos cosas: un **observatorio** (qué emoción domina en cada tema, cómo se mueve día a día y contra quién se dirige) y una comparación con contenido real de lo que serviría cada política por subtema. Para A, mientras no exista el modelo de uplift, "prob_resuelve" se aproxima con un léxico de contenido que ayuda a actuar o verificar ("cómo", "qué hacer", "desmiente", "what to know").

**Privacidad.** De los foros sólo se guarda lo derivado, nunca texto ni usuarios; de las noticias, el titular y su liga solo cuando se muestra. Retención de 12 meses.

**Lo que mostró la primera corrida.** 2 408 titulares nuevos, 58 con emoción (2.4%) según el léxico, que sólo reconoce emoción explícita. Por eso el detector principal pasó a ser el modelo preentrenado, con el léxico como línea base.

**Medición contra personas.** El job crea una muestra estratificada de 300 titulares (por idioma y por acuerdo entre detectores, con pesos de Horvitz-Thompson) que se anota a ciegas con `anotar.html`. Con las etiquetas calcula precisión, recall y F1 ponderados, kappa de Cohen, el mejor umbral por emoción y el acuerdo entre anotadores. Si el kappa entre personas es bajo, el problema está en la definición de la etiqueta, no en el detector.

---

## Anexo A: esquemas de datos

```python
class Necesidad(str, Enum):
    ACCION = "accion"
    CERTEZA = "certeza"
    CONTACTO = "contacto"
    NINGUNA = "ninguna"

@dataclass
class Emocion:
    furia: float
    miedo: float
    antipatia: float
    confianza: float
    objetivos: list[str]
    arousal_conductual: float
    ts: float

@dataclass
class Candidato:
    id: str
    titulo: str
    prob_resuelve: dict[Necesidad, float]   # del modelo causal
    valor_percibido: float
    arousal_esperado: float
    grupo_tema: str
    nivel_desarrollo: int = 0               # peldaño 0..3
    objetivo: str | None = None
    puntaje: float = 0.0

@dataclass
class PerfilDesarrollo:
    niveles: dict[Necesidad, float]          # 0..3 continuo por necesidad
```

Tablas mínimas: `eventos`, `consentimientos`, `emociones_sesion` (TTL 24 h), `perfiles_desarrollo`, `impresiones` (seudónimo, candidato, posición, propensión, política, versión de recompensa), `encuestas` (1 a 5, antes y después), `acciones_utiles`, `recompensas` (por sesión, a 7 y 30 días), `versiones_recompensa` (huella, pesos, revisor).

## Anexo B: mapa del código

| Sección | Módulo |
|---|---|
| 3 · Brújula | `engagement/horizonte.py` |
| 5 · Detección | `engagement/deteccion/` |
| 6 · Necesidad y escalera | `engagement/necesidad.py`, `engagement/desarrollo.py` |
| 7 · Ranking | `engagement/ranking.py` |
| 8 · Presupuesto | `engagement/presupuesto.py` |
| 9 · Recompensa, OPE, límites | `engagement/recompensa.py`, `engagement/ope.py`, `engagement/guardrails.py` |
| 10 · Simulador y B | `simulador/` |
| 11 · Privacidad y sesgo | `engagement/privacidad.py`, `engagement/evaluacion.py` |
| Servicio y API | `engagement/servicio.py`, `engagement/api.py` |
