# Diccionario de datos: Twin-2K-500

Encuesta en 4 olas a 2057 personas de Estados Unidos. La ola 4 repite los experimentos de las olas 1-3.

## Archivos de esta exportación

| Archivo | Qué contiene | Filas | Columnas |
|---|---|---|---|
| `respuestas_long.csv` | Todas las respuestas, una por fila, en códigos | 1,556,371 | `pid`, `wave`, `question_id`, `answer` |
| `preguntas.csv` | Texto y opciones de cada ítem. Se une por `question_id` | 697 | `question_id`, `qid`, `tipo_original`, `bloque`, `varias_respuestas`, `question_text`, `options`, `ola_1_a_3`, `en_ola_4` |
| `respuestas_long.parquet` | Lo mismo que los dos anteriores en una tabla | 1,556,371 | `pid`, `wave`, `question_id`, `question_text`, `options`, `answer`, `answer_text` |
| `holdout_items.csv` | Preguntas de la ola 4 con la respuesta de cada persona en ambas mediciones | 197,482 | `question_id`, `tarea`, `tipo`, `rango_u_opciones`, `producto`, `precio`, `ola_original`, `pid`, `respuesta_olas_1_3`, `respuesta_ola_4` |
| `missingness.csv` | Faltantes por ítem y ola | — | `n_preguntadas`, `n_respondidas`, `n_faltantes`, `pct_faltante`, `pct_no_asignada` |
| `persona_ejemplo.txt` | Inicio del `persona_json` de 2 personas al azar | — | — |
| `inventario.csv` | Los archivos originales: tamaño, filas, columnas y tipos | — | — |

## Columnas clave

- `pid`: identificador de la persona. En los archivos crudos se llama `TWIN_ID`.
- `wave`: ola en que respondió (1, 2, 3 o 4).
- `question_id`: un ítem. `QID287_3` es la fila 3 de la pregunta `QID287`. No siempre son números seguidos.
- `qid`: la pregunta completa de Qualtrics, que puede tener varios ítems.
- `answer`: código de la opción (`4` es la cuarta de `options`), número o texto libre. Si `varias_respuestas` es True, los códigos van separados por `|`.
- `answer_text`: la respuesta en palabras (solo en el parquet).
- `pct_faltante`: de quienes vieron la pregunta, cuántos no la contestaron.
- `pct_no_asignada`: personas a las que no les tocó esa condición. No es un dato perdido.
- `bloque`: en la ola 4, indica la versión del experimento (se une por `question_id`). En los diseños entre sujetos, cada persona ve solo una, la misma en ambas mediciones.
- `ola_original`: ola 1, 2 o 3 en la que se respondió por primera vez.

## Advertencias para el análisis

1. **`QID9_1` a `QID9_40` son posiciones, no productos.** Cada persona vio los productos en otro orden y con su propio precio. Analiza por `producto` y `precio` (en `holdout_items.csv`), nunca por `question_id`.
2. **`QID10` (asociación libre)** parte de una palabra distinta según la persona. La palabra está en `question_text` del parquet.
3. **Respuestas corregidas.** En el CSV y el JSON oficiales, si alguien saltó una fila de una matriz, las siguientes quedaron corridas un lugar. Aquí se corrigieron con los archivos crudos: `QID29` (57 personas); `QID271` (4 personas); `QID272` (2 personas); `QID28` (15 personas).
4. `categórica` incluye escalas ordenadas (por ejemplo, de en contra a a favor). El orden es el de los códigos.
5. Las respuestas numéricas abiertas pueden tener valores extremos. Usa medianas o rangos.
6. Algunas respuestas de texto son literalmente `None` o `NA`. En pandas, léelas con `keep_default_na=False`.
7. La muestra son solo quienes completaron las 4 olas. No sirve para estudiar abandono.

## Por qué no son 88 preguntas

El artículo (arXiv 2505.17479) habla de 88 preguntas en la ola 4: 16 de experimentos entre sujetos, 32 intra sujeto y 40 de precios. Ese número no aparece en los archivos, porque depende de cómo se cuente:

| Forma de contar | Cantidad |
|---|---|
| Según el artículo | 88 |
| `QuestionID` distintos, con todas las condiciones | 84 |
| Ítems distintos, con todas las condiciones | 126 |
| `QuestionID` que ve cada persona | 63 |
| Ítems que responde cada persona | 94 o 98 |

El 88 se puede reconstruir así, aunque el artículo no lo detalla y es una inferencia: los 16 entre sujetos salen contando Linda como 1 pregunta y no como 3; los 32 intra sujeto, contando 20 de falso consenso, 8 de beneficio y riesgo, 1 de omisión, 1 de denominador y 2 problemas de probabilidad (cada persona ve solo uno). `holdout_items.csv` incluye todos los ítems, sin descartar ninguno.

### Tareas del holdout

| Tarea | Diseño | Ítems | Tipos |
|---|---|---|---|
| Falso consenso | intra sujeto | 20 | categórica, numérica |
| Tasa base | entre sujetos | 2 | numérica |
| Encuadre (enfermedad) | entre sujetos | 2 | categórica |
| Conjunción (Linda) | entre sujetos | 6 | categórica |
| Sesgo de resultado | entre sujetos | 2 | categórica |
| Anclaje (países africanos) | entre sujetos | 4 | binaria, numérica |
| Anclaje (secuoya) | entre sujetos | 4 | binaria, numérica |
| Menos es más | entre sujetos | 3 | categórica |
| Dominancia de proporción | entre sujetos | 6 | categórica |
| Costo hundido | entre sujetos | 2 | numérica |
| Ahorro absoluto o relativo | entre sujetos | 2 | binaria |
| Pagar o cobrar por un riesgo (WTA/WTP) | entre sujetos | 3 | categórica |
| Paradoja de Allais | entre sujetos | 2 | binaria |
| Sesgo a favor de lo propio (myside) | entre sujetos | 2 | categórica |
| Igualar o maximizar probabilidad | intra sujeto | 16 | binaria |
| No separabilidad de beneficio y riesgo | intra sujeto | 8 | categórica |
| Sesgo de omisión | intra sujeto | 1 | categórica |
| Descuido del denominador | intra sujeto | 1 | binaria |
| Estudio de precios | precios | 40 | binaria |

## Archivos originales

| Ubicación | Qué contiene | Archivos | Filas | Columnas | Columnas clave |
|---|---|---|---|---|---|
| `full_persona/chunks/` | Persona completa, en 7 partes. Donde una pregunta se repitió, usa la respuesta de la ola 4. | 7 | 293 a 294 | 4 | `pid`, `persona_text`, `persona_summary`, `persona_json` |
| `wave_split/chunks/` | Lo mismo separado para evaluar gemelos: perfil de olas 1-3 y preguntas de la ola 4 con ambas respuestas. | 7 | 293 a 294 | 5 | `pid`, `wave1_3_persona_json`, `wave4_Q_wave1_3_A`, `wave4_Q_wave4_A` |
| `human_response_csv/wave1_3` | Respuestas humanas de olas 1-3, en códigos o en texto (`_label`). | 2 | 2057 | 761 | `pid` y una columna por ítem |
| `human_response_csv/wave4` | Respuestas humanas de la ola 4, en códigos o en texto (`_label`). | 2 | 2057 | 127 | `pid` y una columna por ítem |
| `question_catalog.json` | Catálogo de preguntas: texto, opciones y columnas. | 1 | 256 | 15 | `QuestionID`, `QuestionText`, `Options`, `csv_columns` |
| `raw_data/wave_` | Encuestas crudas por ola. Cuentan 2 filas extra de encabezado. | 8 | 2059 | 164 a 424 | `TWIN_ID` (es el `pid`) |
| `raw_data/wave N scores.csv` | Puntajes ya calculados por ola. | 3 | 2057 | 11 a 28 | Ver archivo |
| `llm_simulations_all_specifications/` | Respuestas simuladas por LLM en 13 experimentos, junto a las humanas. Una fila extra de encabezado. | 78 | 1001 a 2058 | 168 a 181 | `TWIN_ID` y una columna por ítem |
| `GPT4.1-mini-simulation-llm-vs-human/` | Simulación principal con GPT4.1-mini, junto a las humanas. | 3 | 2058 | 168 | `TWIN_ID` y una columna por ítem |

El detalle de cada archivo está en `inventario.csv`.
