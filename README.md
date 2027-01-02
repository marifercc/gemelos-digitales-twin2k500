# ¿Los gemelos digitales conocen a la persona?

Un gemelo digital es un modelo de lenguaje que recibe el perfil de una persona e intenta responder como ella. Este proyecto comprueba si eso aporta algo frente a referencias sencillas, con el dataset [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500): 2057 personas de Estados Unidos encuestadas en cuatro olas.

**Respuesta corta:** los gemelos publicados aciertan menos que responder siempre lo más común. Un modelo pequeño ajustado con LoRA sí aprovecha los datos personales, pero solo empata con una regresión que se entrena en segundos y sin GPU.

**También en este proyecto:** [¿un LoRA escoge mejores titulares que modelos más baratos?](anuncios/) Con pruebas reales de Upworthy, el LoRA es el mejor modelo individual, pero no se demuestra que supere a una mezcla de modelos más baratos.

![Correlación de cada gemelo y de cada persona consigo misma, por tema](comparacion_gemelos.png)

## Resultados

La precisión es la del artículo original: 1 − |predicción − respuesta| / rango, promediada por pregunta, tarea y persona. Los intervalos son del 95 % y salen de un bootstrap por persona.

### Todas las personas (2057 personas, 17 tareas)

| Método | Precisión | Diferencia con lo más común |
|---|---|---|
| La misma persona, semanas después | 81.73 | +7.04 |
| Regresión L2 de menor error, con modelo de compras | 77.37 | +2.67 (2.48 a 2.87) |
| Mediana, y tasa de compra según el precio | 76.46 | +1.77 (1.67 a 1.87) |
| Regresión L2 | 76.03 | +1.34 (1.14 a 1.53) |
| Siempre lo más común | 74.69 | – |
| Gemelo GPT-4.1-mini, simulación publicada | 71.72 | −2.98 (−3.25 a −2.70) |
| Azar | 59.17 | −15.53 |

Ninguna de las especificaciones de gemelos publicadas supera a lo más común ([tabla completa](tabla_especificaciones.csv)).

### LoRA contra regresión con precio (200 personas de prueba, 10 preguntas)

Qwen2.5-3B-Instruct ajustado con otras 1857 personas, en las 10 preguntas donde los datos personales más ayudan. La regla: el LoRA aporta solo si supera a la regresión que también ve el precio, con el intervalo por encima de cero.

| Método | Precisión | Diferencia con la regresión con precio |
|---|---|---|
| Regresión L2 con precio | 73.17 | – |
| LoRA, tasa 5e-5, semilla 42 | 73.42 | +0.25 (−1.51 a 2.00) |
| LoRA, tasa 5e-5, semilla 123 | 73.36 | +0.19 (−1.54 a 1.83) |
| LoRA, tasa 2e-4, semilla 7 | 72.62 | −0.55 (−2.24 a 1.18) |
| LoRA, tasa 2e-4, semilla 2024 | 72.02 | −1.15 (−2.86 a 0.67) |
| LoRA, tasa 2e-4, semilla 42 | 68.26 | −4.91 (−7.08 a −2.74) |
| LoRA, tasa 2e-4, semilla 123 | 59.64 | −13.53 (−16.57 a −10.60) |
| Mediana, y tasa de compra según el precio | 69.30 | – |

- **El LoRA no cumple la regla** con ninguna semilla ni tasa.
- **Sí usa el perfil:** con el de otra persona pierde unos 8 puntos (tasa 5e-5).
- **Con la tasa de 2e-4 el entrenamiento es inestable:** la pérdida da saltos y a veces no se recupera. Con 5e-5 no ocurrió en las dos semillas probadas.
- **El precio importa mucho:** agregarlo a la regresión suma 5.98 puntos (5.39 a 6.60) en las 1857 personas que no son de prueba.
- **Combinar la regresión con los dos LoRA de tasa 5e-5** da 74.40, el valor más alto, pero no es concluyente: +1.23 (−0.15 a 2.64).

### Límites

- Las mismas 200 personas de prueba se usaron en todas las rondas. La tasa de 5e-5 y las combinaciones son exploratorias y falta confirmarlas con otras personas.
- La comparación con la regresión con precio ya se había visto como exploratoria antes de convertirla en regla.
- La precisión se mide contra las olas 1 a 3. Las 4 preguntas binarias de anclaje quedan fuera.
- Los resultados del LoRA valen para 10 preguntas y un modelo de 3 mil millones de parámetros.

## Contenido

| Carpeta o archivo | Qué responde |
|---|---|
| `comparar_gemelos.py`, `comparar_experimentos.py` | ¿Cuánto se parecen los gemelos publicados a su persona? |
| `precision_gemelos.py`, `tabla_especificaciones.py` | ¿Se reproduce la precisión del artículo? ¿Superan a las referencias? |
| `aporte_personal.py`, `verificar_compras.py` | ¿El gemelo conoce a su persona o acierta el promedio? |
| `hibrido/` | ¿Sirve usar al gemelo solo cuando hay poco consenso? La fase 1, con API, no se corrió |
| `sin_costo/` | ¿Qué logran los modelos estadísticos? |
| `agrupamiento/` | ¿Ayuda agrupar personas parecidas? |
| `seleccion/` | ¿En qué preguntas ayudan más los datos personales? |
| `modelo_abierto/` | ¿Qué logra Qwen2.5-3B sin ajustar? |
| `lora/ronda1/` | Primer LoRA, con 300 personas y 20 preguntas |
| `lora/ronda_subconjunto/`, `lora/ronda_precio/` | LoRA con 1857 personas y 10 preguntas; comparación con la regresión con precio |
| `lora/ronda_semilla7/`, `lora/semillas_extra/` | ¿Cuánto cambia el resultado con otra semilla? |
| `lora/tasa_baja/` | ¿Una tasa de aprendizaje menor evita la inestabilidad? |
| `lora/confirmar_precio/` | ¿La ventaja del precio se repite en otras personas? |

Cada script explica su método al inicio y guarda sus resultados junto a él.

## Cómo reproducirlo

```bash
pip install -r requirements.txt
python descargar_y_explorar.py                 # descarga los datos en datos/
python datos/export/preparar_exportacion.py
python precision_gemelos.py
python sin_costo/modelo_estadistico.py
```

El LoRA necesita Windows y una GPU NVIDIA de 8 GB. Cada entrenamiento tarda unos 100 minutos en una RTX 4060 de laptop.

```bash
hf download Qwen/Qwen2.5-3B-Instruct
python lora/ronda_subconjunto/seleccionar.py
python lora/ronda_subconjunto/correr.py entrenar
python lora/ronda_subconjunto/correr.py evaluar
python lora/ronda_subconjunto/analizar.py --detalle
python lora/tasa_baja/cola.py                  # dos entrenamientos seguidos
python lora/tasa_baja/analizar.py
```

## Qué no está en el repositorio

- **Los datos originales.** Se descargan de Hugging Face.
- **Las respuestas y predicciones de cada participante.** Un participante pidió ser retirado del dataset en 2026, así que aquí solo hay resultados agregados y los identificadores que definen los grupos.
- **Los pesos de los LoRA.** Se regeneran con los scripts.

## Fuente de los datos

Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A. y Chen, H. (2025). *Twin-2K-500: A Dataset for Building Digital Twins of 2,000 People*. [arXiv:2505.17479](https://arxiv.org/abs/2505.17479). Licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Licencia

El código de este repositorio tiene licencia [MIT](LICENSE). Los datos de Twin-2K-500 conservan la suya, CC BY 4.0.
