# ¿Un LoRA escoge mejores titulares que modelos más baratos?

Upworthy mostraba la misma nota con distintos titulares a personas elegidas al azar y medía cuál recibía más clics. Con esas pruebas se revisa si vale la pena afinar un modelo de lenguaje con LoRA para escoger titulares, o si bastan modelos más baratos. Es parte del mismo proyecto que los [gemelos digitales](../README.md).

**Respuesta corta:** el LoRA es el mejor modelo individual, pero no se demuestra que supere a una mezcla de modelos más baratos. Los titulares que escoge reciben entre 18.4 % y 19.3 % más clics que escoger al azar; los de la mejor mezcla barata, 17.5 %.

## Qué se compara

| Nombre | Qué es |
|---|---|
| LoRA | Qwen2.5-3B-Instruct afinado para decir cuál de dos titulares recibió más clics. Se entrenó dos veces, con las semillas 0 y 1 |
| Qwen sin afinar + regresión | Los vectores internos del mismo Qwen, con una regresión logística encima |
| Modelo chico afinado | all-mpnet-base-v2, de 110 millones de parámetros, afinado completo para dar un puntaje a cada titular |
| Embeddings | all-mpnet-base-v2 sin afinar, con una regresión logística encima |
| Mezclas | Dos o tres modelos baratos juntos, de dos formas: se promedian sus probabilidades, o se suman sus puntajes en la misma escala |

«Barato» se refiere al entrenamiento: preparar y comparar los tres modelos baratos tarda unos 15 minutos, contra cerca de una hora por cada LoRA. Todas las mezclas incluyen a Qwen, así que para usarlas también hay que cargarlo.

## Resultados

### Examen principal: escoger un titular

Son 2,915 grupos de 2,862 pruebas. Cada grupo tiene de 2 a 9 titulares de la misma prueba y con la misma imagen, haya o no un ganador claro. Cada modelo escoge uno y se mira cuántos clics recibió de verdad, frente al promedio del grupo, que es lo que se espera al escoger al azar.

**Regla escrita antes de correr:** el LoRA vale la pena solo si les gana a todas las opciones baratas, solas y mezcladas, con todo el intervalo del 95 % arriba de cero y en sus dos semillas.

| Quién escoge | Clics frente al azar | Ventaja del LoRA, semilla 0 | Ventaja del LoRA, semilla 1 |
|---|---|---|---|
| LoRA, semilla 1 | +19.3 % (18.2 a 20.6) | – | – |
| LoRA, semilla 0 | +18.4 % (17.2 a 19.7) | – | – |
| Los tres, promedio | +17.5 % (16.3 a 18.7) | **+0.9 (−0.1 a 2.0)** | +1.8 (0.8 a 3.0) |
| Los tres, misma escala | +17.5 % (16.3 a 18.7) | **+0.9 (−0.2 a 2.1)** | +1.8 (0.8 a 3.0) |
| Modelo chico y Qwen, misma escala | +17.4 % (16.2 a 18.7) | **+0.9 (−0.1 a 2.0)** | +1.9 (0.8 a 3.0) |
| Modelo chico y Qwen, promedio | +17.2 % (16.0 a 18.5) | +1.1 (0.1 a 2.3) | +2.1 (1.0 a 3.2) |
| Embeddings y Qwen, promedio | +16.8 % (15.6 a 18.0) | +1.6 (0.6 a 2.8) | +2.6 (1.5 a 3.7) |
| Embeddings y Qwen, misma escala | +16.8 % (15.6 a 18.0) | +1.6 (0.6 a 2.7) | +2.5 (1.5 a 3.7) |
| Modelo chico afinado | +16.4 % (15.2 a 17.6) | +2.0 (0.9 a 3.2) | +2.9 (1.9 a 4.1) |
| Qwen sin afinar + regresión | +15.9 % (14.6 a 17.1) | +2.5 (1.4 a 3.7) | +3.4 (2.3 a 4.7) |
| Embeddings | +14.0 % (12.7 a 15.2) | +4.4 (3.2 a 5.8) | +5.3 (4.1 a 6.7) |

Las ventajas están en puntos porcentuales. Los intervalos son del 95 % y salen de un bootstrap por prueba. En negritas, los que incluyen el cero.

- **La regla no se cumple.** La semilla 1 les gana a las 9 opciones baratas y la semilla 0 solo a 6. En las otras 3 queda arriba por 0.9 puntos, pero no se puede descartar un empate.
- **El LoRA sí es el mejor modelo individual.** Les gana a los tres modelos baratos por separado, con las dos semillas.
- **En clics, la diferencia con la mezcla es pequeña.** Por cada 100,000 personas que ven un titular hay en promedio 938 clics si se escoge al azar, 1,102 con la mejor mezcla barata y de 1,110 a 1,119 con el LoRA.
- **Nadie acierta siempre.** El LoRA escoge el titular con más clics del grupo en 44 % y 46 % de los casos, según la semilla; las mezclas, entre 42 % y 44 %; el azar, en 25 %.

Hubo dos rondas anteriores con rivales más débiles, y en esas el LoRA sí cumplió la regla: contra [Qwen sin afinar + regresión](elegir/resultados.txt) y contra [las mezclas de embeddings y Qwen](elegir/combinado.txt). La conclusión es la de la [última ronda](elegir/combinado_fuerte.txt), que incluye las mezclas más fuertes.

### Examen previo: adivinar cuál de dos titulares ganó

Son 4,421 pares de 1,881 pruebas, solo con una diferencia de clics clara. Al azar se acierta el 50 %.

| Método | Aciertos |
|---|---|
| LoRA, semilla 1 | 82.4 % |
| LoRA, semilla 0 | 82.1 % |
| Modelo chico y Qwen (promedio / misma escala) | 81.0 % / 81.6 % |
| Los tres (promedio / misma escala) | 80.9 % / 81.1 % |
| Embeddings y Qwen (promedio / misma escala) | 79.2 % / 79.7 % |
| Qwen sin afinar + regresión | 79.0 % |
| Modelo chico afinado | 78.7 % |
| Embeddings | 74.5 % |
| Palabras (TF-IDF) | 69.9 % |
| Qwen sin afinar, solo preguntándole | 55.8 % |

Frente al mejor modelo barato individual, el LoRA gana por 3.1 puntos (1.7 a 4.4) con la semilla 0 y por 3.4 (2.0 a 4.7) con la semilla 1. Las mezclas con el modelo chico quedan muy cerca del LoRA, y por eso se probaron en el examen principal.

## Límites

- **No es una confirmación independiente.** La regla se escribió antes de la última ronda, pero con pruebas que ya se habían usado en las anteriores. Los tres archivos de datos de Upworthy ya se usaron, así que confirmarlo requiere titulares de otra fuente.
- **La mejor mezcla se eligió después de ver el examen.** Su 17.5 % puede ser un poco optimista, lo que favorece a las opciones baratas y no al LoRA.
- **Solo aplica a titulares en inglés de Upworthy, de 2013 a 2015.** No dice nada sobre imágenes, precios ni perfiles de persona: los modelos solo vieron el texto del titular.
- **La comparación es contra escoger al azar,** no contra una persona con experiencia editando titulares.
- **Son solo dos semillas del LoRA,** y dan resultados algo distintos.
- **Qwen pudo haber visto estos titulares** en su entrenamiento original, porque son públicos. No se comprobó.

## Datos

El [Upworthy Research Archive](https://upworthy.natematias.com/about-the-archive) reúne 32,487 pruebas, de enero de 2013 a abril de 2015. Se excluyen las del 25 de junio de 2013 al 10 de enero de 2014, porque los autores advierten que en ese periodo pudo fallar la asignación al azar.

Los modelos aprenden de las pruebas más antiguas y el examen son las más nuevas. Ningún titular se repite entre partes.

| Parte | Pares | Pruebas | Fechas |
|---|---|---|---|
| Entrenamiento | 15,932 | 6,632 | Enero de 2013 a octubre de 2014 |
| Validación | 2,305 | 938 | Octubre a diciembre de 2014 |
| Examen | 4,421 | 1,881 | Diciembre de 2014 a abril de 2015 |

Cada par une dos titulares de la misma prueba, con la misma imagen y una diferencia de clics de al menos 1.96 errores estándar. Hay un máximo de 3 pares por prueba. Los grupos del examen principal son del mismo periodo que el examen de pares.

## Contenido

| Archivo o carpeta | Qué responde |
|---|---|
| `correr_anuncios.py` | ¿El LoRA adivina mejor que la estadística cuál de dos titulares ganó? También baja y prepara los datos |
| `semilla1/` | ¿Se repite con otra semilla? |
| `rivales/` | ¿Se sostiene contra modelos baratos más fuertes? |
| `elegir/elegir.py` | ¿Cuántos clics más se consiguen si el modelo escoge el titular? |
| `elegir/combinado.py` | ¿Y contra embeddings y Qwen juntos? |
| `elegir/combinado_fuerte.py` | ¿Y contra todas las opciones baratas? De aquí sale la conclusión |

Cada programa explica su método y su regla al inicio, y guarda sus resultados junto a él.

## Cómo reproducirlo

Necesita una GPU NVIDIA de 8 GB. Los comandos van en este orden, desde la carpeta principal del repositorio. Los datos y los modelos se bajan solos la primera vez, y los tiempos son de una RTX 4060 de laptop.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128  # primero: PyTorch con CUDA
pip install -r requirements.txt
python anuncios/correr_anuncios.py            # LoRA con la semilla 0, 1 hora
python anuncios/semilla1/correr.py            # LoRA con la semilla 1, 1 hora
python anuncios/rivales/rivales.py            # 15 minutos
python anuncios/elegir/elegir.py              # 45 minutos
python anuncios/elegir/combinado.py           # 5 minutos
python anuncios/elegir/combinado_fuerte.py    # 15 minutos
```

Los datos originales y los pesos de los LoRA no están en el repositorio: se obtienen con estos programas.

## Fuente de los datos

Matias, J. N., Munger, K., Le Quere, M. A. y Ebersole, C. (2021). *The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media*. Scientific Data, 8, 195. [doi:10.1038/s41597-021-00934-7](https://doi.org/10.1038/s41597-021-00934-7). Los datos están en [OSF](https://osf.io/jd64p/) con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
