

from huggingface_hub import snapshot_download

ruta = snapshot_download(
    repo_id="LLM-Digital-Twin/Twin-2K-500",
    repo_type="dataset",
    local_dir="./datos",
)
print(ruta)

import os
import json
import pandas as pd

RUTA = "./datos"

# 1. Listar archivos y tamaños
print("=== ARCHIVOS ===")
for raiz, _, archivos in os.walk(RUTA):
    for f in archivos:
        p = os.path.join(raiz, f)
        mb = os.path.getsize(p) / 1e6
        print(f"{mb:10.2f} MB  {p}")

# 2. Abrir las tablas (parquet o csv)
print("\n=== TABLAS ===")
tablas = {}
for raiz, _, archivos in os.walk(RUTA):
    for f in archivos:
        p = os.path.join(raiz, f)
        try:
            if f.endswith(".parquet"):
                df = pd.read_parquet(p)
            elif f.endswith(".csv"):
                df = pd.read_csv(p, low_memory=False)
            else:
                continue
            tablas[p] = df
            print(f"\n{p}")
            print(f"  filas: {df.shape[0]}  columnas: {df.shape[1]}")
            print(f"  primeras columnas: {list(df.columns[:10])}")
        except Exception as e:
            print(f"\n{p}: no se pudo leer ({e})")

# 3. Revisar el JSON de una persona (una lista de bloques de la encuesta)
print("\n=== PERSONA DE EJEMPLO ===")
for p, df in tablas.items():
    if "persona_json" in df.columns:
        persona = json.loads(df.loc[0, "persona_json"])
        print(f"archivo: {p}")
        print(f"número de bloques: {len(persona)}")
        for bloque in persona:
            print(f"  - {bloque['BlockName'].strip()}: {len(bloque['Questions'])} preguntas")

        pregunta = persona[0]["Questions"][0]
        print(f"\nejemplo de pregunta: {pregunta['QuestionText']}")
        print(f"respuesta: {pregunta['Answers']}")
        break
else:
    print("No encontré la columna persona_json en las tablas.")