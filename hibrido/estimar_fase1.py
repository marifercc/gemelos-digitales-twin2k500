"""Estima llamadas, tokens y costo de la fase 1 con los textos reales. No llama al modelo.

Usa los perfiles de las olas 1-3 (wave_split). El persona_json de full_persona NO sirve: incluye
las respuestas del holdout. Requiere tiktoken. Genera estimacion_fase1.csv y piloto_personas.csv.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken

AQUI = Path(__file__).parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
from fase0 import SEMILLA, crudas, mitades  # noqa: E402
from precision_gemelos import PRINCIPAL  # noqa: E402

# USD por millón de tokens (developers.openai.com, consultado el 2026-12-29)
ENTRADA, EN_CACHE, SALIDA = 0.40, 0.10, 1.60
FIJO = 400  # instrucción de sistema y de formato, aproximado
NUMERICAS = {"Slider", "TE"}  # tipos de pregunta que el piloto omite
ANCLA_BINARIA = {"QID163", "QID165", "QID167", "QID169"}
# Bloque del cuestionario -> tarea; el bloque "Non-experimental" tiene varias tareas, por pregunta
POR_PREGUNTA = {"QID288": "riesgo-beneficio", "QID289": "riesgo-beneficio", "QID291": "omisión",
                "QID196": "denominador", "QID290": "falso consenso", "QID287": "falso consenso"}
UNIR = {"Anchoring": "anclaje", "Less is More": "menos es más", "Proportion dominance": "menos es más"}


def limpio(t):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|&nbsp;", " ", str(t or ""))).strip()


def tarea_de(bloque, qid):
    return POR_PREGUNTA.get(qid) or next((v for k, v in UNIR.items() if bloque.startswith(k)), bloque.strip())


def main():
    enc = tiktoken.get_encoding("o200k_base")
    tok = lambda t: len(enc.encode(t, disallowed_special=()))
    real = crudas(PRINCIPAL, "responses_wave1_3_formatted.csv")
    mitad = mitades(real.index)
    azar = np.random.default_rng(SEMILLA)
    piloto = pd.concat([pd.Series(m, index=np.sort(azar.choice(np.sort(mitad.index[mitad == m]), 100, replace=False)))
                        for m in ("calibracion", "prueba")]).rename("mitad").rename_axis("pid")
    piloto.to_csv(AQUI / "piloto_personas.csv", encoding="utf-8-sig")

    lee = lambda d, c: pd.concat([pd.read_parquet(f, columns=["pid", *c]).astype({"pid": int})
                                  .loc[lambda d: d["pid"].isin(piloto.index)] for f in sorted((RAIZ / "datos" / d / "chunks").glob("*"))])
    w = lee("wave_split", ["wave1_3_persona_text", "wave1_3_persona_json", "wave4_Q_wave1_3_A"]).set_index("pid")
    s = lee("full_persona", ["persona_summary"]).set_index("pid")["persona_summary"]
    if len(w) != 200 or len(s) != 200:
        raise ValueError("Faltan personas del piloto")
    perfil = pd.DataFrame({
        "Texto (olas 1-3)": w["wave1_3_persona_text"].map(tok),
        "JSON (olas 1-3)": w["wave1_3_persona_json"].map(tok),
        "Resumen": s.map(tok)})
    perfil["Resumen + JSON"] = perfil["Resumen"] + perfil["JSON (olas 1-3)"]

    # Tokens de cada pregunta y de su respuesta con probabilidades
    filas = []
    for pid, j in w["wave4_Q_wave1_3_A"].items():
        for b in json.loads(j):
            for q in b.get("Questions", []):
                qid = q["QuestionID"]
                if q["QuestionType"] == "DB" or qid in ANCLA_BINARIA:
                    continue
                items = q.get("Rows") or [""]
                opciones = q.get("Options") or q.get("Columns") or []
                texto = " ".join([limpio(q["QuestionText"]), *map(limpio, opciones), *map(limpio, items)])
                num = q["QuestionType"] in NUMERICAS
                # Binarias: una probabilidad; con más opciones: una por opción
                n = 1 if len(opciones) == 2 else len(opciones)
                salida = 0 if num else tok(json.dumps({qid: [{str(k + 1): 0.15 for k in range(n)} for _ in items]}))
                filas.append((pid, tarea_de(b["BlockName"], qid), qid, num, len(opciones), len(items), tok(texto), salida))
    q = pd.DataFrame(filas, columns="pid tarea qid numerica opciones items entrada salida".split())
    if "--detalle" in sys.argv:
        print(q.groupby(["qid", "numerica"])[["opciones", "items", "entrada", "salida"]].mean().round(0).iloc[:70].to_string())
        print(q.groupby("pid").tarea.nunique().value_counts())
    sin = q[~q["numerica"]]
    llamadas = sin.groupby(["pid", "tarea"])[["entrada", "salida"]].sum().reset_index()
    por_persona = llamadas.groupby("pid").agg(n=("tarea", "size"), entrada=("entrada", "sum"), salida=("salida", "sum"))
    todas = q.groupby("pid")["tarea"].nunique().sum()
    prueba = piloto.index[piloto == "prueba"]
    compras = llamadas[llamadas["pid"].isin(prueba) & llamadas["tarea"].str.startswith("Product")]

    print(f"Llamadas con 17 tareas: {todas}; sin las numéricas: {len(llamadas)} ({len(llamadas) / 200:.0f} por persona)")
    res = []
    for nombre, t in perfil.items():
        for plan in ("mínimo", "completo"):
            # mínimo: perfil ajeno solo en compras; el resto se reutiliza de llamadas ya hechas
            extra = compras if plan == "mínimo" else llamadas[llamadas["pid"].isin(prueba)]
            n = len(llamadas) + len(extra)
            tokens_perfil = (t[llamadas["pid"]].sum() + t.mean() * len(extra))
            # la caché solo ahorra desde la segunda llamada con el mismo perfil
            en_cache = tokens_perfil - t.sum() - t.mean() * extra["pid"].nunique()
            otros = llamadas["entrada"].sum() + extra["entrada"].sum() + FIJO * n
            sal = llamadas["salida"].sum() + extra["salida"].sum()
            sin_cache = ((tokens_perfil + otros) * ENTRADA + sal * SALIDA) / 1e6
            con = ((tokens_perfil + otros - en_cache) * ENTRADA + en_cache * EN_CACHE + sal * SALIDA) / 1e6
            res.append({"perfil": nombre, "plan": plan, "llamadas": n, "tokens_por_perfil": t.mean(),
                        "millones_entrada": (tokens_perfil + otros) / 1e6, "millones_salida": sal / 1e6,
                        "usd_sin_cache": sin_cache, "usd_con_cache": con, "usd_batch": sin_cache / 2})
    r = pd.DataFrame(res)
    r.round(2).to_csv(AQUI / "estimacion_fase1.csv", index=False, encoding="utf-8-sig")
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
