"""Arma los perfiles, las preguntas y las verificaciones de fuga. No usa el modelo.

Perfil: texto corto con wave1_3_persona_json (nunca full_persona): demografía, autodescripciones y
cuestionarios de personalidad. Quedan fuera los tests cognitivos y los juegos económicos, por largo.

Preguntas: las binarias y categóricas del holdout. Fuera: numéricas (tasa base, anclaje, costo
hundido y la parte de falso consenso sobre el público) y las 4 binarias de anclaje.
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
from comparar_gemelos import COMPRA, leer_precios  # noqa: E402

SEMILLA = 42
LARGO_TEXTO = 400  # caracteres por respuesta abierta
SISTEMA = ("You are an AI assistant. Your task is to answer the 'New Survey Question' as if you are the person "
           "described in the 'Persona Profile' (which consists of their past survey responses). Adhere to the persona "
           "by being consistent with their previous answers and stated characteristics. Follow all instructions "
           "provided for the new question carefully regarding the format of your answer.")  # el del artículo
ABIERTAS = {"QID268": "The person they aspire to be", "QID269": "The person they ought to be",
            "QID270": "The person they actually are"}
LETRAS = "ABCDEFGHIJ"


def limpio(t):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(t or "")))).strip()


def corta(t, largo=200):
    """Las últimas frases completas de una instrucción, que son las que dicen qué se pregunta."""
    frases = re.split(r"(?<=[.?!:]) +", limpio(t))
    fin = frases.pop()
    while frases and len(frases[-1]) + len(fin) < largo:
        fin = frases.pop() + " " + fin
    return fin


def preguntas_de(j):
    for b in json.loads(j) if isinstance(j, str) else j:
        for q in b.get("Questions", []):
            if q["QuestionType"] != "DB":
                yield b["BlockName"].strip(), q


def perfil(j, holdout):
    """Texto del perfil y los QuestionID que usa."""
    demo, abiertas, rasgos, usados = [], [], [], []
    for bloque, q in preguntas_de(j):
        qid, r = q["QuestionID"], q.get("Answers") or {}
        if qid in holdout:
            raise ValueError(f"El perfil contiene {qid}, que es del holdout")
        if bloque == "Demographics":
            demo.append(f"- {limpio(q['QuestionText'])} {limpio(r.get('SelectedText'))}")
        elif qid in ABIERTAS:
            if not limpio(r.get("Text")):
                continue  # la pregunta sale dos veces en el original, una vacía
            abiertas.append(f"- {ABIERTAS[qid]}: {limpio(r['Text'])[:LARGO_TEXTO]}")
        elif bloque == "Personality" and q["QuestionType"] == "Matrix":
            grupos = {}
            for fila, resp in zip(q["Rows"], r.get("SelectedText") or []):
                grupos.setdefault(limpio(resp), []).append(limpio(fila).rstrip("."))
            orden = [limpio(c) for c in q.get("Columns") or q.get("Options") or []]
            grupos = sorted(grupos.items(), key=lambda g: orden.index(g[0]) if g[0] in orden else 99)
            rasgos.append(f"* {corta(q['QuestionText'])}\n" + "\n".join(f"  {k}: {'; '.join(v)}" for k, v in grupos))
        elif qid == "QID31":
            demo.append(f"- Spending habits, from 1 (tightwad) to 11 (spendthrift): {r.get('SelectedByPosition')}")
        else:
            continue
        usados.append(qid)
    texto = "\n".join(["Demographics:", *demo, "", "In their own words:", *abiertas, "", "Questionnaires:", *rasgos])
    return texto, usados


def items_de(j, pid, columnas, producto):
    """Una fila por pregunta que vio la persona, sin su respuesta en el texto."""
    filas, omitidas = [], set()
    for _, q in preguntas_de(j):
        qid = q["QuestionID"]
        opciones = [limpio(o) for o in (q.get("Columns") or q.get("Options") or [])]
        if q["QuestionType"] not in ("MC", "Matrix") or qid in ("QID163", "QID165", "QID167", "QID169"):
            omitidas.add(qid)
            continue
        if q["QuestionType"] == "Matrix" and q.get("Columns") is None:
            opciones = [limpio(o) for o in q["Options"]]
        resp = q["Answers"]["SelectedByPosition"]
        partes = q["Rows"] if q["QuestionType"] == "Matrix" else [None]
        resp = resp if isinstance(resp, list) else [resp]
        if qid.startswith("QID9_"):
            cols = [producto[pid, qid.removeprefix("QID9_") + "_Q295"]]
        else:
            cols = columnas[qid]
        if not len(cols) == len(partes) == len(resp):
            raise ValueError(f"{qid}: {len(cols)} columnas, {len(partes)} filas, {len(resp)} respuestas")
        for c, fila, r in zip(cols, partes, resp):
            texto = limpio(q["QuestionText"]) + (f"\n{limpio(fila)}" if fila else "")
            filas.append((pid, c, qid, texto, opciones, r))
    return filas, omitidas


def bloque_pregunta(texto, opciones, invertido=False):
    ops = opciones[::-1] if invertido else opciones
    lista = "\n".join(f"{l}. {o}" for l, o in zip(LETRAS, ops))
    return f"{texto}\n{lista}\n\nAnswer with only the letter of the option this person would choose."


def cargar(piloto=None):
    """Perfiles, preguntas y donante de perfil para 200 personas (por defecto, las de hibrido/)."""
    if piloto is None:
        piloto = pd.read_csv(RAIZ / "hibrido/piloto_personas.csv")["pid"].to_numpy()
    if len(piloto) != 200:
        raise ValueError(f"El piloto tiene {len(piloto)} personas")
    # La carpeta es wave_split: full_persona incluye respuestas del holdout
    w = pd.concat([pd.read_parquet(f, columns=["pid", "wave1_3_persona_json", "wave4_Q_wave1_3_A"])
                   .loc[lambda d: d["pid"].astype(int).isin(piloto)]
                   for f in sorted((RAIZ / "datos/wave_split/chunks").glob("*.parquet"))])
    w = w.assign(pid=w["pid"].astype(int)).set_index("pid").loc[piloto]
    mapa = json.loads((RAIZ / "datos/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")
                      .read_text(encoding="utf-8"))
    columnas = {}
    for m in mapa:
        columnas.setdefault(m["QuestionID"], []).append(m["formatted_column"])
    p = leer_precios()
    p = p[p["pid"].isin(piloto)]
    producto = dict(zip(zip(p["pid"], p["columna"]), p["producto"]))

    exportadas = set(pd.read_csv(RAIZ / "datos/export/holdout_items.csv", usecols=["question_id"])["question_id"]
                     .str.replace(r"^(QID(?!9_)\d+)_.*", r"\1", regex=True))
    filas, omitidas, holdout = [], set(), set(exportadas)
    for pid, j in w["wave4_Q_wave1_3_A"].items():
        holdout |= {q["QuestionID"] for _, q in preguntas_de(j)}
        f, o = items_de(j, pid, columnas, producto)
        filas += f
        omitidas |= o
    items = pd.DataFrame(filas, columns=["pid", "pregunta", "qid", "texto", "opciones", "respuesta"])

    perfiles, usados = {}, set()
    for pid, j in w["wave1_3_persona_json"].items():
        perfiles[pid], u = perfil(j, holdout)
        usados |= set(u)
    # Fuga: ni identificadores ni textos del holdout dentro de los perfiles
    assert not usados & holdout
    todos = "\n".join(perfiles.values())
    assert not re.search(r"QID\d", todos)
    fragmentos = {limpio(t).split("\n")[-1][-70:] for t in items["texto"].unique()}
    fragmentos = {f for f in fragmentos if len(f) >= 40}
    fuga = [f for f in fragmentos if f in todos]
    assert not fuga, fuga
    # El prompt de la pregunta no lleva la respuesta marcada
    assert not items["texto"].str.contains(r"Answer:|\[Masked\]").any()
    orden = np.random.default_rng(SEMILLA).permutation(piloto)
    donante = dict(zip(orden, np.roll(orden, 1)))
    assert all(a != b for a, b in donante.items())
    return piloto, perfiles, items, donante, sorted(omitidas), len(usados), len(holdout), len(fragmentos)


if __name__ == "__main__":
    piloto, perfiles, items, donante, omitidas, u, h, fr = cargar()
    print(f"{len(piloto)} personas, {len(items)} respuestas ({len(items) / len(piloto):.1f} por persona), "
          f"{items['pregunta'].nunique()} preguntas distintas")
    print(f"Fuga: 0 de {h} QuestionID del holdout en los perfiles (usan {u}); 0 de {fr} textos del holdout")
    print("Omitidas:", omitidas)
    print("Largo del perfil en caracteres:", pd.Series({k: len(v) for k, v in perfiles.items()}).describe().round().tolist())
    print(items.groupby("pregunta")["opciones"].agg(lambda s: (len(s), len({tuple(x) for x in s}), len(s.iloc[0]))).iloc[:75].to_string())
    print(perfiles[piloto[0]][:2500])
    for i in (0, 12, 30, 60):
        f = items.iloc[i]
        print("----", f.pregunta); print(bloque_pregunta(f.texto, f.opciones))
    # Las respuestas del JSON deben coincidir con la verdad usada en los análisis anteriores
    from precision_gemelos import calcular_aciertos
    y = calcular_aciertos()[3]
    v = np.array([y.at[a, b] if b in y else np.nan for a, b in zip(items["pid"], items["pregunta"])])
    print("Verdad distinta o ausente:", int((v != items["respuesta"]).sum()), "de", len(items))
    print("Columnas de verdad fuera del piloto:", sorted({c for c in y if c not in set(items['pregunta'])}))
