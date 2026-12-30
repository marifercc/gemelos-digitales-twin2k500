"""Perfil compacto, ejemplos de entrenamiento y verificaciones para el LoRA. No usa el modelo.

- 30 variables con mayor perdida_l2 de sin_costo/importancia_variables.csv (las instrucciones la ubicaban
  en seleccion/, pero está en sin_costo/). Esa importancia se calculó con las 2057 personas, incluidas
  las 200 de prueba: solo afecta QUÉ variables se muestran, y favorecería al LoRA, no a la regresión.
- "nombre: valor" con nombres legibles y la etiqueta de cada opción demográfica.
- El sistema es el pedido; se agrega al final la instrucción de responder solo con la letra.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parent
for d in (RAIZ, RAIZ / "modelo_abierto"):
    sys.path.insert(0, str(d))
from comparar_gemelos import leer_precios  # noqa: E402
from preparar import LETRAS, items_de, preguntas_de  # noqa: E402

SEMILLA, N_ENTRENA, N_PREGUNTAS, N_VARIABLES, MAX_TOKENS = 42, 300, 20, 30, 500
SISTEMA = "Eres la persona descrita en el perfil"
NOMBRES = {
    "GREEN": "Environmental values", "numeracy": "Numeracy", "VI": "Vertical individualism", "HC": "Horizontal collectivism",
    "HI": "Horizontal individualism", "VC": "Vertical collectivism", "antonym": "Antonym test", "synonym": "Synonym test",
    "riskaversion": "Risk aversion", "lossaversion": "Loss aversion", "agency": "Agency values", "communion": "Communion values",
    "BES": "Empathy", "SCC": "Self-concept clarity", "wason": "Wason logic test", "conscientiousness": "Conscientiousness",
    "dictator_sender": "Percent given in dictator game", "actual_total": "Total cognitive score",
    "overplacement": "Overplacement", "overconfidence": "Overconfidence", "maximization": "Maximizing tendency",
    "needforclosure": "Need for closure", "crt2_score": "Cognitive reflection", "forwardflow": "Creative thinking (forward flow)",
    "finliteracy": "Financial literacy", "openness": "Openness", "selfmonitor": "Self-monitoring", "neuroticism": "Neuroticism",
    "extraversion": "Extraversion", "agreeableness": "Agreeableness", "needforcognition": "Need for cognition",
    "minimalism": "Minimalism", "fluid": "Fluid intelligence", "crystallized": "Crystallized intelligence",
    "syllogism_priming": "Syllogisms (part 1)", "syllogism_test": "Syllogisms (part 2)", "syllogism_merged": "Syllogisms",
    "ultimatum_sender": "Percent offered in ultimatum game", "ultimatum_accepted": "Percent of ultimatum offers accepted",
    "mentalaccounting": "Mental accounting", "MXsum": "Matrix puzzles", "rotsum": "Rotation puzzles",
    "socialdesirability": "Social desirability", "anxiety": "Anxiety", "deductive_certainty": "Deductive reasoning",
    "discount": "Discount rate", "presentbias": "Present bias", "trustgame_sender": "Percent sent in trust game",
    "trustgame_receiver": "Percent returned in trust game", "RFS": "Regulatory focus", "ST-TW": "Spendthrift score",
    "depression": "Depression", "CNFU-S": "Need for uniqueness"}
DEMOGRAFIA = {"región": ("Region", "QID11"), "sexo": ("Sex", "QID12"), "edad": ("Age", "QID13"),
              "educación": ("Education", "QID14"), "raza": ("Race", "QID15"), "estado civil": ("Marital status", "QID17"),
              "religión": ("Religion", "QID18"), "asistencia religiosa": ("Religious attendance", "QID19"),
              "partido": ("Political party", "QID20"), "ingreso": ("Family income", "QID21"),
              "ideología (liberal)": ("Political views", "QID22"), "tamaño del hogar": ("Household size", "QID23"),
              "empleo": ("Employment", "QID24")}


def perfiles(v=None):
    """Perfil compacto de las 2057 personas. `v`: variables; por defecto, las 30 de la ronda 1."""
    if v is None:
        v = pd.read_csv(RAIZ / "sin_costo/importancia_variables.csv").nlargest(N_VARIABLES, "perdida_l2")["variable"]
    ops = pd.read_csv(RAIZ / "datos/export/preguntas.csv").set_index("question_id")["options"]
    demo = pd.read_csv(RAIZ / "datos/question_catalog_and_human_response_csv/wave1_3_response.csv", low_memory=False).set_index("pid")
    olas = {o: pd.read_csv(RAIZ / f"datos/raw_data/wave {o} scores.csv", low_memory=False).set_index("TWIN_ID").loc[demo.index]
            for o in (1, 2, 3)}
    columnas = {}
    for n in v:
        if n in DEMOGRAFIA:
            nombre, q = DEMOGRAFIA[n]
            etiquetas = dict(p.split("=", 1) for p in ops[q].split(" | "))
            columnas[nombre] = demo[q].map(lambda x: etiquetas[str(int(x))])
        else:
            corto, ola = re.fullmatch(r"(.+) \(ola (\d)\)", n).groups()
            t = olas[int(ola)]
            s = t[f"score_{corto}" if f"score_{corto}" in t else corto]
            num = pd.to_numeric(s, errors="coerce")
            columnas[NOMBRES[corto]] = [f"{a:.2f}".rstrip("0").rstrip(".") if pd.notna(a) else ("unknown" if pd.isna(b) else str(b))
                                        for a, b in zip(num, s)]
    t = pd.DataFrame(columnas, index=demo.index)
    assert t.shape == (2057, N_VARIABLES)
    return {p: "\n".join(f"{k}: {x}" for k, x in f.items()) for p, f in t.iterrows()}


def items(pids):
    """Preguntas candidatas que vio cada persona, con su respuesta de olas 1 a 3."""
    w = pd.concat([pd.read_parquet(f, columns=["pid", "wave4_Q_wave1_3_A"]).loc[lambda d: d["pid"].astype(int).isin(pids)]
                   for f in sorted((RAIZ / "datos/wave_split/chunks").glob("*.parquet"))])
    w = w.assign(pid=w["pid"].astype(int)).set_index("pid").loc[pids, "wave4_Q_wave1_3_A"]
    columnas = {}
    for m in json.loads((RAIZ / "datos/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json").read_text(encoding="utf-8")):
        columnas.setdefault(m["QuestionID"], []).append(m["formatted_column"])
    p = leer_precios()
    p = p[p["pid"].isin(pids)]
    producto = dict(zip(zip(p["pid"], p["columna"]), p["producto"]))
    filas = [f for pid, j in w.items() for f in items_de(j, pid, columnas, producto)[0]]
    t = pd.DataFrame(filas, columns=["pid", "pregunta", "qid", "texto", "opciones", "respuesta"])
    ranking = pd.read_csv(RAIZ / "seleccion/ranking.csv")
    assert set(t["pregunta"]) <= set(ranking["pregunta"]) and len(ranking) == 104
    ids = {q["QuestionID"] for j in w for _, q in preguntas_de(j)}
    return t, set(ranking.loc[ranking["elegida"], "pregunta"]), ids


def personas():
    prueba = pd.read_csv(RAIZ / "modelo_abierto/piloto/piloto_B.csv")["pid"].to_numpy()
    todas = np.sort(pd.read_csv(RAIZ / "datos/raw_data/wave 1 scores.csv", usecols=["TWIN_ID"])["TWIN_ID"].to_numpy())
    resto = np.setdiff1d(todas, prueba)
    assert len(prueba) == 200 and len(resto) == 1857
    entrena = np.random.default_rng(SEMILLA).choice(resto, N_ENTRENA, replace=False)
    assert not set(entrena) & set(prueba)
    return prueba, entrena, resto


def antes(perfil):
    return f"<|im_start|>system\n{SISTEMA}<|im_end|>\n<|im_start|>user\nPerfil:\n{perfil}\n\nPregunta:\n"


def despues(texto, opciones):
    lista = "\n".join(f"{l}. {o}" for l, o in zip(LETRAS, opciones))
    return f"{texto}\n{lista}\n\nResponde solo con la letra.<|im_end|>\n<|im_start|>assistant\n"


def ejemplos(entrena, perf, solo=None):
    """20 preguntas al azar por persona (o las de `solo` que haya visto), con las opciones barajadas."""
    t, _, ids = items(entrena)
    if solo is not None:
        t = t[t["pregunta"].isin(solo)]
    sale = []
    for pid, g in t.groupby("pid"):
        rng = np.random.default_rng([SEMILLA, pid])
        for f in g.iloc[rng.choice(len(g), N_PREGUNTAS if solo is None else len(g), replace=False)].itertuples():
            orden = rng.permutation(len(f.opciones))
            letra = LETRAS[int(np.where(orden == f.respuesta - 1)[0][0])]
            barajadas = [f.opciones[o] for o in orden]
            assert barajadas[LETRAS.index(letra)] == f.opciones[f.respuesta - 1]
            sale.append((pid, f.pregunta, antes(perf[pid]), despues(f.texto, barajadas), letra))
    todo = pd.DataFrame(sale, columns=["pid", "pregunta", "antes", "despues", "letra"])
    return todo.sample(frac=1, random_state=SEMILLA).reset_index(drop=True), ids


def verificar_perfiles(perf, ids, tok):
    texto = "\n".join(perf.values())
    assert not re.search(r"QID\s*\d", texto) and not any(i in texto for i in ids)
    largo = [len(tok.encode(p)) for p in perf.values()]
    assert max(largo) <= MAX_TOKENS, max(largo)
    return max(largo)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    perf = perfiles()
    prueba, entrena, _ = personas()
    e, ids = ejemplos(entrena, perf)
    print("Perfil más largo:", verificar_perfiles(perf, ids, tok), "tokens;", len(ids), "QuestionID del holdout, ninguno en los perfiles")
    print(len(e), "ejemplos,", e["pid"].nunique(), "personas,", e["pregunta"].nunique(), "preguntas; personas de prueba dentro:",
          int(e["pid"].isin(prueba).sum()))
    print("Letras:", e["letra"].value_counts().sort_index().to_dict())
    print("Tokens por ejemplo:", (e["antes"] + e["despues"]).map(lambda s: len(tok.encode(s))).describe().round().tolist())
    print(e.loc[0, "antes"] + e.loc[0, "despues"] + e.loc[0, "letra"])
