"""Prepara una exportación compacta de Twin-2K-500. Solo escribe en la carpeta export/."""
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd

EXPORT = Path(__file__).resolve().parent
DATOS = EXPORT.parent
CSVS = DATOS / "question_catalog_and_human_response_csv"
LIMITE_MB = 40
SEMILLA = 42

# Tarea de cada pregunta de la ola 4 y tipo de diseño según el artículo
TAREAS = [
    (r"QID(154|156)$", "Tasa base", "entre sujetos"),
    (r"QID(157|158)$", "Encuadre (enfermedad)", "entre sujetos"),
    (r"QID(159|160)$", "Conjunción (Linda)", "entre sujetos"),
    (r"QID(161|162)$", "Sesgo de resultado", "entre sujetos"),
    (r"QID(163|164|165|166)$", "Anclaje (países africanos)", "entre sujetos"),
    (r"QID(167|168|169|170)$", "Anclaje (secuoya)", "entre sujetos"),
    (r"QID(171|172|173)$", "Menos es más", "entre sujetos"),
    (r"QID(174|175|176|177|178|179)$", "Dominancia de proporción", "entre sujetos"),
    (r"QID(181|182)$", "Costo hundido", "entre sujetos"),
    (r"QID(183|184)$", "Ahorro absoluto o relativo", "entre sujetos"),
    (r"QID(189|190|191)$", "Pagar o cobrar por un riesgo (WTA/WTP)", "entre sujetos"),
    (r"QID(192|193)$", "Paradoja de Allais", "entre sujetos"),
    (r"QID(194|195)$", "Sesgo a favor de lo propio (myside)", "entre sujetos"),
    (r"QID(287|290)$", "Falso consenso", "intra sujeto"),
    (r"QID(288|289)$", "No separabilidad de beneficio y riesgo", "intra sujeto"),
    (r"QID291$", "Sesgo de omisión", "intra sujeto"),
    (r"QID196$", "Descuido del denominador", "intra sujeto"),
    (r"QID(198|203)$", "Igualar o maximizar probabilidad", "intra sujeto"),
    (r"QID9_\d+$", "Estudio de precios", "precios"),
]
# Estas preguntas tienen otro ID en los archivos crudos de las olas 1-3. La ola se
# comprobó comparando valores persona a persona.
OLA_MANUAL = {"QID10": 2, "QID154": 1, "QID156": 1, "QID161": 1, "QID162": 1, "QID196": 3,
              "QID287": 1, "QID288": 1, "QID289": 1, "QID290": 1, "QID291": 2, "QID9": 3}
PRECIO = re.compile(r"product category: (.*?)\. Suppose.*in that category: (.*)\. "
                    r"The product is priced at: \$([\d.,]+)\. Would", re.S)


def peso_mb(p):
    return p.stat().st_size / 1e6


# ---------------------------------------------------------------- 1. inventario
def describir(p):
    fila = {"archivo": p.relative_to(DATOS).as_posix(), "tipo": p.suffix.lstrip(".") or p.name,
            "MB": round(peso_mb(p), 3)}
    try:
        if p.suffix == ".csv":
            df = pd.read_csv(p, low_memory=False)
        elif p.suffix == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix == ".json":
            df = pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
        else:
            return fila
    except Exception as e:
        return fila | {"tipos": f"NO SE PUDO LEER: {e}"}
    tipos = Counter(str(t) for t in df.dtypes)
    return fila | {"filas": len(df), "columnas": df.shape[1],
                   "tipos": ", ".join(f"{k}: {v}" for k, v in tipos.most_common()),
                   "primeras_columnas": ", ".join(map(str, df.columns[:6]))}


# ---------------------------------------------------------------- lectura del JSON
def valores_json(q):
    """Aplana la respuesta de una pregunta del JSON a {columna: código}."""
    a, qid = q.get("Answers") or {}, q["QuestionID"]
    pos = a.get("SelectedByPosition")
    if q["QuestionType"] == "MC":
        if isinstance(pos, list):
            return {qid: "|".join(str(x) for x in sorted(pos)) or None}
        return {qid: None if pos in (None, "") else str(pos)}
    if q["QuestionType"] == "Matrix":
        ids = q.get("RowsID") or [str(i + 1) for i in range(len(q["Rows"]))]
        pos = pos if isinstance(pos, list) else [pos]
        return {f"{qid}_{i}": None if v in (None, "") else str(v) for i, v in zip(ids, pos)}
    return {}


def leer_bloque(ruta):
    preguntas, textos, codigos = [], [], []
    for r in pd.read_parquet(ruta).itertuples(index=False):
        for fuente, s in (("13", r.wave1_3_persona_json), ("13", r.wave4_Q_wave1_3_A),
                          ("4", r.wave4_Q_wave4_A)):
            for b in json.loads(s):
                for q in b["Questions"]:
                    if q["QuestionType"] == "DB":
                        continue
                    preguntas.append((r.pid, fuente, q["QuestionID"], q["QuestionType"]))
                    if fuente == "13" and re.match(r"QID(9_\d+|10)$", q["QuestionID"]):
                        textos.append((r.pid, q["QuestionID"], q["QuestionText"]))
                    codigos += [(r.pid, fuente, k, v) for k, v in valores_json(q).items()]
    return preguntas, textos, codigos


# ---------------------------------------------------------------- respuestas
def normalizar(s):
    """Texto comparable: '4.0' y '4' pasan a ser iguales."""
    s = s.astype("string").str.strip()
    return s.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True).replace("", pd.NA)


def leer_crudo(ola):
    d = pd.read_csv(DATOS / "raw_data" / f"wave_{ola}_numbers_anonymized.csv",
                    header=None, dtype=str, keep_default_na=False, low_memory=False)
    cols = []
    for x in d.iloc[2]:
        i = json.loads(x) if isinstance(x, str) and x.startswith("{") else {}
        q = i.get("ImportId", "")
        cols.append(f"{q}_{i['choiceId']}" if "choiceId" in i else q)
    x = d.iloc[3:].copy()
    pids = pd.to_numeric(x[0])
    x.columns = cols
    x.index = pids.astype(int)
    return x.loc[:, ~x.columns.duplicated()]


def corregir_corridas(df, preguntas, crudos):
    """Si alguien saltó una fila, el CSV oficial corre las siguientes un lugar. Usa el crudo."""
    arreglos = {}
    for q in preguntas:
        cols = q["csv_columns"]
        if q["QuestionType"] != "Matrix" and "Rows" not in q or len(cols) < 2:
            continue
        crudo = next((c for c in crudos.values() if set(cols) <= set(c.columns)), None)
        if crudo is None:
            continue
        r = crudo[cols].reindex(df.index).apply(normalizar)
        o = df[cols]
        distinta = ((o != r).fillna(False) | (o.isna() != r.isna())).any(axis=1)
        for pid in df.index[distinta & r.isna().any(axis=1)]:
            # Solo si son los mismos valores en el mismo orden, con los huecos movidos al final
            valores = r.loc[pid].dropna().tolist()
            if o.loc[pid].tolist()[:len(valores)] == valores and o.loc[pid].notna().sum() == len(valores):
                df.loc[pid, cols] = r.loc[pid]
                arreglos.setdefault(q["QuestionID"], []).append(pid)
    return arreglos


def tabla_preguntas(catalogo):
    """Una fila por ítem. Las de opción múltiple con varias respuestas quedan en un solo ítem."""
    filas = []
    for q in catalogo:
        if q["QuestionType"] == "DB":
            continue
        qid, cols = q["QuestionID"], q["csv_columns"]
        texto = " ".join(q["QuestionText"].split())
        escala = q.get("Options") or q.get("Columns") or []
        opciones = " | ".join(f"{i}={' '.join(str(o).split())}" for i, o in enumerate(escala, 1))
        multiple = str(q.get("Settings", {}).get("Selector", "")).startswith("MA")
        if not texto:
            texto = "[Sin texto en el original: inventario de depresión de Beck, ver opciones]"
        if re.match(r"QID9_\d+$", qid):
            texto = ("[Producto y precio cambian por persona, ver holdout_items.csv] "
                     "Would you or would you not purchase this product?")
        elif qid == "QID10":
            texto = ("[Asociación libre: la palabra inicial cambia por persona, "
                     "ver question_text en el parquet]")
        subs = q.get("Rows") or q.get("Statements") or []
        if q.get("Range"):
            opciones = f"numérica {q['Range']['Min']} a {q['Range']['Max']}"
        for k, col in enumerate([qid] if multiple else cols):
            sub = " ".join(str(subs[k]).split()) if len(cols) > 1 and not multiple and k < len(subs) else ""
            filas.append({"question_id": col, "qid": qid, "tipo_original": q["QuestionType"],
                          "bloque": q["BlockName"].strip(), "varias_respuestas": multiple,
                          "question_text": f"{texto} — {sub}" if sub else texto,
                          "options": opciones or "respuesta abierta"})
    t = pd.DataFrame(filas)
    if t["question_id"].duplicated().any():
        raise ValueError("Hay question_id repetidos en el catálogo")
    return t


def compactar_multiples(df, catalogo):
    nuevas = {}
    for q in catalogo:
        cols = q["csv_columns"]
        if cols and cols[0] in df.columns and str(q.get("Settings", {}).get("Selector", "")).startswith("MA"):
            marcas = df[cols].notna().to_numpy()
            nuevas[q["QuestionID"]] = pd.Series(
                ["|".join(str(i + 1) for i, v in enumerate(f) if v) or pd.NA for f in marcas],
                index=df.index, dtype="string")
            df = df.drop(columns=cols)
    return pd.concat([df, pd.DataFrame(nuevas)], axis=1)


def main():
    problemas = []

    # 1. Inventario
    archivos = [p for p in DATOS.rglob("*") if p.is_file()
                and ".cache" not in p.parts and EXPORT not in p.parents]
    with ThreadPoolExecutor(6) as ex:
        inv = pd.DataFrame(ex.map(describir, archivos)).sort_values("archivo")
    for c in ("filas", "columnas"):
        inv[c] = inv[c].astype("Int64")
    inv.to_csv(EXPORT / "inventario.csv", index=False, encoding="utf-8")
    print("=== INVENTARIO ===")
    print(inv.groupby("tipo").agg(archivos=("MB", "size"), MB=("MB", "sum")).round(1).to_string())
    ilegibles = inv[inv["tipos"].fillna("").str.startswith("NO SE")]
    if len(ilegibles):
        problemas.append(f"Archivos ilegibles: {ilegibles['archivo'].tolist()}")

    # Lectura
    catalogo = json.loads((CSVS / "question_catalog.json").read_text(encoding="utf-8"))
    leer = lambda n: pd.read_csv(CSVS / n, dtype=str, keep_default_na=False, low_memory=False).astype({"pid": int}).set_index("pid").apply(normalizar)
    r13, r4 = leer("wave1_3_response.csv"), leer("wave4_response.csv")
    crudos = {w: leer_crudo(w) for w in (1, 2, 3, 4)}
    bloques = sorted((DATOS / "wave_split" / "chunks").glob("*.parquet"))
    with ProcessPoolExecutor(4) as ex:
        partes = list(ex.map(leer_bloque, bloques))
    preguntadas = pd.DataFrame([x for p in partes for x in p[0]], columns=["pid", "fuente", "qid", "tipo_original"])
    textos = pd.DataFrame([x for p in partes for x in p[1]], columns=["pid", "qid", "texto"])
    codigos = pd.DataFrame([x for p in partes for x in p[2]], columns=["pid", "fuente", "question_id", "json"])

    # 3. Tabla larga
    originales = {"13": compactar_multiples(r13, catalogo), "4": compactar_multiples(r4, catalogo)}
    arreglos = corregir_corridas(r13, catalogo, {w: crudos[w] for w in (1, 2, 3)})
    anchas = {"13": compactar_multiples(r13, catalogo), "4": originales["4"]}
    preg = tabla_preguntas(catalogo)
    qid_de = preg.set_index("question_id")["qid"]

    ola = {}
    for q in catalogo:
        for col in q["csv_columns"]:
            halladas = [w for w in (1, 2, 3) if col in crudos[w].columns]
            base = "QID9" if q["QuestionID"].startswith("QID9_") else q["QuestionID"]
            w = OLA_MANUAL.get(base) or (halladas[0] if len(halladas) == 1 else None)
            if w is None:
                raise ValueError(f"Ola desconocida para {col}: {halladas}")
            ola[col] = ola[q["QuestionID"]] = w
    preg["ola_1_a_3"] = preg["question_id"].map(ola)
    preg["en_ola_4"] = preg["question_id"].isin(anchas["4"].columns)

    def alargar(ancha):
        t = ancha.rename_axis("pid").reset_index().melt("pid", var_name="question_id", value_name="answer")
        return t.dropna(subset=["answer"])

    l13, l4 = alargar(anchas["13"]), alargar(anchas["4"])
    l13["wave"], l4["wave"] = l13["question_id"].map(ola), 4
    largo = pd.concat([l13, l4])
    largo = largo.sort_values(["wave", "question_id", "pid"])[["pid", "wave", "question_id", "answer"]]
    largo.to_csv(EXPORT / "respuestas_long.csv", index=False, encoding="utf-8")
    preg.to_csv(EXPORT / "preguntas.csv", index=False, encoding="utf-8")

    # Versión completa: texto y opciones en cada fila (parquet comprime las repeticiones)
    completa = largo.merge(preg[["question_id", "qid", "question_text", "options"]], on="question_id")
    completa = completa.merge(textos, on=["pid", "qid"], how="left")
    completa["question_text"] = completa["texto"].fillna(completa["question_text"])
    escala = {}
    for f in preg.itertuples():
        if re.match(r"1=", f.options):
            for parte in f.options.split(" | "):
                n, _, t = parte.partition("=")
                escala[f.question_id, n] = t
    unicos = completa[["question_id", "answer"]].drop_duplicates()
    unicos["answer_text"] = [
        " | ".join(escala.get((q, n), n) for n in a.split("|")) if (q, a.split("|")[0]) in escala else a
        for q, a in zip(unicos["question_id"], unicos["answer"])]
    completa = completa.merge(unicos, on=["question_id", "answer"])
    completa[["pid", "wave", "question_id", "question_text", "options", "answer", "answer_text"]].to_parquet(
        EXPORT / "respuestas_long.parquet", index=False, compression="zstd")

    # Comprobación: el JSON aplanado debe coincidir con el CSV oficial (sin la corrección)
    for fuente, ancha in originales.items():
        oficial = alargar(ancha)
        c = codigos[codigos["fuente"] == fuente].dropna(subset=["json"])
        c = c.merge(oficial, on=["pid", "question_id"], how="left")
        distintos = int((c["json"] != c["answer"].astype(object).where(c["answer"].notna(), "")).sum())
        print(f"JSON contra CSV oficial, olas {fuente}: {len(c):,} comparados, {distintos:,} distintos")
        if distintos:
            ej = c[c["json"] != c["answer"].fillna("")]
            print(ej.head(5).to_string())
            problemas.append(f"{distintos} valores del JSON no coinciden con el CSV oficial (olas {fuente})")

    # 4. Holdout
    h = preg[preg["en_ola_4"]].copy()
    h["tarea"], h["diseno"] = zip(*[next((t, d) for p, t, d in TAREAS if re.match(p, q)) for q in h["qid"]])
    h = h.rename(columns={"bloque": "condicion"})
    n_op = h["options"].str.count(r" \| ") + 1
    numerica = h["tipo_original"].isin(["Slider", "TE"])
    h["tipo"] = ["numérica" if n else "binaria" if k == 2 else "categórica" for n, k in zip(numerica, n_op)]
    for i, f in h[h["tipo_original"] == "TE"].iterrows():
        v = pd.concat([pd.to_numeric(anchas[k][f["question_id"]]) for k in ("13", "4")]).dropna()
        h.loc[i, "options"] = f"número abierto; observado {v.min():g} a {v.max():g}"
    a = l13[l13["question_id"].isin(h["question_id"])].rename(columns={"answer": "respuesta_olas_1_3"})
    b = l4.rename(columns={"answer": "respuesta_ola_4"}).drop(columns="wave")
    hold = a.rename(columns={"wave": "ola_original"}).merge(b, on=["pid", "question_id"], how="outer")
    solo_una = int(hold[["respuesta_olas_1_3", "respuesta_ola_4"]].isna().any(axis=1).sum())
    hold = hold.dropna(subset=["respuesta_olas_1_3", "respuesta_ola_4"]).astype({"ola_original": int})
    hold = hold.merge(h[["question_id", "qid", "tarea", "condicion", "diseno", "tipo", "options"]], on="question_id")
    pr = textos[textos["qid"].str.startswith("QID9_")].copy()
    pr[["categoria", "producto", "precio"]] = pr["texto"].str.extract(PRECIO)
    if pr[["producto", "precio"]].isna().any().any():
        raise ValueError("No pude extraer producto o precio de algún texto")
    hold = hold.merge(pr[["pid", "qid", "producto", "precio"]], on=["pid", "qid"], how="left")
    hold = hold.rename(columns={"options": "rango_u_opciones"})
    hold = hold[["question_id", "tarea", "tipo", "rango_u_opciones", "producto", "precio",
                 "ola_original", "pid", "respuesta_olas_1_3", "respuesta_ola_4"]].sort_values(["question_id", "pid"])
    hold.to_csv(EXPORT / "holdout_items.csv", index=False, encoding="utf-8")
    por_persona = Counter(hold.groupby("pid").size())
    qid_persona = Counter(preguntadas[preguntadas["fuente"] == "4"].groupby("pid").size())
    n_qid = h["qid"].nunique()

    # 5. Personas de ejemplo
    pj = pd.concat(pd.read_parquet(p, columns=["pid", "persona_json"])
                   for p in sorted((DATOS / "full_persona" / "chunks").glob("*.parquet")))
    elegidos = random.Random(SEMILLA).sample(sorted(int(p) for p in pj["pid"]), 2)
    trozos = []
    for p in elegidos:
        s = pj.loc[pj["pid"].astype(int) == p, "persona_json"].iloc[0]
        trozos.append(f"===== pid {p} (primeros 3000 de {len(s)} caracteres) =====\n{s[:3000]}\n")
    (EXPORT / "persona_ejemplo.txt").write_text("\n".join(trozos), encoding="utf-8")

    # 6. Calidad
    print("\n=== CALIDAD ===")
    ids = {w: set(crudos[w].index) for w in crudos}
    solo13 = (ids[1] | ids[2] | ids[3]) - ids[4]
    solo4 = ids[4] - (ids[1] | ids[2] | ids[3])
    dup = {f"ola {w} cruda": int(crudos[w].index.duplicated().sum()) for w in crudos}
    dup |= {"CSV olas 1-3": int(r13.index.duplicated().sum()), "CSV ola 4": int(r4.index.duplicated().sum()),
            "full_persona": int(pj["pid"].duplicated().sum())}
    print("Personas por ola:", {w: len(s) for w, s in ids.items()})
    print(f"En olas 1-3 pero no en 4: {len(solo13)}   En 4 pero no en 1-3: {len(solo4)}")
    print("pid duplicados:", dup)
    if any(dup.values()) or solo13 or solo4:
        problemas.append("Hay pid duplicados o que no están en todas las olas")

    vistas = preguntadas.drop_duplicates().merge(
        preg[["question_id", "qid", "tipo_original"]], on=["qid", "tipo_original"])
    vistas["wave"] = vistas["question_id"].map(ola).where(vistas["fuente"] == "13", 4)
    falta = vistas.groupby(["question_id", "wave"]).size().rename("n_preguntadas").reset_index()
    falta = falta.merge(largo.groupby(["question_id", "wave"]).size().rename("n_respondidas").reset_index(),
                        on=["question_id", "wave"], how="outer").fillna(0)
    falta["n_faltantes"] = falta["n_preguntadas"] - falta["n_respondidas"]
    falta["pct_faltante"] = (100 * falta["n_faltantes"] / falta["n_preguntadas"]).round(2)
    falta["pct_no_asignada"] = (100 * (1 - falta["n_preguntadas"] / len(r13))).round(2)
    falta = falta.sort_values("pct_faltante", ascending=False)
    falta.to_csv(EXPORT / "missingness.csv", index=False, encoding="utf-8")
    if (falta["n_faltantes"] < 0).any():
        problemas.append("Hay más respuestas que preguntas mostradas en algún ítem")
    con_falta = falta[falta["n_faltantes"] > 0]
    print(f"Ítems con algún faltante real: {len(con_falta)} de {len(falta)}. Mayores:")
    print(con_falta.head(8).to_string(index=False))

    for q, pids in arreglos.items():
        problemas.append(f"{q}: {len(pids)} personas con respuestas corridas en el CSV oficial; "
                         "corregidas con el archivo crudo")
    problemas.append("QID9_1 a QID9_40 no son productos fijos: producto y precio cambian por persona")
    problemas.append(f"Holdout: hay {n_qid} QuestionID y {len(h)} ítems, no 88 (ver data_dictionary.md)")
    if solo_una:
        problemas.append(f"{solo_una} respuestas holdout existen solo en una de las dos mediciones")

    # 2. Diccionario
    diccionario(inv, preg, h, hold, largo, n_qid, por_persona, qid_persona, arreglos, len(r13))

    # 7. Resumen
    print("\n=== RESUMEN ===")
    print(f"Personas: {len(r13)}   Respuestas: {len(largo):,}   Ítems: {len(preg)} "
          f"({preg['qid'].nunique()} QuestionID)")
    print(f"Holdout: {n_qid} QuestionID, {len(h)} ítems, {len(hold):,} pares de respuestas")
    print(f"  ítems por persona: {dict(por_persona)}   QuestionID por persona: {dict(qid_persona)}")
    print(h.groupby("diseno").agg(tareas=("tarea", "nunique"), qid=("qid", "nunique"), items=("qid", "size")).to_string())
    print(h["tipo"].value_counts().to_string())
    print("Problemas o avisos:")
    for x in problemas:
        print(" -", x)
    print("Archivos:")
    for p in sorted(EXPORT.iterdir()):
        if p.is_file():
            print(f"  {peso_mb(p):7.2f} MB  {p.name}" + ("  <-- PASA EL LÍMITE" if peso_mb(p) >= LIMITE_MB else ""))


def diccionario(inv, preg, h, hold, largo, n_qid, por_persona, qid_persona, arreglos, n):
    def filas(patron):
        t = inv[inv["archivo"].str.contains(patron, regex=True)]
        f, c = t["filas"].dropna(), t["columnas"].dropna()
        rango = lambda s: "—" if s.empty else str(s.min()) if s.min() == s.max() else f"{s.min()} a {s.max()}"
        return len(t), rango(f), rango(c)

    originales = [
        ("full_persona/chunks/", "Persona completa, en 7 partes. Donde una pregunta se repitió, usa la respuesta de la ola 4.",
         "`pid`, `persona_text`, `persona_summary`, `persona_json`"),
        ("wave_split/chunks/", "Lo mismo separado para evaluar gemelos: perfil de olas 1-3 y preguntas de la ola 4 con ambas respuestas.",
         "`pid`, `wave1_3_persona_json`, `wave4_Q_wave1_3_A`, `wave4_Q_wave4_A`"),
        ("human_response_csv/wave1_3", "Respuestas humanas de olas 1-3, en códigos o en texto (`_label`).", "`pid` y una columna por ítem"),
        ("human_response_csv/wave4", "Respuestas humanas de la ola 4, en códigos o en texto (`_label`).", "`pid` y una columna por ítem"),
        ("question_catalog.json", "Catálogo de preguntas: texto, opciones y columnas.", "`QuestionID`, `QuestionText`, `Options`, `csv_columns`"),
        ("raw_data/wave_", "Encuestas crudas por ola. Cuentan 2 filas extra de encabezado.", "`TWIN_ID` (es el `pid`)"),
        ("raw_data/wave . scores", "Puntajes ya calculados por ola.", "Ver archivo"),
        ("llm_simulations_all_specifications/.*csv$", "Respuestas simuladas por LLM en 13 experimentos, junto a las humanas. Una fila extra de encabezado.",
         "`TWIN_ID` y una columna por ítem"),
        ("GPT4.1-mini-simulation-llm-vs-human/", "Simulación principal con GPT4.1-mini, junto a las humanas.", "`TWIN_ID` y una columna por ítem"),
    ]
    L = ["# Diccionario de datos: Twin-2K-500", "",
         f"Encuesta en 4 olas a {n} personas de Estados Unidos. La ola 4 repite los experimentos de las olas 1-3.",
         "", "## Archivos de esta exportación", "",
         "| Archivo | Qué contiene | Filas | Columnas |", "|---|---|---|---|",
         f"| `respuestas_long.csv` | Todas las respuestas, una por fila, en códigos | {len(largo):,} | `pid`, `wave`, `question_id`, `answer` |",
         f"| `preguntas.csv` | Texto y opciones de cada ítem. Se une por `question_id` | {len(preg)} | `question_id`, `qid`, `tipo_original`, `bloque`, `varias_respuestas`, `question_text`, `options`, `ola_1_a_3`, `en_ola_4` |",
         f"| `respuestas_long.parquet` | Lo mismo que los dos anteriores en una tabla | {len(largo):,} | `pid`, `wave`, `question_id`, `question_text`, `options`, `answer`, `answer_text` |",
         f"| `holdout_items.csv` | Preguntas de la ola 4 con la respuesta de cada persona en ambas mediciones | {len(hold):,} | {', '.join(f'`{c}`' for c in hold.columns)} |",
         "| `missingness.csv` | Faltantes por ítem y ola | — | `n_preguntadas`, `n_respondidas`, `n_faltantes`, `pct_faltante`, `pct_no_asignada` |",
         "| `persona_ejemplo.txt` | Inicio del `persona_json` de 2 personas al azar | — | — |",
         "| `inventario.csv` | Los archivos originales: tamaño, filas, columnas y tipos | — | — |",
         "", "## Columnas clave", "",
         "- `pid`: identificador de la persona. En los archivos crudos se llama `TWIN_ID`.",
         "- `wave`: ola en que respondió (1, 2, 3 o 4).",
         "- `question_id`: un ítem. `QID287_3` es la fila 3 de la pregunta `QID287`. No siempre son números seguidos.",
         "- `qid`: la pregunta completa de Qualtrics, que puede tener varios ítems.",
         "- `answer`: código de la opción (`4` es la cuarta de `options`), número o texto libre. "
         "Si `varias_respuestas` es True, los códigos van separados por `|`.",
         "- `answer_text`: la respuesta en palabras (solo en el parquet).",
         "- `pct_faltante`: de quienes vieron la pregunta, cuántos no la contestaron.",
         "- `pct_no_asignada`: personas a las que no les tocó esa condición. No es un dato perdido.",
         "- `bloque`: en la ola 4, indica la versión del experimento (se une por `question_id`). En los diseños entre sujetos, cada persona ve solo una, la misma en ambas mediciones.",
         "- `ola_original`: ola 1, 2 o 3 en la que se respondió por primera vez.",
         "", "## Advertencias para el análisis", "",
         "1. **`QID9_1` a `QID9_40` son posiciones, no productos.** Cada persona vio los productos en otro orden y con su propio precio. "
         "Analiza por `producto` y `precio` (en `holdout_items.csv`), nunca por `question_id`.",
         "2. **`QID10` (asociación libre)** parte de una palabra distinta según la persona. La palabra está en `question_text` del parquet.",
         "3. **Respuestas corregidas.** En el CSV y el JSON oficiales, si alguien saltó una fila de una matriz, las siguientes quedaron "
         "corridas un lugar. Aquí se corrigieron con los archivos crudos: "
         + ("; ".join(f"`{q}` ({len(p)} personas)" for q, p in arreglos.items()) or "ninguna") + ".",
         "4. `categórica` incluye escalas ordenadas (por ejemplo, de en contra a a favor). El orden es el de los códigos.",
         "5. Las respuestas numéricas abiertas pueden tener valores extremos. Usa medianas o rangos.",
         "6. Algunas respuestas de texto son literalmente `None` o `NA`. En pandas, léelas con `keep_default_na=False`.",
         "7. La muestra son solo quienes completaron las 4 olas. No sirve para estudiar abandono.",
         "", "## Por qué no son 88 preguntas", "",
         "El artículo (arXiv 2505.17479) habla de 88 preguntas en la ola 4: 16 de experimentos entre sujetos, 32 intra sujeto y 40 de precios. "
         "Ese número no aparece en los archivos, porque depende de cómo se cuente:", "",
         "| Forma de contar | Cantidad |", "|---|---|",
         "| Según el artículo | 88 |",
         f"| `QuestionID` distintos, con todas las condiciones | {n_qid} |",
         f"| Ítems distintos, con todas las condiciones | {len(h)} |",
         f"| `QuestionID` que ve cada persona | {', '.join(map(str, sorted(qid_persona)))} |",
         f"| Ítems que responde cada persona | {' o '.join(map(str, sorted(por_persona)))} |", "",
         "El 88 se puede reconstruir así, aunque el artículo no lo detalla y es una inferencia: los 16 entre sujetos salen contando Linda "
         "como 1 pregunta y no como 3; los 32 intra sujeto, contando 20 de falso consenso, 8 de beneficio y riesgo, 1 de omisión, "
         "1 de denominador y 2 problemas de probabilidad (cada persona ve solo uno). "
         "`holdout_items.csv` incluye todos los ítems, sin descartar ninguno.",
         "", "### Tareas del holdout", "", "| Tarea | Diseño | Ítems | Tipos |", "|---|---|---|---|"]
    for (t, d), g in h.groupby(["tarea", "diseno"], sort=False):
        L.append(f"| {t} | {d} | {len(g)} | {', '.join(sorted(g['tipo'].unique()))} |")
    L += ["", "## Archivos originales", "", "| Ubicación | Qué contiene | Archivos | Filas | Columnas | Columnas clave |",
          "|---|---|---|---|---|---|"]
    for patron, que, claves in originales:
        k, f, c = filas(patron)
        nombre = patron.replace(".*csv$", "").replace("wave . scores", "wave N scores.csv")
        L.append(f"| `{nombre}` | {que} | {k} | {f} | {c} | {claves} |")
    L.append("\nEl detalle de cada archivo está en `inventario.csv`.")
    (EXPORT / "data_dictionary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
