"""Precisión de los gemelos con la métrica del artículo Twin-2K-500 (arXiv 2505.17479).

Precisión = 1 - |predicción - respuesta| / rango. La respuesta correcta es la de las olas 1-3.
Se promedia por pregunta, luego por tarea (17) y luego por persona.

Referencias:
  - azar: valor esperado de elegir al azar, con igual probabilidad para cada opción
  - más común: siempre la respuesta más frecuente, calculada con otras personas (5 grupos)
  - mediana: siempre la respuesta mediana, calculada igual. Es la constante que mejor
    puntúa con esta métrica
  - test-retest: la misma persona en la ola 4

Genera precision_gemelos.csv, precision_por_tarea.csv y precision_validacion.csv.
"""
import json
import re

import numpy as np
import pandas as pd

from comparar_experimentos import BASE, NOMBRES, SOLO_DEMOGRAFIA
from comparar_gemelos import AQUI, COMPRA, leer, precios_de

PRINCIPAL = "Text Persona - GPT4.1-mini"
ARTICULO = {  # Tabla 2 del artículo, en %
    "Text Persona - GPT4.1-mini": 71.72, "Text Persona - Gemini-Flash2.5": 69.40,
    "JSON Persona - GPT4.1-mini": 70.48, "JSON Persona - GPT4.1": 71.05,
    "Persona Summary - GPT4.1-mini": 68.02, "Persona Summary - JSON Persona - GPT4.1-mini": 67.88,
    "Text Persona (Reasoning) - GPT4.1-mini": 70.39,
    "Text Persona (Repeating Questions) - GPT4.1-mini": 70.45,
    "Text Persona (Default Temperature) - GPT4.1-mini": 71.24,
    "JSON Persona (Predicted Output) - GPT4.1-mini": 69.00,
    "JSON Persona (Predicted Output) - GPT4.1": 71.92,
    "LLM Finetuning (500 training samples) - GPT4.1-mini": 69.61,
    "Azar": 59.17, "Test-retest": 81.72,
}
# Las 17 tareas, con el nombre que usan los autores en sus archivos
TAREAS = {
    "base rate": r"Q156_1|Form A", "framing problem": r"Q15[78]$",
    "conjunction problem (Linda)": r"Q159_|Q160_", "outcome bias": r"Q16[12]$",
    "anchoring and adjustment": r"Q(164|166|168|170)$", "less is more": r"Q17[1-9]$",
    "sunk cost fallacy": r"Q18[12]$", "absolute vs. relative savings": r"Q18[34]$",
    "WTA/WTP-Thaler": r"Q(189|190|191)$", "Allais": r"Q19[23]$", "myside": r"Q19[45]$",
    "prob matching vs. max": r"Q198_|Q203_", "false consensus": r"False Cons",
    "non-separability of risks and benefits": r"nonseparab", "omission": r"Omission",
    "denominator neglect": r"Denominator", "pricing": COMPRA,
}
ANCLAJE = TAREAS["anchoring and adjustment"]


def tarea(col):
    return next((t for t, p in TAREAS.items() if re.match(p, col, re.I)), None)


def rangos(columnas):
    """Mínimo y máximo posibles de cada pregunta, según el cuestionario."""
    mapa = json.loads((AQUI / "datos/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")
                      .read_text(encoding="utf-8"))
    mapa = {m["formatted_column"].strip(): m["catalog_csv_column"] for m in mapa}
    opciones = pd.read_csv(AQUI / "datos/export/preguntas.csv").set_index("question_id")["options"]
    r = {}
    for c in columnas:
        if c.startswith(COMPRA):
            r[c] = (1, 2)
        elif re.match(ANCLAJE, c):
            r[c] = (1, 10)  # deciles
        elif re.match(TAREAS["sunk cost fallacy"], c):
            r[c] = (0, 20)
        else:
            o = opciones[mapa[c.strip()]]
            r[c] = (0, 100) if o == "numérica 0 a 100" else (1, o.count(" | ") + 1)
    return r


def constantes(real, resumen, grupo):
    """Predice una constante por pregunta, calculada sin las personas a las que se predice."""
    pred = pd.DataFrame(index=real.index, columns=real.columns, dtype=float)
    for g in np.unique(grupo):
        pred[grupo == g] = np.where(real[grupo == g].notna(), resumen(real[grupo != g]), np.nan)
    return pred


def precio_mas_comun(real, grupo):
    """En compras, lo más común para ese mismo producto y precio."""
    pred = constantes(real, lambda d: d.mode().iloc[0], grupo)
    for c in [c for c in real if c.startswith(COMPRA)]:
        precio = precios_de(c, real.index)
        for g in np.unique(grupo):
            moda = real.loc[grupo != g, c].groupby(precio[grupo != g]).agg(lambda s: s.mode().iloc[0])
            pred.loc[grupo == g, c] = precio[grupo == g].map(moda).fillna(pred.loc[grupo == g, c])
    return pred


def calcular_aciertos():
    """Acierto de cada persona en cada pregunta, para cada experimento y referencia."""
    humanos = BASE / SOLO_DEMOGRAFIA / "csv_comparison" / "csv_formatted"
    real = leer(humanos / "responses_wave1_3_formatted.csv")
    real = real[[c for c in real if tarea(c)]]
    tareas = pd.Series({c: tarea(c) for c in real})
    rango = rangos(real.columns)

    # Deciles de las olas 1-3, juntando las condiciones de ancla bajo y alto. El artículo no lo
    # detalla: es la única variante probada que reproduce las cifras de los autores.
    cortes = {}
    for par in (["Q164", "Q166"], ["Q168", "Q170"]):
        for c in par:
            cortes[c] = np.nanquantile(real[par].to_numpy(), np.arange(1, 10) / 10)

    def preparar(t):
        t = t.reindex(real.index)[real.columns].copy()
        for c in cortes:
            t[c] = np.where(t[c].notna(), 1 + np.searchsorted(cortes[c], t[c], side="left"), np.nan)
        return t

    y = preparar(real)
    ancho = pd.Series({c: b - a for c, (a, b) in rango.items()})
    fuera = [c for c in y if y[c].min() < rango[c][0] or y[c].max() > rango[c][1]]
    if fuera:
        raise ValueError(f"Respuestas fuera de rango: {fuera}")

    grupo = np.random.default_rng(0).permutation(len(real)) % 5
    predicciones = {n: preparar(leer(BASE / n / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"))
                    for n in NOMBRES}
    predicciones["Test-retest"] = preparar(leer(humanos / "responses_wave4_formatted.csv"))
    aciertos = {n: 1 - (p - y).abs() / ancho for n, p in predicciones.items()}
    azar = {}
    for c, (a, b) in rango.items():
        valores = np.arange(a, b + 1)
        azar[c] = 1 - y[c].map(lambda v: np.abs(valores - v).mean(), na_action="ignore") / (b - a)
    aciertos["Azar"] = pd.DataFrame(azar)
    ref = {"Siempre lo más común": constantes(real, lambda d: d.mode().iloc[0], grupo),
           "Lo más común a ese precio": precio_mas_comun(real, grupo),
           "Siempre la mediana": constantes(real, lambda d: d.quantile(0.5, interpolation="nearest"), grupo)}
    for n, p in ref.items():
        aciertos[n] = 1 - (preparar(p) - y).abs() / ancho

    return aciertos, tareas, predicciones, y, ancho, preparar, grupo


def acierto_ajeno(acierto, pred, real, ancho):
    """Acierto esperado si a cada persona se le diera el gemelo de otra persona.

    La otra persona vio la misma pregunta y, en compras, el mismo producto al mismo precio.
    """
    r = pd.DataFrame(index=real.index, columns=real.columns, dtype=float)
    for c in real:
        d = pd.DataFrame({"x": pred[c], "y": real[c], "a": acierto[c]}).dropna()
        precio = precios_de(c, d.index)
        for _, g in d.groupby(precio if precio is not None else np.zeros(len(d))):
            if len(g) > 1:
                x, veces = np.unique(g["x"], return_counts=True)
                todas = 1 - np.abs(x[:, None] - g["y"].to_numpy()) / ancho[c]
                r.loc[g.index, c] = (veces @ todas - g["a"]) / (len(g) - 1)
    return r


def main():
    aciertos, tareas, *_ = calcular_aciertos()

    # Pregunta -> tarea -> persona
    por_tarea = {n: a.T.groupby(tareas).mean().T for n, a in aciertos.items()}
    persona = {n: t.mean(axis=1).dropna() for n, t in por_tarea.items()}
    base = persona["Siempre lo más común"]
    med = persona["Siempre la mediana"]
    filas = []
    for n, p in persona.items():
        f = {"nombre": n, "personas": len(p), "precision": 100 * p.mean(), "error_95": 196 * p.sem(),
             "articulo": ARTICULO.get(n)}
        for et, b in (("vs_mas_comun", base), ("vs_mediana", med)):
            d = 100 * (p - b.reindex(p.index))
            f |= {et: d.mean(), et + "_error_95": 1.96 * d.sem()}
        # Entre el azar (0) y el techo humano (100)
        a, t = persona["Azar"].reindex(p.index).mean(), persona["Test-retest"].reindex(p.index).mean()
        f["recorrido_azar_a_retest"] = 100 * (p.mean() - a) / (t - a)
        f["por_pregunta"] = 100 * aciertos[n].mean(axis=1).mean()
        filas.append(f)
    res = pd.DataFrame(filas).set_index("nombre").sort_values("precision", ascending=False)
    res.insert(3, "diferencia_articulo", res["precision"] - res["articulo"])
    res.round(3).to_csv(AQUI / "precision_gemelos.csv", encoding="utf-8-sig")
    pt = pd.DataFrame({n: 100 * por_tarea[n].mean() for n in res.index})
    pt.round(2).to_csv(AQUI / "precision_por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    # Validación contra los cálculos que publicaron los autores
    val = []
    for n in NOMBRES:
        x = BASE / n / "accuracy_evaluation" / "mad_accuracy_summary.xlsx"
        if not x.exists():
            continue
        hojas = pd.read_excel(x, sheet_name=None)
        t = hojas["Accuracy & Corr - task level"].set_index("Task")
        c = hojas["Accuracy & Corr - column level"].set_index("Column")
        for et, mio in (("llm", n), ("wave4", "Test-retest"), ("random_baseline", "Azar")):
            for nivel, h, m in (("tarea", t, por_tarea[mio].mean()), ("pregunta", c, aciertos[mio].mean())):
                col = next(k for k in h if k.startswith(et) and k.endswith("wave1_3"))
                m.index = m.index.str.strip().str.upper()
                o = 1 - h[col].astype(float)
                o.index = o.index.str.strip().str.upper()
                j = pd.concat([m.rename("mio"), o[~o.index.duplicated()].rename("autores")], axis=1).dropna()
                val.append(j.mul(100).rename_axis("item").reset_index().assign(experimento=n, serie=et, nivel=nivel))
    val = pd.concat(val)
    val["diferencia"] = val["mio"] - val["autores"]
    val.round(3).to_csv(AQUI / "precision_validacion.csv", index=False, encoding="utf-8-sig")

    print(res.round(2).to_string())
    print("\nPor tarea:")
    cols = [PRINCIPAL, "Azar", "Siempre lo más común", "Lo más común a ese precio", "Siempre la mediana", "Test-retest"]
    print(pt[cols].round(1).to_string())
    print("\nDiferencia con los autores (puntos):")
    v = val.assign(abs=val["diferencia"].abs())
    print(v.groupby(["nivel", "serie"]).agg(n=("abs", "size"), media=("diferencia", "mean"),
                                         abs_media=("abs", "mean"), maximo=("abs", "max")).round(3).to_string())
    print(v[v["serie"] != "random_baseline"].sort_values("abs", ascending=False).head(12)
          [["experimento", "serie", "nivel", "item", "mio", "autores"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
