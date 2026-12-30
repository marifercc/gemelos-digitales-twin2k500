"""Comprueba con métodos distintos la correlación en compras a igual producto y precio.

Los precios son pocos por producto, así que se puede comparar solo entre personas que vieron
exactamente el mismo producto al mismo precio, sin suponer cómo influye el precio.
Genera verificacion_compras.csv y compras_por_celda.csv (una fila por producto y precio).
"""
import numpy as np
import pandas as pd

from comparar_experimentos import BASE, NOMBRES, PERSONA, SOLO_DEMOGRAFIA
from comparar_gemelos import AQUI, COMPRA, leer, precios_de, spearman

REMUESTREOS = 500
GEMELOS = {"texto_gpt41mini": "Text Persona - GPT4.1-mini", "json_gpt41": "JSON Persona - GPT4.1"}


def corr(a, b):
    return (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())


def main():
    h = BASE / SOLO_DEMOGRAFIA / "csv_comparison" / "csv_formatted"
    w3, w4 = leer(h / "responses_wave1_3_formatted.csv"), leer(h / "responses_wave4_formatted.csv")
    cols = [c for c in w4 if c.startswith(COMPRA)]
    precio = pd.DataFrame({c: precios_de(c, w4.index) for c in cols})
    print("Precios distintos por producto:", precio.nunique().min(), "a", precio.nunique().max())
    azar = np.random.default_rng(0)
    filas = []
    for n in [PERSONA, *NOMBRES]:
        g = w3 if n == PERSONA else leer(BASE / n / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv")
        for objetivo, real in (("ola 4", w4), ("ola 3", w3)):
            if n == PERSONA and objetivo == "ola 3":
                continue
            ids = real.index.intersection(g.index)
            t = pd.DataFrame({"g": g.loc[ids, cols].stack(), "y": real.loc[ids, cols].stack()}).dropna()
            t.index.names = ["pid", "producto"]
            t = t.reset_index()
            t["precio"] = precio.stack().reindex(pd.MultiIndex.from_frame(t[["pid", "producto"]])).to_numpy()
            f = {"nombre": n, "comparado_con": objetivo, "respuestas": len(t)}
            # A: todo mezclado   B: parcial de Spearman por producto (el método de los gráficos)
            f["mezclado"] = t["g"].corr(t["y"])
            f["parcial"] = np.mean([np.nan_to_num(spearman(d["g"], d["y"], d["precio"]))
                                    for _, d in t.groupby("producto")])
            # C: solo entre personas con el mismo producto y el mismo precio exacto
            celda = t.groupby(["producto", "precio"])
            dg, dy = t["g"] - celda["g"].transform("mean"), t["y"] - celda["y"].transform("mean")
            f["misma_celda"] = corr(dg, dy)
            # Intervalo: se remuestrean personas completas
            s = pd.DataFrame({"gy": dg * dy, "gg": dg**2, "yy": dy**2}).groupby(t["pid"]).sum().to_numpy()
            w = azar.multinomial(len(s), np.full(len(s), 1 / len(s)), size=REMUESTREOS) @ s
            f["ic_bajo"], f["ic_alto"] = np.percentile(w[:, 0] / np.sqrt(w[:, 1] * w[:, 2]), [2.5, 97.5])
            # D: acierto propio contra el de la respuesta de otra persona de la misma celda
            m, k = celda["g"].transform("mean") - 1, celda["g"].transform("size")
            otra = ((m * k - (t["g"] - 1)) / (k - 1))[k > 1]
            yy = (t["y"] - 1)[k > 1]
            f["acierto"] = 100 * (t["g"] == t["y"])[k > 1].mean()
            f["acierto_otra_persona"] = 100 * (otra * yy + (1 - otra) * (1 - yy)).mean()
            filas.append(f)
    # Una fila por producto y precio, con el número de personas
    d = pd.DataFrame({"precio": precio.stack(), "ola3": w3[cols].stack(), "ola4": w4[cols].stack()})
    for et, n in GEMELOS.items():
        d[et] = leer(BASE / n / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv")[cols].stack()
    d.index.names = ["pid", "producto"]
    celdas = []
    for (prod, p), x in d.reset_index().groupby(["producto", "precio"]):
        f = {"producto": prod.removeprefix(COMPRA), "precio": p, "personas": len(x)}
        for s in ("ola3", "ola4", *GEMELOS):
            f[f"pct_compra_{s}"] = 100 * (x[s] == 1).mean()
        for s in ("ola3", *GEMELOS):  # vacío si todos respondieron igual
            f[f"corr_{s}_con_ola4"] = x[s].corr(x["ola4"]) if x[s].nunique() > 1 and x["ola4"].nunique() > 1 else np.nan
        celdas.append(f)
    c = pd.DataFrame(celdas)
    c.round(4).to_csv(AQUI / "compras_por_celda.csv", index=False, encoding="utf-8-sig")
    print(f"Celdas: {len(c)}, personas por celda: {c['personas'].min()} a {c['personas'].max()} "
          f"(mediana {c['personas'].median():.0f}), suma {c['personas'].sum()}")
    print(c.filter(like="corr_").describe().round(3).to_string())
    print("Correlación entre celdas del % que compra (gemelo contra ola 4):",
          {s: round(c[f"pct_compra_{s}"].corr(c["pct_compra_ola4"]), 3) for s in ("ola3", *GEMELOS)}, "\n")

    r = pd.DataFrame(filas)
    r.round(4).to_csv(AQUI / "verificacion_compras.csv", index=False, encoding="utf-8-sig")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
