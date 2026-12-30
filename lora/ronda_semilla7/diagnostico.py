"""De dónde sale la diferencia entre semillas: pérdida, aciertos por pregunta, uso del perfil y del orden. Exploratorio."""
import numpy as np
import pandas as pd
from analizar import ANTES, AQUI, an

_, tareas, _, y, ancho, _, _ = an.me.calcular_aciertos()
F = {42: ANTES, 7: AQUI}
P = pd.DataFrame({s: pd.read_csv(f / "perdida_por_paso.csv")["perdida"] for s, f in F.items()})
print("Pérdida media por tramo de 2000 ejemplos\n", P.groupby(P.index // 250).mean().round(3).T.to_string())
filas = {}
for s, f in F.items():
    d = pd.read_parquet(f / "probabilidades.parquet")
    d["real"] = [y.at[p, q] for p, q in zip(d["pid"], d["pregunta"])]
    d["b"] = d["probabilidades"].map(an.optima)
    d["ac"] = 100 * (1 - (d["b"] - d["real"]).abs() / d["pregunta"].map(ancho))
    d["logp"] = [-np.log(p[int(r) - 1]) for p, r in zip(d["probabilidades"], d["real"])]
    q = d[d["perfil"] == "propio"].copy()
    q["compra_si"] = q["probabilidades"].str[0]
    if s == 42:
        precio = {c: an.me.precios_de(c, y.index) for c in d["pregunta"].unique() if c.startswith("Compra")}
    filas[f"b_{s}"] = q.groupby("pregunta")["ac"].mean()
    filas[f"ajeno_{s}"] = d[d["perfil"] == "ajeno"].groupby("pregunta")["ac"].mean()
    filas[f"perdida_{s}"] = q.groupby("pregunta")["logp"].mean()
    c = q[q["pregunta"].isin(precio)].copy()
    c["precio"] = [precio[k][p] for k, p in zip(c["pregunta"], c["pid"])]
    c["real_si"] = (c["real"] == 1).astype(float)
    print(f"\nSemilla {s}: correlación entre precio y prob. de comprar", round(c.groupby("pregunta")[["compra_si", "precio"]].apply(lambda g: g.corr(method="spearman").iloc[0, 1]).mean(), 2),
          "| dice que sí:", round(100 * (c["b"] == 1).mean(), 1), "% | real:", round(100 * c["real_si"].mean(), 1), "%",
          "| misma opción al invertir:", round(100 * (q["original"].map(np.argmax) == q["invertido"].map(np.argmax)).mean(), 1), "%")
t = pd.DataFrame(filas)
t.index = t.index.str[:30]
print(t.round(2).to_string())
