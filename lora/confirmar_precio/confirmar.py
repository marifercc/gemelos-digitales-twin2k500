"""¿La ventaja de dar el precio a la regresión L2 se repite en otras personas?

Las 1857 personas que NO son las 200 de prueba, en 5 partes: cada una se predice con un modelo entrenado en las
otras cuatro. Mismas regresiones que ../ronda_subconjunto/analizar.py, en los mismos 10 ítems.
Límite: los 10 ítems y las 30 variables se eligieron con estas personas. Por eso se repite con todas las
variables, que no pasaron por esa elección; la elección de ítems no usó el precio.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

AQUI = Path(__file__).parent
ANTES = AQUI.parent / "ronda_subconjunto"
spec = importlib.util.spec_from_file_location("anterior", ANTES / "analizar.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
me = an.me
lista = lambda n: (ANTES / n).read_text(encoding="utf-8").split("\n")

if __name__ == "__main__":
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    prueba, _, resto = an.personas()
    cols, resto = lista("items_10.txt"), np.sort(resto)
    compras = [c for c in cols if c.startswith(me.COMPRA)]
    todos = y.index
    x, variables, _ = me.entradas(todos)
    x = x.loc[resto] if hasattr(x, "loc") else x
    Y = y.loc[resto, cols]
    top = np.isin(variables, lista("variables_30.txt"))
    parte = np.random.default_rng(42).permutation(len(resto)) % 5
    precio = {c: me.precios_de(c, resto).to_numpy(float) if c in compras else None for c in cols}
    X, todas = x.to_numpy(float), np.ones(len(variables), bool)
    tareas_ = [(c, k, n) for c in cols for k in range(5) for n in ("30", "todas")]
    sal = Parallel(n_jobs=4)(delayed(an.regresiones)(Y[c].to_numpy(float), X, top if n == "30" else todas, precio[c],
                                                     ancho[c], parte == k) for c, k, n in tareas_)
    pred = {}
    for (c, k, n), s in zip(tareas_, sal):
        for i, m in ((0, "sin precio"), (2, "con precio")):
            t = pred.setdefault(f"L2 {n} variables, {m}", pd.DataFrame(np.nan, resto, cols))
            t.loc[resto[parte == k], c] = s[i][parte == k]
    real = an.crudas(me.PRINCIPAL, "responses_wave1_3_formatted.csv").loc[resto, cols]
    _, mediana, _ = an.poblacion(real, real)
    tasa = mediana.copy()
    tasa[compras] = an.poblacion(real[compras], real[compras], por_precio=True)[0]
    pred["Mediana y tasa por precio"] = tasa
    ac = {n: 100 * (1 - (p - Y).abs() / ancho[cols]) for n, p in pred.items()}
    assert all(t.notna().equals(Y.notna()) for t in ac.values())
    peso = np.random.default_rng(42).multinomial(len(resto), np.full(len(resto), 1 / len(resto)), 2000) / len(resto)
    medidas = {"10 ítems": lambda t: t.T.groupby(tareas[cols]).mean().T.mean(axis=1), "5 compras": lambda t: t[compras].mean(axis=1)}
    pares = [("L2 30 variables, con precio", "L2 30 variables, sin precio"), ("L2 todas variables, con precio", "L2 todas variables, sin precio"),
             ("L2 30 variables, con precio", "Mediana y tasa por precio"), ("L2 todas variables, con precio", "Mediana y tasa por precio")]
    filas = []
    for g, f in medidas.items():
        for a, b in pares:
            d = (f(ac[a]) - f(ac[b])).to_numpy()
            lo, hi = np.percentile(peso @ d, [2.5, 97.5])
            filas.append({"preguntas": g, "metodo": a, "contra": b, "precision": f(ac[a]).mean(), "precision_contra": f(ac[b]).mean(),
                          "diferencia": d.mean(), "ic95_bajo": lo, "ic95_alto": hi})
    r = pd.DataFrame(filas).round(2)
    r.to_csv(AQUI / "resultado.csv", index=False, encoding="utf-8-sig")
    print(len(resto), "personas, ninguna de prueba:", not set(resto) & set(prueba)); print(r.to_string())
