"""EXPLORATORIO: media de las dos semillas con tasa 5e-5, aporte personal y mezcla a partes iguales con la regresión con precio."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "semillas_extra"))
from comparar import REF, REF_OPT, an, lista, me, regresion  # noqa: E402

if __name__ == "__main__":
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    pids, cols, todos = np.sort(an.personas()[0]), lista("items_10.txt"), y.index
    Y, tareas, ancho = y.loc[pids, cols], tareas[cols], ancho[cols]
    x, variables, _ = me.entradas(todos)
    X = x.to_numpy(float)[:, np.isin(variables, lista("variables_30.txt"))]
    precio = lambda c: me.precios_de(c, todos).to_numpy(float) if c.startswith(me.COMPRA) else None
    sal = Parallel(n_jobs=4)(delayed(regresion)(y[c].to_numpy(float), X, precio(c), int(ancho[c]) + 1, np.isin(todos, pids)) for c in cols)
    prob = {REF_OPT: {(todos[i], c): q for c, (te, p) in zip(cols, sal) for i, q in zip(te, p)}}
    ajeno, loras = {}, ["LoRA 5e-5 semilla 42", "LoRA 5e-5 semilla 123"]
    for m in loras:
        d = pd.read_parquet(AQUI / f"semilla_{m.split()[-1]}" / "probabilidades.parquet")
        for q, dest in (("propio", prob), ("ajeno", ajeno)):
            g = d[d["perfil"] == q]
            dest[m] = {(a, b): np.array(p) for a, b, p in zip(g["pid"], g["pregunta"], g["probabilidades"])}
    claves = list(prob[loras[0]])
    assert all(set(p) == set(claves) for p in [*prob.values(), *ajeno.values()])
    mezcla = lambda ms: {k: np.mean([prob[m][k] for m in ms], axis=0) for k in claves}
    prob["2 LoRA promediados"] = mezcla(loras)
    prob["Regresión con precio + 2 LoRA"] = mezcla([REF_OPT, "2 LoRA promediados"])

    def puntos(p, f=an.optima):
        t = pd.Series({k: f(v) for k, v in p.items()}).unstack().loc[pids, cols]
        ac = 100 * (1 - (t - Y).abs() / ancho)
        assert ac.notna().equals(Y.notna())
        return ac
    persona = lambda t: t.T.groupby(tareas).mean().T.mean(axis=1)
    ac = {m: puntos(p) for m, p in prob.items()}
    ac[REF] = puntos(prob[REF_OPT], lambda p: int(np.argmax(p)) + 1)
    S = {m: persona(t) for m, t in ac.items()}
    assert round(S[REF].mean(), 2) == 73.17
    S["Media de las 2 semillas"] = (S[loras[0]] + S[loras[1]]) / 2
    peso = np.random.default_rng(42).multinomial(200, np.full(200, 1 / 200), 2000) / 200
    ic = lambda d: np.percentile(peso @ d.to_numpy(), [2.5, 97.5])
    grupos = {"politicas": [c for c in cols if c.startswith("False")], "compras": [c for c in cols if c.startswith(me.COMPRA)]}
    filas = []
    for m, s in S.items():
        f = {"metodo": m, "precision": s.mean()}
        for n, r in (("regla", REF), ("menor_error", REF_OPT)):
            f[f"dif_{n}"] = (s - S[r]).mean()
            f[f"bajo_{n}"], f[f"alto_{n}"] = ic(s - S[r])
        if m in ajeno:
            d = s - persona(puntos(ajeno[m]))
            f["aporte_personal"] = d.mean()
            f["ap_bajo"], f["ap_alto"] = ic(d)
        if m in ac:
            f |= {g: ac[m][q].mean(axis=1).mean() for g, q in grupos.items()}
        filas.append(f)
    r = pd.DataFrame(filas).set_index("metodo").sort_values("precision", ascending=False)
    r.round(3).to_csv(AQUI / "combinaciones.csv", encoding="utf-8-sig")
    print(r.round(2).to_string())
