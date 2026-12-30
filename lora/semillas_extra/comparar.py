"""Las cuatro semillas del LoRA contra la regresión L2 con precio, en las mismas 200 personas y 10 ítems.

Definido antes de ver las semillas 123 y 2024: se reportan todas las semillas y su promedio, sin descartar ninguna.
Exploratorio: (1) promediar las probabilidades de los cuatro LoRA; (2) promediar a partes iguales (peso fijo,
no ajustado) las probabilidades de la regresión con precio y las de los LoRA. Todas con menor error esperado.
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
CARPETAS = {42: ANTES, 7: AQUI.parent / "ronda_semilla7", 123: AQUI / "semilla_123", 2024: AQUI / "semilla_2024"}
REF, REF_OPT = "Regresión L2 con precio (regla)", "Regresión L2 con precio, menor error"
lista = lambda n: (ANTES / n).read_text(encoding="utf-8").split("\n")


def regresion(y, X, precio, k, prueba):
    """Igual que an.regresiones con precio, pero devuelve las probabilidades."""
    tr, te = np.where(~prueba & ~np.isnan(y))[0], np.where(prueba & ~np.isnan(y))[0]
    xt, xv = me.escalar(X[tr], X[te])
    if precio is not None:
        a, b = me.escalar(precio[tr, None], precio[te, None])
        xt, xv = np.hstack([xt, 3 * a]), np.hstack([xv, 3 * b])
    m = me.logistica(xt, y[tr])
    p = np.zeros((len(te), k))
    p[:, m.classes_.astype(int) - 1] = m.predict_proba(xv)
    return te, p


if __name__ == "__main__":
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    pids, cols, todos = np.sort(an.personas()[0]), lista("items_10.txt"), y.index
    Y, tareas, ancho = y.loc[pids, cols], tareas[cols], ancho[cols]
    prob = {}  # método -> {(persona, pregunta): probabilidades}
    ajeno = {}
    for s, f in CARPETAS.items():
        d = pd.read_parquet(f / "probabilidades.parquet")
        for q, dest in (("propio", prob), ("ajeno", ajeno)):
            g = d[d["perfil"] == q]
            dest[f"LoRA semilla {s}"] = {(a, b): np.array(p) for a, b, p in zip(g["pid"], g["pregunta"], g["probabilidades"])}
    loras = list(prob)
    claves = list(prob[loras[0]])
    assert all(set(p) == set(claves) for p in [*prob.values(), *ajeno.values()]) and len(claves) == Y.notna().sum().sum()
    x, variables, _ = me.entradas(todos)
    X = x.to_numpy(float)[:, np.isin(variables, lista("variables_30.txt"))]
    precio = lambda c: me.precios_de(c, todos).to_numpy(float) if c.startswith(me.COMPRA) else None
    sal = Parallel(n_jobs=4)(delayed(regresion)(y[c].to_numpy(float), X, precio(c), int(ancho[c]) + 1, np.isin(todos, pids)) for c in cols)
    prob[REF_OPT] = {(todos[i], c): q for c, (te, p) in zip(cols, sal) for i, q in zip(te, p)}
    mezcla = lambda ms, de=prob: {k: np.mean([de[m][k] for m in ms], axis=0) for k in claves}
    prob["4 LoRA promediados"], ajeno["4 LoRA promediados"] = mezcla(loras), mezcla(loras, ajeno)
    prob["Regresión con precio + 4 LoRA"] = mezcla([REF_OPT, "4 LoRA promediados"])
    for s in loras:
        prob[f"Regresión con precio + {s}"] = mezcla([REF_OPT, s])

    def puntos(p, f=an.optima):
        t = pd.Series({k: f(v) for k, v in p.items()}).unstack().loc[pids, cols]
        ac = 100 * (1 - (t - Y).abs() / ancho)
        assert ac.notna().equals(Y.notna())
        return ac
    ac = {m: puntos(p) for m, p in prob.items()}
    ac[REF] = puntos(prob[REF_OPT], lambda p: int(np.argmax(p)) + 1)
    persona = lambda t: t.T.groupby(tareas).mean().T.mean(axis=1)
    S = {m: persona(t) for m, t in ac.items()}
    assert round(S[REF].mean(), 2) == 73.17 and round(S["LoRA semilla 42"].mean(), 2) == 68.26 and round(S["LoRA semilla 7"].mean(), 2) == 72.62
    S["Media de las 4 semillas"] = sum(S[m] for m in loras) / 4
    A = {m: S[m] - persona(puntos(p)) for m, p in ajeno.items()}
    peso = np.random.default_rng(42).multinomial(200, np.full(200, 1 / 200), 2000) / 200
    ic = lambda d: np.percentile(peso @ d.to_numpy(), [2.5, 97.5])
    filas = []
    pol, com = [c for c in cols if c.startswith("False")], [c for c in cols if c.startswith(me.COMPRA)]
    for m, s in S.items():
        f = {"metodo": m, "precision": s.mean()}
        for n, r in (("regla", REF), ("menor_error", REF_OPT)):
            lo, hi = ic(s - S[r])
            f |= {f"dif_{n}": (s - S[r]).mean(), f"bajo_{n}": lo, f"alto_{n}": hi}
        if m in A:
            lo, hi = ic(A[m]); f |= {"aporte_personal": A[m].mean(), "ap_bajo": lo, "ap_alto": hi}
        if m in ac:
            f |= {"politicas": ac[m][pol].mean(axis=1).mean(), "compras": ac[m][com].mean(axis=1).mean()}
        filas.append(f)
    r = pd.DataFrame(filas).set_index("metodo").sort_values("precision", ascending=False)
    r.round(3).to_csv(AQUI / "comparacion_semillas.csv", encoding="utf-8-sig")
    print(r.round(2).to_string())
    v = np.array([S[m].mean() for m in loras])
    e = 3.182 * v.std(ddof=1) / 2  # t con 3 grados de libertad
    print(f"Entre semillas: media {v.mean():.2f}, desviación {v.std(ddof=1):.2f}, rango {v.min():.2f} a {v.max():.2f}; "
          f"IC 95 % de la media solo por semilla: {v.mean() - e:.2f} a {v.mean() + e:.2f}")
    P = pd.DataFrame({s: pd.read_csv(f / "perdida_por_paso.csv")["perdida"] for s, f in CARPETAS.items()})
    print("Pérdida por tramo de 2000 ejemplos"); print(P.groupby(P.index // 250).mean().round(3).T.to_string())
