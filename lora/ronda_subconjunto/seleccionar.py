"""Elige 10 ítems y 30 variables usando solo las 1857 personas de entrenamiento.

Ítems: aporte = precisión de la regresión L2 con datos personales menos la misma regresión sin ellos (que
predice siempre lo más común), en 5 pliegues dentro de entrenamiento. Se eligen los 10 mayores de los 104.
Variables: mismo cálculo que perdida_l2 de sin_costo/ (las 122 preguntas, 17 tareas; pérdida al revolver
una variable entre personas del pliegue, 2 veces), pero sin las 200 personas de prueba.

Genera ranking_entrenamiento.csv, items_10.txt, importancia_entrenamiento.csv y variables_30.txt.
"""
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent))
from datos_lora import RAIZ, personas  # noqa: E402

sys.path.insert(0, str(RAIZ / "sin_costo"))
import modelo_estadistico as me  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

N_ITEMS, N_VARIABLES, REVUELTOS = 10, 30, 2


def una(y, X, ancho, minimo, maximo, numerica, g, k, ajenos, variables, unicas):
    warnings.filterwarnings("ignore")
    tr, te = (np.where(s & ~np.isnan(y))[0] for s in (g != k, g == k))
    xt, xv = me.escalar(X[tr], X[te])
    if numerica:
        m = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(xt, y[tr])
        f = lambda z: np.clip(np.round(m.predict(z)), minimo, maximo)
    else:
        f = me.logistica(xt, y[tr]).predict
    ac = lambda p: 100 * (1 - np.abs(p - y[te]) / ancho)
    v, n = np.unique(y[tr], return_counts=True)
    propia = ac(f(xv))
    imp, ajena = np.zeros((len(te), len(unicas))), []
    for a in ajenos:
        z = me.escalar(X[tr], X[a[te]])[1]
        ajena.append(ac(f(z)))
        m3 = np.repeat(xv[None], len(unicas), axis=0)
        for j, var in enumerate(unicas):
            m3[j][:, variables == var] = z[:, variables == var]
        imp += (propia - ac(f(m3.reshape(-1, xv.shape[1])).reshape(len(unicas), -1))).T / len(ajenos)
    return te, propia, ac(np.full(len(te), v[n.argmax()])), np.mean(ajena, axis=0), imp


def main():
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    prueba, _, resto = personas()
    y = y.loc[np.sort(resto)]  # desde aquí, las 200 de prueba no existen
    assert len(y) == 1857 and not set(y.index) & set(prueba)
    x, variables, _ = me.entradas(y.index)
    X, unicas = x.to_numpy(float), np.unique(variables)
    rng = np.random.default_rng(42)
    g = rng.permutation(len(y)) % 5
    ajenos = []
    for d in range(1, REVUELTOS + 1):
        a = np.empty(len(y), int)
        for k in range(5):
            o = rng.permutation(np.where(g == k)[0])
            a[o] = np.roll(o, d)
        ajenos.append(a)
    rango = me.rangos(y.columns)
    numerica = [ancho[c] >= 20 or c in ("Q164", "Q166", "Q168", "Q170") for c in y]
    trabajos = [(j, k) for j in range(y.shape[1]) for k in range(5)]
    sal = Parallel(n_jobs=8)(delayed(una)(y.iloc[:, j].to_numpy(float), X, ancho.iloc[j], *rango[y.columns[j]], numerica[j],
                                          g, k, ajenos, variables, unicas) for j, k in trabajos)
    P, C, O = (np.full(y.shape, np.nan) for _ in range(3))
    I = np.full((*y.shape, len(unicas)), np.nan)
    for (j, _), (te, p, c, o, i) in zip(trabajos, sal):
        P[te, j], C[te, j], O[te, j], I[te, j] = p, c, o, i

    cand = set(pd.read_csv(RAIZ / "seleccion/ranking.csv")["pregunta"])
    r = pd.DataFrame({"pregunta": y.columns, "tarea": tareas.to_numpy(), "personas": (~np.isnan(P)).sum(axis=0),
                      "precision_l2": np.nanmean(P, axis=0), "precision_sin_datos": np.nanmean(C, axis=0),
                      "aporte": np.nanmean(P - C, axis=0),
                      "aporte_error_estandar": np.nanstd(P - C, axis=0, ddof=1) / np.sqrt((~np.isnan(P)).sum(axis=0)),
                      "aporte_contra_otra_persona": np.nanmean(P - O, axis=0)})
    r = r[r["pregunta"].isin(cand)].sort_values("aporte", ascending=False, kind="stable").reset_index(drop=True)
    assert len(r) == 104
    r["elegida"] = r.index < N_ITEMS
    r.round(3).to_csv(AQUI / "ranking_entrenamiento.csv", index=False, encoding="utf-8-sig")
    (AQUI / "items_10.txt").write_text("\n".join(r["pregunta"].head(N_ITEMS)), encoding="utf-8")

    codigos, nt = pd.factorize(tareas)
    warnings.filterwarnings("ignore")
    por_t = np.stack([np.nanmean(I[:, codigos == k], axis=1) for k in range(len(nt))])
    imp = pd.DataFrame({"variable": unicas, "perdida_l2": por_t.mean(axis=0).mean(axis=0)}).sort_values(
        "perdida_l2", ascending=False)
    imp.round(4).to_csv(AQUI / "importancia_entrenamiento.csv", index=False, encoding="utf-8-sig")
    top = imp["variable"].head(N_VARIABLES).tolist()
    (AQUI / "variables_30.txt").write_text("\n".join(top), encoding="utf-8")
    antes = pd.read_csv(RAIZ / "sin_costo/importancia_variables.csv").nlargest(N_VARIABLES, "perdida_l2")["variable"]

    print(r.head(14).round(2).to_string())
    print("Ejemplos de entrenamiento posibles:", int(r["personas"].head(N_ITEMS).sum()))
    print(f"{len(set(top) & set(antes))} de 30 variables coinciden con las de la ronda 1. Variables: {', '.join(top)}")
    if r["aporte"].iloc[N_ITEMS - 1] < 0:
        sys.exit("ALTO: el décimo ítem tiene aporte negativo")


if __name__ == "__main__":
    main()
