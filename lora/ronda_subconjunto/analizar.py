"""LoRA contra referencias en 200 personas de prueba y los 10 ítems elegidos.

REGLA (fijada antes de ver resultados): el LoRA aporta solo si b supera a la regresión L2 de 30 variables
entrenada con las 1857 personas (la que elige la opción más probable), con el IC 95 % sobre cero.
Precisión: pregunta -> tarea -> persona, como en todas las rondas. Se añade el promedio simple por
pregunta como comprobación, porque aquí solo hay 3 tareas y Q172 la vio un tercio de las personas.

Exploratorio, también definido antes: en compras el LoRA ve el precio y la regresión no. "Con precio" agrega
el precio como una variable más, para separar leer el precio de conocer a la persona.

Genera resultado.csv, aporte_personal.csv y por_pregunta.csv. --simular: probabilidades al azar, no guarda.
"""
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent))
from datos_lora import RAIZ, personas  # noqa: E402

for d in ("hibrido", "sin_costo"):
    sys.path.insert(0, str(RAIZ / d))
import modelo_estadistico as me  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fase0 import crudas, poblacion  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

A, B = "a: LoRA, más probable", "b: LoRA, menor error esperado"
COMUN, MEDIANA, META = "Lo más común", "Mediana por pregunta", "Regresión L2, 30 variables (META)"
OPT, TODAS = "Regresión L2, 30 variables, menor error esperado", "Regresión L2, todas las variables"
PRECIO, PRECIO_OPT = "Regresión L2, 30 variables y precio (exploratorio)", "Regresión L2, 30 variables y precio, menor error (exploratorio)"
MED_PRECIO = "Mediana y tasa por precio (exploratorio)"
SIMULAR = "--simular" in sys.argv


def optima(p):
    v = np.arange(len(p))
    return (np.abs(v[:, None] - v) @ np.asarray(p)).argmin() + 1


def regresiones(y, X, treinta, precio, ancho, prueba):
    warnings.filterwarnings("ignore")
    tr, te = np.where(~prueba & ~np.isnan(y))[0], np.where(prueba & ~np.isnan(y))[0]
    s = np.full((5, len(y)), np.nan)
    xt, xv = me.escalar(X[tr][:, treinta], X[te][:, treinta])
    m = me.logistica(xt, y[tr])
    s[0, te], s[1, te] = m.predict(xv), me.optima(m, xv, ancho)
    if precio is not None:  # x3: menos penalización para el precio, como en sin_costo/
        pt, pv = me.escalar(precio[tr, None], precio[te, None])
        xt, xv = np.hstack([xt, 3 * pt]), np.hstack([xv, 3 * pv])
        m = me.logistica(xt, y[tr])
    s[2, te], s[3, te] = m.predict(xv), me.optima(m, xv, ancho)
    xt, xv = me.escalar(X[tr], X[te])
    s[4, te] = me.logistica(xt, y[tr]).predict(xv)
    return s


def main():
    aciertos, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    cols = (AQUI / "items_10.txt").read_text(encoding="utf-8").split("\n")
    prueba, _, _ = personas()
    pids, todos = np.sort(prueba), y.index
    Y, tareas, ancho = y.loc[pids, cols], tareas[cols], ancho[cols]
    if SIMULAR:
        rng = np.random.default_rng(0)
        largo = Y.rename_axis("pid").reset_index().melt("pid", var_name="pregunta", value_name="respuesta").dropna()
        prob = pd.concat([largo.assign(perfil=q) for q in ("propio", "ajeno")])
        for c in ("original", "invertido", "probabilidades"):
            prob[c] = [rng.dirichlet(np.ones(int(ancho[q]) + 1)) for q in prob["pregunta"]]
    else:
        prob = pd.read_parquet(AQUI / "probabilidades.parquet")
    assert set(prob["pid"]) == set(pids) and set(prob["pregunta"]) == set(cols)
    def tabla(q, f, de="probabilidades"):
        d = prob[prob["perfil"] == q]
        return d.assign(v=d[de].map(f)).pivot(index="pid", columns="pregunta", values="v").loc[pids, cols].astype(float)
    mayor = lambda p: int(np.argmax(p)) + 1
    pred = {A: tabla("propio", mayor), B: tabla("propio", optima)}
    ajeno = {A: tabla("ajeno", mayor), B: tabla("ajeno", optima)}

    real = crudas(me.PRINCIPAL, "responses_wave1_3_formatted.csv").loc[todos, cols]
    compras = [c for c in cols if c.startswith(me.COMPRA)]
    moda, mediana, _ = poblacion(real, real)
    pred[COMUN], pred[MEDIANA], pred[MED_PRECIO] = moda.loc[pids], mediana.loc[pids], mediana.loc[pids].copy()
    pred[MED_PRECIO][compras] = poblacion(real[compras], real[compras], por_precio=True)[0].loc[pids]
    x, variables, _ = me.entradas(todos)
    top = (AQUI / "variables_30.txt").read_text(encoding="utf-8").split("\n")
    treinta = np.isin(variables, top)
    assert len(set(variables[treinta])) == 30
    precio = lambda c: me.precios_de(c, todos).to_numpy(float) if c in compras else None
    sal = Parallel(n_jobs=4)(delayed(regresiones)(y[c].to_numpy(float), x.to_numpy(float), treinta, precio(c), ancho[c],
                                                  np.isin(todos, pids)) for c in cols)
    for i, n in enumerate((META, OPT, PRECIO, PRECIO_OPT, TODAS)):
        pred[n] = pd.DataFrame({c: s[i] for c, s in zip(cols, sal)}, index=todos).loc[pids]

    medir = lambda p: 100 * (1 - (p - Y).abs() / ancho)
    ac = {n: medir(p) for n, p in pred.items()}
    assert all(t.notna().equals(Y.notna()) for t in [*ac.values(), *map(medir, ajeno.values())])
    ac["Azar"], ac["Test-retest (ola 4)"] = (100 * aciertos[n].loc[pids, cols] for n in ("Azar", "Test-retest"))
    persona = lambda t: t.T.groupby(tareas).mean().T.mean(axis=1)
    peso = np.random.default_rng(42).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), 2000)

    def ic(d):
        s = d.notna().to_numpy()
        w = peso[:, s]
        return np.percentile(w @ d[s].to_numpy(float) / w.sum(axis=1), [2.5, 97.5])
    veredicto = lambda lo, hi: "sí" if lo > 0 else "no" if hi < 0 else "no concluyente"

    def resumen(mide):
        s = {n: mide(t) for n, t in ac.items()}
        filas = []
        for n, p in s.items():
            lo, hi = ic(p)
            f = {"metodo": n, "personas": int(p.notna().sum()), "precision": p.mean(), "ic95_bajo": lo, "ic95_alto": hi}
            if n != B:
                lo, hi = ic(s[B] - p)
                f |= {"b_menos_metodo": (s[B] - p).mean(), "dif_bajo": lo, "dif_alto": hi, "b_supera": veredicto(lo, hi)}
            filas.append(f)
        return pd.DataFrame(filas).set_index("metodo").sort_values("precision", ascending=False)
    r = resumen(persona)
    simple = resumen(lambda t: t.mean(axis=1))
    politicas = [c for c in cols if c.startswith("False Cons")]
    grupos = {"4 políticas": politicas, "5 compras": compras}
    por_grupo = {n: resumen(lambda t, q=q: t[q].mean(axis=1)) for n, q in grupos.items()}
    ap = []
    for m in (A, B):
        dt = medir(pred[m]) - medir(ajeno[m])
        for n, d in {"total": persona(dt), **{k: dt[q].mean(axis=1) for k, q in grupos.items()}, **{c: dt[c] for c in cols}}.items():
            lo, hi = ic(d)
            q = cols if n == "total" else grupos.get(n, [n])
            ap.append({"metodo": m, "preguntas": n, "personas": int(d.notna().sum()), "aporte_personal": d.mean(),
                       "ic95_bajo": lo, "ic95_alto": hi, "positivo": veredicto(lo, hi), "pct_respuestas_que_cambian":
                       100 * (pred[m][q] != ajeno[m][q])[Y[q].notna()].sum().sum() / Y[q].notna().sum().sum()})
    ap = pd.DataFrame(ap)
    pp = pd.DataFrame({n: ac[n].mean() for n in r.index})
    if not SIMULAR:
        r.join(simple[["precision", "b_menos_metodo", "dif_bajo", "dif_alto", "b_supera"]].add_suffix("_promedio_simple")
               ).round(3).to_csv(AQUI / "resultado.csv", encoding="utf-8-sig")
        ap.round(3).to_csv(AQUI / "aporte_personal.csv", index=False, encoding="utf-8-sig")
        pp.round(2).to_csv(AQUI / "por_pregunta.csv", index_label="pregunta", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    def linea(q, m, r=r):
        z = r.loc[m]
        return f"{q} {z['b_supera'].upper()}: {z['b_menos_metodo']:+.2f} ({z['dif_bajo']:+.2f} a {z['dif_alto']:+.2f}); {m} = {z['precision']:.2f}"
    if SIMULAR:
        print("SIMULACIÓN: probabilidades al azar")
    print(f"200 personas, 10 ítems. b = {r.loc[B, 'precision']:.2f} ({r.loc[B, 'ic95_bajo']:.2f} a {r.loc[B, 'ic95_alto']:.2f}); a = {r.loc[A, 'precision']:.2f}")
    print(linea("¿b supera a la regresión L2?", META))
    print(linea("¿Y con promedio simple por pregunta?", META, simple))
    print(linea("¿Y si la regresión también ve el precio?", PRECIO))
    print(linea("¿Y a la mediana?", MEDIANA))
    print(linea("¿Y a lo más común?", COMUN))
    z = ap[(ap["metodo"] == B) & (ap["preguntas"] == "total")].iloc[0]
    print(f"¿Aporte personal de b positivo? {z['positivo'].upper()}: {z['aporte_personal']:+.2f} ({z['ic95_bajo']:+.2f} a {z['ic95_alto']:+.2f})")
    if not SIMULAR:
        print((AQUI / "tiempo_entrenamiento.txt").read_text(encoding="utf-8").strip().split("\n")[-1])
    print("DECISIÓN: " + {"sí": "el LoRA aporta: supera a la regresión L2", "no": "el LoRA pierde contra la regresión L2",
                          "no concluyente": "el LoRA empata con la regresión L2; no aporta"}[r.loc[META, "b_supera"]])
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        for n, q in {"principal": r, "promedio simple": simple, **por_grupo}.items():
            print("\n" + n); print(q.round(2).to_string())
        print(ap.round(2).to_string())
        print(pp.rename(index=lambda c: c[:32]).rename(columns=lambda c: c[:26]).round(1).T.to_string())
        q = prob[prob["perfil"] == "propio"]
        for c in ("original", "invertido"):
            print(c, round(persona(medir(tabla("propio", optima, c))).mean(), 2))
        print("Misma opción al invertir:", round(100 * (q["original"].map(np.argmax) == q["invertido"].map(np.argmax)).mean(), 1), "%")


if __name__ == "__main__":
    main()
