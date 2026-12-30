"""Compara el LoRA de la ronda 1 con las referencias, en las 200 personas y 20 preguntas del piloto.

La meta de esta ronda es la regresión L2 entrenada con las MISMAS 300 personas del LoRA (fijado antes de
ver resultados). La de 1857 personas (70.32) es la referencia de la ronda completa. El 70.28 del piloto es
otro modelo: 5 pliegues, con ~1645 personas de entrenamiento que incluyen a otras personas de prueba.
Exploratorio: la regresión de 300 personas con solo las 30 variables del perfil del LoRA.

Genera ronda1/resultado_ronda1.csv, aporte_personal.csv y por_tarea.csv.
--simular prueba el código con probabilidades al azar y no guarda nada.
"""
import sys
import warnings

from datos_lora import AQUI, N_VARIABLES, RAIZ, personas

for d in ("hibrido", "sin_costo"):
    sys.path.insert(0, str(RAIZ / d))
import modelo_estadistico as me  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fase0 import crudas, poblacion  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

SALIDA = AQUI / "ronda1"
A, B = "a: LoRA, más probable", "b: LoRA, menor error esperado"
COMUN, MEDIANA, L2 = "Lo más común", "Mediana por pregunta", "Regresión L2 (1857 personas, sin las de prueba)"
L2_5, L2_300 = "Regresión L2 (5 pliegues, como en el piloto)", "Regresión L2 (las mismas 300 personas del LoRA)"
L2_30 = "Regresión L2 (300 personas, las 30 variables del LoRA)"
L2_OPT = "Regresión L2 de menor error esperado (1857 personas)"
SIMULAR = "--simular" in sys.argv


def optima(p):
    v = np.arange(len(p))
    return (np.abs(v[:, None] - v) @ np.asarray(p)).argmin() + 1


def regresiones(y, X, ancho, prueba, entrena300, g, treinta):
    warnings.filterwarnings("ignore")
    hay = ~np.isnan(y)
    s = np.full((5, len(y)), np.nan)

    def ajusta(tr, te):
        xt, xv = me.escalar(X[tr], X[te])
        m = me.logistica(xt, y[tr])
        return m, xv
    te = np.where(prueba & hay)[0]
    m, xv = ajusta(np.where(~prueba & hay)[0], te)
    s[0, te], s[3, te] = m.predict(xv), me.optima(m, xv, ancho)
    m, xv = ajusta(np.where(entrena300 & hay)[0], te)
    s[2, te] = m.predict(xv)
    tr = np.where(entrena300 & hay)[0]
    xt, xv = me.escalar(X[tr][:, treinta], X[te][:, treinta])
    s[4, te] = me.logistica(xt, y[tr]).predict(xv)
    for k in range(me.PLIEGUES):
        tk = np.where((g == k) & prueba & hay)[0]
        m, xv = ajusta(np.where((g != k) & hay)[0], tk)
        s[1, tk] = m.predict(xv)
    return s


def main():
    aciertos, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    ranking = pd.read_csv(RAIZ / "seleccion/ranking.csv")
    cols = [c for c in y if c in set(ranking.loc[ranking["elegida"], "pregunta"])]
    prueba, entrena, _ = personas()
    pids, todos = np.sort(prueba), y.index
    Y, tareas, ancho = y.loc[pids, cols], tareas[cols], ancho[cols]
    if SIMULAR:
        rng = np.random.default_rng(0)
        largo = Y.rename_axis("pid").reset_index().melt("pid", var_name="pregunta", value_name="respuesta").dropna()
        prob = pd.concat([largo.assign(perfil=q) for q in ("propio", "ajeno")])
        for c in ("original", "invertido", "probabilidades"):
            prob[c] = [rng.dirichlet(np.ones(int(ancho[q]) + 1)) for q in prob["pregunta"]]
    else:
        prob = pd.read_parquet(SALIDA / "probabilidades.parquet")
    assert set(prob["pid"]) == set(pids) and set(prob["pregunta"]) == set(cols)
    tabla = lambda q, f: prob[prob["perfil"] == q].assign(v=lambda d: d["probabilidades"].map(f)).pivot(
        index="pid", columns="pregunta", values="v").loc[pids, cols].astype(float)
    mayor = lambda p: int(np.argmax(p)) + 1
    pred = {A: tabla("propio", mayor), B: tabla("propio", optima)}
    ajeno = {A: tabla("ajeno", mayor), B: tabla("ajeno", optima)}

    real = crudas(me.PRINCIPAL, "responses_wave1_3_formatted.csv").loc[todos, cols]
    moda, mediana, _ = poblacion(real, real)
    pred[COMUN], pred[MEDIANA] = moda.loc[pids], mediana.loc[pids]
    x, variables, _ = me.entradas(todos)
    X = x.to_numpy(float)
    top = pd.read_csv(RAIZ / "sin_costo/importancia_variables.csv").nlargest(N_VARIABLES, "perdida_l2")["variable"]
    treinta = np.isin(variables, top)
    assert len(set(variables[treinta])) == N_VARIABLES
    g = np.random.default_rng(me.SEMILLA).permutation(len(todos)) % me.PLIEGUES
    sal = Parallel(n_jobs=me.PROCESOS)(delayed(regresiones)(
        y[c].to_numpy(float), X, ancho[c], np.isin(todos, pids), np.isin(todos, entrena), g, treinta) for c in cols)
    for i, n in enumerate((L2, L2_5, L2_300, L2_OPT, L2_30)):
        pred[n] = pd.DataFrame({c: s[i] for c, s in zip(cols, sal)}, index=todos).loc[pids]

    medir = lambda p: 100 * (1 - (p - Y).abs() / ancho)
    ac = {n: medir(p) for n, p in pred.items()}
    assert all(t.notna().equals(Y.notna()) for t in [*ac.values(), *map(medir, ajeno.values())])
    ac["Azar"], ac["Test-retest (ola 4)"] = (100 * aciertos[n].loc[pids, cols] for n in ("Azar", "Test-retest"))
    persona = lambda t: t.T.groupby(tareas).mean().T.mean(axis=1)
    peso = np.random.default_rng(42).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), 2000) / len(pids)
    ic = lambda d: np.percentile(peso @ d.to_numpy(float), [2.5, 97.5])
    veredicto = lambda lo, hi: "sí" if lo > 0 else "no" if hi < 0 else "no concluyente"

    s = {n: persona(t) for n, t in ac.items()}
    filas = []
    for n, p in s.items():
        lo, hi = ic(p)
        f = {"metodo": n, "personas": len(p), "precision": p.mean(), "ic95_bajo": lo, "ic95_alto": hi}
        if n != B:
            lo, hi = ic(s[B] - p)
            f |= {"b_menos_metodo": (s[B] - p).mean(), "dif_bajo": lo, "dif_alto": hi, "b_supera": veredicto(lo, hi)}
        filas.append(f)
    r = pd.DataFrame(filas).set_index("metodo").sort_values("precision", ascending=False)
    ap = []
    for m in (A, B):
        t = medir(pred[m]) - medir(ajeno[m])
        d = persona(t)
        lo, hi = ic(d)
        ap.append({"metodo": m, "tarea": "total", "aporte_personal": d.mean(), "ic95_bajo": lo, "ic95_alto": hi,
                   "positivo": veredicto(lo, hi), "pct_respuestas_que_cambian":
                   100 * (pred[m] != ajeno[m])[Y.notna()].sum().sum() / Y.notna().sum().sum()})
        ap += [{"metodo": m, "tarea": k, "aporte_personal": v.mean()} for k, v in t.T.groupby(tareas).mean().T.items()]
    ap = pd.DataFrame(ap)
    pt = pd.DataFrame({n: ac[n].T.groupby(tareas).mean().T.mean() for n in r.index})
    if not SIMULAR:
        r.round(3).to_csv(SALIDA / "resultado_ronda1.csv", encoding="utf-8-sig")
        ap.round(3).to_csv(SALIDA / "aporte_personal.csv", index=False, encoding="utf-8-sig")
        pt.round(2).to_csv(SALIDA / "por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    def linea(q, m):
        z = r.loc[m]
        return f"{q} {z['b_supera'].upper()}: {z['b_menos_metodo']:+.2f} ({z['dif_bajo']:+.2f} a {z['dif_alto']:+.2f}); {m} = {z['precision']:.2f}"
    if SIMULAR:
        print("SIMULACIÓN: probabilidades al azar")
    print(f"200 personas, 20 preguntas. b = {r.loc[B, 'precision']:.2f} ({r.loc[B, 'ic95_bajo']:.2f} a {r.loc[B, 'ic95_alto']:.2f}); a = {r.loc[A, 'precision']:.2f}")
    print(linea("¿b supera a la regresión L2 con las mismas 300 personas (meta)?", L2_300))
    print(linea("¿Y a la de 1857 personas (meta de la ronda completa)?", L2))
    print(linea("¿Y a la mediana?", MEDIANA))
    print(linea("¿Y a lo más común?", COMUN))
    z = ap.query("metodo == @B and tarea == 'total'").iloc[0]
    print(f"¿Aporte personal de b positivo? {z['positivo'].upper()}: {z['aporte_personal']:+.2f} ({z['ic95_bajo']:+.2f} a {z['ic95_alto']:+.2f})")
    if not SIMULAR:
        t = (SALIDA / "tiempo_entrenamiento.txt").read_text(encoding="utf-8").strip().split("\n")
        print(f"{t[-1]}. {t[2]}")
    print("PARO: " + {"sí": "b supera la meta (300 personas); esperar confirmación para la ronda completa",
                      "no": "b NO supera la meta (300 personas); no entrenar la ronda completa sin confirmación",
                      "no concluyente": "no se demuestra que b supere la meta (300 personas); no entrenar la ronda completa "
                                        "sin confirmación"}[r.loc[L2_300, "b_supera"]])
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        d = s[L2] - s[L2_5]
        distinta = (pred[L2] != pred[L2_5])[Y.notna()]
        print(f"1857 personas menos 5 pliegues: {d.mean():+.3f} ({ic(d)[0]:+.2f} a {ic(d)[1]:+.2f}); predicciones distintas "
              f"{int(distinta.sum().sum())} de {int(Y.notna().sum().sum())}; entrenamiento por pliegue "
              f"{[int((g != k).sum()) for k in range(5)]}, con personas de prueba dentro {[int(((g != k) & np.isin(todos, pids)).sum()) for k in range(5)]}")
        print(r.round(2).to_string()); print(ap.round(2).to_string()); print(pt.round(1).to_string())
        for c in ("original", "invertido"):
            t = prob[prob["perfil"] == "propio"].assign(v=lambda d: d[c].map(optima)).pivot(index="pid", columns="pregunta", values="v").loc[pids, cols]
            print(c, round(persona(medir(t.astype(float))).mean(), 2))
        q = prob[prob["perfil"] == "propio"]
        print("Misma opción al invertir:", round(100 * (q["original"].map(np.argmax) == q["invertido"].map(np.argmax)).mean(), 1), "%")


if __name__ == "__main__":
    main()
