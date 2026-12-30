"""Compara Qwen2.5-3B con las referencias en las 200 personas de la mitad B.

Precisión = 1 - |predicción - respuesta| / rango, contra las olas 1-3; pregunta -> tarea -> persona.
Principal: las 20 preguntas elegidas en seleccion/. Exploratorio: las otras 84.

Referencias, siempre sin la persona evaluada:
  c, e  moda y mediana de las otras 2056 personas
  d     moda de su celda edad x sexo x región (mínimo 10 personas; si no, edad x sexo; si no, todas)
  f     regresión L2 de sin_costo/, en sus mismos 5 pliegues: la persona no está en el entrenamiento
  g     compras: lo que hace la mayoría con ese producto a ese precio. Se compara solo en compras (g) y
        también en el conjunto, junto con la mediana en lo demás (e+g)
f no ve el precio y el LLM sí. Por eso agrego "f+": la misma regresión con respuesta de menor error
esperado y el modelo de compras con precio de sin_costo/. Es el mejor modelo estadístico que hay.

Genera resumen_20.csv, resumen_84.csv, aporte_personal.csv, calibracion.csv, deportaciones.csv y
por_tarea.csv. --simular prueba el código con probabilidades al azar y no guarda nada.
"""
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
for d in (RAIZ, RAIZ / "hibrido", RAIZ / "sin_costo"):
    sys.path.insert(0, str(d))
import modelo_estadistico as me  # noqa: E402  (fija los hilos antes de cargar numpy)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fase0 import crudas, poblacion  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

SEMILLA, REPLICAS = 42, 2000
A, B = "a: LLM, más probable", "b: LLM, menor error esperado"
C, D, E, F = "c: lo más común", "d: más común por demografía", "e: mediana", "f: regresión L2"
EG, FM = "e+g: mediana y tasa por precio", "f+: regresión óptima y compras con precio"
DEPORTACIONES = "False Cons. self _9"
SIMULAR = "--simular" in sys.argv


def optima(p):
    v = np.arange(len(p))
    return (np.abs(v[:, None] - v) @ np.asarray(p)).argmin() + 1


def regresion(y, X, ancho, g, quienes, demograficas):
    """Predicción fuera de muestra para `quienes`: más probable, óptima, y solo con demografía."""
    warnings.filterwarnings("ignore")
    s = np.full((3, len(y)), np.nan)
    for k in range(me.PLIEGUES):
        tr = np.where((g != k) & ~np.isnan(y))[0]
        te = np.where((g == k) & ~np.isnan(y) & quienes)[0]
        if len(te):
            xt, xv = me.escalar(X[tr], X[te])
            m = me.logistica(xt, y[tr])
            s[0, te], s[1, te] = m.predict(xv), me.optima(m, xv, ancho)
            if demograficas is not None:
                xt, xv = me.escalar(X[tr][:, demograficas], X[te][:, demograficas])
                s[2, te] = me.logistica(xt, y[tr]).predict(xv)
    return s


def comun_demografia(real, demo, pids):
    """Moda de la celda sin la persona evaluada."""
    claves = [demo[v].astype(int).astype(str).agg("|".join, axis=1) for v in (["QID13", "QID12", "QID11"], ["QID13", "QID12"])]
    pred = pd.DataFrame(np.nan, index=pids, columns=real.columns)
    for c in real:
        y = real[c].dropna()
        for p in pids[np.isin(pids, y.index)]:
            otros = y.drop(p)
            for k in claves:
                celda = otros[(k[otros.index] == k[p]).to_numpy()]
                if len(celda) >= me.MINIMO:
                    break
            else:
                celda = otros
            v, n = np.unique(celda, return_counts=True)
            pred.at[p, c] = v[n.argmax()]
    return pred


def main():
    aciertos, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    ranking = pd.read_csv(RAIZ / "seleccion/ranking.csv")
    elegidas = ranking.loc[ranking["elegida"], "pregunta"].tolist()
    cols = [c for c in y if c in set(ranking["pregunta"])]
    pids = np.sort(pd.read_csv(AQUI / "piloto_B.csv")["pid"].to_numpy())
    todos, Y = y.index, y.loc[pids, cols]
    if SIMULAR:
        rng = np.random.default_rng(0)
        largo = Y.rename_axis("pid").reset_index().melt("pid", var_name="pregunta", value_name="respuesta").dropna()
        prob = pd.concat([largo.assign(perfil=q, probabilidades=[rng.dirichlet(np.ones(int(ancho[c]) + 1))
                          for c in largo["pregunta"]]) for q in ("propio", "ajeno")])
        prob["opciones"] = [list(map(str, range(len(p)))) for p in prob["probabilidades"]]
    else:
        prob = pd.read_parquet(AQUI / "probabilidades.parquet")
    assert set(prob["pid"]) == set(pids)
    cols = [c for c in cols if c in set(prob["pregunta"])]
    resto = [c for c in cols if c not in elegidas]
    Y, tareas, ancho_c = Y[cols], tareas[cols], ancho[cols]
    compras = [c for c in cols if c.startswith(me.COMPRA)]

    # ---- LLM ----
    prob["a"] = [int(np.argmax(p)) + 1 for p in prob["probabilidades"]]
    prob["b"] = [optima(p) for p in prob["probabilidades"]]
    tabla = lambda q, v: prob[prob["perfil"] == q].pivot(index="pid", columns="pregunta", values=v).loc[pids, cols].astype(float)
    pred = {A: tabla("propio", "a"), B: tabla("propio", "b")}
    ajeno = {A: tabla("ajeno", "a"), B: tabla("ajeno", "b")}

    # ---- Referencias ----
    real = crudas(me.PRINCIPAL, "responses_wave1_3_formatted.csv").loc[todos, cols]
    moda, mediana, _ = poblacion(real, real)
    pred[C], pred[E] = moda.loc[pids], mediana.loc[pids]
    pred[EG] = pred[E].copy()
    pred[EG][compras] = poblacion(real[compras], real[compras], por_precio=True)[0].loc[pids]
    x, variables, demo = me.entradas(todos)
    pred[D] = comun_demografia(real, demo, pids)
    X = x.to_numpy(float)
    g = np.random.default_rng(me.SEMILLA).permutation(len(todos)) % me.PLIEGUES  # los pliegues de sin_costo/
    dentro = np.isin(todos, pids)
    demograficas = np.array(["(ola" not in v for v in variables])
    sal = Parallel(n_jobs=me.PROCESOS)(delayed(regresion)(
        y[c].to_numpy(float), X, ancho[c], g, dentro, demograficas if c == DEPORTACIONES else None) for c in cols)
    f, fo = (pd.DataFrame({c: s[i] for c, s in zip(cols, sal)}, index=todos).loc[pids] for i in (0, 1))
    pred[F], pred[FM] = f, fo
    f_demo = pd.Series(sal[cols.index(DEPORTACIONES)][2], index=todos)[pids]
    todas_compras = [c for c in y if c.startswith(me.COMPRA)]
    largo = pd.concat([pd.DataFrame({"i": np.arange(len(todos)), "p": n, "r": me.precios_de(c, todos).to_numpy(),
                                    "y": y[c].to_numpy()}) for n, c in enumerate(todas_compras)]).dropna()
    arg = ((largo["y"] == 1).to_numpy(float), largo["p"].to_numpy(), largo["r"].to_numpy(), largo["i"].to_numpy())
    mc = np.full((len(todos), len(todas_compras)), np.nan)
    modelo_compras = "Modelo con producto, precio, puntajes e interacciones"
    nadie = [np.arange(len(todos))]  # el intercambio de personas no se usa aquí
    for te, propio, _ in Parallel(n_jobs=min(3, me.PLIEGUES))(delayed(me.compras_pliegue)(
            *arg, X, np.where(g != k)[0], np.where(g == k)[0], nadie) for k in range(me.PLIEGUES)):
        mc[arg[3][te], arg[1][te]] = np.where(propio[modelo_compras] == 1, arg[0][te], 1 - arg[0][te])
    mc = pd.DataFrame(np.where(np.isnan(mc), np.nan, 2 - mc), index=todos, columns=todas_compras).loc[pids]
    pred[FM][compras] = mc[compras]

    ac = {n: 100 * (1 - (p - Y).abs() / ancho_c) for n, p in pred.items()}
    aj = {n: 100 * (1 - (p - Y).abs() / ancho_c) for n, p in ajeno.items()}
    for n, t in [*ac.items(), *aj.items()]:
        if not t.notna().equals(Y.notna()):
            raise ValueError(f"{n}: cobertura distinta de la verdad")
    ac["Test-retest (ola 4)"] = 100 * aciertos["Test-retest"].loc[pids, cols]

    peso = np.random.default_rng(SEMILLA).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), REPLICAS)

    def ic(d):
        s = d.notna().to_numpy()
        w = peso[:, s]
        return np.percentile(w @ d[s].to_numpy(float) / w.sum(axis=1), [2.5, 97.5])
    persona = lambda t, q: t[q].T.groupby(tareas[q]).mean().T.mean(axis=1)
    veredicto = lambda lo, hi: "sí" if lo > 0 else "no" if hi < 0 else "no concluyente"

    def resumen(q, mide=persona):
        s = {n: mide(t, q) for n, t in ac.items()}
        solo = [c for c in q if c in compras]
        filas = []
        for n, p in s.items():
            lo, hi = ic(p)
            fila = {"metodo": n, "personas": int(p.notna().sum()), "preguntas": len(q), "precision": p.mean(),
                    "ic95_bajo": lo, "ic95_alto": hi}
            if n != B:
                d = s[B] - p
                lo, hi = ic(d)
                fila |= {"b_menos_metodo": d.mean(), "dif_bajo": lo, "dif_alto": hi, "b_supera": veredicto(lo, hi)}
            filas.append(fila)
        if solo and mide is persona:
            for n, et in ((B, "solo compras: b"), (EG, "solo compras: g, tasa por producto y precio"), (F, "solo compras: f"),
                          (FM, "solo compras: f+, con precio")):
                p, d = ac[n][solo].mean(axis=1), (ac[B] - ac[n])[solo].mean(axis=1)
                lo, hi = ic(p)
                fila = {"metodo": et, "personas": int(p.notna().sum()), "preguntas": len(solo), "precision": p.mean(),
                        "ic95_bajo": lo, "ic95_alto": hi}
                if n != B:
                    lo, hi = ic(d)
                    fila |= {"b_menos_metodo": d.mean(), "dif_bajo": lo, "dif_alto": hi, "b_supera": veredicto(lo, hi)}
                filas.append(fila)
        return pd.DataFrame(filas).set_index("metodo")

    conjuntos = {"20 elegidas": elegidas, "84 restantes": resto} if resto else {"20 elegidas": elegidas}
    R = {n: resumen(q) for n, q in conjuntos.items()}
    sin_dep = resumen([c for c in elegidas if c != DEPORTACIONES])
    ap = []
    for n, q in [*conjuntos.items(), ("20 elegidas sin deportaciones", [c for c in elegidas if c != DEPORTACIONES]),
                 *((c.strip(), [c]) for c in elegidas)]:
        for m in (A, B):
            d = persona(ac[m], q) - persona(aj[m], q)
            lo, hi = ic(d)
            cambia = (pred[m][q] != ajeno[m][q])[Y[q].notna()].sum().sum() / Y[q].notna().sum().sum()
            ap.append({"preguntas": n, "metodo": m, "personas": int(d.notna().sum()), "aporte_personal": d.mean(),
                       "ic95_bajo": lo, "ic95_alto": hi, "positivo": veredicto(lo, hi), "pct_respuestas_que_cambian": 100 * cambia})
    ap = pd.DataFrame(ap)

    cal = []
    for c, h in prob[prob["perfil"] == "propio"].groupby("pregunta"):
        p = np.stack(h["probabilidades"])
        for o in range(p.shape[1]):
            cal.append({"conjunto": "20 elegidas" if c in elegidas else "84 restantes", "tarea": tareas[c], "pregunta": c,
                        "opcion": o + 1, "texto_opcion": h["opciones"].iloc[0][o], "personas": len(h),
                        "probabilidad_llm": p[:, o].mean(), "frecuencia_real": (h["respuesta"] == o + 1).mean()})
    cal = pd.DataFrame(cal)
    cal["diferencia"] = cal["probabilidad_llm"] - cal["frecuencia_real"]

    ac["f solo con demografía (incluye partido e ideología)"] = pd.DataFrame(
        {DEPORTACIONES: 100 * (1 - (f_demo - Y[DEPORTACIONES]).abs() / ancho_c[DEPORTACIONES])})
    dep = resumen([DEPORTACIONES], lambda t, q: t[q[0]]).drop(index=[EG])
    pt = pd.DataFrame({(k, n): t[q].T.groupby(tareas[q]).mean().T.mean() for k, q in conjuntos.items()
                       for n, t in ac.items() if set(q) <= set(t)})

    if not SIMULAR:
        R["20 elegidas"].round(3).to_csv(AQUI / "resumen_20.csv", encoding="utf-8-sig")
        if resto:
            R["84 restantes"].round(3).to_csv(AQUI / "resumen_84.csv", encoding="utf-8-sig")
        ap.round(3).to_csv(AQUI / "aporte_personal.csv", index=False, encoding="utf-8-sig")
        cal.round(4).to_csv(AQUI / "calibracion.csv", index=False, encoding="utf-8-sig")
        dep.round(3).to_csv(AQUI / "deportaciones.csv", encoding="utf-8-sig")
        pt.round(2).to_csv(AQUI / "por_tarea.csv", encoding="utf-8-sig")

    # Resumen: máximo 12 líneas
    r = R["20 elegidas"]
    def linea(pregunta, m):
        z = r.loc[m]
        return (f"{pregunta} {z['b_supera'].upper()}: {z['b_menos_metodo']:+.2f} ({z['dif_bajo']:+.2f} a {z['dif_alto']:+.2f}); "
                f"{m} = {z['precision']:.2f}")
    if SIMULAR:
        print("SIMULACIÓN: probabilidades al azar")
    print(f"{len(pids)} personas de la mitad B; en las 20 elegidas b = {r.loc[B, 'precision']:.2f}, a = {r.loc[A, 'precision']:.2f}")
    print(linea("¿b supera a la mediana?", E))
    print(linea("¿b supera a g, en compras?", "solo compras: g, tasa por producto y precio"))
    print(linea("¿b supera a lo más común?", C))
    print(linea("¿b supera a la demografía?", D))
    print(linea("¿b supera al modelo estadístico?", F))
    z = ap[(ap["preguntas"] == "20 elegidas") & (ap["metodo"] == B)].iloc[0]
    print(f"¿Aporte personal de b positivo? {z['positivo'].upper()}: {z['aporte_personal']:+.2f} ({z['ic95_bajo']:+.2f} a {z['ic95_alto']:+.2f})")
    print(f"Deportaciones: b {dep.loc[B, 'precision']:.1f}, f {dep.loc[F, 'precision']:.1f}, demografía {dep.loc[D, 'precision']:.1f}")
    if resto:
        q = R["84 restantes"]
        print(f"84 restantes (exploratorio): b {q.loc[B, 'precision']:.2f}, mediana {q.loc[E, 'precision']:.2f}, f {q.loc[F, 'precision']:.2f}")
    if not SIMULAR:
        print((AQUI / "tiempo_104.txt").read_text(encoding="utf-8").strip().split("\n")[-1])
    print("PARO: " + ("b supera a f" if r.loc[F, "b_supera"] == "sí" else "b NO supera al modelo estadístico; no seguir sin confirmación"))
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        for n, q in {**R, "20 sin deportaciones": sin_dep, "deportaciones": dep}.items():
            print("\n" + n); print(q.round(2).to_string())
        print(ap.round(2).to_string())
        print(cal.groupby("conjunto")["diferencia"].apply(lambda s: 100 * s.abs().mean()).round(1).to_dict())
        print(pt["20 elegidas"].round(1).to_string())
        print(cal[cal["pregunta"] == DEPORTACIONES].round(3).to_string())
        # Control: f debe reproducir sin_costo/ y seleccion/ en orden de magnitud; c y e, a fase0
        print("Compras, prob. media de 'Sí':", cal[cal["pregunta"].isin(compras) & (cal["opcion"] == 1)][["probabilidad_llm", "frecuencia_real"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
