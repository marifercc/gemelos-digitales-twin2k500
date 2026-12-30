"""¿Los datos personales predicen las respuestas mejor que "responder siempre lo más común"?

Solo modelos estadísticos: no llama a ninguna API ni modelo de lenguaje.

- Entradas: puntajes de las olas 1-3 y demografía. Ninguna respuesta del holdout, de ninguna ola.
- Verdad: olas 1-3. Métrica del artículo, sin las 4 binarias de anclaje (ver ../precision_gemelos.py).
- 5 pliegues por persona, semilla 42. Todo se estima solo con las personas de entrenamiento.
- Aporte personal: mismas predicciones con las entradas de otra persona del mismo pliegue.

Genera resumen.csv, por_tarea.csv, compras.csv, aporte_personal.csv, aporte_personal_por_tarea.csv
e importancia_variables.csv.

Comprobaciones, que no guardan archivos: --nulo (entradas barajadas entre todas las personas: la
ventaja debe desaparecer) y --semilla=N (otros pliegues). --procesos=N limita los procesos.
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # se paraleliza por pregunta, no dentro de cada modelo
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, RidgeCV  # noqa: E402

AQUI = Path(__file__).parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
from comparar_experimentos import BASE  # noqa: E402
from comparar_gemelos import COMPRA, leer, precios_de  # noqa: E402
from precision_gemelos import PRINCIPAL, calcular_aciertos, constantes, rangos  # noqa: E402

OPCION = dict(o.lstrip("-").split("=") for o in sys.argv[1:] if "=" in o)
NULO = "--nulo" in sys.argv
SEMILLA, PLIEGUES, REPLICAS = int(OPCION.get("semilla", 42)), 5, 2000
PROCESOS = int(OPCION.get("procesos", -1))
COMPROBACION = NULO or SEMILLA != 42
INTERCAMBIOS = 5  # veces que se repite el cambio de persona
CS = (0.0003, 0.003, 0.03)  # fuerza de L2: se elige dentro de entrenamiento
BOOSTING = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=20, random_state=SEMILLA)
MINIMO = 10  # personas por celda demográfica; si hay menos: edad x sexo, y luego todas
NOMINALES = {"QID11": "región", "QID12": "sexo", "QID15": "raza", "QID17": "estado civil", "QID18": "religión",
             "QID20": "partido", "QID24": "empleo"}
ORDINALES = {"QID13": "edad", "QID14": "educación", "QID19": "asistencia religiosa", "QID21": "ingreso",
             "QID22": "ideología (liberal)", "QID23": "tamaño del hogar"}  # QID16: 4 no ciudadanos, no aporta


def entradas(pids):
    """Matriz de entradas y, para cada columna, la variable a la que pertenece."""
    partes = []
    for ola in (1, 2, 3):
        t = pd.read_csv(RAIZ / f"datos/raw_data/wave {ola} scores.csv", low_memory=False).set_index("TWIN_ID").loc[pids]
        for c in t:
            nombre = f"{c.replace('score_', '')} (ola {ola})"
            n = pd.to_numeric(t[c], errors="coerce")
            if c == "score_discount":
                n = np.sign(n) * np.log1p(n.abs())  # va de -1 a 4.5e15
            partes.append(n.rename((nombre, nombre)))
            if (t[c].astype(str) == "no switch").any():
                partes.append((t[c] == "no switch").astype(float).rename((nombre, nombre + ": sin cambio")))
    d = pd.read_csv(RAIZ / "datos/raw_data/wave_1_numbers_anonymized.csv", low_memory=False, dtype=str)
    ids = d.iloc[1]
    d = d.iloc[2:].assign(TWIN_ID=lambda t: t["TWIN_ID"].astype(int)).set_index("TWIN_ID").loc[pids]
    demo = {}
    for q in [*NOMINALES, *ORDINALES]:
        col = [c for c in d if f'"{q}"' in str(ids[c])]
        if len(col) != 1:
            raise ValueError(f"{q}: {col}")
        demo[q] = d[col[0]].astype(float)
    demo = pd.DataFrame(demo)
    oficial = pd.read_csv(RAIZ / "datos/question_catalog_and_human_response_csv/wave1_3_response.csv",
                          usecols=["pid", *demo], low_memory=False).set_index("pid").loc[pids, demo.columns]
    if not np.array_equal(oficial.to_numpy(float), demo.to_numpy(float)):
        raise ValueError("La demografía cruda no coincide con la oficial")
    for q, n in ORDINALES.items():
        partes.append(demo[q].rename((n, n)))
    for q, n in NOMINALES.items():
        for v in np.sort(demo[q].unique())[1 if demo[q].nunique() == 2 else 0:]:
            partes.append((demo[q] == v).astype(float).rename((n, f"{n}={v:.0f}")))
    x = pd.concat(partes, axis=1)
    return x, np.array([c[0] for c in x.columns]), demo


def escalar(entrena, *otros):
    """Imputa la mediana, recorta extremos y estandariza, todo con datos de entrenamiento."""
    med = np.nanmedian(entrena, axis=0)
    llena = lambda a: np.where(np.isnan(a), med, a)
    e = llena(entrena)
    bajo, alto = np.percentile(e, [0.5, 99.5], axis=0)
    raras = bajo == alto  # indicadoras poco frecuentes: no recortar
    bajo[raras], alto[raras] = -np.inf, np.inf
    e = np.clip(e, bajo, alto)
    m, s = e.mean(axis=0), e.std(axis=0)
    s[s == 0] = 1
    return [(np.clip(llena(a), bajo, alto) - m) / s for a in (entrena, *otros)]


def logistica(x, y, semilla=SEMILLA):
    """Logística L2 multinomial; C se elige con 3 pliegues internos por pérdida logarítmica."""
    g = np.random.default_rng(semilla).permutation(len(y)) % 3
    perdida = []
    for c in CS:
        p = 0
        for k in range(3):
            if len(np.unique(y[g != k])) < 2:
                continue
            m = LogisticRegression(C=c, max_iter=300).fit(x[g != k], y[g != k])
            pr = m.predict_proba(x[g == k])
            i = np.searchsorted(m.classes_, y[g == k])
            i = np.minimum(i, len(m.classes_) - 1)
            ok = m.classes_[i] == y[g == k]
            p -= np.log(np.where(ok, pr[np.arange(len(i)), i], 1e-6)).sum()
        perdida.append(p)
    return LogisticRegression(C=CS[int(np.argmin(perdida))], max_iter=500).fit(x, y)


def optima(modelo, x, ancho):
    """Opción que minimiza el error absoluto esperado (la que premia esta métrica)."""
    v = modelo.classes_
    return v[(modelo.predict_proba(x) @ np.abs(v[:, None] - v)).argmin(axis=1)]


def una_pregunta(y, x, ancho, minimo, maximo, numerica, entrena, prueba, ajenos, variables, revueltos):
    """Ajusta y predice una pregunta en un pliegue. Devuelve aciertos propios, ajenos e importancia."""
    warnings.filterwarnings("ignore")
    te = prueba[~np.isnan(y[prueba])]
    tr = entrena[~np.isnan(y[entrena])]
    yt, yv = y[tr], y[te]
    xt, xv = escalar(x[tr], x[te])
    redondeo = lambda p: np.clip(np.round(p), minimo, maximo)
    if numerica:
        lin = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(xt, yt)
        hgb = HistGradientBoostingRegressor(**BOOSTING).fit(xt, yt)
        centro = np.median(yt - lin.predict(xt))
        pred = {"l2": lambda z: redondeo(lin.predict(z)), "boosting": lambda z: redondeo(hgb.predict(z)),
                "optima": lambda z: redondeo(lin.predict(z) + centro)}
        constante = redondeo(yt.mean())
        pesos = np.abs(lin.coef_) / yt.std()
    else:
        log = logistica(xt, yt)
        hgb = HistGradientBoostingClassifier(**BOOSTING).fit(xt, yt)
        pred = {"l2": log.predict, "boosting": hgb.predict, "optima": lambda z: optima(log, z, ancho)}
        v, n = np.unique(yt, return_counts=True)
        constante = v[n.argmax()]
        pesos = np.abs(log.coef_).mean(axis=0)
    ac = lambda p: 1 - np.abs(p - yv) / ancho
    propio = {k: ac(f(xv)) for k, f in pred.items()} | {"constante": ac(np.full(len(yv), constante))}
    otros = [escalar(x[tr], x[a[te]])[1] for a in ajenos]
    ajeno = {k: np.mean([ac(f(z)) for z in otros], axis=0) for k, f in pred.items()}
    # Importancia: cuánto acierto se pierde al revolver una sola variable entre personas
    imp = {k: np.zeros((len(te), len(np.unique(variables)))) for k in ("l2", "boosting")}
    # (todas las variables en una sola matriz: una predicción grande es más rápida que muchas chicas)
    unicas = np.unique(variables)
    for z in otros[:revueltos]:
        m = np.repeat(xv[None], len(unicas), axis=0)
        for j, var in enumerate(unicas):
            m[j][:, variables == var] = z[:, variables == var]
        for k in imp:
            p = pred[k](m.reshape(-1, xv.shape[1])).reshape(len(unicas), -1)
            imp[k] += (propio[k] - ac(p)).T / revueltos
    return te, propio, ajeno, imp, pesos


def compras_pliegue(y, producto, precio, quien, x, entrena, prueba, ajenos):
    """Compras: todos los productos juntos, una fila por persona y producto. y: 1 compra, 0 no."""
    tr, te = np.isin(quien, entrena), np.isin(quien, prueba)
    yt = y[tr]
    # Porcentaje de compra por producto y precio en entrenamiento
    celda = pd.DataFrame({"p": producto[tr], "r": precio[tr], "y": yt}).groupby(["p", "r"])["y"].mean()
    tasa = celda.reindex(pd.MultiIndex.from_arrays([producto[te], precio[te]])).to_numpy()
    general = pd.Series(yt).groupby(producto[tr]).mean()
    tasa = np.where(np.isnan(tasa), general.reindex(producto[te]).to_numpy(), tasa)
    res = {"Tasa por producto y precio": (tasa > 0.5).astype(float)}
    # Precio relativo al promedio de ese producto en entrenamiento
    media = pd.Series(precio[tr]).groupby(producto[tr]).mean()
    rel = precio / media.reindex(producto).to_numpy() - 1
    s = rel[tr].std()
    rel = rel / s
    k = producto.max() + 1
    ind = np.eye(k)[producto]
    base = np.hstack([ind * 3, ind * rel[:, None] * 3])  # x3: casi sin penalizar producto y precio
    xs = np.full(x.shape, np.nan)
    xs[entrena], xs[prueba] = escalar(x[entrena], x[prueba])

    def matriz(filas, persona, forma):
        z = xs[persona]
        partes = [base[filas]]
        if forma != "nada":
            partes.append(z)
        if forma == "interacciones":
            partes.append(z * rel[filas][:, None])
        return np.hstack(partes)

    ajeno = {}
    for nombre, forma in (("Modelo con producto y precio", "nada"),
                          ("Modelo con producto, precio y puntajes", "puntajes"),
                          ("Modelo con producto, precio, puntajes e interacciones", "interacciones")):
        m = LogisticRegression(C=0.003 if forma != "nada" else 1, max_iter=1000).fit(matriz(tr, quien[tr], forma), yt)
        res[nombre] = m.predict(matriz(te, quien[te], forma))
        if forma != "nada":
            ajeno[nombre] = np.mean([m.predict(matriz(te, a[quien[te]], forma)) == y[te] for a in ajenos], axis=0)
    return np.where(te)[0], {n: (p == y[te]).astype(float) for n, p in res.items()}, ajeno


def comun_demografia(crudas, demo, grupo, demo_prueba):
    """Lo más común por edad x sexo x región, con las celdas de entrenamiento."""
    clave = lambda d, v: d[v].astype(int).astype(str).agg("|".join, axis=1)
    pred = pd.DataFrame(index=crudas.index, columns=crudas.columns, dtype=float)
    niveles = [["QID13", "QID12", "QID11"], ["QID13", "QID12"]]
    ce, cp = ([clave(d, v) for v in niveles] for d in (demo, demo_prueba))
    for c in crudas:
        y = crudas[c].dropna()
        for g in range(PLIEGUES):
            dentro, fuera = y[grupo[y.index] != g], y.index[grupo[y.index] == g]
            p = pd.Series(np.nan, index=fuera)
            for e, q in zip(ce, cp):
                t = pd.crosstab(e[dentro.index].to_numpy(), dentro.to_numpy())
                t = t[t.sum(axis=1) >= MINIMO]
                p = p.fillna(q[fuera].map(t.idxmax(axis=1)))
            pred.loc[fuera, c] = p.fillna(dentro.mode().iloc[0])
    return pred


def main():
    aciertos, tareas, _, y, ancho, preparar, _ = calcular_aciertos()
    pids = y.index
    x, variables, demo = entradas(pids)
    X = x.to_numpy(float)
    rng = np.random.default_rng(SEMILLA)
    if NULO:
        X = X[np.random.default_rng(1).permutation(len(X))]
    grupo = pd.Series(rng.permutation(len(pids)) % PLIEGUES, index=pids)
    g = grupo.to_numpy()
    # A cada persona, otra de su mismo pliegue (nunca ella misma)
    ajenos = []
    for desfase in range(1, INTERCAMBIOS + 1):
        a = np.empty(len(pids), int)
        for k in range(PLIEGUES):
            orden = rng.permutation(np.where(g == k)[0])
            a[orden] = np.roll(orden, desfase)
        ajenos.append(a)
    assert all((a != np.arange(len(a))).all() and (g[a] == g).all() for a in ajenos)

    crudas = leer(BASE / PRINCIPAL / "csv_comparison/csv_formatted/responses_wave1_3_formatted.csv")
    crudas = crudas.loc[pids, y.columns]
    rango = rangos(y.columns)
    vacia = lambda: pd.DataFrame(index=pids, columns=y.columns, dtype=float)
    a = {}  # acierto por persona y pregunta
    aj = {}
    mide = lambda pred: 1 - (preparar(pred) - y).abs() / ancho
    a["Siempre lo más común"] = mide(constantes(crudas, lambda d: d.mode().iloc[0], g))
    a["Siempre la mediana"] = mide(constantes(crudas, lambda d: d.quantile(0.5, interpolation="nearest"), g))
    a["Más común por demografía"] = mide(comun_demografia(crudas, demo, grupo, demo))
    aj["Más común por demografía"] = sum(mide(comun_demografia(crudas, demo, grupo, demo.iloc[z].set_axis(pids)))
                                       for z in ajenos) / INTERCAMBIOS

    trabajos = [(j, k) for j in range(y.shape[1]) for k in range(PLIEGUES)]
    numerica = [ancho[c] >= 20 or c in ("Q164", "Q166", "Q168", "Q170") for c in y]
    Y = y.to_numpy(float)
    salida = Parallel(n_jobs=PROCESOS)(delayed(una_pregunta)(
        Y[:, j], X, ancho.iloc[j], *rango[y.columns[j]], numerica[j], np.where(g != k)[0], np.where(g == k)[0],
        ajenos, variables, 0 if COMPROBACION else 2) for j, k in trabajos)
    nombres = {"l2": "Regresión L2", "boosting": "Gradient boosting", "optima": "Regresión L2, respuesta óptima",
               "constante": "Regresión sin entradas"}
    unicas = np.unique(variables)
    imp = {m: np.full((*Y.shape, len(unicas)), np.nan) for m in ("l2", "boosting")}
    pesos = np.zeros(X.shape[1])
    P = {n: np.full(Y.shape, np.nan) for n in nombres}
    Q = {n: np.full(Y.shape, np.nan) for n in ("l2", "boosting", "optima")}
    for (j, k), (te, propio, ajeno, im, w) in zip(trabajos, salida):
        for n in P:
            P[n][te, j] = propio[n]
        for n in Q:
            Q[n][te, j] = ajeno[n]
        for n in imp:
            imp[n][te, j] = im[n]
        pesos += w / len(trabajos)
    for n, t in nombres.items():
        a[t] = vacia().fillna(0) + P[n]
        if n in Q:
            aj[t] = vacia().fillna(0) + Q[n]

    # Compras con precio
    cols = [c for c in y if c.startswith(COMPRA)]
    largo = pd.concat([pd.DataFrame({"i": np.arange(len(pids)), "p": n, "r": precios_de(c, pids).to_numpy(),
                                    "y": y[c].to_numpy()}) for n, c in enumerate(cols)]).dropna()
    argumentos = ((largo["y"] == 1).to_numpy(float), largo["p"].to_numpy(), largo["r"].to_numpy(), largo["i"].to_numpy())
    compra, compra_aj = {}, {}
    for te, propio, ajeno in Parallel(n_jobs=PLIEGUES)(delayed(compras_pliegue)(
            *argumentos, X, np.where(g != k)[0], np.where(g == k)[0], ajenos) for k in range(PLIEGUES)):
        for origen, destino in ((propio, compra), (ajeno, compra_aj)):
            for n, v in origen.items():
                t = destino.setdefault(n, pd.DataFrame(index=pids, columns=cols, dtype=float))
                t.values[argumentos[3][te], argumentos[1][te]] = v

    # Los métodos anteriores, con las compras resueltas con producto y precio
    def con_compras(t, c):
        t = t.copy()
        t[cols] = c[cols]
        return t
    tasa, completo = "Tasa por producto y precio", "Modelo con producto, precio, puntajes e interacciones"
    for n in ("Siempre lo más común", "Siempre la mediana", "Regresión sin entradas"):
        a[f"{n} + tasa por precio"] = con_compras(a[n], compra[tasa])
    for n in ("Regresión L2", "Gradient boosting", "Regresión L2, respuesta óptima"):
        a[f"{n} + modelo de compras"] = con_compras(a[n], compra[completo])
        aj[f"{n} + modelo de compras"] = con_compras(aj[n], compra_aj[completo])
    a["Azar"], a["Test-retest"] = aciertos["Azar"], aciertos["Test-retest"]
    a["Gemelo GPT4.1-mini (simulación existente)"] = aciertos[PRINCIPAL]

    peso = rng.multinomial(len(pids), np.full(len(pids), 1 / len(pids)), REPLICAS) / len(pids)
    ic = lambda s: np.percentile(peso @ s.to_numpy(), [2.5, 97.5])
    por_tarea = lambda t: 100 * t.T.groupby(tareas).mean().T
    persona = {n: por_tarea(t).mean(axis=1) for n, t in a.items()}
    for n, t in a.items():  # misma cobertura que la verdad, salvo donde falte
        if n not in ("Test-retest", "Gemelo GPT4.1-mini (simulación existente)") and not t.notna().equals(y.notna()):
            raise ValueError(f"{n}: cobertura distinta de la verdad")

    def fila(p, refs):
        f = {"personas": int(p.notna().sum()), "precision": p.mean()}
        f["ic95_bajo"], f["ic95_alto"] = ic(p)
        for et, r in refs.items():
            d = p - r
            b, t = ic(d)
            f |= {f"dif_{et}": d.mean(), f"dif_{et}_bajo": b, f"dif_{et}_alto": t,
                  f"supera_{et}": "" if d.abs().max() == 0 else "sí" if b > 0 else "no" if t < 0 else "no concluyente"}
        return f
    refs = {"mas_comun": persona["Siempre lo más común"],
            "mas_comun_con_precio": persona["Siempre lo más común + tasa por precio"], "mediana_con_precio":
            persona["Siempre la mediana + tasa por precio"]}
    r = pd.DataFrame([{"metodo": n, **fila(p, refs)} for n, p in persona.items()]).set_index("metodo")
    r = r.sort_values("precision", ascending=False)
    # La misma regla de predicción, sin datos personales: separa lo personal de lo que da la regla
    igual = {"Más común por demografía": "Siempre lo más común", "Regresión L2": "Regresión sin entradas",
             "Gradient boosting": "Regresión sin entradas", "Regresión L2, respuesta óptima": "Siempre la mediana"}
    igual |= {f"{n} + modelo de compras": f"{igual[n]} + tasa por precio" for n in list(igual)[1:]}
    if COMPROBACION:
        print("PRUEBA NULA" if NULO else f"SEMILLA {SEMILLA}")
        for n, b in igual.items():
            d = persona[n] - persona[b]
            e = por_tarea(a[n] - aj[n]).mean(axis=1)
            print(f"  {n}: {persona[n].mean():.2f}; vs. misma regla sin datos {d.mean():+.2f} "
                  f"({ic(d)[0]:+.2f} a {ic(d)[1]:+.2f}); aporte personal {e.mean():+.2f} ({ic(e)[0]:+.2f} a {ic(e)[1]:+.2f})")
        d = 100 * (compra[completo] - compra[tasa]).mean(axis=1)
        print(f"  Compras, puntajes vs. tasa: {d.mean():+.2f} ({ic(d)[0]:+.2f} a {ic(d)[1]:+.2f})")
        return
    r.round(3).to_csv(AQUI / "resumen.csv", encoding="utf-8-sig")
    pd.DataFrame({n: por_tarea(a[n]).mean() for n in r.index}).round(2).to_csv(
        AQUI / "por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    solo = {"Siempre lo más común": a["Siempre lo más común"][cols], **compra}
    solo = {n: 100 * t.mean(axis=1) for n, t in solo.items()}
    rc = pd.DataFrame([{"metodo": n, **fila(p, {"mas_comun": solo["Siempre lo más común"], "tasa_precio": solo[tasa]})}
                       for n, p in solo.items()]).set_index("metodo")
    rc.round(3).to_csv(AQUI / "compras.csv", encoding="utf-8-sig")

    ap, tareas_ap = [], {}
    for n, t in [*aj.items(), *compra_aj.items()]:
        en_compras = n in compra_aj
        propio = compra[n] if en_compras else a[n]
        dt = por_tarea(propio - t)
        d = 100 * (propio - t).mean(axis=1) if en_compras else dt.mean(axis=1)
        b, alto = ic(d)
        total = (100 * propio.mean(axis=1)).mean() if en_compras else persona[n].mean()
        ap.append({"metodo": n, "alcance": "solo compras" if en_compras else "17 tareas", "precision_propia": total,
                   "precision_con_datos_ajenos": total - d.mean(), "aporte_personal": d.mean(),
                   "ic95_bajo": b, "ic95_alto": alto})
        m = solo[n] - solo[tasa] if en_compras else persona[n] - persona[igual[n]]
        b, alto = ic(m)
        ap[-1] |= {"misma_regla_sin_datos_personales": tasa if en_compras else igual[n],
                   "mejora_neta": m.mean(), "mejora_neta_bajo": b, "mejora_neta_alto": alto}
        if not en_compras:
            tareas_ap[n] = dt.mean()
    ap = pd.DataFrame(ap).set_index("metodo")
    ap.round(3).to_csv(AQUI / "aporte_personal.csv", encoding="utf-8-sig")
    pd.DataFrame(tareas_ap).round(2).to_csv(AQUI / "aporte_personal_por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    # Importancia, con el mismo promedio que la métrica: pregunta -> tarea -> persona
    codigos, nt = pd.factorize(tareas)
    filas = pd.DataFrame({"peso_medio_l2": pd.Series(pesos).groupby(variables).max()}).loc[unicas]
    for m, t in (("l2", "perdida_l2"), ("boosting", "perdida_boosting")):
        por_t = np.stack([np.nanmean(imp[m][:, codigos == k], axis=1) for k in range(len(nt))])
        pp = 100 * por_t.mean(axis=0)
        filas[t] = pp.mean(axis=0)
        filas[t + "_bajo"], filas[t + "_alto"] = np.percentile(peso @ pp, [2.5, 97.5], axis=0)
        filas[t + "_tarea_principal"] = [nt[k] for k in por_t.mean(axis=1).argmax(axis=0)]
    filas = filas.rename_axis("variable").sort_values("perdida_l2", ascending=False)
    filas.round(4).to_csv(AQUI / "importancia_variables.csv", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    def linea(n, et="mas_comun"):
        f = r.loc[n]
        return (f"{n}: {f['precision']:.2f} ({f[f'dif_{et}']:+.2f}, IC {f[f'dif_{et}_bajo']:+.2f} a "
                f"{f[f'dif_{et}_alto']:+.2f}: {f[f'supera_{et}']})")
    comun = r.loc["Siempre lo más común", "precision"]
    print(f"Azar {r.loc['Azar', 'precision']:.2f}; más común {comun:.2f}; test-retest {r.loc['Test-retest', 'precision']:.2f}")
    print("Contra lo más común:")
    for n in ("Más común por demografía", "Regresión L2", "Gradient boosting", "Regresión L2 + modelo de compras"):
        print("  " + linea(n) + f"; aporte personal {ap.loc[n, 'aporte_personal']:+.2f}")
    f = ap.loc["Regresión L2 + modelo de compras"]
    print(f"De esa mejora, por datos personales: {f['mejora_neta']:+.2f} (IC {f['mejora_neta_bajo']:+.2f} a "
          f"{f['mejora_neta_alto']:+.2f}); el resto es de promedio (precio y redondeo)")
    c = rc.loc[completo]
    print(f"Compras: tasa por precio {rc.loc[tasa, 'precision']:.2f}; con puntajes {c['precision']:.2f} "
          f"({c['dif_tasa_precio']:+.2f}, IC {c['dif_tasa_precio_bajo']:+.2f} a {c['dif_tasa_precio_alto']:+.2f})")
    print("Variables con más peso: " + ", ".join(f"{v} ({p:.2f})" for v, p in filas["perdida_l2"].head(5).items()))
    menos = r.index[r["personas"] < len(pids)]
    print(f"Métodos con menos de {len(pids)} personas: {', '.join(menos) or 'ninguno'}")
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        print(r.drop(columns="personas").round(2).to_string())
        print(rc.round(2).to_string())
        print(ap.round(2).to_string())
        print(pd.DataFrame(tareas_ap)[["Regresión L2 + modelo de compras", "Regresión L2, respuesta óptima + modelo de compras"]].round(2).to_string())
        print(pd.DataFrame({n: por_tarea(a[n]).mean() for n in ("Siempre lo más común + tasa por precio", "Regresión sin entradas", "Regresión L2 + modelo de compras", "Gradient boosting + modelo de compras", "Siempre la mediana + tasa por precio", "Regresión L2, respuesta óptima + modelo de compras")}).round(1).to_string())
        print(filas.head(15).round(3).to_string())


if __name__ == "__main__":
    main()
