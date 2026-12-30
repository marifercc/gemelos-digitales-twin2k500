"""Parte 1: ¿agrupar personas (k-means) explica más que la regresión L2? No llama a ninguna API.

Reutiliza sin_costo/modelo_estadistico.py: mismas entradas, pliegues (semilla 42), verdad y preguntas.

R² fuera de muestra: 1 - error cuadrático / error de predecir el promedio de entrenamiento. Todo se
ajusta con 4 pliegues y se evalúa en el quinto. En binarias equivale a la reducción de impureza
(Gini/Brier). Puede ser negativo: predice peor que el promedio.

Decisiones que las instrucciones dejaban abiertas:
- k-means usa solo los puntajes, como se pidió. La versión con demografía es una comprobación.
- Regresión de referencia: lineal L2 (la misma RidgeCV de sin_costo/) en todas las preguntas. En
  sin_costo/ las categóricas usan logística; también se reporta, con su valor esperado.
- Edad x sexo x región: se usa el promedio de la celda, no su moda, porque R² mide variación
  explicada. Celdas de menos de 10 personas: edad x sexo, igual que en sin_costo/.
- Anclaje: en deciles, como en la métrica.

Genera prueba_rapida.csv. --nulo baraja las entradas entre personas y no guarda nada.
"""
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "sin_costo"))
import modelo_estadistico as me  # noqa: E402  (fija los hilos antes de cargar numpy)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

KS = (3, 5, 8)
UMBRAL = 0.01
L2, LOGISTICA, DEMO = "Regresión lineal L2", "Regresión de sin_costo (logística en categóricas)", "Edad x sexo x región"
GRUPOS = [f"k-means, k={k}" for k in KS]


def promedio_por_grupo(y, etiqueta_tr, etiqueta_te, general, minimo=1):
    t = pd.Series(y).groupby(etiqueta_tr).agg(["mean", "size"])
    return pd.Series(etiqueta_te).map(t.loc[t["size"] >= minimo, "mean"]).to_numpy(float)


def una_pregunta(y, X, entrena, prueba, etiquetas, celdas, numerica):
    """Predicciones de cada método para una pregunta en un pliegue."""
    warnings.filterwarnings("ignore")
    tr, te = entrena[~np.isnan(y[entrena])], prueba[~np.isnan(y[prueba])]
    xt, xv = me.escalar(X[tr], X[te])
    media = y[tr].mean()
    p = {"promedio": np.full(len(te), media)}
    for n, e in etiquetas.items():
        g = promedio_por_grupo(y[tr], e[tr], e[te], media)
        p[n] = np.where(np.isnan(g), media, g)
    d = np.full(len(te), np.nan)
    for c in celdas:
        d = np.where(np.isnan(d), promedio_por_grupo(y[tr], c[tr], c[te], media, me.MINIMO), d)
    p[DEMO] = np.where(np.isnan(d), media, d)
    p[L2] = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(xt, y[tr]).predict(xv)
    if numerica:
        p[LOGISTICA] = p[L2]
    else:
        m = me.logistica(xt, y[tr])
        p[LOGISTICA] = m.predict_proba(xv) @ m.classes_
    return te, {n: (v - y[te]) ** 2 for n, v in p.items()}


def main():
    nulo = "--nulo" in sys.argv
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    pids, Y = y.index, y.to_numpy(float)
    x, variables, demo = me.entradas(pids)
    X = x.to_numpy(float)
    g = np.random.default_rng(me.SEMILLA).permutation(len(pids)) % me.PLIEGUES  # igual que sin_costo/
    if nulo:
        orden = np.random.default_rng(1).permutation(len(pids))
        X, demo = X[orden], demo.iloc[orden]
    puntajes = np.array(["(ola" in v for v in variables])
    texto = lambda v: demo[v].astype(int).astype(str).agg("|".join, axis=1).to_numpy()
    celdas = [texto(["QID13", "QID12", "QID11"]), texto(["QID13", "QID12"])]

    # Los grupos se ajustan una vez por pliegue, sin ver a las personas de prueba
    etiquetas, tamanos = {}, []
    for f in range(me.PLIEGUES):
        tr, te = np.where(g != f)[0], np.where(g == f)[0]
        etiquetas[f] = {}
        for sufijo, cols in (("", puntajes), (" (con demografía)", np.ones(len(variables), bool))):
            zt, zv = me.escalar(X[tr][:, cols], X[te][:, cols])
            for k in KS:
                km = KMeans(k, n_init=10, random_state=me.SEMILLA).fit(zt)
                e = np.empty(len(pids), int)
                e[tr], e[te] = km.labels_, km.predict(zv)
                etiquetas[f][f"k-means, k={k}{sufijo}"] = e
                if not sufijo:
                    tamanos.append((k, np.bincount(km.labels_).min()))

    trabajos = [(j, f) for j in range(Y.shape[1]) for f in range(me.PLIEGUES)]
    numerica = [ancho[c] >= 20 or c in ("Q164", "Q166", "Q168", "Q170") for c in y]
    salida = Parallel(n_jobs=me.PROCESOS)(delayed(una_pregunta)(
        Y[:, j], X, np.where(g != f)[0], np.where(g == f)[0], etiquetas[f], celdas, numerica[j]) for j, f in trabajos)
    error = {n: np.zeros(Y.shape) for n in salida[0][1]}
    for (j, _), (te, e) in zip(trabajos, salida):
        for n, v in e.items():
            error[n][te, j] = v

    metodos = [n for n in error if n != "promedio"]
    r2 = pd.DataFrame({n: 1 - error[n].sum(axis=0) / error["promedio"].sum(axis=0) for n in metodos}, index=y.columns)
    compras = np.array([c.startswith(me.COMPRA) for c in y])

    # Intervalos: bootstrap de personas
    peso = np.random.default_rng(me.SEMILLA).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), me.REPLICAS)
    base = peso @ error["promedio"]
    b2 = {n: 1 - (peso @ error[n]) / base for n in metodos}
    filas = []
    for alcance, cols in (("todas", np.ones(len(compras), bool)), ("sin compras", ~compras)):
        for n in metodos:
            d = (r2[n] - r2[L2])[cols]
            bajo, alto = np.percentile(np.median((b2[n] - b2[L2])[:, cols], axis=1), [2.5, 97.5])
            filas.append({"alcance": alcance, "metodo": n, "preguntas": int(cols.sum()), "r2_mediana": r2.loc[cols, n].median(),
                          "r2_media": r2.loc[cols, n].mean(), "dif_mediana_vs_l2": d.median(), "bajo": bajo, "alto": alto,
                          "preguntas_que_gana": int((d > 0).sum()), "gana_por_mas_de_0.01": int((d > UMBRAL).sum())})
    r = pd.DataFrame(filas).set_index(["alcance", "metodo"])
    # La puerta se evalúa con y sin compras: basta con que un k pase en cualquiera de las dos
    mejor = r.loc[r.index.get_level_values("metodo").isin(GRUPOS), "dif_mediana_vs_l2"]
    pasa = mejor.max() > UMBRAL

    if not nulo:
        t = r2.copy()
        for n in metodos:
            if n != L2:
                t[f"dif vs L2: {n}"] = r2[n] - r2[L2]
        t.insert(0, "tarea", tareas)
        t.insert(1, "personas", y.notna().sum())
        t.round(4).to_csv(AQUI / "prueba_rapida.csv", index_label="pregunta", encoding="utf-8-sig")

    print("PRUEBA NULA" if nulo else f"Personas: {int(y.notna().any(axis=1).sum())} de {len(pids)} en todos los métodos; "
          f"preguntas: {len(r2)} ({int(compras.sum())} de compras)")
    for n in (*GRUPOS, DEMO, L2):
        f = r.loc["todas", :].loc[n]
        extra = "" if n == L2 else f"; vs. L2 {f['dif_mediana_vs_l2']:+.4f} (IC {f['bajo']:+.4f} a {f['alto']:+.4f})"
        print(f"{n}: R² mediana {f['r2_mediana']:.4f}{extra}")
    print(f"¿Pasa la parte 1 (superar a L2 por más de {UMBRAL})? {'SÍ' if pasa else 'NO: no se corre la parte 2'}")
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        print(r.round(4).to_string())
        print("Grupo más chico por k:", pd.DataFrame(tamanos, columns=["k", "n"]).groupby("k").n.min().to_dict())
        print(r2[[*GRUPOS, DEMO, L2]].groupby(tareas).mean().round(3).to_string())
        d = r2[GRUPOS].max(axis=1) - r2[L2]
        print(d.sort_values(ascending=False).head(6).round(4).to_string())
        # Mismos pliegues que sin_costo/: debe reproducir su 74.69
        crudas = me.leer(me.BASE / me.PRINCIPAL / "csv_comparison/csv_formatted/responses_wave1_3_formatted.csv").loc[pids, y.columns]
        _, _, _, _, _, preparar, _ = me.calcular_aciertos()
        ac = 1 - (preparar(me.constantes(crudas, lambda q: q.mode().iloc[0], g)) - y).abs() / ancho
        previo = pd.read_csv(AQUI.parent / "sin_costo/resumen.csv", index_col=0).loc["Siempre lo más común", "precision"]
        print("Control de pliegues:", round(100 * ac.T.groupby(tareas).mean().T.mean(axis=1).mean(), 3), "vs", previo)


if __name__ == "__main__":
    main()
