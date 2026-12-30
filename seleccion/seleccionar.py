"""Qué preguntas y cuántas personas usar en el piloto del modelo abierto.

No usa resultados de ningún modelo de lenguaje. Reglas fijadas antes de ver resultados:
- Mitades con semilla 42 (la misma división de hibrido/): A elige, B mide. B no se usa para elegir.
- Candidatas: binarias y categóricas del holdout, sin las 4 binarias de anclaje.
- En A: 5 pliegues con semilla 42, regresión L2 de sin_costo/ (misma función, mismas entradas).
- Regla: fuera si más del 90 % responde igual; luego, por aporte personal, las 20 mejores con
  máximo 2 por tarea.

Decisiones que las instrucciones dejaban abiertas:
- En B, la regresión y "lo más común" se ajustan solo con A. Así B queda intacta. El perfil ajeno es el
  de otra persona de B.
- El aporte personal promedia 5 personas ajenas para elegir (menos ruido, igual que sin_costo/). Para la
  potencia usa 1 sola, porque el piloto con el modelo abierto hará un solo intercambio.
- Diferencia por persona: promedio por tarea y luego entre tareas, como en el artículo.
- En compras, ni la regresión ni "lo más común" ven el precio, como se pidió.

Genera ranking.csv, validacion_B.csv y potencia.csv.
"""
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "sin_costo"))
sys.path.insert(0, str(RAIZ / "hibrido"))
import modelo_estadistico as me  # noqa: E402  (fija los hilos antes de cargar numpy)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fase0 import mitades  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import norm  # noqa: E402

SEMILLA, REPLICAS, AJENOS = 42, 2000, 5
MAX_IGUAL, CUANTAS, POR_TAREA = 0.90, 20, 2
DELTAS, ALFA, POTENCIA = (0.5, 1, 2), 0.05, 0.80
ANCLA_BINARIA = {"QID163", "QID165", "QID167", "QID169"}


def candidatas(columnas):
    """Binarias y categóricas según export/holdout_items.csv, con el nombre de columna de los análisis."""
    import json
    h = pd.read_csv(RAIZ / "datos/export/holdout_items.csv", usecols=["question_id", "tipo", "producto"],
                    low_memory=False).drop_duplicates()
    h = h[~h["tipo"].str.contains("num|abierta", case=False) & ~h["question_id"].isin(ANCLA_BINARIA)]
    mapa = json.loads((RAIZ / "datos/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")
                      .read_text(encoding="utf-8"))
    ids = {m["catalog_csv_column"]: m["formatted_column"] for m in mapa}
    nombres = set(h["question_id"].map(ids).dropna()) | set(me.COMPRA + h["producto"].dropna())
    return [c for c in columnas if c in nombres or c.strip() in {n.strip() for n in nombres}], sorted(h["tipo"].unique())


def ajenos_de(ids, rng):
    """Para cada persona de `ids`, otras AJENOS personas de `ids`."""
    orden = rng.permutation(ids)
    return [dict(zip(orden, np.roll(orden, d + 1))) for d in range(AJENOS)]


def ajustar(y, X, ancho, entrena, prueba, ajenos):
    """Aciertos en `prueba` de lo más común, la regresión propia y la regresión con cada persona ajena."""
    warnings.filterwarnings("ignore")
    tr, te = entrena[~np.isnan(y[entrena])], prueba[~np.isnan(y[prueba])]
    xt, xv = me.escalar(X[tr], X[te])
    m = me.logistica(xt, y[tr])
    v, n = np.unique(y[tr], return_counts=True)
    ac = lambda p: 100 * (1 - np.abs(p - y[te]) / ancho)
    otros = [ac(m.predict(me.escalar(X[tr], X[[a[i] for i in te]])[1])) for a in ajenos]
    return te, ac(np.full(len(te), v[n.argmax()])), ac(m.predict(xv)), np.stack(otros)


def main():
    _, tareas, _, y, ancho, _, _ = me.calcular_aciertos()
    pids = y.index
    cols, tipos = candidatas(y.columns)
    tareas, ancho, Y = tareas[cols], ancho[cols], y[cols].to_numpy(float)
    X = me.entradas(pids)[0].to_numpy(float)
    mitad = mitades(pids).to_numpy()
    A, B = np.where(mitad == "calibracion")[0], np.where(mitad == "prueba")[0]
    assert len(np.intersect1d(A, B)) == 0 and len(A) + len(B) == len(pids)
    rng = np.random.default_rng(SEMILLA)
    pliegue = rng.permutation(len(A)) % 5
    ajenos_a = [ajenos_de(A[pliegue == k], rng) for k in range(5)]
    ajenos_b = ajenos_de(B, rng)

    # ---- Mitad A: elegir ----
    trabajos = [(j, k) for j in range(len(cols)) for k in range(5)]
    con = Parallel(n_jobs=me.PROCESOS)
    sal = con(delayed(ajustar)(Y[:, j], X, ancho.iloc[j], A[pliegue != k], A[pliegue == k], ajenos_a[k])
              for j, k in trabajos)
    filas = []
    for j, c in enumerate(cols):
        partes = [s for (jj, _), s in zip(trabajos, sal) if jj == j]
        comun, propia = (np.concatenate([p[i] for p in partes]) for i in (1, 2))
        ajena = np.concatenate([p[3].mean(axis=0) for p in partes])
        v = Y[A, j][~np.isnan(Y[A, j])]
        assert len(v) == len(comun)
        filas.append({"pregunta": c, "tarea": tareas[c], "personas_A": len(v),
                      "pct_respuesta_mas_comun": 100 * np.unique(v, return_counts=True)[1].max() / len(v),
                      "precision_mas_comun": comun.mean(), "precision_l2": propia.mean(),
                      "dif_l2_vs_mas_comun": (propia - comun).mean(), "aporte_personal": (propia - ajena).mean(),
                      "aporte_error_estandar": (propia - ajena).std(ddof=1) / np.sqrt(len(v))})
    r = pd.DataFrame(filas).sort_values("aporte_personal", ascending=False, kind="stable").reset_index(drop=True)
    r["descartada_por_variabilidad"] = r["pct_respuesta_mas_comun"] > 100 * MAX_IGUAL
    ok = r[~r["descartada_por_variabilidad"]]
    elegidas = ok[ok.groupby("tarea").cumcount() < POR_TAREA].head(CUANTAS)["pregunta"].tolist()
    r["elegida"] = r["pregunta"].isin(elegidas)
    r.round(3).to_csv(AQUI / "ranking.csv", index=False, encoding="utf-8-sig")

    # ---- Mitad B: medir. La lista `elegidas` ya no cambia ----
    sal = con(delayed(ajustar)(Y[:, j], X, ancho.iloc[j], A, B, ajenos_b) for j in range(len(cols)))
    vacia = lambda: pd.DataFrame(np.nan, index=B, columns=cols)
    comun, propia, una, varias = vacia(), vacia(), vacia(), vacia()
    for c, (te, m, p, o) in zip(cols, sal):
        comun.loc[te, c], propia.loc[te, c], una.loc[te, c], varias.loc[te, c] = m, p, o[0], o.mean(axis=0)
    peso = np.random.default_rng(SEMILLA).multinomial(len(B), np.full(len(B), 1 / len(B)), REPLICAS)

    def ic(d):
        s = d.notna().to_numpy()
        w = peso[:, s]
        return np.percentile(w @ d[s].to_numpy() / w.sum(axis=1), [2.5, 97.5])

    def fila(nombre, tarea, m, p, a):
        d, ap = p - m, p - a
        (b1, b2), (a1, a2) = ic(d), ic(ap)
        return {"pregunta": nombre, "tarea": tarea, "personas_B": int(d.notna().sum()), "precision_mas_comun": m.mean(),
                "precision_l2": p.mean(), "diferencia": d.mean(), "ic95_bajo": b1, "ic95_alto": b2,
                "supera_mas_comun": "sí" if b1 > 0 else "no" if b2 < 0 else "no concluyente",
                "aporte_personal": ap.mean(), "aporte_bajo": a1, "aporte_alto": a2}
    persona = lambda t, q: t[q].T.groupby(tareas[q]).mean().T.mean(axis=1)
    val = [fila(c, tareas[c], comun[c], propia[c], varias[c]) for c in elegidas]
    val.append(fila("TOTAL: las elegidas", "", *(persona(t, elegidas) for t in (comun, propia, varias))))
    val.append(fila("TOTAL: todas las candidatas", "", *(persona(t, cols) for t in (comun, propia, varias))))
    val = pd.DataFrame(val)
    val.round(3).to_csv(AQUI / "validacion_B.csv", index=False, encoding="utf-8-sig")

    # ---- Potencia ----
    z = (norm.ppf(1 - ALFA / 2) + norm.ppf(POTENCIA)) ** 2
    pot = []
    for alcance, q in (("elegidas", elegidas), ("todas las candidatas", cols)):
        s1 = (persona(propia, q) - persona(comun, q)).std(ddof=1)
        s2 = (persona(propia, q) - persona(una, q)).std(ddof=1)
        for d in DELTAS:
            pot.append({"preguntas": alcance, "delta": d, "sd_vs_mas_comun": s1, "n_vs_mas_comun": int(np.ceil(z * s1**2 / d**2)),
                        "sd_aporte_personal": s2, "n_aporte_personal": int(np.ceil(z * s2**2 / d**2))})
    pot = pd.DataFrame(pot)
    pot.round(3).to_csv(AQUI / "potencia.csv", index=False, encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    corto = lambda c: c.replace(me.COMPRA, "").strip()[:28]
    por = r[r["elegida"]].groupby("tarea", sort=False)["pregunta"].agg(lambda s: ", ".join(map(corto, s)))
    print(f"{len(cols)} candidatas; {int(r['descartada_por_variabilidad'].sum())} descartadas por variabilidad; {len(elegidas)} elegidas")
    print("Elegidas: " + "; ".join(f"{t}: {q}" for t, q in por.items()))
    con_ok = set(ok["tarea"])
    print(f"Tareas sin candidatas: {', '.join(sorted(set(tareas) - con_ok)) or 'ninguna'} (además, solo numéricas: "
          f"{', '.join(sorted(set(me.calcular_aciertos()[1]) - set(tareas)))}); con candidatas pero sin elegidas: "
          f"{', '.join(sorted(con_ok - set(por.index))) or 'ninguna'}")
    t = val[val["pregunta"] == "TOTAL: las elegidas"].iloc[0]
    print(f"Validación en B: lo más común {t['precision_mas_comun']:.2f}, L2 {t['precision_l2']:.2f}, diferencia "
          f"{t['diferencia']:+.2f} ({t['ic95_bajo']:+.2f} a {t['ic95_alto']:+.2f}): {t['supera_mas_comun']}")
    v = val.iloc[:len(elegidas)]["supera_mas_comun"].value_counts()
    print("Por pregunta, supera a lo más común: " + ", ".join(f"{k} {n}" for k, n in v.items()))
    for f in pot[pot["preguntas"] == "elegidas"].itertuples():
        print(f"δ={f.delta}: {f.n_vs_mas_comun} personas contra lo más común; {f.n_aporte_personal} para el aporte personal")
    print("Ojo: la desviación viene de un modelo estadístico; si el LLM varía más, harán falta más personas")
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        print("Tipos:", tipos)
        print(r.assign(pregunta=r.pregunta.map(corto)).query("elegida or descartada_por_variabilidad").round(2).to_string())
        print(val.assign(pregunta=val.pregunta.map(corto)).round(2).to_string())
        print(pot.round(2).to_string())


if __name__ == "__main__":
    main()
