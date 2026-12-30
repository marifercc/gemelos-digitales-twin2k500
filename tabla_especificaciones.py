"""Las especificaciones de gemelos contra cuatro referencias, con la métrica del artículo.

Precisión = 1 - |predicción - respuesta| / rango, contra las respuestas de las olas 1-3
(ver precision_gemelos.py). Las comparaciones son pareadas: mismas personas y mismas preguntas.
Los intervalos salen de un bootstrap por persona.

"Más común por demografía": la respuesta más frecuente entre personas de la misma edad, sexo y
región. Se calcula en 5 grupos: nadie se usa para predecirse a sí mismo. Si quedan menos de
MINIMO personas, se usa edad y sexo; si aún son pocas, todas.

Genera tabla_especificaciones.csv, tabla_por_tarea.csv y sensibilidad_demografia.csv.
"""
import numpy as np
import pandas as pd

from comparar_experimentos import BASE, NOMBRES, SOLO_DEMOGRAFIA
from comparar_gemelos import AQUI, leer
from precision_gemelos import calcular_aciertos

MINIMO = 10
REMUESTREOS = 2000
COMUN, COMUN_DEMO = "Siempre lo más común", "Más común por demografía"
REFERENCIAS = {"mas_comun": COMUN, "mas_comun_demografia": COMUN_DEMO, "demographics_only": SOLO_DEMOGRAFIA}
DEMOGRAFIA = {"region": "QID11", "sexo": "QID12", "edad": "QID13", "educacion": "QID14", "raza": "QID15"}
NIVELES = [["edad", "sexo", "region"], ["edad", "sexo"]]


def moda(s):
    """La más frecuente; si hay empate, la menor (igual que en la referencia global)."""
    v, n = np.unique(s, return_counts=True)
    return v[n.argmax()]


def comun_por_demografia(crudas, demo, niveles, minimo, grupo):
    """Devuelve la predicción y la fracción que usó el primer nivel."""
    pred = pd.DataFrame(index=crudas.index, columns=crudas.columns, dtype=float)
    primero = total = 0
    for c in crudas:
        y = crudas[c].dropna()
        for g in np.unique(grupo):
            dentro, fuera = y[grupo[y.index] != g], y[grupo[y.index] == g].index
            p = pd.Series(np.nan, index=fuera)
            for i, vars_ in enumerate(niveles):
                clave = demo[vars_].astype(str).agg("|".join, axis=1)
                por_celda = dentro.groupby(clave[dentro.index])
                m = por_celda.agg(moda)[por_celda.size() >= minimo]
                nuevo = clave[fuera].map(m)
                p = p.fillna(nuevo)
                if i == 0:
                    primero, total = primero + int(nuevo.notna().sum()), total + len(fuera)
            pred.loc[fuera, c] = p.fillna(moda(dentro))
    return pred, primero / total


def bootstrap(p, azar):
    """Intervalo del 95 % de la media, remuestreando personas."""
    x = p.dropna().to_numpy()
    medias = azar.multinomial(len(x), np.full(len(x), 1 / len(x)), size=REMUESTREOS) @ x / len(x)
    return np.percentile(medias, [2.5, 97.5])


def main():
    aciertos, tareas, _, y, ancho, preparar, grupo = calcular_aciertos()
    azar = np.random.default_rng(0)
    grupo = pd.Series(grupo, index=y.index)
    por_tarea = lambda a: 100 * a.T.groupby(tareas).mean().T

    demo = pd.read_csv(AQUI / "datos/question_catalog_and_human_response_csv/wave1_3_response.csv",
                       index_col="pid", usecols=["pid", *DEMOGRAFIA.values()], low_memory=False)
    demo = demo.rename(columns={v: k for k, v in DEMOGRAFIA.items()}).loc[y.index]
    crudas = leer(BASE / SOLO_DEMOGRAFIA / "csv_comparison/csv_formatted/responses_wave1_3_formatted.csv")
    crudas = crudas.loc[y.index, y.columns]

    # Sensibilidad: que la conclusión no dependa del tamaño mínimo ni de las variables elegidas
    sens = []
    for niveles, minimo in ((NIVELES, MINIMO), (NIVELES, 5), (NIVELES, 30), ([["edad", "sexo"]], 10),
                            ([["educacion", "edad"]], 10), ([["raza", "sexo"]], 10)):
        pred, usado = comun_por_demografia(crudas, demo, niveles, minimo, grupo)
        a = 1 - (preparar(pred) - y).abs() / ancho
        if niveles is NIVELES and minimo == MINIMO:
            aciertos[COMUN_DEMO] = a
        d = por_tarea(a - aciertos[COMUN]).mean(axis=1)
        bajo, alto = bootstrap(d, azar)
        sens.append({"variables": " x ".join(niveles[0]), "minimo_personas": minimo, "pct_primer_nivel": 100 * usado,
                     "precision": por_tarea(a).mean(axis=1).mean(), "vs_mas_comun": d.mean(),
                     "ic_bajo": bajo, "ic_alto": alto})
    pd.DataFrame(sens).round(3).to_csv(AQUI / "sensibilidad_demografia.csv", index=False, encoding="utf-8-sig")

    filas, tabla = [], {}
    esperadas = y.notna()
    for n in [*NOMBRES, "Azar", COMUN, COMUN_DEMO, "Test-retest"]:
        a = aciertos[n]
        t = por_tarea(a)
        p = t.mean(axis=1).dropna()
        tabla[n] = t.mean()
        bajo, alto = bootstrap(p, azar)
        gente = a.index[a.notna().any(axis=1)]
        falta = 100 * (1 - a.loc[gente].notna().sum().sum() / esperadas.loc[gente].sum().sum())
        f = {"especificacion": n, "tipo": "gemelo" if n in NOMBRES else "referencia", "personas": len(gente),
             "tareas": int(t.notna().any().sum()), "pct_respuestas_faltantes": falta,
             "precision": p.mean(), "ic95_bajo": bajo, "ic95_alto": alto}
        for et, ref in REFERENCIAS.items():
            if n == ref:
                continue
            d = por_tarea(a - aciertos[ref]).mean(axis=1).dropna()
            bajo, alto = bootstrap(d, azar)
            f |= {f"dif_{et}": d.mean(), f"dif_{et}_ic95_bajo": bajo, f"dif_{et}_ic95_alto": alto,
                  f"supera_{et}": "sí" if bajo > 0 else "no" if alto < 0 else "no concluyente"}
        filas.append(f)
    r = pd.DataFrame(filas).set_index("especificacion").sort_values("precision", ascending=False)
    r.round(3).to_csv(AQUI / "tabla_especificaciones.csv", encoding="utf-8-sig")
    pd.DataFrame(tabla)[r.index].round(2).to_csv(AQUI / "tabla_por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    g = r[r["tipo"] == "gemelo"]
    corto = lambda s: ", ".join(NOMBRES[n] for n in s.index) or "ninguna"
    ref = lambda n: f"{r.loc[n, 'precision']:.2f}"
    print(f"Referencias (%): azar {ref('Azar')}, más común {ref(COMUN)}, más común por demografía {ref(COMUN_DEMO)}, "
          f"test-retest {ref('Test-retest')}")
    print(f"Mejor gemelo: {NOMBRES[g.index[0]]}, {g['precision'].iloc[0]:.2f}. Demographics Only: {ref(SOLO_DEMOGRAFIA)}")
    for et, nombre in (("mas_comun", "lo más común"), ("mas_comun_demografia", "lo más común por demografía")):
        print(f"Superan a {nombre}: {corto(g[g[f'supera_{et}'] == 'sí'])}")
    s = g["supera_demographics_only"]
    for valor, texto in (("sí", "Superan a Demographics Only"), ("no", "Quedan por debajo de Demographics Only"),
                         ("no concluyente", "No concluyentes contra Demographics Only")):
        print(f"{texto}: {corto(g[s == valor])}")
    inc = g[(g["personas"] < len(y)) | (g["tareas"] < 17) | (g["pct_respuestas_faltantes"] > 0.05)]
    print("Datos incompletos: " + "; ".join(
        f"{NOMBRES[n]}: {f.personas} personas, falta {f.pct_respuestas_faltantes:.1f}%" for n, f in inc.iterrows()))
    print(f"Todas cubren las 17 tareas: {'sí' if (g['tareas'] == 17).all() else 'NO'}")


if __name__ == "__main__":
    main()
