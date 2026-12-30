"""Fase 0: ¿una regla híbrida supera a responder siempre lo más común? No llama a ninguna API.

Regla A: si el gemelo elige una opción minoritaria (la elige menos del X % de las demás
personas), se usa la respuesta del gemelo; si no, la más común. X se elige en la mitad de
calibración y se reporta en la de prueba.

Verdad: olas 1-3. Métrica: la del artículo (ver ../precision_gemelos.py). Toda referencia
poblacional excluye a la persona evaluada (leave-one-out).

Las filas de tipo "exploratorio" no son parte del plan: son pruebas gratuitas que ayudan a
decidir si vale la pena pagar la fase 1.

Genera resumen.csv, umbrales.csv y diagnostico_regla_a.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent))
from comparar_experimentos import BASE  # noqa: E402
from comparar_gemelos import leer, precios_de  # noqa: E402
from precision_gemelos import PRINCIPAL, calcular_aciertos  # noqa: E402

SEMILLA, REPLICAS = 42, 2000
UMBRALES = (20, 30, 40)
MARGENES = (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0)
VOTANTES = [PRINCIPAL, "Text Persona (Default Temperature) - GPT4.1-mini",
            "Text Persona (Repeating Questions) - GPT4.1-mini", "Text Persona (Reasoning) - GPT4.1-mini",
            "JSON Persona - GPT4.1", "Text Persona - Gemini-Flash2.5"]
COMUN, GEMELO = "Más común", "Gemelo solo"


def crudas(nombre, archivo="responses_llm_imputed_formatted.csv"):
    return leer(BASE / nombre / "csv_comparison/csv_formatted" / archivo)


def mitades(pids):
    """Dos mitades fijas de personas. Devuelve una serie con 'calibracion' o 'prueba'."""
    orden = np.random.default_rng(SEMILLA).permutation(np.sort(pids))
    calibracion = set(orden[:len(orden) // 2])
    return pd.Series(["calibracion" if p in calibracion else "prueba" for p in pids], index=pids)


def mediana_menor(v, n):
    return v[np.searchsorted(np.cumsum(n), n.sum() / 2)]


def poblacion(real, gemelo, por_precio=False):
    """Moda, mediana y % que elige la respuesta del gemelo, siempre sin la persona evaluada."""
    moda, mediana, apoyo = (pd.DataFrame(index=real.index, columns=real.columns, dtype=float) for _ in range(3))
    for c in real:
        y = real[c].dropna()
        precio = precios_de(c, y.index) if por_precio else None
        for _, g in y.groupby(precio if precio is not None else np.zeros(len(y))):
            v, n = np.unique(g, return_counts=True)
            for i, valor in enumerate(v):  # quien respondió `valor` se resta a sí mismo
                quienes = g.index[g == valor]
                otros = n.copy()
                otros[i] -= 1
                moda.loc[quienes, c] = v[otros.argmax()]  # empate: la menor
                mediana.loc[quienes, c] = mediana_menor(v, otros)
                pct = pd.Series(100 * otros / otros.sum(), index=v)
                t = gemelo.loc[quienes, c]
                apoyo.loc[quienes, c] = t.map(pct).fillna(0).where(t.notna())
    return moda, mediana, apoyo


def main():
    aciertos, tareas, _, y, ancho, preparar, _ = calcular_aciertos()
    real = crudas(PRINCIPAL, "responses_wave1_3_formatted.csv").loc[y.index, y.columns]
    gemelo = crudas(PRINCIPAL).loc[y.index, y.columns].where(real.notna())
    mitad = mitades(y.index)
    acierto = lambda pred: 1 - (preparar(pred) - y).abs() / ancho
    persona = lambda a: 100 * a.T.groupby(tareas).mean().T.mean(axis=1)  # pregunta -> tarea -> persona

    moda, mediana, apoyo = poblacion(real, gemelo)
    regla = lambda usar, otra=gemelo, base=moda: otra.where(usar & otra.notna(), base)
    pred = {("referencia", COMUN): moda, ("referencia", "Mediana"): mediana, ("gemelo", GEMELO): gemelo}
    for x in UMBRALES:
        pred["regla A", f"Regla A, X={x}%"] = regla(apoyo < x)
        pred["exploratorio", f"Regla A al revés (gemelo si >={x}%)"] = regla(apoyo >= x)

    # Votación de seis gemelos con perfil completo: aproxima gratis la probabilidad de la fase 1
    votos = np.stack([crudas(n).reindex(y.index)[y.columns].to_numpy() for n in VOTANTES])
    veces = np.stack([(votos == v).sum(axis=0) for v in votos])
    ganadora = pd.DataFrame(np.take_along_axis(votos, veces.argmax(axis=0)[None], 0)[0], y.index, y.columns)
    ventaja = pd.DataFrame((veces.max(axis=0) - (votos == moda.to_numpy()).sum(axis=0)) / len(VOTANTES),
                           y.index, y.columns)
    for m in MARGENES:
        pred["exploratorio", f"Votación de 6 gemelos, ventaja >={m:.0%}"] = regla(
            (ventaja >= m - 1e-9) & (ganadora != moda), ganadora)

    # Lo más común para el mismo producto y precio, con su propia regla A
    moda_p, _, apoyo_p = poblacion(real, gemelo, por_precio=True)
    pred["exploratorio", "Más común a igual precio"] = moda_p
    for x in UMBRALES:
        pred["exploratorio", f"Regla A a igual precio, X={x}%"] = regla(apoyo_p < x, base=moda_p)

    p = {k: persona(acierto(v)) for k, v in pred.items()}
    p["referencia", "Azar"] = persona(aciertos["Azar"])
    p["referencia", "Test-retest"] = persona(aciertos["Test-retest"])
    p = pd.DataFrame(p)
    if p.isna().any().any():
        raise ValueError("Hay personas sin precisión en algún método")
    comun = p["referencia", COMUN]

    filas = []
    for m in ("calibracion", "prueba"):
        x = p[mitad == m]
        peso = np.random.default_rng(SEMILLA).multinomial(len(x), np.full(len(x), 1 / len(x)), REPLICAS) / len(x)
        ic = lambda s: np.percentile(peso @ s.to_numpy(), [2.5, 97.5])
        for k in p:
            d = x[k] - comun[x.index]
            a, b = ic(x[k]), ic(d)
            filas.append({"fase": 0, "tipo": k[0], "metodo": k[1], "mitad": m, "personas": len(x),
                          "precision": x[k].mean(), "ic95_bajo": a[0], "ic95_alto": a[1],
                          "dif_vs_mas_comun": d.mean(), "dif_ic95_bajo": b[0], "dif_ic95_alto": b[1],
                          "supera_a_mas_comun": "" if k[1] == COMUN else
                          "sí" if b[0] > 0 else "no" if b[1] < 0 else "no concluyente"})
    r = pd.DataFrame(filas)
    prueba = r[r["mitad"] == "prueba"].drop(columns="mitad").set_index("metodo")
    cal = r[r["mitad"] == "calibracion"].set_index("metodo")

    # Uso de la regla: qué pasa en las respuestas donde cambia algo
    a_g, a_m = acierto(gemelo), acierto(moda)
    uso, diag = {}, []
    for x in UMBRALES:
        cambia = (apoyo < x) & (gemelo != moda) & gemelo.notna()
        uso[x] = 100 * cambia[mitad == "calibracion"].sum().sum() / real[mitad == "calibracion"].notna().sum().sum()
        for t, cols in [("TODAS", list(y)), *[(t, list(s.index)) for t, s in tareas.groupby(tareas)]]:
            f = cambia.loc[mitad == "prueba", cols]
            g, c = (z.loc[f.index, cols].where(f) for z in (a_g, a_m))
            n = int(f.sum().sum())
            diag.append({"X": x, "tarea": t, "respuestas_cambiadas": n,
                         "pct_cambiadas": 100 * n / real.loc[f.index, cols].notna().sum().sum(),
                         "acierto_gemelo": 100 * g.stack().mean(), "acierto_mas_comun": 100 * c.stack().mean()})
    pd.DataFrame(diag).round(2).to_csv(AQUI / "diagnostico_regla_a.csv", index=False, encoding="utf-8-sig")

    u = pd.DataFrame([{"regla": "A", "parametro": "X", "valor": x, "pct_respuestas_cambiadas": uso[x],
                       **cal.loc[f"Regla A, X={x}%", ["precision", "ic95_bajo", "ic95_alto", "dif_vs_mas_comun",
                                                    "dif_ic95_bajo", "dif_ic95_alto"]]} for x in UMBRALES])
    u["elegido"] = np.where(u["precision"] == u["precision"].max(), "sí", "")
    u.round(3).to_csv(AQUI / "umbrales.csv", index=False, encoding="utf-8-sig")
    elegido = u.loc[u["precision"].idxmax(), "valor"]
    prueba.insert(2, "elegido_en_calibracion", ["sí" if n == f"Regla A, X={elegido}%" else "" for n in prueba.index])
    prueba.sort_values("precision", ascending=False).round(3).to_csv(AQUI / "resumen.csv", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    def linea(n):
        f = prueba.loc[n]
        return (f"{n}: {f.precision:.2f} ({f.ic95_bajo:.2f} a {f.ic95_alto:.2f}); vs. más común "
                f"{f.dif_vs_mas_comun:+.2f} ({f.dif_ic95_bajo:+.2f} a {f.dif_ic95_alto:+.2f})")
    print(f"Mitad de prueba: {(mitad == 'prueba').sum()} personas; calibración: {(mitad == 'calibracion').sum()}")
    for n in ("Azar", COMUN, GEMELO, *[f"Regla A, X={x}%" for x in UMBRALES], "Test-retest"):
        print(linea(n))
    print(f"X elegido en calibración: {elegido}%. ¿Supera a lo más común en prueba? "
          f"{prueba.loc[f'Regla A, X={elegido}%', 'supera_a_mas_comun'].upper()}")
    if "--detalle" in sys.argv:
        print(prueba[prueba["tipo"].isin(["exploratorio", "referencia"])].round(2).to_string())
        print(cal[["precision", "dif_vs_mas_comun"]].round(2).to_string())
        print(pd.DataFrame(diag).query("X == @elegido or tarea == 'TODAS'").round(1).to_string(index=False))
        print("sd pareada vs común:", (p.sub(comun, axis=0)[mitad == "prueba"]).std().round(2).to_string())


if __name__ == "__main__":
    main()
