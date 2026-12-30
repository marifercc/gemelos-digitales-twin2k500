"""LoRA con semilla 7 contra la regresión L2 con precio, y contra el LoRA de semilla 42.

Referencias, precisión y bootstrap: el código de ../ronda_subconjunto/analizar.py, sin cambios.
REGLA (la de ../ronda_precio/, conocida antes de entrenar esta semilla): el LoRA aporta solo si b supera a la
regresión con precio con IC 95 % sobre cero.
Genera resultado.csv y semillas.csv. --probar: usa las probabilidades de la semilla 42 y no guarda.
"""
import contextlib
import importlib.util
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
ANTES = AQUI.parent / "ronda_subconjunto"
spec = importlib.util.spec_from_file_location("anterior", ANTES / "analizar.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

ESPERADO, PROBAR = 73.17, "--probar" in sys.argv
NOMBRES = {an.PRECIO: "Regresión L2, 30 variables y precio (referencia de la regla)",
           an.PRECIO_OPT: "Regresión L2, 30 variables y precio, menor error esperado",
           an.META: "Regresión L2, 30 variables, sin precio (contexto)", an.MED_PRECIO: "Mediana y tasa por precio"}
REF = NOMBRES[an.PRECIO]


def referencias(fuente):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for f in ("items_10.txt", "variables_30.txt", "tiempo_entrenamiento.txt"):
            shutil.copy(ANTES / f, t)
        shutil.copy(fuente / "probabilidades.parquet", t)
        an.AQUI = t
        with contextlib.redirect_stdout(io.StringIO()):
            an.main()
        r = pd.read_csv(t / "resultado.csv")
    r["metodo"] = r["metodo"].replace(NOMBRES)
    return r.set_index("metodo")


def semillas(fuente):
    """b y a de cada semilla por persona, y su diferencia pareada con el mismo bootstrap."""
    _, tareas, _, y, ancho, _, _ = an.me.calcular_aciertos()
    pids, filas, eleccion = np.sort(an.personas()[0]), [], {}
    peso = np.random.default_rng(42).multinomial(200, np.full(200, 1 / 200), 2000) / 200
    punt = {}
    for s, carpeta in ((42, ANTES), (7, fuente)):
        d = pd.read_parquet(carpeta / "probabilidades.parquet").query("perfil == 'propio'")
        for m, f in ((an.B, an.optima), (an.A, lambda p: int(np.argmax(p)) + 1)):
            v = d.assign(v=d["probabilidades"].map(f)).pivot(index="pid", columns="pregunta", values="v").loc[pids].astype(float)
            ac = 100 * (1 - (v - y.loc[pids, v.columns]).abs() / ancho[v.columns])
            assert ac.notna().equals(y.loc[pids, v.columns].notna())
            punt[m, s], eleccion[m, s] = ac.T.groupby(tareas[v.columns]).mean().T.mean(axis=1), v
    for m in (an.B, an.A):
        dif = punt[m, 7] - punt[m, 42]
        lo, hi = np.percentile(peso @ dif.to_numpy(), [2.5, 97.5])
        v, w = eleccion[m, 42], eleccion[m, 7]
        filas.append({"metodo": m, "semilla_42": punt[m, 42].mean(), "semilla_7": punt[m, 7].mean(), "diferencia": dif.mean(),
                      "ic95_bajo": lo, "ic95_alto": hi,
                      "pct_misma_respuesta": 100 * ((v == w) & v.notna()).sum().sum() / v.notna().sum().sum()})
    return pd.DataFrame(filas).set_index("metodo")


def main():
    fuente = ANTES if PROBAR else AQUI
    r = referencias(fuente)
    if round(r.loc[REF, "precision"], 2) != ESPERADO:
        sys.exit(f"ALTO: la referencia da {r.loc[REF, 'precision']:.2f}, no {ESPERADO}")
    s = semillas(fuente)
    assert abs(s.loc[an.B, "semilla_7"] - r.loc[an.B, "precision"]) < 0.002
    if not PROBAR:
        r.to_csv(AQUI / "resultado.csv", encoding="utf-8-sig")
        s.round(3).to_csv(AQUI / "semillas.csv", encoding="utf-8-sig")
    f = lambda m: f"{r.loc[m, 'b_menos_metodo']:+.2f} ({r.loc[m, 'dif_bajo']:+.2f} a {r.loc[m, 'dif_alto']:+.2f})"
    z = s.loc[an.B]
    print(f"Referencia con precio reproducida: {r.loc[REF, 'precision']:.2f}. b con semilla 7 = {z['semilla_7']:.2f}")
    print(f"¿b supera a la regresión con precio? {r.loc[REF, 'b_supera'].upper()}: {f(REF)}")
    print(f"Semilla 7 menos semilla 42 ({z['semilla_42']:.2f}): {z['diferencia']:+.2f} ({z['ic95_bajo']:+.2f} a {z['ic95_alto']:+.2f}); "
          f"misma respuesta en {z['pct_misma_respuesta']:.0f} %")
    print(f"b menos mediana y tasa por precio: {f(NOMBRES[an.MED_PRECIO])}; menos L2 sin precio: {f(NOMBRES[an.META])}")
    print(f"b menos mediana: {f(an.MEDIANA)}; menos lo más común: {f(an.COMUN)}")
    print("DECISIÓN: el LoRA", "aporta más allá del precio" if r.loc[REF, "b_supera"] == "sí" else "no aporta más allá del precio")
    if "--detalle" in sys.argv:
        print(s.round(2).to_string()); print(r.iloc[:, :8].round(2).to_string())


if __name__ == "__main__":
    main()
