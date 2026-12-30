"""LoRA contra la regresión L2 que también ve el precio.

No hay entrenamiento nuevo: el LoRA de ../ronda_subconjunto/ ya tenía el precio en el texto, con las mismas
personas, preguntas, perfil, ajustes y semilla. Aquí se comprueba eso, se recalculan las referencias con
el mismo código (../ronda_subconjunto/analizar.py) y se usan las probabilidades ya guardadas.

REGLA: el LoRA aporta solo si b supera a la regresión con precio con IC 95 % sobre cero. Si no, se reporta que
no aporta más allá del precio. Se escribió cuando la ronda anterior ya había mostrado esa diferencia.
"""
import contextlib
import importlib.util
import io
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent
ANTES = AQUI.parent / "ronda_subconjunto"
spec = importlib.util.spec_from_file_location("anterior", ANTES / "analizar.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
from datos_lora import ejemplos, perfiles, personas  # noqa: E402

ESPERADO = 73.17
NOMBRES = {an.PRECIO: "Regresión L2, 30 variables y precio (referencia de la regla)",
           an.PRECIO_OPT: "Regresión L2, 30 variables y precio, menor error esperado",
           an.META: "Regresión L2, 30 variables, sin precio (contexto)", an.MED_PRECIO: "Mediana y tasa por precio"}
REF = NOMBRES[an.PRECIO]


def comprobar_entrenamiento():
    lista = lambda n: (ANTES / n).read_text(encoding="utf-8").split("\n")
    prueba, _, resto = personas()
    e, _ = ejemplos(resto, perfiles(lista("variables_30.txt")), lista("items_10.txt"))
    assert len(e) == 17315 and e["pid"].nunique() == 1857 and not set(e["pid"]) & set(prueba)
    n = 0
    for c, g in e[e["pregunta"].str.startswith(an.me.COMPRA)].groupby("pregunta"):
        texto = g["despues"].str.extract(r"priced at: \$([\d.]+\d)")[0].astype(float)
        visto = an.me.precios_de(c, g["pid"].to_numpy()).to_numpy(float)
        assert texto.notna().all() and abs(texto.to_numpy() - visto).max() < 0.006, c
        n += len(g)
    return n


def main():
    n = comprobar_entrenamiento()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for f in ("items_10.txt", "variables_30.txt", "probabilidades.parquet", "tiempo_entrenamiento.txt"):
            shutil.copy(ANTES / f, t)
        an.AQUI = t
        with contextlib.redirect_stdout(io.StringIO()):
            an.main()
        r, ap, pp = (pd.read_csv(t / f) for f in ("resultado.csv", "aporte_personal.csv", "por_pregunta.csv"))
    r["metodo"] = r["metodo"].replace(NOMBRES)
    r = r.set_index("metodo")
    obtenido = r.loc[REF, "precision"]
    if round(obtenido, 2) != ESPERADO:
        sys.exit(f"ALTO: la referencia da {obtenido:.2f}, no {ESPERADO} (difiere {obtenido - ESPERADO:+.2f})")
    r.to_csv(AQUI / "resultado.csv", encoding="utf-8-sig")
    ap.to_csv(AQUI / "aporte_personal.csv", index=False, encoding="utf-8-sig")
    pp.rename(columns=NOMBRES).to_csv(AQUI / "por_pregunta.csv", index=False, encoding="utf-8-sig")
    tiempo = (ANTES / "tiempo_entrenamiento.txt").read_text(encoding="utf-8").strip().split("\n")[-1]
    (AQUI / "tiempo_entrenamiento.txt").write_text(
        "Sin entrenamiento nuevo: se usa el LoRA de lora/ronda_subconjunto/, que ya veía el precio.\n"
        f"Tiempo de aquel entrenamiento. {tiempo}\n", encoding="utf-8")

    def linea(m):
        z = r.loc[m]
        return f"{z['b_menos_metodo']:+.2f} ({z['dif_bajo']:+.2f} a {z['dif_alto']:+.2f}); {m} = {z['precision']:.2f}"
    z = ap[(ap["metodo"] == an.B) & (ap["preguntas"] == "total")].iloc[0]
    print(f"Precio correcto en el texto de los {n} ejemplos de compra; referencia reproducida: {obtenido:.2f}")
    print(f"b = {r.loc[an.B, 'precision']:.2f}; LoRA ya entrenado en ronda_subconjunto, sin entrenamiento nuevo")
    print(f"¿b supera a la regresión con precio? {r.loc[REF, 'b_supera'].upper()}: {linea(REF)}")
    for m in (NOMBRES[an.MED_PRECIO], NOMBRES[an.META], an.MEDIANA, an.COMUN):
        print("b menos referencia:", linea(m))
    print(f"Aporte personal de b: {z['aporte_personal']:+.2f} ({z['ic95_bajo']:+.2f} a {z['ic95_alto']:+.2f})")
    print("DECISIÓN: el LoRA", "aporta más allá del precio" if r.loc[REF, "b_supera"] == "sí" else "no aporta más allá del precio")


if __name__ == "__main__":
    main()
