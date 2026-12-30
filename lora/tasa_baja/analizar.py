"""EXPLORATORIO: LoRA con tasa 5e-5 contra la regresión con precio. Usa las semillas que ya estén evaluadas."""
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "ronda_semilla7"))
import analizar as a7  # noqa: E402  (este archivo se llama igual; la ruta de arriba va primero)

an, OPT = a7.an, a7.NOMBRES[a7.an.PRECIO_OPT]
filas = []
for s in (42, 123):
    d = AQUI / f"semilla_{s}"
    if not (d / "probabilidades.parquet").exists():
        continue
    r = a7.referencias(d)
    assert round(r.loc[a7.REF, "precision"], 2) == a7.ESPERADO
    p = pd.read_csv(d / "perdida_por_paso.csv")["perdida"]
    peor = p.groupby(p.index // 25).mean().iloc[4:].max()
    f = {"semilla": s, "b": r.loc[an.B, "precision"], "peor_tramo_perdida": peor, "estable": "sí" if peor <= 1.5 else "no"}
    for n, m in (("regla", a7.REF), ("menor_error", OPT), ("tasa_por_precio", a7.NOMBRES[an.MED_PRECIO])):
        f |= {f"dif_{n}": r.loc[m, "b_menos_metodo"], f"bajo_{n}": r.loc[m, "dif_bajo"], f"alto_{n}": r.loc[m, "dif_alto"]}
    filas.append(f)
t = pd.DataFrame(filas).set_index("semilla")
t.round(3).to_csv(AQUI / "resultado.csv", encoding="utf-8-sig")
print(t.round(2).T.to_string())
