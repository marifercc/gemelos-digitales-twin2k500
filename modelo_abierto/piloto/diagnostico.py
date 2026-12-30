"""¿El mal resultado es del modelo o del código? Usa 20 personas del mismo piloto, no agrega nuevas.

1. Letras elegidas en la corrida completa.
2. Lectura del perfil: datos que están escritos en él (sexo, edad, partido, ideología), por el mismo camino.
3. Las 20 preguntas con las opciones en orden inverso.
Genera diagnostico.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
for d in (AQUI.parent, RAIZ):
    sys.path.insert(0, str(d))
from correr_modelo import Lector  # noqa: E402
from preparar import LETRAS, bloque_pregunta, cargar, limpio, preguntas_de  # noqa: E402


def main():
    sale = []
    di = lambda *t: (sale.append(" ".join(map(str, t))), print(*t, flush=True))
    todo = pd.read_parquet(AQUI / "probabilidades.parquet").query("perfil == 'propio'")
    todo["n"] = todo["probabilidades"].map(len)
    todo["letra"] = todo["probabilidades"].map(lambda p: LETRAS[int(np.argmax(p))])
    todo["real"] = todo["respuesta"].map(lambda r: LETRAS[int(r) - 1])
    for n, g in todo.groupby("n"):
        f = lambda c: {k: round(v) for k, v in (100 * g[c].value_counts(normalize=True)).sort_index().items()}
        di(f"{n} opciones ({len(g)} respuestas): LLM {f('letra')} | real {f('real')}")

    piloto = pd.read_csv(AQUI / "piloto_B.csv")["pid"].to_numpy()
    _, perfiles, items, *_ = cargar(piloto)
    gente = piloto[:20]
    elegidas = set(pd.read_csv(RAIZ / "seleccion/ranking.csv").query("elegida")["pregunta"])
    w = pd.concat([pd.read_parquet(f, columns=["pid", "wave1_3_persona_json"]).loc[lambda d: d["pid"].astype(int).isin(gente)]
                   for f in sorted((RAIZ / "datos/wave_split/chunks").glob("*.parquet"))])
    w = w.assign(pid=w["pid"].astype(int)).set_index("pid")["wave1_3_persona_json"]
    lector, lectura, filas = Lector(), [], []
    for p in gente:
        qs = [q for _, q in preguntas_de(json.loads(w[p])) if q["QuestionID"] in ("QID12", "QID13", "QID20", "QID22")]
        g = items[(items["pid"] == p) & items["pregunta"].isin(elegidas)]
        ops = [[limpio(o) for o in q["Options"]] for q in qs]
        textos = [bloque_pregunta(limpio(q["QuestionText"]), o) for q, o in zip(qs, ops)]
        textos += [bloque_pregunta(t, o, True) for t, o in zip(g["texto"], g["opciones"])]
        r = lector.leer(perfiles[p], textos, [len(o) for o in [*ops, *g["opciones"]]])
        lectura += [(q["QuestionID"], r[i][0].argmax() + 1 == q["Answers"]["SelectedByPosition"]) for i, q in enumerate(qs)]
        filas += [(p, c, v[0][::-1].tolist()) for c, v in zip(g["pregunta"], r[len(qs):])]
    t = pd.DataFrame(lectura, columns=["qid", "ok"]).groupby("qid")["ok"].mean()
    di("Lectura del perfil, % correcto:", {k: round(100 * v) for k, v in t.items()}, "(sexo, edad, partido, ideología)")
    j = pd.DataFrame(filas, columns=["pid", "pregunta", "inv"]).merge(todo, on=["pid", "pregunta"], validate="one_to_one")
    arg = lambda s: s.map(lambda p: int(np.argmax(p)) + 1)
    rango = j["n"] - 1
    ac = lambda x: 100 * (1 - (x - j["respuesta"]).abs() / rango).mean()
    prom = pd.Series([(np.array(a) + b) / 2 for a, b in zip(j["probabilidades"], j["inv"])])
    di(f"Invertir opciones ({len(j)} respuestas): misma opción elegida {100 * (arg(j['probabilidades']) == arg(j['inv'])).mean():.0f}%")
    di(f"Precisión simple: original {ac(arg(j['probabilidades'])):.1f}, invertido {ac(arg(j['inv'])):.1f}, promedio de ambos {ac(arg(prom)):.1f}")
    azar = [np.mean([1 - abs(v - r) / (n - 1) for v in range(1, n + 1)]) for r, n in zip(j["respuesta"], j["n"])]
    di(f"Azar en esas mismas respuestas: {100 * np.mean(azar):.1f}")
    (AQUI / "diagnostico.txt").write_text("\n".join(sale), encoding="utf-8")


if __name__ == "__main__":
    main()
