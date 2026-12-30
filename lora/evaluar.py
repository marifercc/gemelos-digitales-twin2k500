"""Probabilidades del modelo con LoRA en las 200 personas de prueba y las 20 preguntas elegidas.

Dos órdenes de opciones (original e invertido) y dos perfiles (propio y de otra persona de la prueba).
Genera ronda1/probabilidades.parquet. --prueba: 2 personas, sin guardar.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from peft import PeftModel

from datos_lora import AQUI, SEMILLA, antes, despues, items, perfiles, personas  # antes: agrega las rutas
from correr_modelo import Lector

SALIDA = AQUI / "ronda1"


class LectorLora(Lector):
    def __init__(self, adaptador):
        super().__init__()
        if adaptador:
            self.m = PeftModel.from_pretrained(self.m, adaptador).eval().base_model.model

    def partes(self, perfil, texto):
        return (self.tok.encode(p, add_special_tokens=False) for p in (antes(perfil), texto))


def main(SALIDA=SALIDA, perf=None, solo=None):
    rapida = "--prueba" in sys.argv
    prueba, _, _ = personas()
    perf = perf or perfiles()
    t, elegidas, _ = items(prueba)
    elegidas = solo or elegidas
    t = t[t["pregunta"].isin(elegidas)]
    assert t["pregunta"].nunique() == len(elegidas) and t["pid"].nunique() == 200
    orden = np.random.default_rng(SEMILLA).permutation(prueba)
    recibe = dict(zip(np.roll(orden, 1), orden))  # dueño del perfil -> quién lo recibe
    assert all(a != b for a, b in recibe.items())
    lector = LectorLora(None if rapida and not (SALIDA / "adapter_config.json").exists() else SALIDA)
    por_pid = {k: g for k, g in t.groupby("pid")}

    # Control: reutilizar el perfil debe dar lo mismo que el prompt completo
    g = por_pid[prueba[0]]
    textos, n = [despues(a, o) for a, o in zip(g["texto"], g["opciones"])], [len(o) for o in g["opciones"]]
    x, z = (lector.leer(perf[prueba[0]], textos, n, reutilizar=r) for r in (True, False))
    dif = max(np.abs(a[0] - b[0]).max() for a, b in zip(x, z))
    print(f"Control de reutilización: diferencia máxima {dif:.4f}", flush=True)
    assert dif < 0.06

    sale, t0 = [], time.time()
    for i, dueno in enumerate(prueba[:2] if rapida else prueba):
        f = pd.concat([por_pid[dueno].assign(perfil="propio"), por_pid[recibe[dueno]].assign(perfil="ajeno")])
        ops = f["opciones"].tolist()
        textos = [despues(a, o) for a, o in zip(f["texto"], ops)] + [despues(a, o[::-1]) for a, o in zip(f["texto"], ops)]
        r = lector.leer(perf[dueno], textos, [len(o) for o in ops] * 2)
        f["original"] = [p.tolist() for p, _ in r[:len(f)]]
        f["invertido"] = [p[::-1].tolist() for p, _ in r[len(f):]]
        f["masa_en_letras"] = [m for _, m in r[:len(f)]]
        sale.append(f.drop(columns="texto"))
        if (i + 1) % 50 == 0 or rapida:
            print(f"{i + 1} personas, {time.time() - t0:.0f} s", flush=True)
    r = pd.concat(sale)
    if rapida:
        return
    assert len(r) == 2 * len(t) and not r.duplicated(["pid", "pregunta", "perfil"]).any()
    r["probabilidades"] = [((np.array(a) + b) / 2).tolist() for a, b in zip(r["original"], r["invertido"])]
    r.to_parquet(SALIDA / "probabilidades.parquet", index=False)


if __name__ == "__main__":
    main()
