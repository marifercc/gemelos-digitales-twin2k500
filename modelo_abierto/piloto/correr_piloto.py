"""Piloto: 200 personas de la mitad B, 104 preguntas candidatas, perfil propio y ajeno.

Mide las primeras 10 personas. Si 200 tardarían más de 90 minutos, sigue solo con las 20 elegidas.
Guarda avances en partes/ cada 10 personas y retoma desde ahí si se interrumpe.
Genera piloto_B.csv, tiempo_104.txt y probabilidades.parquet. Modelo local; no usa ninguna API.
"""
import ctypes
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
for d in (AQUI.parent, RAIZ, RAIZ / "hibrido"):
    sys.path.insert(0, str(d))
from correr_modelo import MODELO, Lector, una_persona  # noqa: E402
from fase0 import mitades  # noqa: E402
from preparar import bloque_pregunta, cargar  # noqa: E402

SEMILLA, PERSONAS, GRUPO, LIMITE_MIN = 42, 200, 10, 90
PARTES = AQUI / "partes"


def main():
    PARTES.mkdir(exist_ok=True)
    pids = np.sort(pd.read_csv(RAIZ / "datos/question_catalog_and_human_response_csv/wave4_response.csv",
                               usecols=["pid"])["pid"].to_numpy())
    mitad = mitades(pids)  # la misma división que seleccion/
    B = np.sort(mitad.index[mitad == "prueba"].to_numpy())
    piloto = np.random.default_rng(SEMILLA).choice(B, PERSONAS, replace=False)
    pd.DataFrame({"pid": piloto, "mitad": "B"}).to_csv(AQUI / "piloto_B.csv", index=False, encoding="utf-8-sig")

    ranking = pd.read_csv(RAIZ / "seleccion/ranking.csv")
    elegidas = set(ranking.loc[ranking["elegida"], "pregunta"])
    _, perfiles, items, donante, _, usados, holdout, textos = cargar(piloto)
    assert set(items["pregunta"]) == set(ranking["pregunta"]) and len(ranking) == 104 and len(elegidas) == 20
    prompts = [bloque_pregunta(t, o) for t, o in zip(items["texto"], items["opciones"])]
    assert not any(re.search(r"QID\d", t) for t in [*prompts, *perfiles.values()])
    print(f"Fuga: 0 de {holdout} QuestionID del holdout en los perfiles, 0 de {textos} textos; ningún prompt contiene "
          f"identificadores. {len(B)} personas en B; {len(items) / PERSONAS:.1f} preguntas por persona", flush=True)

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # que Windows no se duerma mientras corre
    lector = Lector()
    recibe = {b: a for a, b in donante.items()}
    solo20, segundos = False, []
    for g in range(0, PERSONAS, GRUPO):
        archivo = PARTES / f"{g:03d}.parquet"
        if archivo.exists():
            continue
        t0 = time.time()
        por_pid = {k: v for k, v in (items[items["pregunta"].isin(elegidas)] if solo20 else items).groupby("pid")}
        pd.concat([una_persona(lector, p, perfiles, por_pid, recibe[p], False) for p in piloto[g:g + GRUPO]]
                  ).to_parquet(archivo, index=False)
        segundos.append((time.time() - t0) / GRUPO)
        print(f"{g + GRUPO} personas; {segundos[-1]:.1f} s por persona", flush=True)
        if g == 0:
            total = segundos[0] * PERSONAS / 60
            solo20 = total > LIMITE_MIN
            decision = ("Supera 90 minutos: se sigue solo con las 20 elegidas" if solo20
                        else "No supera 90 minutos: se corren las 104")
            texto = (f"Modelo: {MODELO}, float16\n104 preguntas candidatas (cada persona ve unas 80), perfil propio y ajeno\n"
                     f"Medido con {GRUPO} personas: {segundos[0]:.1f} s por persona\n"
                     f"Estimado para {PERSONAS}: {total:.0f} min\n{decision}\n")
            (AQUI / "tiempo_104.txt").write_text(texto, encoding="utf-8")
            print(texto, flush=True)
    r = pd.concat([pd.read_parquet(f) for f in sorted(PARTES.glob("*.parquet"))])
    assert r["pid"].nunique() == PERSONAS and not r.duplicated(["pid", "pregunta", "perfil"]).any()
    assert solo20 or len(r) == 2 * len(items)
    r.to_parquet(AQUI / "probabilidades.parquet", index=False)
    if len(segundos) == PERSONAS // GRUPO:
        with open(AQUI / "tiempo_104.txt", "a", encoding="utf-8") as f:
            f.write(f"Corrida real: {sum(segundos) * GRUPO / 60:.0f} min para {PERSONAS} personas\n")
    print(f"Listo: {len(r)} filas")


if __name__ == "__main__":
    main()
