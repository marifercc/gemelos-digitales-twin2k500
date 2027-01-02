"""¿El LoRA sigue escogiendo mejor si se JUNTAN los dos modelos baratos?

elegir.py comparó el LoRA contra el mejor modelo barato por separado. Juntar dos modelos baratos casi siempre
sale mejor que usar uno, y en el examen de pares esa mezcla había quedado muy cerca del LoRA. Aquí se revisa eso
para la tarea de escoger titular. No corre ningún LoRA: usa lo que ya escogieron (elecciones.csv).

REGLA ESCRITA ANTES DE CORRER: el LoRA solo "sigue valiendo la pena" si le gana a la MEJOR de las dos mezclas,
con todo el intervalo de 95% arriba de cero en las DOS semillas.
Es una revisión hecha después de ver el primer resultado, con los mismos datos: no es una confirmación nueva.

Uso, desde la carpeta "Hugging Face":
    python anuncios/elegir/combinado.py --prueba    rápido: revisa que todo cargue
    python anuncios/elegir/combinado.py
Solo escribe anuncios/elegir/combinado.txt.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
import correr_anuncios as original  # mismos modelos de siempre
import elegir  # mismos grupos y misma forma de entrenar los modelos baratos

PRUEBA = "--prueba" in sys.argv
R = elegir.RIVAL
MEZCLAS = ["Mezcla: promedio de probabilidades", "Mezcla: misma escala"]
LORAS = ["LoRA semilla 0", "LoRA semilla 1"]


def sigmoide(x):
    return 1 / (1 + np.exp(-x))


def main():
    t0 = time.time()
    antes = pd.read_csv(AQUI / "elecciones.csv")
    tr, va, ex = elegir.leer_pares()
    grupos = elegir.leer_grupos(tr, va)
    if len(grupos) != len(antes) or not np.allclose([c.mean() for _, _, c in grupos], antes.promedio):
        sys.exit("OJO: los grupos no coinciden con elecciones.csv. No sigo.")
    if PRUEBA:
        grupos, antes, tr, va, ex = grupos[:30], antes.head(30), tr.head(300), va.head(200), ex.head(200)
    textos = [h for _, hs, _ in grupos for h in hs] + [t for x in (tr, va, ex) for c in ("a", "b") for t in x[c]]
    textos = sorted(pd.unique(pd.Series(textos)), key=len)
    pos = {t: i for i, t in enumerate(textos)}
    print(f"{len(grupos)} grupos, {len(textos)} textos", flush=True)

    emb = elegir.puntajes_regresion(original.cargar_embeddings()(textos), pos, tr, (0.1, 1, 10, 100), va)
    print("listo: Embeddings", flush=True)
    tok, modelo = original.cargar_modelo()
    modelo.eval()
    qwen = elegir.puntajes_regresion(elegir.vectores_qwen(tok, modelo, textos), pos, tr, elegir.C_RIVAL)
    print(f"listo: {R}", flush=True)

    # "misma escala": cada puntaje se divide entre cuánto varía en los pares de ENTRENAMIENTO
    escala = [np.std([f(a) - f(b) for a, b in zip(tr.a, tr.b)]) + 1e-9 for f in (emb, qwen)]

    filas = []
    for _, hs, ctr in grupos:
        e = np.array([emb(h) for h in hs])
        q = np.array([qwen(h) for h in hs])
        p = (sigmoide(e[:, None] - e[None, :]) + sigmoide(q[:, None] - q[None, :])) / 2
        np.fill_diagonal(p, 0)
        eleccion = {"Embeddings": e, R: q, MEZCLAS[0]: p.sum(1), MEZCLAS[1]: e / escala[0] + q / escala[1]}
        fila = {}
        for n, s in eleccion.items():
            i = int(np.argmax(s))
            fila[n], fila["acierta " + n] = ctr[i], float(ctr[i] == ctr.max())
        filas.append(fila)
    t = pd.DataFrame(filas)
    for c in ["prueba", "promedio"] + LORAS + ["acierta " + n for n in LORAS]:
        t[c] = antes[c].to_numpy()

    # comprobación: los modelos baratos deben escoger lo mismo que en elegir.py
    L = ["Comprobación (deben repetir lo de elegir.py):"]
    for n in ("Embeddings", R):
        igual = np.isclose(t[n], antes[n]).mean()
        L.append(f"  {n}: mismo titular en {100 * igual:.1f}% de los grupos"
                 + ("" if igual >= 0.98 or PRUEBA else "   <-- OJO: NO COINCIDE, no uses el resultado"))
    # y en el examen de pares (esta mezcla da 79.2% y 79.7%; el 81.0% y 81.5% eran de otra: modelo chico + Qwen)
    ae, be, aq, bq = (np.array([f(x) for x in ex[c]]) for f in (emb, qwen) for c in ("a", "b"))
    simple = (sigmoide(ae - be) + sigmoide(aq - bq)) / 2 > 0.5
    misma = (ae - be) / escala[0] + (aq - bq) / escala[1] > 0
    L.append(f"  Examen de pares con las mezclas: {100 * (simple == ex.y).mean():.1f}% y {100 * (misma == ex.y).mean():.1f}%")

    nombres = ["Embeddings", R] + MEZCLAS + LORAS
    por = t.groupby("prueba")[["promedio"] + nombres].sum()
    rng = np.random.default_rng(0)
    muestras = [rng.integers(0, len(por), len(por)) for _ in range(2000)]
    M = {c: por[c].to_numpy() for c in por.columns}

    def g(n, i=slice(None)):
        return M[n][i].sum() / M["promedio"][i].sum() - 1

    L += ["", f"{len(t)} grupos de {len(por)} pruebas", f"{'Quién escoge':36s} clics extra vs azar (IC 95%)   escoge el mejor"]
    for n in nombres:
        lo, hi = np.percentile([g(n, i) for i in muestras], [2.5, 97.5]) * 100
        L.append(f"{n:36s} {f'{100 * g(n):+.1f}% ({lo:+.1f} a {hi:+.1f})':30s} {100 * t['acierta ' + n].mean():.1f}%")
    mejor = max(MEZCLAS, key=g)  # se compara contra la que salga mejor: a favor del rival
    L.append("")
    bajos, altos = [], []
    for m in MEZCLAS:
        for n in LORAS:
            lo, hi = np.percentile([g(n, i) - g(m, i) for i in muestras], [2.5, 97.5]) * 100
            if m == mejor:
                bajos.append(lo)
                altos.append(hi)
            L.append(f"{n} menos {m}: {100 * (g(n) - g(m)):+.1f} puntos (IC 95%: {lo:+.1f} a {hi:+.1f})")
    L.append(f"Mejor mezcla barata: {mejor}")
    L.append("Según la regla: " + ("el LoRA SÍ sigue valiendo la pena" if min(bajos) > 0 else
                                   "la mezcla barata escoge MEJOR que el LoRA" if max(altos) < 0 else
                                   "NO se demuestra que el LoRA escoja mejor que juntar los dos baratos"))
    texto = "\n".join(L)
    if PRUEBA:
        print("\n" + texto + f"\n\nPRUEBA OK ({time.time() - t0:.0f} s). Estos números son de una muestra mínima: no los uses.")
        return
    (AQUI / "combinado.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto + f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
