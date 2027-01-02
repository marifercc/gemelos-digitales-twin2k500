"""La revisión que faltaba: el LoRA contra la mezcla MÁS FUERTE de modelos baratos.

combinado.py mezcló Embeddings + Qwen con regresión. La mezcla que casi empataba con el LoRA en el examen de
pares (81.0% y 81.5%) era otra: el modelo chico afinado + Qwen con regresión. Aquí se prueba esa escogiendo
titulares. El modelo chico no quedó guardado, así que se vuelve a entrenar igual que en rivales.py (mismos
datos, semillas, vueltas y orden; se usa la mejor vuelta según validación). No corre ningún LoRA.

REGLA ESCRITA ANTES DE CORRER: el LoRA solo "sigue valiendo la pena" si le gana a TODAS las opciones baratas
(cada modelo solo y cada mezcla), con todo el intervalo de 95% arriba de cero, en sus DOS semillas.
Es la última ronda de rivales baratos: lo que salga es la respuesta.
Se hace con datos que ya vimos, así que no es una confirmación independiente.

Uso, desde la carpeta "Hugging Face":
    python anuncios/elegir/combinado_fuerte.py --prueba    rápido: revisa que todo cargue
    python anuncios/elegir/combinado_fuerte.py
Solo escribe combinado_fuerte.txt y combinado_fuerte.csv dentro de anuncios/elegir/.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
ANUNCIOS = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(ANUNCIOS))
import correr_anuncios as original  # mismos modelos de siempre
import elegir  # mismos grupos y mismas regresiones

PRUEBA = "--prueba" in sys.argv
DEV = os.environ.get("RIVALES_DEV", "cuda")
CHICO = "sentence-transformers/all-mpnet-base-v2"
E, Q, C = "Embeddings", elegir.RIVAL, "Modelo chico afinado"
COMBOS = {"Embeddings+Qwen": [E, Q], "Chico+Qwen": [C, Q], "Los tres": [E, Q, C]}
LORAS = ["LoRA semilla 0", "LoRA semilla 1"]


def sigmoide(x):
    return 1 / (1 + np.exp(-x))


def modelo_chico(tr, va, textos, semillas, vueltas):
    """Igual que chico_afinado() de rivales.py, pero devuelve el puntaje de cada titular en la mejor vuelta."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    y = torch.tensor(tr.y.values, dtype=torch.float32)
    mejor = None
    for semilla in semillas:
        torch.manual_seed(semilla)
        tok = AutoTokenizer.from_pretrained(CHICO, local_files_only=True)
        m = AutoModel.from_pretrained(CHICO, dtype=torch.float32, local_files_only=True).to(DEV)
        cabeza = torch.nn.Linear(m.config.hidden_size, 1).to(DEV)
        params = list(m.parameters()) + list(cabeza.parameters())
        lote, pasos = 32, vueltas * -(-len(tr) // 32)
        opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: min((k + 1) / max(1, 0.1 * pasos), max(0.0, (pasos - k) / (0.9 * pasos))))
        esc = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

        def puntaje(x):
            e = tok(list(x), padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                h = m(**e).last_hidden_state
            w = e["attention_mask"].unsqueeze(-1).float()
            return cabeza((h.float() * w).sum(1) / w.sum(1)).squeeze(1)

        def evaluar(x):
            x = list(x)
            m.eval()
            with torch.no_grad():
                return np.concatenate([puntaje(x[i:i + 128]).float().cpu().numpy() for i in range(0, len(x), 128)])

        for vuelta in range(vueltas):
            m.train()
            orden = np.random.default_rng(100 * semilla + vuelta).permutation(len(tr))
            for i in range(0, len(tr), lote):
                k = orden[i:i + lote]
                z = puntaje(tr.a.iloc[k]) - puntaje(tr.b.iloc[k])
                perdida = torch.nn.functional.binary_cross_entropy_with_logits(z, y[k].to(DEV))
                assert torch.isfinite(perdida), "pérdida no finita"
                esc.scale(perdida).backward()
                esc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                esc.step(opt)
                esc.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            v = ((evaluar(va.a) - evaluar(va.b) > 0) == va.y.values).mean()
            print(f"  modelo chico, semilla {semilla}, vuelta {vuelta + 1}: validación {100 * v:.1f}%", flush=True)
            if mejor is None or v > mejor[0]:
                mejor = (v, evaluar(textos), f"semilla {semilla}, vuelta {vuelta + 1}")
        del m, cabeza, params, opt, sched
        if DEV == "cuda":
            torch.cuda.empty_cache()
    return mejor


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

    val, s_chico, cual = modelo_chico(tr, va, textos, (0,) if PRUEBA else (0, 1), 1 if PRUEBA else 4)
    puntaje = {C: lambda t: s_chico[pos[t]]}
    print(f"listo: {C} ({cual}, validación {100 * val:.1f}%)", flush=True)
    puntaje[E] = elegir.puntajes_regresion(original.cargar_embeddings()(textos), pos, tr, (0.1, 1, 10, 100), va)
    print(f"listo: {E}", flush=True)
    tok, modelo = original.cargar_modelo()
    modelo.eval()
    puntaje[Q] = elegir.puntajes_regresion(elegir.vectores_qwen(tok, modelo, textos), pos, tr, elegir.C_RIVAL)
    print(f"listo: {Q}", flush=True)

    # "misma escala": cada puntaje se divide entre cuánto varía en los pares de ENTRENAMIENTO
    escala = {n: np.std([f(a) - f(b) for a, b in zip(tr.a, tr.b)]) + 1e-9 for n, f in puntaje.items()}
    mezclas = [f"{c}: {modo}" for c in COMBOS for modo in ("promedio", "misma escala")]

    filas = []
    for _, hs, ctr in grupos:
        s = {n: np.array([f(h) for h in hs], dtype=float) for n, f in puntaje.items()}
        eleccion = dict(s)
        for combo, quienes in COMBOS.items():
            p = sum(sigmoide(s[n][:, None] - s[n][None, :]) for n in quienes) / len(quienes)
            np.fill_diagonal(p, 0)
            eleccion[f"{combo}: promedio"] = p.sum(1)
            eleccion[f"{combo}: misma escala"] = sum(s[n] / escala[n] for n in quienes)
        fila = {}
        for n, x in eleccion.items():
            i = int(np.argmax(x))
            fila[n], fila["acierta " + n] = ctr[i], float(ctr[i] == ctr.max())
        filas.append(fila)
    t = pd.DataFrame(filas)
    for c in ["prueba", "promedio"] + LORAS + ["acierta " + n for n in LORAS]:
        t[c] = antes[c].to_numpy()

    # comprobaciones
    L = ["Comprobación:"]
    for n in (E, Q):
        igual = np.isclose(t[n], antes[n]).mean()
        L.append(f"  {n}: mismo titular que en elegir.py en {100 * igual:.1f}% de los grupos"
                 + ("" if igual >= 0.98 or PRUEBA else "   <-- OJO: NO COINCIDE, no uses el resultado"))
    dif = {n: np.array([f(a) - f(b) for a, b in zip(ex.a, ex.b)]) for n, f in puntaje.items()}
    gana = ex.y.to_numpy()
    acc_chico = ((dif[C] > 0) == gana).mean()
    L.append(f"  {C} vuelto a entrenar ({cual}): {100 * acc_chico:.1f}% en el examen de pares (antes 78.7%)"
             + ("" if acc_chico >= 0.777 or PRUEBA else "   <-- OJO: SALIÓ MÁS DÉBIL QUE ANTES, no uses el resultado"))
    for combo, quienes in COMBOS.items():
        prom = sum(sigmoide(dif[n]) for n in quienes) / len(quienes) > 0.5
        esc = sum(dif[n] / escala[n] for n in quienes) > 0
        L.append(f"  Examen de pares, {combo}: {100 * (prom == gana).mean():.1f}% y {100 * (esc == gana).mean():.1f}%")

    nombres = [E, Q, C] + mezclas + LORAS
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
    baratos = [E, Q, C] + mezclas
    mejor = max(baratos, key=g)
    L += ["", "LoRA menos cada opción barata, en puntos (IC 95%):"]
    bajos, altos_mejor = [], []
    for m in baratos:
        partes = []
        for k, n in enumerate(LORAS):
            lo, hi = np.percentile([g(n, i) - g(m, i) for i in muestras], [2.5, 97.5]) * 100
            bajos.append(lo)
            if m == mejor:
                altos_mejor.append(hi)
            partes.append(f"semilla {k} {100 * (g(n) - g(m)):+.1f} ({lo:+.1f} a {hi:+.1f})")
        L.append(f"  {m:34s} " + " | ".join(partes))
    L.append(f"Mejor opción barata: {mejor}")
    L.append("Según la regla: " + ("el LoRA SÍ le gana a todas las opciones baratas" if min(bajos) > 0 else
                                   "la mejor opción barata escoge MEJOR que el LoRA" if max(altos_mejor) < 0 else
                                   "NO se demuestra que el LoRA escoja mejor que todas las opciones baratas"))
    texto = "\n".join(L)
    if PRUEBA:
        print("\n" + texto + f"\n\nPRUEBA OK ({time.time() - t0:.0f} s). Estos números son de una muestra mínima: no los uses.")
        return
    (AQUI / "combinado_fuerte.txt").write_text(texto, encoding="utf-8")
    t.to_csv(AQUI / "combinado_fuerte.csv", index=False)
    print("\n" + texto + f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
