"""¿El LoRA de titulares le gana también a rivales más fuertes que los de correr_anuncios.py?

Rivales (mismos 15932 pares de entrenamiento; todo se elige SOLO con validación, nunca con el examen):
  1. Qwen sin entrenar + regresión: los vectores internos del mismo Qwen2.5-3B (capas 12, 18, 24 y 30) y una
     regresión logística encima. Si empata con el LoRA, el mérito era del modelo base y no del LoRA.
  2. Modelo chico afinado: all-mpnet-base-v2 (110 M) entrenado completo para dar un puntaje a cada titular.
     Hasta 4 vueltas y 2 semillas; se usa la mejor en validación.

REGLA ESCRITA ANTES DE CORRER: la ventaja del LoRA se sostiene si "LoRA menos el mejor rival según validación"
tiene todo el intervalo de 95% arriba de cero en las DOS semillas del LoRA. Si no, se reporta que no se sostiene.

Uso, desde la carpeta "Hugging Face":  python anuncios/rivales/rivales.py [--prueba]
No modifica nada fuera de anuncios/rivales/. No usa API.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

AQUI = Path(__file__).resolve().parent
ANUNCIOS = AQUI.parent
PRUEBA = "--prueba" in sys.argv
DEV = os.environ.get("RIVALES_DEV", "cuda")
QWEN = os.environ.get("RIVALES_QWEN", "Qwen/Qwen2.5-3B-Instruct")
CHICO = "sentence-transformers/all-mpnet-base-v2"
CAPAS = [1, 2] if "RIVALES_QWEN" in os.environ else [12, 18, 24, 30]
CS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def acierto(p, y):
    return ((p > 0.5) == y).mean()


def promedio(h, mascara):
    w = mascara.unsqueeze(-1).float()
    return (h.float() * w).sum(1) / w.sum(1)


def qwen_congelado(tr, va, ex):
    textos = pd.unique(pd.concat([x[c] for x in (tr, va, ex) for c in ("a", "b")]))
    textos = sorted(textos, key=len)
    pos = {t: i for i, t in enumerate(textos)}
    tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    m = AutoModel.from_pretrained(QWEN, dtype=torch.float16 if DEV == "cuda" else torch.float32, local_files_only=True).to(DEV).eval()
    V = {c: [] for c in CAPAS}
    with torch.no_grad():
        for i in range(0, len(textos), 64):
            e = tok(textos[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
            hs = m(**e, output_hidden_states=True, use_cache=False).hidden_states
            for c in CAPAS:
                V[c].append(promedio(hs[c], e["attention_mask"]).cpu().numpy())
    del m
    if DEV == "cuda":
        torch.cuda.empty_cache()
    print(f"Qwen: {len(textos)} titulares convertidos en vectores", flush=True)
    V = {c: np.concatenate(v) for c, v in V.items()}

    def dif(c, d):
        return V[c][[pos[t] for t in d.a]] - V[c][[pos[t] for t in d.b]]

    def ajustar(c):
        X, escala, salida = dif(c, tr), None, []
        escala = X.std(0) + 1e-6
        for C in CS:
            r = LogisticRegression(C=C, fit_intercept=False, max_iter=1000).fit(X / escala, tr.y)
            salida.append((acierto(r.predict_proba(dif(c, va) / escala)[:, 1], va.y.values), c, C,
                           r.predict_proba(dif(c, ex) / escala)[:, 1]))
        return salida

    todos = sum(Parallel(n_jobs=min(4, len(CAPAS)), prefer="threads")(delayed(ajustar)(c) for c in CAPAS), [])
    for v, c, C, _ in todos:
        print(f"  capa {c} C={C:g}: validación {100 * v:.1f}%", flush=True)
    v, c, C, p = max(todos, key=lambda t: t[0])
    return v, p, f"capa {c}, C={C:g}"


def chico_afinado(tr, va, ex, semilla, vueltas):
    torch.manual_seed(semilla)
    tok = AutoTokenizer.from_pretrained(CHICO, local_files_only=True)
    m = AutoModel.from_pretrained(CHICO, dtype=torch.float32, local_files_only=True).to(DEV)
    cabeza = torch.nn.Linear(m.config.hidden_size, 1).to(DEV)
    params = list(m.parameters()) + list(cabeza.parameters())
    lote, pasos = 32, vueltas * -(-len(tr) // 32)
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / max(1, 0.1 * pasos), max(0.0, (pasos - k) / (0.9 * pasos))))
    esc = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    def puntaje(textos):
        e = tok(list(textos), padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            h = m(**e).last_hidden_state
        return cabeza(promedio(h, e["attention_mask"])).squeeze(1)

    def prob(d):
        m.eval()
        with torch.no_grad():
            z = [(puntaje(d.a.iloc[i:i + 128]) - puntaje(d.b.iloc[i:i + 128])).cpu() for i in range(0, len(d), 128)]
        return torch.sigmoid(torch.cat(z)).numpy()

    mejor, y = None, torch.tensor(tr.y.values, dtype=torch.float32)
    for vuelta in range(vueltas):
        m.train()
        orden = np.random.default_rng(100 * semilla + vuelta).permutation(len(tr))
        suma = 0.0
        for i in range(0, len(tr), lote):
            k = orden[i:i + lote]
            z = puntaje(tr.a.iloc[k]) - puntaje(tr.b.iloc[k])
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(z, y[k].to(DEV))
            assert torch.isfinite(perdida), "pérdida no finita"
            esc.scale(perdida).backward()
            esc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            esc.step(opt); esc.update(); sched.step(); opt.zero_grad(set_to_none=True)
            suma += perdida.item() * len(k)
        v = acierto(prob(va), va.y.values)
        print(f"  modelo chico, semilla {semilla}, vuelta {vuelta + 1}: pérdida {suma / len(tr):.3f}, validación {100 * v:.1f}%", flush=True)
        if mejor is None or v > mejor[0]:
            mejor = (v, prob(ex), f"semilla {semilla}, vuelta {vuelta + 1}")
    return mejor


def main():
    t0 = time.time()
    P = pd.read_csv(ANUNCIOS / "pares.csv")
    tr, va, ex = (P[P.parte == n].reset_index(drop=True) for n in ("entrenamiento", "validacion", "examen"))
    original = pd.read_csv(ANUNCIOS / "probabilidades.csv")
    otra = ANUNCIOS / "semilla1" / "probabilidades.csv"
    repetida = pd.read_csv(otra) if otra.exists() or not PRUEBA else original
    for d in (original, repetida):
        assert (d.prueba.values == ex.prueba.values).all() and (d.y.values == ex.y.values).all(), "el examen no coincide"
    loras = {"LoRA semilla 0": original.LoRA.values, "LoRA semilla 1": repetida.LoRA.values}
    if PRUEBA:
        tr, va, ex = tr.head(96), va.head(64), ex.head(64)
        loras = {n: p[:64] for n, p in loras.items()}
        original = original.head(64)
    rivales = {"Qwen sin entrenar + regresión": qwen_congelado(tr, va, ex)}
    rivales["Modelo chico afinado"] = max((chico_afinado(tr, va, ex, s, 1 if PRUEBA else 4) for s in (0, 1)), key=lambda t: t[0])
    mejor = max(rivales, key=lambda n: rivales[n][0])

    y = ex.y.values
    g = np.unique(ex.prueba, return_inverse=True)[1]
    n = np.bincount(g)
    rng = np.random.default_rng(0)
    muestras = [rng.integers(0, len(n), len(n)) for _ in range(2000)]
    probs = {"Embeddings (rival anterior)": original["Embeddings"].values, **{k: r[1] for k, r in rivales.items()}, **loras}
    ok = {k: ((p > 0.5) == y).astype(float) for k, p in probs.items()}
    L = [f"Examen: {len(y)} pares de {len(n)} pruebas (al azar = 50%)"]
    L += [f"{k:34s} {100 * v.mean():.1f}%" + (f"   (validación {100 * rivales[k][0]:.1f}%; {rivales[k][2]})" if k in rivales else "")
          for k, v in ok.items()]
    L.append(f"Mejor rival según validación: {mejor}")
    bajos = []
    for l in loras:
        for r in rivales:
            d = ok[l] - ok[r]
            s = np.bincount(g, d)
            lo, hi = np.percentile([s[k].sum() / n[k].sum() for k in muestras], [2.5, 97.5]) * 100
            L.append(f"{l} menos {r}: {100 * d.mean():+.1f} puntos (IC 95%: {lo:+.1f} a {hi:+.1f})")
            if r == mejor:
                bajos.append(lo)
    L.append("Según la regla: " + ("la ventaja del LoRA SE SOSTIENE contra rivales más fuertes" if min(bajos) > 0
                                   else "la ventaja del LoRA NO se sostiene contra rivales más fuertes"))
    if PRUEBA:
        print(f"PRUEBA OK ({time.time() - t0:.0f} s)")
        return
    (AQUI / "resultados.txt").write_text("\n".join(L), encoding="utf-8")
    pd.DataFrame({"prueba": ex.prueba, "y": y, **{k: np.round(p, 5) for k, p in probs.items()}}).to_csv(AQUI / "probabilidades.csv", index=False)
    print("\n" + "\n".join(L) + f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
