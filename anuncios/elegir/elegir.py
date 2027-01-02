"""Si el modelo escoge el titular, ¿cuántos clics más se consiguen que escogiendo al azar?

Usa las pruebas de Upworthy del periodo del examen (las más nuevas) con TODAS sus versiones, tengan o no un
ganador claro. En cada grupo (misma prueba, misma imagen, 2 o más titulares) cada modelo escoge un titular y
se mira cuántos clics tuvo, frente al promedio del grupo (que es lo que se espera escogiendo al azar).
No se entrena ningún LoRA: se usan los dos que ya están guardados.

REGLA ESCRITA ANTES DE CORRER: el LoRA "vale la pena para escoger" frente al rival barato (Qwen sin afinar +
regresión) solo si la diferencia de ganancia tiene todo el intervalo de 95% arriba de cero en las DOS semillas.

Uso, desde la carpeta "Hugging Face":
    python anuncios/elegir/elegir.py --prueba    rápido: revisa que todo cargue
    python anuncios/elegir/elegir.py
No modifica nada fuera de anuncios/elegir/.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
ANUNCIOS = AQUI.parent
sys.path.insert(0, str(ANUNCIOS))
import correr_anuncios as original  # mismos modelos, instrucciones y filtros de siempre

PRUEBA = "--prueba" in sys.argv
CAPA, C_RIVAL = 24, 1e-4  # lo que ganó en validación en la prueba de rivales
RIVAL = "Qwen sin afinar + regresión"


def leer_pares():
    p = pd.read_csv(ANUNCIOS / "pares.csv")
    p["fecha"] = pd.to_datetime(p.fecha, utc=True, format="mixed")
    return [p[p.parte == n].reset_index(drop=True) for n in ("entrenamiento", "validacion", "examen")]


def leer_grupos(tr, va):
    """Grupos del periodo del examen. Ningún titular ni prueba usados antes."""
    archivos = sorted(x for x in (ANUNCIOS / "datos").iterdir() if original.PATRON.match(x.name))
    d = pd.concat([pd.read_csv(x, low_memory=False) for x in archivos], ignore_index=True)
    d["fecha"] = pd.to_datetime(d.created_at.astype(str).str.replace(" UTC", "", regex=False), utc=True,
                                errors="coerce", format="mixed")
    d = d[d.fecha.notna() & (d.impressions > 0) & d.headline.notna()].copy()
    d["headline"] = d.headline.astype(str).str.strip()
    d = d[d.headline != ""]
    mala = (d.fecha >= pd.Timestamp("2013-06-25", tz="UTC")) & (d.fecha < pd.Timestamp("2014-01-11", tz="UTC"))
    if "problem" in d:
        mala |= d.problem.astype(str).str.lower().isin(["1", "1.0", "true"])
    d = d[~d.clickability_test_id.isin(set(d.loc[mala, "clickability_test_id"]))].copy()
    d["eyecatcher_id"] = d.eyecatcher_id.fillna("sin imagen").astype(str)
    fecha = d.groupby("clickability_test_id").fecha.min()
    corte = va.fecha.max()
    antes = pd.concat([tr, va])
    vistos = set(antes.a.str.lower()) | set(antes.b.str.lower())
    nuevas = set(fecha[fecha > corte].index) - set(antes.prueba)
    d = d[d.clickability_test_id.isin(nuevas)].copy()
    d["clave"] = d.headline.str.lower()
    g = d.groupby(["clickability_test_id", "eyecatcher_id", "clave"], as_index=False).agg(
        headline=("headline", "first"), n=("impressions", "sum"), c=("clicks", "sum"))
    grupos = []
    for (prueba, _), x in g.groupby(["clickability_test_id", "eyecatcher_id"], sort=True):
        if len(x) >= 2 and not set(x.clave) & vistos and x.c.sum() > 0:
            grupos.append((prueba, x.headline.tolist(), (x.c / x.n).to_numpy(float)))
    return grupos


# ---------------------------------------------------------------- modelos baratos
def puntajes_regresion(V, pos, tr, C, va=None):
    """Regresión sobre la diferencia de vectores; devuelve una función titular -> puntaje."""
    from sklearn.linear_model import LogisticRegression

    def dif(d):
        return V[[pos[t] for t in d.a]] - V[[pos[t] for t in d.b]]

    X = dif(tr)
    escala = X.std(0) + 1e-6 if va is None else 1.0
    mejor = None
    for c in (C if isinstance(C, tuple) else (C,)):
        r = LogisticRegression(C=c, fit_intercept=False, max_iter=3000 if va is not None else 1000).fit(X / escala, tr.y)
        acc = 0 if va is None else ((r.predict_proba(dif(va) / escala)[:, 1] > 0.5) == va.y).mean()
        if mejor is None or acc > mejor[0]:
            mejor = (acc, r)
    s = (V / escala) @ mejor[1].coef_[0]
    return lambda t: s[pos[t]]


def vectores_qwen(tok, modelo, textos):
    import torch
    dev = next(modelo.parameters()).device
    salida = []
    with torch.no_grad():
        for i in range(0, len(textos), 64):
            e = tok(textos[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h = modelo.model(**e, output_hidden_states=True, use_cache=False).hidden_states[CAPA]
            w = e["attention_mask"].unsqueeze(-1).float()
            salida.append(((h.float() * w).sum(1) / w.sum(1)).cpu().numpy())
    return np.concatenate(salida)


# ---------------------------------------------------------------- LoRA
def probabilidades_lora(tok, modelo, pares, nombre):
    """P(gana el primero) para cada par (a, b), tal como se le preguntó al entrenar."""
    import torch
    dev = next(modelo.parameters()).device
    A, B = (tok.encode(w, add_special_tokens=False)[0] for w in ("A", "B"))
    relleno = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def codificar(a, b):
        usuario = f"A: {a}\nB: {b}\n\nWhich headline got more clicks?"
        texto = tok.apply_chat_template([{"role": "system", "content": original.SISTEMA},
                                         {"role": "user", "content": usuario}],
                                        tokenize=False, add_generation_prompt=True)
        return tok.encode(texto, add_special_tokens=False)

    secuencias = [codificar(a, b) for a, b in pares]
    orden = sorted(range(len(pares)), key=lambda i: len(secuencias[i]))
    p = np.zeros(len(pares))
    t0, lotes = time.time(), -(-len(pares) // 16)
    with torch.no_grad():
        for k in range(lotes):
            cuales = orden[k * 16:(k + 1) * 16]
            largo = max(len(secuencias[i]) for i in cuales)
            ids = torch.full((len(cuales), largo), relleno)
            mascara = torch.zeros_like(ids)
            for f, i in enumerate(cuales):
                x = secuencias[i]
                ids[f, :len(x)], mascara[f, :len(x)] = torch.tensor(x), 1
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                h = modelo.model(ids.to(dev), attention_mask=mascara.to(dev), use_cache=False).last_hidden_state
                z = modelo.lm_head(h[torch.arange(len(cuales)), torch.tensor([len(secuencias[i]) - 1 for i in cuales])])
            p[cuales] = torch.softmax(z.float()[:, [A, B]], 1)[:, 0].cpu().numpy()
            if k == 9 or (k + 1) % 250 == 0:
                print(f"{nombre}: {k + 1}/{lotes} | faltan ~{(time.time() - t0) / (k + 1) * (lotes - k - 1) / 60:.0f} min",
                      flush=True)
    return p


# ---------------------------------------------------------------- todo junto
def main():
    t0 = time.time()
    tr, va, ex = leer_pares()
    grupos = leer_grupos(tr, va)
    if PRUEBA:
        grupos, tr, va = grupos[:30], tr.head(300), va.head(200)
        en = {(a, b) for _, hs, _ in grupos for a in hs for b in hs if a != b}
        ex = ex[[(a, b) in en for a, b in zip(ex.a, ex.b)]]  # conserva su número de fila
    titulares = [h for _, hs, _ in grupos for h in hs]
    print(f"{len(grupos)} grupos de {len(set(p for p, _, _ in grupos))} pruebas, {len(titulares)} titulares", flush=True)
    textos = sorted(pd.unique(pd.Series(titulares + [t for x in (tr, va, ex) for c in ("a", "b") for t in x[c]])), key=len)
    textos = list(textos)
    pos = {t: i for i, t in enumerate(textos)}

    puntaje = {"Embeddings": puntajes_regresion(original.cargar_embeddings()(textos), pos, tr, (0.1, 1, 10, 100), va)}
    print("listo: Embeddings", flush=True)

    from peft import PeftModel
    tok, modelo = original.cargar_modelo()
    modelo.eval()
    puntaje[RIVAL] = puntajes_regresion(vectores_qwen(tok, modelo, textos), pos, tr, C_RIVAL)
    print(f"listo: {RIVAL}", flush=True)

    # cada grupo: todos los pares en los dos órdenes
    ordenados = [(hs[i], hs[j]) for _, hs, _ in grupos for i in range(len(hs)) for j in range(len(hs)) if i != j]
    unicos = list(dict.fromkeys(ordenados))
    print(f"{len(unicos)} preguntas para cada LoRA", flush=True)
    con_lora = PeftModel.from_pretrained(modelo, str(ANUNCIOS / "adaptador"), adapter_name="s0")
    con_lora.load_adapter(str(ANUNCIOS / "semilla1" / "adaptador"), adapter_name="s1")
    guardado = pd.read_csv(ANUNCIOS / "rivales" / "probabilidades.csv")
    indice = {(a, b): k for k, a, b in zip(ex.index, ex.a, ex.b)}
    probs, coincide = {}, {}
    for semilla in (0, 1):
        nombre = f"LoRA semilla {semilla}"
        con_lora.set_adapter(f"s{semilla}")
        con_lora.eval()
        pr = dict(zip(unicos, probabilidades_lora(tok, modelo, unicos, nombre)))
        sim = {(a, b): (v + 1 - pr[(b, a)]) / 2 for (a, b), v in pr.items()}
        probs[nombre] = sim
        comunes = [(k, sim[par]) for par, k in indice.items() if par in sim]
        antes = np.array([guardado[nombre].iloc[k] for k, _ in comunes])
        ahora = np.array([v for _, v in comunes])
        gano = ex.y.loc[[k for k, _ in comunes]].to_numpy()
        coincide[nombre] = (np.abs(antes - ahora).mean(), ((ahora > 0.5) == gano).mean(), len(comunes))

    # comprobación: ¿son los mismos modelos de antes?
    y = ex.y.to_numpy()
    L = ["Comprobación sobre el examen de pares (antes: Embeddings 74.5%, Qwen + regresión 79.0%):"]
    for n, f in puntaje.items():
        acc = np.mean([(f(a) > f(b)) == t for a, b, t in zip(ex.a, ex.b, y)])
        L.append(f"  {n}: {100 * acc:.1f}%")
    for n, (dif, acc, k) in coincide.items():
        L.append(f"  {n}: {100 * acc:.1f}% en {k} pares (antes 82.1% y 82.4%); diferencia media de probabilidad "
                 f"contra lo guardado {dif:.4f}" + ("" if dif < 0.02 else "   <-- OJO: NO COINCIDE, no uses el resultado"))

    # escoger
    nombres = list(puntaje) + list(probs)
    filas = []
    for prueba, hs, ctr in grupos:
        fila = {"prueba": prueba, "k": len(hs), "promedio": ctr.mean(), "azar_acierta": (ctr == ctr.max()).mean()}
        for n in nombres:
            if n in puntaje:
                s = [puntaje[n](h) for h in hs]
            else:
                s = [np.mean([probs[n][(a, b)] for b in hs if b != a]) for a in hs]
            i = int(np.argmax(s))
            fila[n], fila["acierta " + n] = ctr[i], float(ctr[i] == ctr.max())
        filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(AQUI / "elecciones.csv", index=False)

    por_prueba = t.groupby("prueba")[["promedio"] + nombres].sum()
    rng = np.random.default_rng(0)
    muestras = [rng.integers(0, len(por_prueba), len(por_prueba)) for _ in range(2000)]
    base = por_prueba.promedio.to_numpy()

    def ganancia(n, filas_=None):
        x = por_prueba[n].to_numpy()
        return (x.sum() / base.sum() - 1) if filas_ is None else (x[filas_].sum() / base[filas_].sum() - 1)

    L += ["", f"{len(grupos)} grupos de {len(por_prueba)} pruebas, de {t.k.min()} a {t.k.max()} titulares cada uno",
          f"{'Quién escoge':32s} clics extra vs azar (IC 95%)      escoge el mejor",
          f"{'Al azar':32s} {'+0.0%':32s} {100 * t.azar_acierta.mean():.1f}%"]
    for n in nombres:
        lo, hi = np.percentile([ganancia(n, m) for m in muestras], [2.5, 97.5]) * 100
        L.append(f"{n:32s} {f'{100 * ganancia(n):+.1f}% ({lo:+.1f} a {hi:+.1f})':32s} {100 * t['acierta ' + n].mean():.1f}%")
    bajos, altos = [], []
    for n in probs:
        d = [ganancia(n, m) - ganancia(RIVAL, m) for m in muestras]
        lo, hi = np.percentile(d, [2.5, 97.5]) * 100
        bajos.append(lo)
        altos.append(hi)
        L.append(f"{n} menos {RIVAL}: {100 * (ganancia(n) - ganancia(RIVAL)):+.1f} puntos de ganancia "
                 f"(IC 95%: {lo:+.1f} a {hi:+.1f})")
    L.append("Según la regla: " + ("el LoRA SÍ vale la pena para escoger" if min(bajos) > 0 else
                                   "el rival barato escoge MEJOR que el LoRA" if max(altos) < 0 else
                                   "NO se demuestra que el LoRA escoja mejor que el rival barato"))
    texto = "\n".join(L)
    if PRUEBA:
        print("\n" + texto + f"\n\nPRUEBA OK ({time.time() - t0:.0f} s). Estos números son de una muestra mínima: no los uses.")
        return
    (AQUI / "resultados.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto + f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    ignorar = AQUI / ".gitignore"
    if not ignorar.exists():
        ignorar.write_text("elecciones.csv\n__pycache__/\n")
    main()
