"""¿Un LoRA aprende qué titular gana mejor que la estadística?

Datos: Upworthy Research Archive (Matias et al., 2021; licencia CC BY 4.0), pruebas A/B reales de titulares.
Solo se comparan titulares de la misma prueba con la MISMA imagen y con una diferencia de clics clara.
Se aprende con las pruebas más antiguas y el examen son las más nuevas.

Regla fijada ANTES de correr: el LoRA "sí" funciona si en el examen le gana a la mejor estadística
(elegida en validación) y todo el intervalo de 95% de la diferencia queda arriba de cero.

Uso, desde la carpeta "Hugging Face":
    python anuncios/correr_anuncios.py --datos    baja los datos y mide solo la estadística
    python anuncios/correr_anuncios.py --prueba   unos minutos: revisa que la GPU y el modelo funcionen
    python anuncios/correr_anuncios.py            todo: entrena y evalúa
Si se interrumpe, vuelve a correr el mismo comando: retoma donde iba.
"""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
DATOS = AQUI / "datos"
SALIDA = AQUI / "adaptador"
MODELO = "Qwen/Qwen2.5-3B-Instruct"
EMBEDDINGS = "sentence-transformers/all-mpnet-base-v2"
LOTE, MICRO, LR = 16, 4, 5e-5
MAX_ENTRENAMIENTO = 100000  # tope de pares para el LoRA: 100000 = usa todos, igual que la estadística
MAX_POR_PRUEBA = 3        # para que una prueba con muchas versiones no pese demasiado
PATRON = re.compile(r"upworthy-archive-(exploratory|confirmatory|holdout)-packages.*\.csv$", re.I)
SISTEMA = ("You predict which of two headlines for the same article got the higher click-through rate. "
           "Answer A or B.")


# ---------------------------------------------------------------- datos
def archivos_osf(url):
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        for it in d["data"]:
            a = it["attributes"]
            if a["kind"] == "folder":
                yield from archivos_osf(it["relationships"]["files"]["links"]["related"]["href"])
            else:
                yield a["name"], it["links"]["download"]
        url = d["links"].get("next")


def bajar_datos():
    DATOS.mkdir(exist_ok=True)
    try:
        if not (DATOS / "completo.txt").exists():
            for nombre, liga in archivos_osf("https://api.osf.io/v2/nodes/jd64p/files/osfstorage/"):
                if PATRON.match(nombre) and not (DATOS / nombre).exists():
                    print("Bajando", nombre, flush=True)
                    urllib.request.urlretrieve(liga, DATOS / (nombre + ".parte"))
                    (DATOS / (nombre + ".parte")).replace(DATOS / nombre)
            if any(PATRON.match(p.name) for p in DATOS.iterdir()):
                (DATOS / "completo.txt").write_text("descarga completa")
    except Exception as e:
        print(f"No se pudo bajar de osf.io: {e}")
    archivos = sorted(p for p in DATOS.iterdir() if PATRON.match(p.name))
    if not archivos:
        sys.exit("No hay datos. Bájalos a mano de https://osf.io/jd64p/ (carpeta upworthy-archive-datasets) "
                 f"y ponlos en {DATOS}")
    print("Archivos usados:", ", ".join(p.name for p in archivos))
    if len(archivos) < 3:
        print("OJO: el archivo de Upworthy tiene 3 archivos de 'packages'; estás usando menos.")
    return archivos


def preparar():
    """Devuelve los pares de titulares divididos en entrenamiento, validación y examen."""
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in bajar_datos()], ignore_index=True)
    faltan = {"created_at", "clickability_test_id", "headline", "eyecatcher_id", "impressions", "clicks"} - set(d.columns)
    if faltan:
        sys.exit(f"Faltan columnas {faltan}. Hay: {list(d.columns)}")
    d["fecha"] = pd.to_datetime(d.created_at.astype(str).str.replace(" UTC", "", regex=False), utc=True,
                                errors="coerce", format="mixed")
    if d.fecha.notna().mean() < 0.9:
        sys.exit(f"No entiendo las fechas. Ejemplos: {d.created_at.head(3).tolist()}")
    d = d[d.fecha.notna() & (d.impressions > 0) & d.headline.notna()].copy()
    d["headline"] = d.headline.astype(str).str.strip()
    d = d[d.headline != ""]
    # Los autores avisan que del 25-jun-2013 al 10-ene-2014 la asignación al azar falló: fuera.
    mala = (d.fecha >= pd.Timestamp("2013-06-25", tz="UTC")) & (d.fecha < pd.Timestamp("2014-01-11", tz="UTC"))
    if "problem" in d:
        mala |= d.problem.astype(str).str.lower().isin(["1", "1.0", "true"])
    d = d[~d.clickability_test_id.isin(set(d.loc[mala, "clickability_test_id"]))].copy()
    d["eyecatcher_id"] = d.eyecatcher_id.fillna("sin imagen").astype(str)
    g = d.groupby(["clickability_test_id", "eyecatcher_id", "headline"], as_index=False).agg(
        n=("impressions", "sum"), c=("clicks", "sum"), fecha=("fecha", "min"))

    pares = []
    for (prueba, _), x in g.groupby(["clickability_test_id", "eyecatcher_id"], sort=True):
        if len(x) < 2:
            continue
        n, c, h = x.n.to_numpy(float), x.c.to_numpy(float), x.headline.to_numpy()
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                p = (c[i] + c[j]) / (n[i] + n[j])
                ee = np.sqrt(max(p * (1 - p), 0) * (1 / n[i] + 1 / n[j]))
                dif = c[i] / n[i] - c[j] / n[j]
                if ee > 0 and abs(dif) >= 1.96 * ee and h[i].lower() != h[j].lower():
                    pares.append((prueba, x.fecha.min(), *((h[i], h[j]) if dif > 0 else (h[j], h[i]))))
    p = pd.DataFrame(pares, columns=["prueba", "fecha", "gana", "pierde"])
    if len(p) < 500:
        sys.exit(f"Solo salieron {len(p)} pares con diferencia clara: muy pocos. Revisa los datos bajados.")
    p["fecha"] = p.groupby("prueba").fecha.transform("min")
    p = p.sample(frac=1, random_state=0).groupby("prueba").head(MAX_POR_PRUEBA).copy()
    voltea = np.random.default_rng(0).random(len(p)) < 0.5  # que la ganadora no sea siempre la A
    p["a"] = np.where(voltea, p.pierde, p.gana)
    p["b"] = np.where(voltea, p.gana, p.pierde)
    p["y"] = (~voltea).astype(int)  # 1 = ganó A

    fechas = p.groupby("prueba").fecha.first().sort_values()
    c1, c2 = fechas.quantile(0.70), fechas.quantile(0.80)
    p["parte"] = np.where(p.fecha <= c1, "entrenamiento", np.where(p.fecha <= c2, "validacion", "examen"))
    partes, vistos = {}, set()
    for nombre in ["entrenamiento", "validacion", "examen"]:
        x = p[p.parte == nombre]
        x = x[~x.a.str.lower().isin(vistos) & ~x.b.str.lower().isin(vistos)]  # ningún titular repetido entre partes
        vistos |= set(x.a.str.lower()) | set(x.b.str.lower())
        partes[nombre] = x.sample(frac=1, random_state=1).reset_index(drop=True)
        fuera = f"{x.fecha.min():%Y-%m-%d} a {x.fecha.max():%Y-%m-%d}" if len(x) else "sin datos"
        print(f"{nombre:14s} {len(x):6d} pares de {x.prueba.nunique():5d} pruebas ({fuera})")
    pd.concat(partes.values())[["parte", "prueba", "fecha", "a", "b", "y"]].to_csv(AQUI / "pares.csv", index=False)
    return partes


# ---------------------------------------------------------------- estadística
def cargar_embeddings():
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(EMBEDDINGS)
    m = AutoModel.from_pretrained(EMBEDDINGS).to(dev).eval()

    def incrustar(textos):
        salida = []
        with torch.no_grad():
            for i in range(0, len(textos), 128):
                e = tok(textos[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                h, w = m(**e).last_hidden_state, e["attention_mask"].unsqueeze(-1)
                salida.append(torch.nn.functional.normalize((h * w).sum(1) / w.sum(1), dim=1).cpu().numpy())
        return np.vstack(salida)

    return incrustar


def estadistica(partes):
    """Regresión logística sobre la diferencia entre los dos titulares. Devuelve {nombre: (acierto_val, prob_examen)}."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tr, va, ex = partes["entrenamiento"], partes["validacion"], partes["examen"]
    chico, salida = tr.head(MAX_ENTRENAMIENTO), {}

    def ajustar(nombre, vec, datos):
        mejor = None
        for C in (0.1, 1, 10, 100):
            m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(vec(datos.a) - vec(datos.b), datos.y)
            acc = ((m.predict_proba(vec(va.a) - vec(va.b))[:, 1] > 0.5) == va.y).mean()
            if mejor is None or acc > mejor[0]:
                mejor = (acc, m)
        salida[nombre] = (mejor[0], mejor[1].predict_proba(vec(ex.a) - vec(ex.b))[:, 1])
        print(f"listo: {nombre}", flush=True)

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(pd.concat([tr.a, tr.b]))
    ajustar("Palabras (TF-IDF)", tf.transform, chico)
    if len(tr) > len(chico):
        ajustar("Palabras (TF-IDF), todos los pares", tf.transform, tr)
    try:
        incrustar = cargar_embeddings()
    except Exception as e:
        print(f"Se omiten los embeddings: {type(e).__name__}: {e}")
    else:
        textos = list(pd.unique(pd.concat([x[c] for x in partes.values() for c in ("a", "b")])))
        E, pos = incrustar(textos), {t: i for i, t in enumerate(textos)}
        vec = lambda s: E[[pos[t] for t in s]]
        ajustar("Embeddings", vec, chico)
        if len(tr) > len(chico):
            ajustar("Embeddings, todos los pares", vec, tr)
    return salida


# ---------------------------------------------------------------- modelo de lenguaje
def cargar_modelo():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELO)
    base = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float16, device_map={"": 0},
                                                attn_implementation="sdpa")
    return tok, base


def modelo_de_lenguaje(partes, prueba):
    """Devuelve las probabilidades de 'ganó A' en el examen: modelo sin LoRA y con LoRA."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    solo_cpu = os.environ.get("ANUNCIOS_CPU") == "1"  # solo para pruebas internas del código
    assert torch.cuda.is_available() or solo_cpu, "No se detecta la GPU (CUDA). Usa el mismo Python que en los otros LoRA."
    dev = "cpu" if solo_cpu else "cuda"
    torch.manual_seed(0)
    tok, base = cargar_modelo()
    A, B = (tok.encode(w, add_special_tokens=False)[0] for w in ("A", "B"))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    params = [p for p in m.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    qwen = m.base_model.model
    relleno = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def codificar(a, b):
        usuario = f"A: {a}\nB: {b}\n\nWhich headline got more clicks?"
        texto = tok.apply_chat_template([{"role": "system", "content": SISTEMA}, {"role": "user", "content": usuario}],
                                        tokenize=False, add_generation_prompt=True)
        return tok.encode(texto, add_special_tokens=False)

    def logits_ab(secuencias):
        largo = max(map(len, secuencias))
        ids = torch.full((len(secuencias), largo), relleno)
        mascara = torch.zeros_like(ids)
        for f, x in enumerate(secuencias):
            ids[f, :len(x)], mascara[f, :len(x)] = torch.tensor(x), 1
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            h = qwen.model(ids.to(dev), attention_mask=mascara.to(dev), use_cache=False).last_hidden_state
            z = qwen.lm_head(h[torch.arange(len(secuencias)), torch.tensor([len(x) - 1 for x in secuencias])])
        return z.float()[:, [A, B]]

    tr = partes["entrenamiento"].head(MAX_ENTRENAMIENTO)
    ejemplos = [(a, b, y) for a, b, y in zip(tr.a, tr.b, tr.y)] + [(b, a, 1 - y) for a, b, y in zip(tr.a, tr.b, tr.y)]
    ejemplos = [ejemplos[i] for i in np.random.default_rng(2).permutation(len(ejemplos))]

    pesos = SALIDA / "adapter_model.safetensors"
    if pesos.exists() and not prueba:
        from safetensors.torch import load_file
        set_peft_model_state_dict(m, load_file(pesos))
        print("Ya había un LoRA entrenado; solo evalúo.", flush=True)
    else:
        pasos = 5 if prueba else -(-len(ejemplos) // LOTE)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / max(1, int(0.05 * pasos))))
        esc = torch.amp.GradScaler("cuda", init_scale=2.0**12, enabled=dev == "cuda")
        avance, inicio = AQUI / "avance.pt", 0
        if avance.exists() and not prueba:
            c = torch.load(avance, weights_only=False)
            set_peft_model_state_dict(m, c["lora"])
            opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); esc.load_state_dict(c["esc"])
            inicio = c["paso"]
            print(f"Retoma en el paso {inicio} de {pasos}", flush=True)
        m.train()
        t0, perdidas = time.time(), []
        for paso in range(inicio, pasos):
            lote = ejemplos[paso * LOTE:(paso + 1) * LOTE]
            total = 0.0
            for i in range(0, len(lote), MICRO):
                trozo = lote[i:i + MICRO]
                objetivo = torch.tensor([1 - y for _, _, y in trozo], device=dev)  # 0 = A, 1 = B
                perdida = torch.nn.functional.cross_entropy(
                    logits_ab([codificar(a, b) for a, b, _ in trozo]), objetivo, reduction="sum") / len(lote)
                esc.scale(perdida).backward()
                total += perdida.item()
            esc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            esc.step(opt); esc.update(); sched.step(); opt.zero_grad(set_to_none=True)
            if not np.isfinite(total):
                raise FloatingPointError(f"Pérdida no finita en el paso {paso}")
            perdidas.append(total)
            hechos = paso + 1 - inicio
            if prueba or hechos in (10, 25) or (paso + 1) % 100 == 0:
                resto = (time.time() - t0) / hechos * (pasos - paso - 1) / 60
                print(f"paso {paso + 1}/{pasos} | pérdida {np.mean(perdidas[-100:]):.3f} | faltan ~{resto:.0f} min", flush=True)
            if (paso + 1) % 100 == 0 and not prueba:
                torch.save({"lora": get_peft_model_state_dict(m), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "esc": esc.state_dict(), "paso": paso + 1}, avance)
        if not prueba:
            m.save_pretrained(SALIDA)

    m.eval()
    ex = partes["examen"].head(16) if prueba else partes["examen"]

    @torch.no_grad()
    def probabilidades(nombre):
        def una_orden(x, z):
            p = []
            for i in range(0, len(x), 16):
                sec = [codificar(a, b) for a, b in zip(x[i:i + 16], z[i:i + 16])]
                p += torch.softmax(logits_ab(sec), 1)[:, 0].cpu().tolist()
            return np.array(p)
        print(f"evaluando: {nombre}", flush=True)
        a, b = ex.a.tolist(), ex.b.tolist()
        return (una_orden(a, b) + 1 - una_orden(b, a)) / 2  # se promedian los dos órdenes

    con = probabilidades("con LoRA")
    with m.disable_adapter():
        sin = probabilidades("sin LoRA")
    return sin, con


# ---------------------------------------------------------------- informe
def informe(partes, est, extra, archivo):
    ex = partes["examen"]
    y = ex.y.to_numpy()
    probs = {n: p for n, (_, p) in est.items()} | extra
    aciertos = {n: ((p > 0.5) == y).astype(float) for n, p in probs.items()}
    mejor = max(est, key=lambda n: est[n][0])
    grupos = list(ex.groupby("prueba").indices.values())
    sumas_n = np.array([len(g) for g in grupos])

    def intervalo(d):
        s = np.array([d[g].sum() for g in grupos])
        rng = np.random.default_rng(0)
        v = [s[k].sum() / sumas_n[k].sum() for k in (rng.integers(0, len(grupos), len(grupos)) for _ in range(2000))]
        return np.percentile(v, [2.5, 97.5]) * 100

    lineas = [f"Examen: {len(y)} pares de {len(grupos)} pruebas (al azar = 50%)"]
    lineas += [f"{n:40s} {100 * v.mean():.1f}%" for n, v in aciertos.items()]
    lineas.append(f"Mejor estadística según validación: {mejor}")
    if "LoRA" in aciertos:
        for otro in (mejor, "Modelo sin LoRA"):
            d = aciertos["LoRA"] - aciertos[otro]
            lo, hi = intervalo(d)
            lineas.append(f"LoRA menos {otro}: {100 * d.mean():+.1f} puntos (IC 95%: {lo:+.1f} a {hi:+.1f})")
        lo, hi = intervalo(aciertos["LoRA"] - aciertos[mejor])
        lineas.append("Veredicto: " + ("SÍ, el LoRA le gana a la estadística" if lo > 0 else
                                       "NO, la estadística le gana al LoRA" if hi < 0 else
                                       "NO HAY DIFERENCIA CLARA"))
    texto = "\n".join(lineas)
    (AQUI / archivo).write_text(texto, encoding="utf-8")
    tabla = ex[["prueba", "y"]].copy()
    for n, p in probs.items():
        tabla[n] = np.round(p, 5)
    tabla.to_csv(AQUI / archivo.replace("resultados", "probabilidades").replace(".txt", ".csv"), index=False)
    print("\n" + texto)


def main():
    ignorar = AQUI / ".gitignore"
    if not ignorar.exists():  # que los datos y el modelo entrenado no se suban a GitHub
        ignorar.write_text("datos/\nadaptador/\navance.pt\npares.csv\nprobabilidades*.csv\n__pycache__/\n")
    partes = preparar()
    if "--prueba" in sys.argv:
        modelo_de_lenguaje(partes, prueba=True)
        print("\nPRUEBA OK. Ahora corre sin --prueba.")
        return
    est = estadistica(partes)
    if "--datos" in sys.argv:
        informe(partes, est, {}, "resultados_estadistica.txt")
        return
    sin, con = modelo_de_lenguaje(partes, prueba=False)
    informe(partes, est, {"Modelo sin LoRA": sin, "LoRA": con}, "resultados.txt")


if __name__ == "__main__":
    main()
