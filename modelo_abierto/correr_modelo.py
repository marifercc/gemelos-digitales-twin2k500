"""Lee las probabilidades de Qwen2.5-3B-Instruct (float16, local) para cada persona y pregunta.

El perfil se procesa una vez y se reutiliza: con cada perfil se responden las preguntas de su dueño
y las de la persona a la que se le presta (aporte personal). La distribución sale de los logits del
siguiente token en las letras de las opciones, normalizados.

    correr_modelo.py --tiempo      mide 10 personas y escribe tiempo.txt
    correr_modelo.py --verificar   compara con prompts completos, sin reutilizar, y con bfloat16
    correr_modelo.py [--invertido] corre las 200; con --invertido, las opciones en orden inverso
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from preparar import LETRAS, SISTEMA, bloque_pregunta, cargar

AQUI = Path(__file__).parent
MODELO = "Qwen/Qwen2.5-3B-Instruct"
TRAMO = 512  # el perfil se procesa por tramos: de una sola vez la atención no cabe en 8 GB
TOKENS_LOTE = 600  # tokens de preguntas por pasada
LIMITE_HORAS = 3


class Lector:
    def __init__(self, dtype=torch.float16):
        self.tok = AutoTokenizer.from_pretrained(MODELO, local_files_only=True)
        self.m = AutoModelForCausalLM.from_pretrained(MODELO, dtype=dtype, device_map={"": 0},
                                                      attn_implementation="sdpa", local_files_only=True).eval()
        self.letras = torch.tensor([self.tok.encode(l, add_special_tokens=False)[0] for l in LETRAS], device=0)
        assert all(len(self.tok.encode(l, add_special_tokens=False)) == 1 for l in LETRAS)

    def partes(self, perfil, texto):
        antes = (f"<|im_start|>system\n{SISTEMA}<|im_end|>\n<|im_start|>user\n## Persona Profile (This individual's "
                 f"past survey responses):\n{perfil}\n\n---\n## New Survey Question & Instructions (Please respond as "
                 f"the persona described above):\n")
        despues = f"{texto}<|im_end|>\n<|im_start|>assistant\n"
        return (self.tok.encode(p, add_special_tokens=False) for p in (antes, despues))

    @torch.inference_mode()
    def leer(self, perfil, textos, n_opciones, reutilizar=True):
        """Probabilidades sobre las letras y masa total que el modelo pone en ellas."""
        antes = None
        colas = []
        for t in textos:
            a, d = self.partes(perfil, t)
            antes = antes or a
            colas.append(d if reutilizar else a + d)
        n0, capas = 0, None
        if reutilizar:
            base = DynamicCache()
            for i in range(0, len(antes), TRAMO):
                self.m.model(torch.tensor([antes[i:i + TRAMO]], device=0), past_key_values=base, use_cache=True)
            capas = [(c.keys, c.values) for c in base.layers]
            n0 = len(antes)
        # Varias preguntas en una secuencia, con una sola copia del perfil en memoria. La máscara impide
        # que una pregunta vea a otra, y las posiciones se reinician: equivale a prompts separados.
        lotes, actual = [], []
        for k, c in enumerate(colas):
            if actual and (not reutilizar or sum(len(colas[q]) for q in actual) + len(c) > TOKENS_LOTE):
                lotes.append(actual)
                actual = []
            actual.append(k)
        lotes.append(actual)
        res = [None] * len(textos)
        for idx in lotes:
            largos = [len(colas[k]) for k in idx]
            dueno = torch.repeat_interleave(torch.arange(len(idx)), torch.tensor(largos)).cuda()
            pos = torch.cat([torch.arange(n0, n0 + l) for l in largos])[None].cuda()
            ids = torch.tensor([[x for k in idx for x in colas[k]]], device=0)
            mismo = (dueno[:, None] == dueno[None]).tril()
            mascara = torch.cat([torch.ones(len(dueno), n0, dtype=torch.bool, device=0), mismo], dim=1)[None, None]
            cache = None
            if reutilizar:
                cache = DynamicCache()
                for c, (k, v) in enumerate(capas):
                    cache.update(k, v, c)
            h = self.m.model(ids, attention_mask={"full_attention": mascara}, position_ids=pos,
                             past_key_values=cache, use_cache=reutilizar).last_hidden_state[0]
            logits = self.m.lm_head(h[torch.tensor(largos).cumsum(0).cuda() - 1]).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Logits no finitos en float16")
            p = logits.softmax(-1)[:, self.letras].cpu().numpy().astype(float)
            for f, k in enumerate(idx):
                q = p[f, :n_opciones[k]]
                res[k] = (q / q.sum(), q.sum())
        return res


def una_persona(lector, dueno, perfiles, por_pid, recibe, invertido):
    """Con el perfil de `dueno`: sus preguntas y las de quien recibe su perfil prestado."""
    filas = pd.concat([por_pid[dueno].assign(perfil="propio"), por_pid[recibe].assign(perfil="ajeno")])
    textos = [bloque_pregunta(t, o, invertido) for t, o in zip(filas["texto"], filas["opciones"])]
    r = lector.leer(perfiles[dueno], textos, [len(o) for o in filas["opciones"]])
    filas["perfil_de"] = dueno
    filas["probabilidades"] = [(p[::-1] if invertido else p).tolist() for p, _ in r]  # siempre en orden original
    filas["masa_en_letras"] = [m for _, m in r]
    return filas.drop(columns="texto")


def main():
    piloto, perfiles, items, donante, *_ = cargar()
    por_pid = {k: g for k, g in items.groupby("pid")}
    recibe = {b: a for a, b in donante.items()}  # dueño del perfil -> quién lo recibe
    invertido = "--invertido" in sys.argv
    t0 = time.time()
    lector = Lector()
    carga = time.time() - t0
    print(f"Modelo cargado en {carga:.0f} s; {torch.cuda.memory_allocated() / 1e9:.1f} GB en la GPU", flush=True)

    if "--verificar" in sys.argv:
        g = pd.concat([por_pid[p].iloc[[0, 12, 20, 25, 30, 50, 79]] for p in piloto[:2]])
        textos = [bloque_pregunta(t, o) for t, o in zip(g["texto"], g["opciones"])]
        n = [len(o) for o in g["opciones"]]
        corto = perfiles[piloto[0]][:5000]  # recortado: el prompt completo debe caber en una sola pasada
        rapido = lector.leer(corto, textos, n)
        lento = lector.leer(corto, textos, n, reutilizar=False)
        lector.m = lector.m.to(torch.bfloat16)  # los pesos originales son bfloat16: la conversión no pierde nada
        bf = lector.leer(corto, textos, n)
        dif = lambda a, b: max(np.abs(x[0] - z[0]).max() for x, z in zip(a, b))
        igual = lambda a, b: sum(x[0].argmax() == z[0].argmax() for x, z in zip(a, b))
        print(f"Reutilizar vs. prompt completo: diferencia máxima {dif(rapido, lento):.4f}, misma opción {igual(rapido, lento)}/{len(n)}")
        print(f"float16 vs. bfloat16: diferencia máxima {dif(rapido, bf):.4f}, misma opción {igual(rapido, bf)}/{len(n)}")
        print("Masa en las letras:", [round(m, 3) for _, m in rapido])
        return

    gente = piloto[:10] if "--tiempo" in sys.argv else piloto
    torch.cuda.reset_peak_memory_stats()
    t0, salida = time.time(), []
    for i, p in enumerate(gente):
        salida.append(una_persona(lector, p, perfiles, por_pid, recibe[p], invertido))
        if (i + 1) % 20 == 0:
            print(f"{i + 1} personas, {time.time() - t0:.0f} s", flush=True)
    s = (time.time() - t0) / len(gente)
    if "--tiempo" in sys.argv:
        largo = np.mean([len(lector.tok.encode(perfiles[p])) for p in gente])
        texto = (f"Modelo: {MODELO}, float16, hasta {TOKENS_LOTE} tokens de preguntas por pasada\n"
                 f"Medido con {len(gente)} personas: {s:.2f} s por persona, con perfil propio y ajeno "
                 f"({2 * len(items) / len(piloto):.0f} preguntas); carga {carga:.0f} s\n"
                 f"Perfil: {largo:.0f} tokens en promedio; memoria máxima {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\n"
                 f"Estimado para 200 personas: {s * 200 / 60:.0f} min\n"
                 f"Estimado para 2057 personas: {s * 2057 / 3600:.1f} h\n")
        (AQUI / "tiempo.txt").write_text(texto, encoding="utf-8")
        print(texto)
        print("NO SEGUIR: supera 3 horas" if s * 200 / 3600 > LIMITE_HORAS else "Dentro del límite de 3 horas")
        return
    r = pd.concat(salida).assign(orden="invertido" if invertido else "original")
    nombre = "probabilidades_orden_invertido.parquet" if invertido else "probabilidades.parquet"
    r.to_parquet(AQUI / nombre, index=False)
    if not invertido:
        with open(AQUI / "tiempo.txt", "a", encoding="utf-8") as f:
            f.write(f"Corrida real de {len(gente)} personas: {(time.time() - t0) / 60:.1f} min ({s:.2f} s por persona)\n")
    print(f"{nombre}: {len(r)} filas; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
