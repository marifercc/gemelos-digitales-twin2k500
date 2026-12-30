"""Entrena el LoRA de la ronda 1. Pesos base en float16; los del LoRA, en float32 con escalado de gradiente.

La pérdida se calcula solo en la letra de la respuesta. No indicado en las instrucciones, y elegido
antes de entrenar: AdamW sin decaimiento, calentamiento lineal en el 5 % de los pasos, recorte de
gradiente a 1.0. Guarda avances cada 100 pasos en ronda1/avance.pt y retoma desde ahí.
--prueba: 5 pasos, sin guardar.
"""
import ctypes
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from datos_lora import AQUI, N_PREGUNTAS, SEMILLA, ejemplos, perfiles, personas, verificar_perfiles

MODELO = "Qwen/Qwen2.5-3B-Instruct"
SALIDA = AQUI / "ronda1"
LOTE, MICRO, LR = 8, 4, 2e-4
LIMITE_HORAS = 3


def ronda1():
    perf = perfiles()
    de_prueba, entrena, _ = personas()
    e, ids = ejemplos(entrena, perf)
    assert not e["pid"].isin(de_prueba).any() and len(e) == len(entrena) * N_PREGUNTAS
    horas = lambda s, n: s * n * N_PREGUNTAS / 3600
    extra = lambda s: (f"Estimado ronda completa, 2057 x {N_PREGUNTAS}: {horas(s, 2057):.1f} h\n"
                       f"Estimado ronda completa sin las 200 de prueba, 1857 x {N_PREGUNTAS}: {horas(s, 1857):.1f} h\n")
    entrenar(e, perf, ids, SALIDA, SALIDA / "avance.pt", 100, LIMITE_HORAS, extra)


def entrenar(e, perf, ids, SALIDA, avance, cada, limite_horas, extra=lambda s: ""):
    """e: ejemplos ya barajados. cada: pasos entre avances guardados en `avance`."""
    prueba_rapida = "--prueba" in sys.argv
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # que Windows no se duerma
    torch.manual_seed(SEMILLA)
    tok = AutoTokenizer.from_pretrained(MODELO, local_files_only=True)
    verificar_perfiles(perf, ids, tok)
    # Perfil y pregunta se codifican por separado, igual que en la evaluación
    cod = lambda s: tok.encode(s, add_special_tokens=False)
    X = [cod(a) + cod(d) for a, d in zip(e["antes"], e["despues"])]
    Y = [cod(l)[0] for l in e["letra"]]

    m = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float16, device_map={"": 0},
                                             attn_implementation="sdpa", local_files_only=True)
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    params = [p for p in m.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    print(f"{sum(p.numel() for p in params) / 1e6:.1f} M parámetros entrenables", flush=True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    pasos = -(-len(X) // LOTE)  # el último lote puede ser más chico
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * pasos))))
    esc = torch.amp.GradScaler("cuda", init_scale=2.0**12)
    qwen = m.base_model.model
    inicio, perdidas, segundos = 0, [], 0.0
    if avance.exists() and not prueba_rapida:
        c = torch.load(avance, weights_only=False)
        set_peft_model_state_dict(m, c["lora"])
        opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); esc.load_state_dict(c["esc"])
        inicio, perdidas, segundos = c["paso"], c["perdidas"], c["segundos"]
        print(f"Retoma en el paso {inicio}", flush=True)
    m.train()
    t0 = time.time()
    saltados = 0
    for paso in range(inicio, 5 if prueba_rapida else pasos):
        total = 0.0
        for i in range(paso * LOTE, (paso + 1) * LOTE, MICRO):
            x, y = X[i:i + MICRO], torch.tensor(Y[i:i + MICRO], device=0)
            if not x:
                continue
            largo = max(map(len, x))
            ids_t = torch.full((len(x), largo), tok.pad_token_id)
            mask = torch.zeros_like(ids_t)
            for f, s in enumerate(x):
                ids_t[f, :len(s)], mask[f, :len(s)] = torch.tensor(s), 1
            with torch.autocast("cuda", dtype=torch.float16):
                h = qwen.model(ids_t.cuda(), attention_mask=mask.cuda()).last_hidden_state
                logits = qwen.lm_head(h[torch.arange(len(x)), torch.tensor([len(s) - 1 for s in x])])
            perdida = torch.nn.functional.cross_entropy(logits.float(), y) * len(x) / LOTE
            esc.scale(perdida).backward()
            total += perdida.item()
        esc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        antes_e = esc.get_scale()
        esc.step(opt)
        esc.update()
        if esc.get_scale() < antes_e:
            saltados += 1
        sched.step()
        opt.zero_grad(set_to_none=True)
        perdidas.append(total)
        if not np.isfinite(total):
            raise FloatingPointError(f"Pérdida no finita en el paso {paso}")
        hechos = (paso + 1) * LOTE
        if prueba_rapida:
            print(f"paso {paso + 1}: pérdida {total:.3f}, {(time.time() - t0) / (paso + 1):.1f} s/paso, "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        elif hechos == 104 and inicio == 0:  # primer múltiplo de 8 que cubre 100 ejemplos
            s = (time.time() - t0) / hechos
            texto = (f"Primeros {hechos} ejemplos: {s:.2f} s por ejemplo; memoria máxima {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\n"
                     f"Estimado de esta ronda ({len(X)} ejemplos): {s * len(X) / 60:.0f} min\n" + extra(s))
            (SALIDA / "tiempo_entrenamiento.txt").write_text(texto, encoding="utf-8")
            print(texto, flush=True)
            if s * len(X) / 3600 > limite_horas:
                sys.exit(f"ALTO: tardaría más de {limite_horas} horas; me detengo para consultar")
        if (paso + 1) % 50 == 0:
            print(f"{hechos} ejemplos; pérdida media {np.mean(perdidas[-50:]):.3f}; {(time.time() - t0) / 60:.0f} min; "
                  f"pasos saltados {saltados}", flush=True)
        if (paso + 1) % cada == 0 and not prueba_rapida:
            torch.save({"lora": get_peft_model_state_dict(m), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "esc": esc.state_dict(), "paso": paso + 1, "perdidas": perdidas,
                        "segundos": segundos + time.time() - t0}, avance)
    if prueba_rapida:
        return
    segundos += time.time() - t0
    m.save_pretrained(SALIDA)
    np.savetxt(SALIDA / "perdida_por_paso.csv", perdidas, fmt="%.4f", header="perdida", comments="")
    with open(SALIDA / "tiempo_entrenamiento.txt", "a", encoding="utf-8") as f:
        f.write(f"Real de esta ronda: {segundos / 60:.0f} min ({segundos / len(X):.2f} s por ejemplo)\n")
    print(f"Listo en {segundos / 60:.0f} min; pérdida {np.mean(perdidas[:50]):.3f} -> {np.mean(perdidas[-50:]):.3f}")


if __name__ == "__main__":
    ronda1()
