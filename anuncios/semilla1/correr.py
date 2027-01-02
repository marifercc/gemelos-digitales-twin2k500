"""Repite anuncios/correr_anuncios.py con otra semilla, sin modificar ese archivo.

Solo cambian la semilla de torch (0 -> 1) y el orden de los ejemplos (2 -> 3). Mismos pares y mismo examen.
Regla escrita antes de correr: el resultado queda confirmado si "LoRA menos Embeddings" vuelve a tener
todo el intervalo de 95% arriba de cero. Si no, se reporta como no confirmado.

Uso, desde la carpeta "Hugging Face":  python anuncios/semilla1/correr.py [--prueba]
Todo se guarda en anuncios/semilla1/. Si se interrumpe, el mismo comando retoma.
"""
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ORIGINAL = AQUI.parent / "correr_anuncios.py"


def construir():
    s = ORIGINAL.read_text(encoding="utf-8")
    for viejo, nuevo in [
        ("AQUI = Path(__file__).resolve().parent\n", "AQUI = Path(__file__).resolve().parent / 'semilla1'\n"),
        ('DATOS = AQUI / "datos"', 'DATOS = AQUI.parent / "datos"'),
        ("torch.manual_seed(0)", "torch.manual_seed(1)"),
        ("np.random.default_rng(2).permutation(len(ejemplos))", "np.random.default_rng(3).permutation(len(ejemplos))"),
    ]:
        assert s.count(viejo) == 1, f"correr_anuncios.py cambió; no encuentro: {viejo}"
        s = s.replace(viejo, nuevo)
    return s


if __name__ == "__main__":
    exec(compile(construir(), "correr_anuncios[semilla1]", "exec"), {"__name__": "__main__", "__file__": str(ORIGINAL)})
