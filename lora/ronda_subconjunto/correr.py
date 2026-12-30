"""Entrena y evalúa el LoRA con los 10 ítems y 30 variables elegidos en seleccionar.py.

Mismos ajustes que la ronda 1 (ver ../entrenar.py). Se detiene si el entrenamiento pasaría de 2 horas.
Avances cada 5000 ejemplos en ckpt/. --prueba: pocos pasos y 2 personas, sin guardar.
"""
import sys
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent))
from datos_lora import ejemplos, perfiles, personas  # noqa: E402

LIMITE_HORAS, GUARDAR_CADA = 2, 5000


def lista(nombre):
    return (AQUI / nombre).read_text(encoding="utf-8").split("\n")


if __name__ == "__main__":
    perf = perfiles(lista("variables_30.txt"))
    solo = lista("items_10.txt")
    if "entrenar" in sys.argv:
        from entrenar import LOTE, entrenar
        prueba, _, resto = personas()
        e, ids = ejemplos(resto, perf, solo)
        assert not set(e["pid"]) & set(prueba) and e["pid"].nunique() == 1857 and e["pregunta"].nunique() == 10
        assert not e.duplicated(["pid", "pregunta"]).any()
        print(f"{len(e)} ejemplos de {e['pid'].nunique()} personas; 0 de prueba", flush=True)
        entrenar(e, perf, ids, AQUI, AQUI / "ckpt/avance.pt", GUARDAR_CADA // LOTE, LIMITE_HORAS)
    if "evaluar" in sys.argv:
        import evaluar
        evaluar.main(AQUI, perf, set(solo))
