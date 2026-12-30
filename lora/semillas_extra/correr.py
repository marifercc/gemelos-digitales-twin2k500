"""Repite el LoRA de ../ronda_subconjunto/ con la semilla dada (--semilla N); todo lo demás igual.

La semilla cambia: inicialización del LoRA, dropout, orden de los ejemplos y barajado de opciones. No hay
muestreo que cambiar: entran siempre las 1857 personas y todas sus preguntas. La evaluación conserva la semilla
de antes (qué perfil ajeno recibe cada persona), para que solo difiera el entrenamiento.
Argumentos: comprobar | entrenar | evaluar (entrenar y evaluar, en procesos separados).
"""
import sys
from pathlib import Path

AQUI = Path(__file__).parent
ANTES = AQUI.parent / "ronda_subconjunto"
sys.path.insert(0, str(AQUI.parent))
import datos_lora  # noqa: E402

SEMILLA, LIMITE_HORAS, GUARDAR_CADA = int(sys.argv[sys.argv.index("--semilla") + 1]), 2, 5000
SALIDA = AQUI / f"semilla_{SEMILLA}"
(SALIDA / "ckpt").mkdir(parents=True, exist_ok=True)


def lista(nombre):
    return (ANTES / nombre).read_text(encoding="utf-8").split("\n")


def preparar(semilla):
    datos_lora.SEMILLA = semilla
    prueba, _, resto = datos_lora.personas()
    e, ids = datos_lora.ejemplos(resto, perf, solo)
    assert len(e) == 17315 and e["pid"].nunique() == 1857 and e["pregunta"].nunique() == 10
    assert not set(e["pid"]) & set(prueba) and not e.duplicated(["pid", "pregunta"]).any()
    compra = e[e["pregunta"].str.startswith("Compra")]
    assert compra["despues"].str.contains(r"priced at: \$\d").all()
    return e, ids


if __name__ == "__main__":
    perf, solo = datos_lora.perfiles(lista("variables_30.txt")), lista("items_10.txt")
    if "comprobar" in sys.argv:
        v, n = preparar(42)[0], preparar(SEMILLA)[0]
        j = v.merge(n, on=["pid", "pregunta"], suffixes=("_42", "_n"), validate="1:1")
        assert len(j) == len(v) and (j["antes_42"] == j["antes_n"]).all()
        print(f"Mismos {len(j)} ejemplos y perfiles; 0 personas de prueba; precio en todas las compras")
        print(f"Opciones en otro orden: {100 * (j['despues_42'] != j['despues_n']).mean():.0f} %; "
              f"ejemplos en la misma posición: {((v['pid'] == n['pid']) & (v['pregunta'] == n['pregunta'])).sum()}")
    if "entrenar" in sys.argv:
        e, ids = preparar(SEMILLA)
        import entrenar  # después de fijar la semilla: la toma de datos_lora
        assert entrenar.SEMILLA == SEMILLA
        print(f"Semilla {SEMILLA}: {len(e)} ejemplos de {e['pid'].nunique()} personas; 0 de prueba", flush=True)
        entrenar.entrenar(e, perf, ids, SALIDA, SALIDA / "ckpt/avance.pt", GUARDAR_CADA // entrenar.LOTE, LIMITE_HORAS)
    if "evaluar" in sys.argv:
        import evaluar
        assert evaluar.SEMILLA == 42
        evaluar.main(SALIDA, perf, set(solo))
