"""EXPLORATORIO: ¿bajar la tasa de aprendizaje de 2e-4 a 5e-5 evita que el LoRA se descomponga?

Repite las semillas que fallaron (42 y 123) con 5e-5 y nada más distinto. El ajuste se eligió por los saltos de
la pérdida de ENTRENAMIENTO, antes de ver resultados con esta tasa. Criterio fijado antes: es estable si, después
del paso 100, ningún tramo de 25 pasos tiene pérdida media mayor de 1.5. La regla contra la regresión con precio no cambia.
"""
import sys
from pathlib import Path

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent / "ronda_semilla7"))
import correr as base  # noqa: E402  (agrega lora/ a las rutas)

if __name__ == "__main__":
    semilla = int(sys.argv[2])
    salida = AQUI / f"semilla_{semilla}"
    (salida / "ckpt").mkdir(parents=True, exist_ok=True)
    base.perf = base.datos_lora.perfiles(base.lista("variables_30.txt"))
    base.solo = base.lista("items_10.txt")
    if sys.argv[1] == "entrenar":
        e, ids = base.preparar(semilla)
        import entrenar
        assert entrenar.SEMILLA == semilla and entrenar.LR == 2e-4
        entrenar.LR = 5e-5
        print(f"Semilla {semilla}, tasa {entrenar.LR}: {len(e)} ejemplos; 0 personas de prueba", flush=True)
        entrenar.entrenar(e, base.perf, ids, salida, salida / "ckpt/avance.pt", 5000 // entrenar.LOTE, 2)
    else:
        import evaluar
        assert evaluar.SEMILLA == 42
        evaluar.main(salida, base.perf, set(base.solo))
