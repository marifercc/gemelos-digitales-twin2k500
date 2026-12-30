"""Espera a que termine la semilla 7 y corre las semillas 123 y 2024, una por una, sin que Windows se duerma."""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).parent
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def memoria():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True))


limite = time.time() + 3600
while not (AQUI.parent / "ronda_semilla7/probabilidades.parquet").exists() or memoria() > 1000:
    if time.time() > limite:
        sys.exit("ALTO: la semilla 7 no terminó o la GPU no se liberó en una hora")
    time.sleep(20)
fallas = 0
for s in ("123", "2024"):
    d = AQUI / f"semilla_{s}"
    d.mkdir(exist_ok=True)
    with open(d / "registro.txt", "a", encoding="utf-8") as f:
        for paso in ("entrenar", "evaluar"):
            c = subprocess.run([sys.executable, AQUI / "correr.py", paso, "--semilla", s], stdout=f, stderr=subprocess.STDOUT).returncode
            print(time.strftime("%H:%M"), "semilla", s, paso, "salida", c, flush=True)
            if c:
                fallas += 1
                break
    time.sleep(120)  # descanso para la GPU
sys.exit(fallas)
