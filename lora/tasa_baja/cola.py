"""Corre las semillas 42 y 123 con tasa 5e-5, una por una, sin que Windows se duerma."""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).parent
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
fallas = 0
for s in ("42", "123"):
    d = AQUI / f"semilla_{s}"
    d.mkdir(exist_ok=True)
    with open(d / "registro.txt", "a", encoding="utf-8") as f:
        for paso in ("entrenar", "evaluar"):
            c = subprocess.run([sys.executable, AQUI / "correr.py", paso, s], stdout=f, stderr=subprocess.STDOUT).returncode
            print(time.strftime("%H:%M"), "semilla", s, paso, "salida", c, flush=True)
            if c:
                fallas += 1
                break
    time.sleep(60)
sys.exit(fallas)
