"""¿El gemelo conoce a su persona, o solo acierta la respuesta promedio?

Compara el acierto del gemelo propio con el que tendría el gemelo de otra persona que vio la misma
pregunta (en compras, el mismo producto al mismo precio). La diferencia es el aporte personal.
Genera aporte_personal.csv.
"""
import pandas as pd

from comparar_experimentos import SOLO_DEMOGRAFIA
from comparar_gemelos import AQUI
from precision_gemelos import acierto_ajeno, calcular_aciertos


def main():
    aciertos, tareas, predicciones, real, ancho, *_ = calcular_aciertos()
    personal, filas, por_tarea = {}, [], {}
    for n, pred in predicciones.items():
        d = 100 * (aciertos[n] - acierto_ajeno(aciertos[n], pred, real, ancho))
        d = d.T.groupby(tareas).mean().T
        personal[n] = d.mean(axis=1).dropna()
        por_tarea[n] = d.mean()
    for n, p in personal.items():
        x = (p - personal[SOLO_DEMOGRAFIA]).dropna()
        filas.append({"especificacion": n, "aporte_personal": p.mean(), "error_95": 1.96 * p.sem(),
                      "menos_demografia": x.mean(), "menos_demografia_error_95": 1.96 * x.sem()})
    t = pd.DataFrame(filas).set_index("especificacion")
    t = t.join(pd.DataFrame(por_tarea).T).sort_values("aporte_personal", ascending=False)
    t.round(3).to_csv(AQUI / "aporte_personal.csv", encoding="utf-8-sig")
    print(t.round(2).T.to_string())


if __name__ == "__main__":
    main()
