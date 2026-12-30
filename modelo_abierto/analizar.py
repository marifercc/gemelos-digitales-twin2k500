"""Compara las predicciones de Qwen2.5-3B con las referencias, en las 200 personas del piloto.

Las referencias se recalculan solo con las preguntas usadas aquí (104 de 122: sin numéricas), así que
NO son comparables con las cifras de sin_costo/ (74.69, 77.37...), que usan las 17 tareas completas.
Se calculan con las 2057 personas, sin la evaluada. "Mediana con precio": mediana por pregunta y, en
compras, lo que hace la mayoría con ese producto a ese precio.

Genera resumen.csv, por_tarea.csv, aporte_personal.csv, calibracion.csv y senal_por_tarea.csv.
Si existe probabilidades_orden_invertido.parquet, agrega el promedio de ambos órdenes (exploratorio).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "hibrido"))
from comparar_gemelos import COMPRA, precios_de  # noqa: E402
from fase0 import crudas, poblacion  # noqa: E402
from precision_gemelos import PRINCIPAL, calcular_aciertos  # noqa: E402

SEMILLA, REPLICAS = 42, 2000
COMUN, MEDIANA = "Lo más común", "Mediana con precio"
A, B = "Qwen 3B, a: más probable", "Qwen 3B, b: menor error esperado"


def optima(p):
    v = np.arange(len(p))
    return (np.abs(v[:, None] - v) @ p).argmin() + 1


def main():
    aciertos, tareas, _, y, ancho, _, _ = calcular_aciertos()
    prob = pd.read_parquet(AQUI / "probabilidades.parquet")
    pids = np.sort(prob["pid"].unique())
    cols = [c for c in y if c in set(prob["pregunta"])]
    tareas, ancho, Y = tareas[cols], ancho[cols], y.loc[pids, cols]
    compras = [c for c in cols if c.startswith(COMPRA)]

    real = crudas(PRINCIPAL, "responses_wave1_3_formatted.csv").loc[y.index, cols]
    gemelo = crudas(PRINCIPAL).loc[y.index, cols].where(real.notna())
    moda, mediana, _ = poblacion(real, gemelo)
    mediana[compras] = poblacion(real[compras], gemelo[compras], por_precio=True)[0]

    tabla = lambda d, v: d.pivot(index="pid", columns="pregunta", values=v).loc[pids, cols].astype(float)
    def predicciones(d):
        d = d.assign(a=[int(np.argmax(p)) + 1 for p in d["probabilidades"]], b=[optima(p) for p in d["probabilidades"]],
                     e=[float(np.dot(p, np.arange(1, len(p) + 1))) for p in d["probabilidades"]])
        return {(q, k): tabla(g, k) for q, g in d.groupby("perfil") for k in "abe"}
    P = predicciones(prob)
    pred = {A: P["propio", "a"], B: P["propio", "b"], COMUN: moda.loc[pids], MEDIANA: mediana.loc[pids]}
    pares = {A: ("a", P), B: ("b", P)}
    invertido = AQUI / "probabilidades_orden_invertido.parquet"
    if invertido.exists():
        i = pd.read_parquet(invertido)
        claves = ["pid", "pregunta", "perfil"]
        j = prob.merge(i[[*claves, "probabilidades"]], on=claves, suffixes=("", "_i"), validate="one_to_one")
        assert len(j) == len(prob)
        j["probabilidades"] = [(np.array(p) + q) / 2 for p, q in zip(j["probabilidades"], j["probabilidades_i"])]
        PI, PS = predicciones(i), predicciones(j)
        for k, n in (("a", A), ("b", B)):
            for et, z in (("opciones invertidas", PI), ("promedio de ambos órdenes", PS)):
                pred[f"{n}, {et} (exploratorio)"] = z["propio", k]
                pares[f"{n}, {et} (exploratorio)"] = (k, z)

    ac = {n: 1 - (p - Y).abs() / ancho for n, p in pred.items()}
    for n, t in ac.items():
        assert t.notna().equals(Y.notna()), n
    for n, k in (("Azar", "Azar"), ("Test-retest", "Test-retest"), ("Gemelo GPT4.1-mini (existente)", PRINCIPAL)):
        ac[n] = aciertos[k].loc[pids, cols]
    por_tarea = lambda t: 100 * t.T.groupby(tareas).mean().T
    persona = {n: por_tarea(t).mean(axis=1) for n, t in ac.items()}
    peso = np.random.default_rng(SEMILLA).multinomial(len(pids), np.full(len(pids), 1 / len(pids)), REPLICAS) / len(pids)
    ic = lambda s: np.percentile(peso @ s.to_numpy(), [2.5, 97.5])

    filas = []
    for n, p in persona.items():
        f = {"metodo": n, "personas": int(p.notna().sum()), "preguntas": len(cols), "tareas": tareas.nunique(),
             "precision": p.mean()}
        f["ic95_bajo"], f["ic95_alto"] = ic(p)
        for et, r in (("mas_comun", COMUN), ("mediana_con_precio", MEDIANA)):
            d = p - persona[r]
            b, a = ic(d)
            f |= {f"dif_{et}": d.mean(), f"dif_{et}_bajo": b, f"dif_{et}_alto": a,
                  f"supera_{et}": "" if n == r else "sí" if b > 0 else "no" if a < 0 else "no concluyente"}
        filas.append(f)
    r = pd.DataFrame(filas).set_index("metodo").sort_values("precision", ascending=False)
    r.round(3).to_csv(AQUI / "resumen.csv", encoding="utf-8-sig")
    pt = pd.DataFrame({n: por_tarea(ac[n]).mean() for n in r.index})
    pt.round(2).to_csv(AQUI / "por_tarea.csv", index_label="tarea", encoding="utf-8-sig")

    ap = []
    for n, (k, z) in pares.items():
        ajeno = 1 - (z["ajeno", k] - Y).abs() / ancho
        t = por_tarea(ac[n] - ajeno)
        for alcance, d in (("total", t.mean(axis=1)), *t.items()):
            d = d.dropna()
            b, a = ic(d) if len(d) == len(pids) else (np.nan, np.nan)
            ap.append({"metodo": n, "tarea": alcance, "aporte_personal": d.mean(), "ic95_bajo": b, "ic95_alto": a,
                       "pct_respuestas_que_cambian": 100 * (z["propio", k] != z["ajeno", k])[Y.notna()].sum().sum()
                       / Y.notna().sum().sum() if alcance == "total" else np.nan})
    ap = pd.DataFrame(ap)
    ap.round(3).to_csv(AQUI / "aporte_personal.csv", index=False, encoding="utf-8-sig")

    # Calibración: probabilidad promedio contra frecuencia real, por pregunta y opción
    propio = prob[prob["perfil"] == "propio"]
    cal = []
    for c, g in propio.groupby("pregunta"):
        p = np.stack(g["probabilidades"])
        for o in range(p.shape[1]):
            cal.append({"tarea": tareas[c], "pregunta": c, "opcion": o + 1, "texto_opcion": g["opciones"].iloc[0][o],
                        "personas": len(g), "probabilidad_modelo": p[:, o].mean(),
                        "frecuencia_real": (g["respuesta"] == o + 1).mean()})
    cal = pd.DataFrame(cal)
    cal["diferencia"] = cal["probabilidad_modelo"] - cal["frecuencia_real"]
    cal.round(4).to_csv(AQUI / "calibracion.csv", index=False, encoding="utf-8-sig")
    error_cal = cal["diferencia"].abs().mean()
    confianza = np.array([max(p) for p in propio["probabilidades"]])
    acerto = np.array([np.argmax(p) + 1 == v for p, v in zip(propio["probabilidades"], propio["respuesta"])])
    tramo = np.minimum((confianza * 10).astype(int), 9)
    ece = sum(abs(confianza[tramo == t].mean() - acerto[tramo == t].mean()) * (tramo == t).mean() for t in np.unique(tramo))

    # ¿Hay señal, aunque la respuesta esté mal calibrada? Correlación por pregunta entre personas
    senal = []
    for c in cols:
        d = pd.DataFrame({"y": Y[c], "propio": P["propio", "e"][c], "ajeno": P["ajeno", "e"][c]}).dropna()
        precio = precios_de(c, d.index)
        rangos = d.rank()
        if precio is not None:  # descontar el precio, que cualquier perfil ve
            z = precio.rank()
            rangos = rangos.apply(lambda s: s - np.polyval(np.polyfit(z, s, 1), z))
        senal.append({"tarea": tareas[c], "pregunta": c, **{k: rangos[k].corr(rangos["y"]) for k in ("propio", "ajeno")}})
    senal = pd.DataFrame(senal).groupby("tarea")[["propio", "ajeno"]].mean()
    senal.round(3).to_csv(AQUI / "senal_por_tarea.csv", encoding="utf-8-sig")

    # Resumen: máximo 10 líneas
    print(f"{len(pids)} personas, {len(cols)} preguntas, {tareas.nunique()} tareas (sin numéricas)")
    for n in (A, B):
        f = r.loc[n]
        print(f"{n}: {f['precision']:.2f} ({f['ic95_bajo']:.2f} a {f['ic95_alto']:.2f}); vs. más común "
              f"{f['dif_mas_comun']:+.2f}; vs. mediana con precio {f['dif_mediana_con_precio']:+.2f} "
              f"({f['dif_mediana_con_precio_bajo']:+.2f} a {f['dif_mediana_con_precio_alto']:+.2f})")
    print("Referencias: " + ", ".join(f"{n} {r.loc[n, 'precision']:.2f}" for n in ("Azar", COMUN, MEDIANA, "Test-retest")))
    t = ap[(ap["metodo"] == B) & (ap["tarea"] == "total")].iloc[0]
    signo = "positivo" if t["ic95_bajo"] > 0 else "negativo" if t["ic95_alto"] < 0 else "no concluyente"
    print(f"Aporte personal de b: {t['aporte_personal']:+.2f} ({t['ic95_bajo']:+.2f} a {t['ic95_alto']:+.2f}): {signo}")
    print(f"Error de calibración: {100 * error_cal:.1f} puntos por opción; ECE {100 * ece:.1f} "
          f"(confianza media {100 * confianza.mean():.0f}%, acierto exacto {100 * acerto.mean():.0f}%)")
    print((AQUI / "tiempo.txt").read_text(encoding="utf-8").strip().split("\n")[-1])
    ok = r.loc[B, "supera_mediana_con_precio"] == "sí"
    print("¿b supera a la mediana con precio? " + ("SÍ" if ok else "NO: regla de paro, no seguir con más personas ni LoRA"))
    if "--detalle" in sys.argv:
        pd.set_option("display.width", 250)
        print(r.drop(columns=["personas", "preguntas", "tareas"]).round(2).to_string())
        print(pt[[A, B, COMUN, MEDIANA, "Test-retest", "Gemelo GPT4.1-mini (existente)"]].round(1).to_string())
        print(ap[ap.tarea == "total"].round(2).to_string())
        print(ap[ap.metodo == B].round(2).to_string())
        print(senal.round(3).to_string(), "\nmedia", senal.mean().round(3).to_dict())
        print("Masa en letras:", propio["masa_en_letras"].describe().round(3).to_dict())
        print(cal[cal.texto_opcion.str.startswith("Yes, I would")][["probabilidad_modelo", "frecuencia_real"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
