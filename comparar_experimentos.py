"""Compara los 13 experimentos de gemelos digitales entre sí y con las personas reales.

Para que la comparación sea justa, solo usa respuestas (persona y pregunta) que existen
en los 13 experimentos. Mide la correlación de Spearman por pregunta y la promedia.
Si un gemelo responde igual para todos en una pregunta, ahí cuenta como 0: no distingue a nadie.

Las compras se comparan por producto y descontando el precio (ver comparar_gemelos.py).

Genera comparacion_experimentos.csv, comparacion_experimentos_por_tema.csv
y comparacion_experimentos.png.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comparar_gemelos import AQUI, AZUL, LINEA, NARANJA, TEXTO, TEXTO_SUAVE, leer, precios_de, tema_de

BASE = AQUI / "datos" / "LLM_simulation_results" / "llm_simulations_all_specifications"
SOLO_DEMOGRAFIA = "Demographics Only - GPT4.1-mini"
PERSONA = "Persona consigo misma"
REMUESTREOS = 1000
GRIS = "#8a8a8a"

# Nombre de la carpeta -> nombre en el gráfico
NOMBRES = {
    "Demographics Only - GPT4.1-mini": "Solo demografía · GPT4.1-mini",
    "JSON Persona (Predicted Output) - GPT4.1": "JSON, salida predicha · GPT4.1",
    "JSON Persona (Predicted Output) - GPT4.1-mini": "JSON, salida predicha · GPT4.1-mini",
    "JSON Persona - GPT4.1": "JSON · GPT4.1",
    "JSON Persona - GPT4.1-mini": "JSON · GPT4.1-mini",
    "LLM Finetuning (500 training samples) - GPT4.1-mini": "Ajuste fino con 500 personas · GPT4.1-mini",
    "Persona Summary - GPT4.1-mini": "Resumen · GPT4.1-mini",
    "Persona Summary - JSON Persona - GPT4.1-mini": "Resumen y JSON · GPT4.1-mini",
    "Text Persona (Default Temperature) - GPT4.1-mini": "Texto, temperatura por defecto · GPT4.1-mini",
    "Text Persona (Reasoning) - GPT4.1-mini": "Texto, con razonamiento · GPT4.1-mini",
    "Text Persona (Repeating Questions) - GPT4.1-mini": "Texto, repite preguntas · GPT4.1-mini",
    "Text Persona - Gemini-Flash2.5": "Texto · Gemini-Flash2.5",
    "Text Persona - GPT4.1-mini": "Texto · GPT4.1-mini",
}


def cargar():
    """Devuelve la wave 4 y un diccionario de respuestas a comparar, todo alineado."""
    carpetas = {d.name: d / "csv_comparison" / "csv_formatted" for d in BASE.iterdir() if d.is_dir()}
    if set(carpetas) != set(NOMBRES):
        raise ValueError(f"Carpetas inesperadas: {set(carpetas) ^ set(NOMBRES)}")

    # Las respuestas humanas son iguales en todas las carpetas; esta tiene a las 2057 personas
    humanos = carpetas[SOLO_DEMOGRAFIA]
    real = leer(humanos / "responses_wave4_formatted.csv")
    tablas = {PERSONA: leer(humanos / "responses_wave1_3_formatted.csv")}
    for nombre in NOMBRES:
        tablas[nombre] = leer(carpetas[nombre] / "responses_llm_imputed_formatted.csv")

    ids = real.index
    for nombre, t in tablas.items():
        print(f"  {len(t):>5} personas  {nombre}")
        ids = ids.intersection(t.index)
    real = real.loc[ids]
    tablas = {n: t.loc[ids, real.columns] for n, t in tablas.items()}

    comun = real.notna()
    posibles = int(comun.sum().sum())
    for t in tablas.values():
        comun &= t.notna()
    print(f"\nEn común: {len(ids)} personas y {comun.sum().sum() / posibles:.1%} de sus respuestas")
    return real.where(comun), {n: t.where(comun) for n, t in tablas.items()}


def correlaciones(a, b, pesos, control=None):
    """Spearman entre a y b, parcial si hay control.

    Cada fila de pesos es un remuestreo; la primera es la muestra real.
    """
    ok = a.notna().to_numpy()
    w = pesos[:, ok]
    w = w / w.sum(axis=1, keepdims=True)
    x, y = a[ok].rank().to_numpy(), b[ok].rank().to_numpy()
    r = corr_ponderada(x, y, w)
    if control is None:
        return r
    z = control[ok].rank().to_numpy()
    rx, ry = corr_ponderada(x, z, w), corr_ponderada(y, z, w)
    return (r - rx * ry) / np.sqrt((1 - rx**2) * (1 - ry**2))


def corr_ponderada(x, y, w):
    x, y = x - x.mean(), y - y.mean()
    mx, my = w @ x, w @ y
    cov = w @ (x * y) - mx * my
    prod = (w @ x**2 - mx**2) * (w @ y**2 - my**2)
    r = np.zeros(len(w))  # sin variación queda en 0
    varia = prod > 1e-9
    r[varia] = cov[varia] / np.sqrt(prod[varia])
    return r


def graficar(res, n_personas, n_preguntas, salida):
    persona = res.loc[PERSONA]
    g = res.drop(PERSONA).sort_values("correlacion")
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for y, (nombre, f) in enumerate(g.iterrows()):
        color = GRIS if nombre == SOLO_DEMOGRAFIA else NARANJA
        ax.plot([f["ic_bajo"], f["ic_alto"]], [y, y], color=color, lw=2, alpha=0.6, zorder=2)
        ax.scatter(f["correlacion"], y, s=95, color=color, edgecolor="white", lw=1.5, zorder=3)
        ax.text(f["ic_alto"] + 0.008, y, f"{f['correlacion']:.2f}", va="center",
                fontsize=10, color=TEXTO)
    ax.axvspan(persona["ic_bajo"], persona["ic_alto"], color=AZUL, alpha=0.15, lw=0)
    ax.axvline(persona["correlacion"], color=AZUL, lw=2)
    ax.text(persona["ic_bajo"] - 0.008, len(g) - 1, f"Persona consigo misma: {persona['correlacion']:.2f}",
            ha="right", va="center", color=TEXTO)

    ax.set_yticks(range(len(g)), [NOMBRES[n] for n in g.index])
    ax.set_ylim(-0.7, len(g) - 0.3)
    ax.set_xlim(0, persona["ic_alto"] + 0.05)
    ax.set_xlabel("Correlación promedio con la respuesta de la persona en la wave 4", color=TEXTO_SUAVE)
    ax.grid(axis="x", color=LINEA, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=TEXTO)
    fig.text(0.03, 0.945, "¿Qué forma de crear gemelos se acerca más a la persona?",
             fontsize=17, weight="bold", color=TEXTO)
    fig.text(0.03, 0.905, f"Las mismas {n_personas} personas y {n_preguntas} preguntas en los 13 "
             "experimentos. Líneas: intervalo de confianza del 95 %. En gris: solo demografía.",
             fontsize=10, color=TEXTO_SUAVE)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.89))
    fig.savefig(salida, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    print("Experimentos:")
    real, tablas = cargar()
    n = len(real)

    # Las mismas personas remuestreadas para todos, así las diferencias son comparables
    azar = np.random.default_rng(0)
    pesos = np.vstack([np.ones(n), azar.multinomial(n, np.full(n, 1 / n), size=REMUESTREOS)])

    precios = {c: precios_de(c, real.index) for c in real.columns}
    corr = {nombre: np.array([correlaciones(t[c], real[c], pesos, precios[c]) for c in real.columns])
            for nombre, t in tablas.items()}  # preguntas x remuestreos
    temas = np.array([tema_de(c) for c in real.columns])
    unicos = list(dict.fromkeys(temas))
    base = corr[SOLO_DEMOGRAFIA].mean(axis=0)

    filas, por_tema = {}, {}
    for nombre, t in tablas.items():
        media = corr[nombre].mean(axis=0)
        dif = media - base
        bajo, alto = np.percentile(media[1:], [2.5, 97.5])
        dif_bajo, dif_alto = np.percentile(dif[1:], [2.5, 97.5])
        por_tema[nombre] = {k: corr[nombre][temas == k, 0].mean() for k in unicos}
        filas[nombre] = {
            "correlacion": media[0], "ic_bajo": bajo, "ic_alto": alto,
            "dif_vs_demografia": dif[0], "dif_ic_bajo": dif_bajo, "dif_ic_alto": dif_alto,
            "correlacion_temas_igual_peso": np.mean(list(por_tema[nombre].values())),
            "coincidencia_exacta": np.mean([(t[c] == real[c])[real[c].notna()].mean() for c in real]),
            "preguntas_constantes": int((t.nunique() == 1).sum()),
        }
    res = pd.DataFrame(filas).T.sort_values("correlacion", ascending=False)
    moda = np.mean([real[c].value_counts(normalize=True).iloc[0] for c in real])

    res.round(4).to_csv(AQUI / "comparacion_experimentos.csv", index_label="experimento",
                        encoding="utf-8-sig")
    pd.DataFrame(por_tema)[res.index].round(4).to_csv(
        AQUI / "comparacion_experimentos_por_tema.csv", index_label="tema", encoding="utf-8-sig")
    graficar(res, n, len(real.columns), AQUI / "comparacion_experimentos.png")

    print("\n" + res.round(3).to_string())
    print(f"\nReferencia: responder siempre lo más común coincide {moda:.1%}")
    print("\nGuardado: comparacion_experimentos.csv, comparacion_experimentos_por_tema.csv "
          "y comparacion_experimentos.png")


if __name__ == "__main__":
    main()
