"""Compara a los gemelos digitales (GPT4.1-mini) con las personas reales, pregunta por pregunta.

Para cada pregunta de la wave 4 calcula:
  - persona:  waves 1-3 contra wave 4 de la misma persona (la referencia)
  - gemelo:   respuesta del LLM contra wave 4 de la persona

Compras: cada persona vio los 40 productos en otro orden y con su propio precio. Por eso se
comparan por producto (no por posición) y se descuenta el efecto del precio.

Genera comparacion_gemelos.csv (una fila por pregunta) y comparacion_gemelos.png.
"""
import re
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).parent
RUTA = AQUI / "datos" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"
PRECIOS = AQUI / "datos" / "export" / "holdout_items.csv"  # lo crea preparar_exportacion.py
COMPRA = "Compra: "

# Tema de cada pregunta, según cómo empieza el nombre de su columna
TEMAS = {
    "Opiniones políticas propias": r"False Cons\. self",
    "Apoyo que cree que hay en el público": r"False cons\. others",
    "Compra de productos (a igual precio)": r"\d+_Q295|Compra: ",
    "Beneficio de tecnologías": r"nonseparabilty bene",
    "Riesgo de tecnologías": r"nonseparability ris",
    "Tasa base (ingenieros y abogados)": r"Q156_|Form A",
    "Encuadre (enfermedad)": r"Q15[78]$",
    "Conjunción (Linda)": r"Q159_|Q160_",
    "Sesgo de resultado (cirugía)": r"Q16[12]$",
    "Anclaje (países y secuoyas)": r"Q16[3-9]$|Q170$",
    "Apuestas, seguridad vial y auto": r"Q17[1-9]$",
    "Costo hundido (café)": r"Q18[12]$",
    "Ahorro absoluto o relativo": r"Q18[34]$",
    "Pagar o cobrar por un riesgo": r"Q189$|Q19[01]$",
    "Paradoja de Allais": r"Q19[23]$",
    "Sesgo a favor de lo propio (autos)": r"Q19[45]$",
    "Predecir cartas y dados": r"Q198_|Q203_",
    "Omisión (vacuna)": r"Omission bias",
    "Denominador (canicas)": r"Denominator neglect",
}

AZUL, NARANJA = "#257de0", "#f47230"
TEXTO, TEXTO_SUAVE, LINEA = "#191919", "#666666", "#e4e4e4"


def tema_de(columna):
    for tema, patron in TEMAS.items():
        if re.match(patron, columna):
            return tema
    return None


@lru_cache
def leer_precios():
    """Producto y precio que vio cada persona en cada posición (1 a 40)."""
    if not PRECIOS.exists():
        raise FileNotFoundError(f"Falta {PRECIOS}. Ejecuta datos/export/preparar_exportacion.py")
    t = pd.read_csv(PRECIOS, usecols=["pid", "question_id", "producto", "precio"], low_memory=False)
    t = t[t["question_id"].str.startswith("QID9_")]
    t["columna"] = t["question_id"].str.removeprefix("QID9_") + "_Q295"
    t["producto"] = COMPRA + t["producto"]
    t["precio"] = t["precio"].astype(float)
    return t


def compras_por_producto(df):
    """Cambia las columnas de posición (1_Q295...) por una columna para cada producto."""
    cols = [c for c in df.columns if c.endswith("_Q295")]
    largo = df[cols].rename_axis("pid").reset_index().melt("pid", var_name="columna", value_name="r")
    largo = largo.merge(leer_precios(), on=["pid", "columna"], how="left", validate="one_to_one")
    if largo["producto"].isna().any():
        raise ValueError("Hay compras sin producto asociado")
    tabla = largo.pivot(index="pid", columns="producto", values="r").reindex(df.index)
    return pd.concat([df.drop(columns=cols), tabla], axis=1)


def precios_de(columna, ids):
    """Precio que vio cada persona, o None si la pregunta no es de compras."""
    if not columna.startswith(COMPRA):
        return None
    t = leer_precios()
    return t[t["producto"] == columna].set_index("pid")["precio"].reindex(ids)


def leer(nombre):
    """Lee un CSV, quita la fila de encabezados repetidos y usa TWIN_ID como índice."""
    df = pd.read_csv(RUTA / nombre, low_memory=False).iloc[1:]
    df["TWIN_ID"] = df["TWIN_ID"].astype(int)
    df = df.set_index("TWIN_ID")
    if not df.index.is_unique:
        raise ValueError(f"{nombre} tiene TWIN_ID repetidos")
    preguntas = [c for c in df.columns if tema_de(c)]
    return compras_por_producto(df[preguntas].apply(pd.to_numeric, errors="coerce"))


def spearman(a, b, control=None):
    """Correlación por rangos: no se distorsiona con respuestas extremas.

    Con control, es la correlación parcial: lo que a y b comparten más allá del control.
    """
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")  # todos respondieron igual: no se puede calcular
    r = a.rank().corr(b.rank())
    if control is None:
        return r
    ra, rb = (x.rank().corr(control.rank()) for x in (a, b))
    return (r - ra * rb) / ((1 - ra**2) * (1 - rb**2)) ** 0.5


def comparar(antes, despues, gemelo):
    filas = []
    for col in despues.columns:
        # Solo quienes tienen las tres respuestas, para comparar a la misma gente
        d = pd.DataFrame(
            {"antes": antes[col], "despues": despues[col], "gemelo": gemelo[col]}
        ).dropna()
        precio = precios_de(col, d.index)
        filas.append({
            "pregunta": col.strip(),
            "tema": tema_de(col),
            "n": len(d),
            "corr_persona": spearman(d["antes"], d["despues"], precio),
            "corr_gemelo": spearman(d["gemelo"], d["despues"], precio),
            "coincide_persona": (d["antes"] == d["despues"]).mean(),
            "coincide_gemelo": (d["gemelo"] == d["despues"]).mean(),
            "gemelo_constante": d["gemelo"].nunique() == 1,
        })
    return pd.DataFrame(filas)


def graficar(res, n_personas, salida):
    # Las medianas usan solo preguntas donde ambas correlaciones existen
    validas = res.dropna(subset=["corr_persona", "corr_gemelo"])
    med = validas.groupby("tema")[["corr_persona", "corr_gemelo"]].median()
    orden = med["corr_gemelo"].sort_values().index.tolist()
    sin_gemelo = [t for t in res["tema"].unique() if t not in orden]
    orden = sin_gemelo + orden  # abajo, los temas sin variación en el gemelo

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    for y, tema in enumerate(orden):
        g = res[res["tema"] == tema]
        ax.scatter(g["corr_persona"], [y] * len(g), s=16, color=AZUL, alpha=0.3, lw=0, zorder=2)
        ax.scatter(g["corr_gemelo"], [y] * len(g), s=16, color=NARANJA, alpha=0.3, lw=0, zorder=2)
        if tema in med.index:
            p, t = med.loc[tema]
            ax.plot([t, p], [y, y], color="#b5b5b5", lw=2, zorder=1)
            ax.scatter(t, y, s=95, color=NARANJA, edgecolor="white", lw=1.5, zorder=4)
        else:
            p = g["corr_persona"].median()
            ax.text(g["corr_persona"].max() + 0.03, y, "el gemelo dio la misma respuesta a todos",
                    va="center", fontsize=9, color=TEXTO_SUAVE)
        ax.scatter(p, y, s=95, color=AZUL, edgecolor="white", lw=1.5, zorder=3)

    conteo = res.groupby("tema").size()
    ax.set_yticks(range(len(orden)), [f"{t}  ({conteo[t]})" for t in orden], color=TEXTO)
    ax.set_ylim(-0.7, len(orden) - 0.3)
    ax.set_xlim(min(-0.15, validas["corr_gemelo"].min() - 0.03), 1)
    ax.set_xlabel("Correlación de Spearman con la respuesta de la persona en la wave 4",
                  color=TEXTO_SUAVE)
    ax.grid(axis="x", color=LINEA, lw=0.8)
    ax.axvline(0, color="#b5b5b5", lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=TEXTO)

    leyenda = [
        ax.scatter([], [], s=95, color=NARANJA, label="Gemelo (LLM) con la persona"),
        ax.scatter([], [], s=95, color=AZUL, label="Persona consigo misma"),
    ]
    fig.legend(handles=leyenda, loc="upper left", bbox_to_anchor=(0.02, 0.915), ncol=2,
               frameon=False, labelcolor=TEXTO)
    fig.text(0.03, 0.96, "¿Cuánto se parece el gemelo digital a la persona real?",
             fontsize=17, weight="bold", color=TEXTO)
    fig.text(0.03, 0.93, f"{n_personas} personas, {len(res)} preguntas. Punto grande: mediana del "
             "tema. Punto pequeño: una pregunta. Entre paréntesis: número de preguntas.",
             fontsize=10, color=TEXTO_SUAVE)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.88))
    fig.savefig(salida, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    antes = leer("responses_wave1_3_formatted.csv")
    despues = leer("responses_wave4_formatted.csv")
    gemelo = leer("responses_llm_imputed_formatted.csv")

    # Las filas vienen en distinto orden en cada archivo: se alinean por TWIN_ID
    ids = despues.index.intersection(antes.index).intersection(gemelo.index)
    res = comparar(antes.loc[ids], despues.loc[ids], gemelo.loc[ids])

    res.round(4).to_csv(AQUI / "comparacion_gemelos.csv", index=False, encoding="utf-8-sig")
    graficar(res, len(ids), AQUI / "comparacion_gemelos.png")

    validas = res.dropna(subset=["corr_persona", "corr_gemelo"])
    print(f"Personas: {len(ids)}   Preguntas: {len(res)}")
    print(f"Preguntas donde el gemelo respondió igual para todos: {res['gemelo_constante'].sum()}")
    print(f"\nMedianas por tema ({len(validas)} preguntas con ambas correlaciones):")
    resumen = validas.groupby("tema")[["corr_persona", "corr_gemelo"]].median()
    print(resumen.sort_values("corr_gemelo", ascending=False).round(2).to_string())
    print(f"\nMediana general: persona {validas['corr_persona'].median():.2f}, "
          f"gemelo {validas['corr_gemelo'].median():.2f}")
    print(f"Coincidencia exacta promedio: persona {res['coincide_persona'].mean():.0%}, "
          f"gemelo {res['coincide_gemelo'].mean():.0%}")
    print("\nGuardado: comparacion_gemelos.csv y comparacion_gemelos.png")


if __name__ == "__main__":
    main()
