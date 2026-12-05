"""Exporta a ARFF las variables del clustering para usarlas en Weka.

Uso:
    python scripts/exportar_weka.py

Salida:
    weka/cervezas_clustering.arff   11 variables numéricas (CLR de 10 descriptores + log ABV), ya estandarizadas
                                    (media 0, desviación 1), y la familia de estilo como último atributo nominal
                                    (para "Classes to clusters evaluation"; no debe entrar en el clustering).
    weka/cervezas_ids.csv           Mismo orden de filas: nombre, cervecera, estilo, familia, cerveza destacada y
                                    el grupo que obtuvo k-means (k = 6) en Python, para comparar.

En Weka (SimpleKMeans): distanceFunction = EuclideanDistance con dontNormalize = True, porque los datos ya vienen
estandarizados. Si se deja la normalización por defecto (min-max), cada variable pesa distinto y los grupos cambian.
"""
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from clustering import SABOR, ajustar, cargar, nombrar  # noqa: E402


def ascii(s):
    """Sin tildes: Weka en Windows suele leer los ARFF con la codificación del sistema."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def main():
    d, X = cargar()
    attrs = [f"clr_{c}" for c in SABOR] + ["log_abv"]
    d["g"] = ajustar(X, 6, "kmeans")
    d["grupo_python"] = d.g.map(nombrar(d))
    fam = d.familia.map(ascii)
    clases = sorted(fam.unique())

    out = ROOT / "weka"
    out.mkdir(exist_ok=True)
    lines = [
        "% Beer Profile and Ratings (Kaggle): 2.721 cervezas con >= 10 resenas, ABV conocido y >= 50 descriptores.",
        "% Variables: log-cocientes centrados (CLR) de 10 descriptores de sabor (recuentos + 1) y log(ABV),",
        "% estandarizadas (media 0, desviacion 1). En SimpleKMeans usar EuclideanDistance con dontNormalize = True.",
        "% 'familia' es la familia de estilo: usar solo para Classes to clusters evaluation, no para agrupar.",
        "@relation cervezas_perfil_sabor",
        "",
    ]
    lines += [f"@attribute {a} numeric" for a in attrs]
    lines.append("@attribute familia {" + ",".join(f"'{c}'" for c in clases) + "}")
    lines += ["", "@data"]
    for row, f in zip(X, fam):
        lines.append(",".join(f"{v:.6f}" for v in row) + f",'{f}'")
    (out / "cervezas_clustering.arff").write_text("\n".join(lines) + "\n", encoding="ascii")

    ids = d[["nombre", "cervecera", "estilo", "familia", "destacada", "grupo_python"]].copy()
    ids.insert(0, "fila", range(1, len(ids) + 1))
    ids.to_csv(out / "cervezas_ids.csv", index=False, encoding="utf-8-sig")
    print(f"{len(d)} filas, {len(attrs)} variables + familia ({len(clases)} clases) -> {out}")


if __name__ == "__main__":
    main()
