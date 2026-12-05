"""Prepara el dataset Beer Profile and Ratings para el clustering.

Uso:
    python scripts/preparar.py

Entrada:  data/raw/beer_profile_and_ratings.csv, data/estilos_familias.csv, data/cervezas_destacadas.csv
Salida:   data/cervezas_limpio.csv y un resumen por pantalla.

Decisiones (ver README):
- Salty fuera (59 % de ceros). Min/Max IBU fuera: son el rango del estilo, no de la cerveza.
- ABV = 0 es un dato ausente (son lagers ámbar, milds, weizens), no cerveza sin alcohol.
- Perfil de sabor en proporciones (cada descriptor / total), para quitar el efecto de cuánto texto había,
  y en log-cocientes centrados (CLR, con +1 a los recuentos) para que las proporciones pequeñas cuenten.
- Se marcan como incluidas las cervezas con >= 10 reseñas, ABV conocido y al menos 50 descriptores.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SABOR = ["Astringency", "Body", "Alcohol", "Bitter", "Sweet", "Sour", "Fruits", "Hoppy", "Spices", "Malty"]
MIN_RESENAS, MIN_DESCRIPTORES = 10, 50


def main():
    d = pd.read_csv(ROOT / "data/raw/beer_profile_and_ratings.csv", encoding="utf-8-sig")
    fam = pd.read_csv(ROOT / "data/estilos_familias.csv")
    d = d.merge(fam, left_on="Style", right_on="estilo", how="left").drop(columns="estilo")
    assert d.familia.notna().all(), "Hay estilos sin familia"

    # Nombre limpio: algunos traen la cervecera pegada al final
    def limpiar(r):
        n, b = r.Name, r.Brewery
        i = n.find(b) if b else -1
        # La cervecera aparece pegada sin espacio (p. ej. "Blue Moon Belgian WhiteCoors Brewing Company (Molson-Coors)")
        return n[:i].strip() if i > 0 and n[i - 1] != " " else n
    d["nombre"] = d.apply(limpiar, axis=1)

    d["abv"] = d.ABV.replace(0, np.nan)
    d["log_abv"] = np.log(d.abv)
    d["total_descriptores"] = d[SABOR].sum(axis=1)
    tot = d.total_descriptores.replace(0, np.nan)
    for c in SABOR:
        d[f"p_{c.lower()}"] = d[c] / tot
    lg = np.log(d[SABOR] + 1)
    clr = lg.sub(lg.mean(axis=1), axis=0)
    for c in SABOR:
        d[f"clr_{c.lower()}"] = clr[c]

    d["incluida"] = (d.number_of_reviews >= MIN_RESENAS) & d.abv.notna() & (d.total_descriptores >= MIN_DESCRIPTORES)

    # Cervezas destacadas: coincidencia exacta del nombre (y cervecera si se indica)
    dest = pd.read_csv(ROOT / "data/cervezas_destacadas.csv", keep_default_na=False)
    d["destacada"] = ""
    for r in dest.itertuples():
        m = d.nombre.str.lower() == r.nombre.lower()
        if r.cervecera_contiene:
            m &= d.Brewery.str.contains(r.cervecera_contiene, case=False, regex=False)
        if m.sum() != 1:
            print(f"AVISO: '{r.etiqueta}' coincide con {m.sum()} cervezas")
        d.loc[m, "destacada"] = r.etiqueta

    cols = (["nombre", "Brewery", "Style", "familia", "abv", "log_abv", "number_of_reviews", "total_descriptores", "incluida", "destacada"]
            + SABOR + [f"p_{c.lower()}" for c in SABOR] + [f"clr_{c.lower()}" for c in SABOR]
            + ["review_overall", "review_taste", "review_aroma", "review_appearance", "review_palate"])
    out = d[cols].rename(columns={"Brewery": "cervecera", "Style": "estilo", "number_of_reviews": "n_resenas"})
    out.to_csv(ROOT / "data/cervezas_limpio.csv", index=False, encoding="utf-8-sig")

    inc = out[out.incluida]
    print(f"Total: {len(out)} | incluidas: {len(inc)} | fuera por < {MIN_RESENAS} reseñas: {(out.n_resenas < MIN_RESENAS).sum()}, "
          f"por ABV ausente: {out.abv.isna().sum()}, por < {MIN_DESCRIPTORES} descriptores: {(out.total_descriptores < MIN_DESCRIPTORES).sum()}")
    print(f"Nombres corregidos (cervecera pegada): {(d.nombre != d.Name).sum()}")
    print(f"Destacadas encontradas: {(out.destacada != '').sum()} de {len(dest)}; incluidas: {(inc.destacada != '').sum()}")
    print("\nIncluidas por familia:\n" + inc.familia.value_counts().to_string())


if __name__ == "__main__":
    main()
