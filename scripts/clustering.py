"""Clustering de cervezas por perfil de sabor (CLR de los descriptores) y graduación (log ABV).

Uso:
    python scripts/clustering.py seleccion        -> métricas para elegir k (k = 2..12)
    python scripts/clustering.py final K           -> ajuste final, perfiles, NMI y gráficos
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score as nmi, silhouette_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
SABOR = ["astringency", "body", "alcohol", "bitter", "sweet", "sour", "fruits", "hoppy", "spices", "malty"]
ES = {"astringency": "Astringente", "body": "Cuerpo", "alcohol": "Alcohólica", "bitter": "Amarga", "sweet": "Dulce",
      "sour": "Ácida", "fruits": "Afrutada", "hoppy": "Lupulada", "spices": "Especiada", "malty": "Maltosa"}


def cargar(fusionar_bitter_hoppy=False):
    d = pd.read_csv(ROOT / "data/cervezas_limpio.csv", encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    d = d[d.incluida].reset_index(drop=True)
    d["destacada"] = d.destacada.fillna("")
    if fusionar_bitter_hoppy:
        # CLR recalculado con Bitter+Hoppy como un solo descriptor (comparten el 58 % de palabras)
        cnt = d[[c.capitalize() for c in SABOR]].copy()
        cnt.columns = SABOR
        cnt["bitter_hoppy"] = cnt.pop("bitter") + cnt.pop("hoppy")
        lg = np.log(cnt + 1)
        feats = lg.sub(lg.mean(axis=1), axis=0)
    else:
        feats = d[[f"clr_{c}" for c in SABOR]].copy()
    feats["log_abv"] = d.log_abv
    X = ((feats - feats.mean()) / feats.std(ddof=0)).values
    return d, X


def ajustar(X, k, metodo):
    if metodo == "ward":
        return fcluster(linkage(X, "ward"), k, criterion="maxclust") - 1
    if metodo == "kmeans":
        return KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
    cov = metodo.split("_")[1]
    return GaussianMixture(k, covariance_type=cov, n_init=3, reg_covar=1e-3, random_state=SEED).fit(X).predict(X)


def estabilidad(X, k, metodo, B=30):
    rng = np.random.default_rng(SEED)
    base = ajustar(X, k, metodo)
    aris = []
    for _ in range(B):
        idx = rng.choice(len(X), len(X), replace=True)
        lab = ajustar(X[idx], k, metodo)
        u, first = np.unique(idx, return_index=True)
        aris.append(adjusted_rand_score(base[u], lab[first]))
    return float(np.mean(aris))


def seleccion():
    d, X = cargar()
    print(f"n = {len(d)}, variables = {X.shape[1]}")
    fam = d.familia.values
    filas = []
    for k in range(2, 13):
        f = {"k": k}
        lk, lw = ajustar(X, k, "kmeans"), ajustar(X, k, "ward")
        f["sil_kmeans"], f["sil_ward"] = silhouette_score(X, lk), silhouette_score(X, lw)
        for cov in ("full", "diag"):
            f[f"bic_{cov}"] = GaussianMixture(k, covariance_type=cov, n_init=3, reg_covar=1e-3, random_state=SEED).fit(X).bic(X)
        f["estab_kmeans"] = estabilidad(X, k, "kmeans")
        f["estab_ward"] = estabilidad(X, k, "ward", B=15)
        f["nmi_familia_kmeans"] = nmi(fam, lk)
        f["min_grupo"] = np.bincount(lk).min()
        filas.append(f)
        print(f"k={k} listo", flush=True)
    t = pd.DataFrame(filas).round(3)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/seleccion_k.csv", index=False)


# ---------------------------------------------------------------- ajuste final y gráficos
# Paleta de referencia (skill dataviz, modo claro). Con 6 grupos no hay 6 colores distinguibles a la vez
# para daltónicos: el mapa usa paneles por grupo (azul sobre gris) y los mapas de calor, escalas de un tono
# o divergentes con el valor escrito en cada celda.
SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c3"
BLUE, ORANGE, RED, MID = "#2a78d6", "#eb6834", "#e34948", "#f0efec"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def nombrar(d):
    """Nombre de cada grupo según su rasgo dominante (son interpretaciones)."""
    m = d.groupby("g")[[f"p_{c}" for c in SABOR] + ["abv"]].mean()
    reglas = [("p_sour", "Ácidas y afrutadas"), ("abv", "Fuertes y dulces"), ("p_hoppy", "Lupuladas y amargas"),
              ("p_body", "Con cuerpo y tostadas"), ("p_spices", "Afrutadas y especiadas")]
    nombres, resto = {}, list(m.index)
    for col, nom in reglas:
        if not resto:
            break
        g = m.loc[resto, col].idxmax()
        nombres[g] = nom
        resto.remove(g)
    for i, g in enumerate(resto):
        nombres[g] = "Maltosas y ligeras" if i == 0 else f"Grupo {g}"
    return nombres


def estilo(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def heatmap(ax, valores, texto, cmap, vmin, vmax, filas, cols, umbral_blanco):
    ax.imshow(valores, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            ax.text(j, i, texto[i][j], ha="center", va="center", fontsize=8.5,
                    color=SURFACE if umbral_blanco(valores[i, j]) else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=8, color=INK2)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels(filas, fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(filas)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)


def etiquetar(fig, ax, puntos, textos, iters=300, paso=1.5):
    """Coloca etiquetas junto a sus puntos y separa verticalmente las que se solapan.
    Las que se alejan más de 6 pt de su punto llevan una línea guía."""
    kw = dict(textcoords="offset points", fontsize=7, color=INK, va="center", zorder=6,
              bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    x0, x1 = ax.get_xlim()
    izq = [p[0] > x0 + 0.68 * (x1 - x0) for p in puntos]  # cerca del borde derecho: etiqueta a la izquierda
    anns = [ax.annotate(t, p, xytext=(-5 if l else 5, 0), ha="right" if l else "left", **kw)
            for p, t, l in zip(puntos, textos, izq)]
    if len(anns) > 1:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        off = [[-5.0 if l else 5.0, 0.0] for l in izq]
        for _ in range(iters):
            cajas = [a.get_window_extent(r) for a in anns]
            movido = False
            for i in range(len(anns)):
                for j in range(i + 1, len(anns)):
                    a, b = cajas[i], cajas[j]
                    if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                        arriba, abajo = (i, j) if (a.y0 + a.y1) >= (b.y0 + b.y1) else (j, i)
                        off[arriba][1] += paso
                        off[abajo][1] -= paso
                        movido = True
            if not movido:
                break
            for a, o in zip(anns, off):
                a.xyann = tuple(o)
        # Recrear las que se han movido con línea guía
        for k, (a, o) in enumerate(zip(anns, off)):
            if abs(o[1]) > 6:
                a.remove()
                anns[k] = ax.annotate(textos[k], puntos[k], xytext=(o[0] + (-8 if izq[k] else 8), o[1]),
                                      ha="right" if izq[k] else "left",
                                      arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6, shrinkA=0, shrinkB=3), **kw)
    return anns


def final(k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.decomposition import PCA

    figs = ROOT / "figs"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "figure.facecolor": SURFACE})
    d, X = cargar()
    d["g"] = ajustar(X, k, "kmeans")
    nombres = nombrar(d)
    orden = [n for n in ["Ácidas y afrutadas", "Afrutadas y especiadas", "Lupuladas y amargas", "Maltosas y ligeras",
                         "Con cuerpo y tostadas", "Fuertes y dulces"] if n in nombres.values()]
    orden += [n for n in nombres.values() if n not in orden]
    d["grupo"] = pd.Categorical(d.g.map(nombres), orden, ordered=True)
    n = d.grupo.value_counts().reindex(orden)

    # --- tablas
    P = [f"p_{c}" for c in SABOR]
    prof = d.groupby("grupo", observed=True)[P].mean() * 100
    prof.columns = [ES[c[2:]] for c in P]
    prof["ABV (mediana)"] = d.groupby("grupo", observed=True).abv.median()
    print(f"n = {len(d)}, k = {k}\n\nPerfil medio (% de descriptores) y ABV:\n{prof.round(1).assign(n=n).to_string()}\n")
    rng = np.random.default_rng(SEED)
    for ext in ["familia", "estilo"]:
        obs = nmi(d[ext], d.g)
        base = np.mean([nmi(rng.permutation(d[ext].values), d.g) for _ in range(200)])
        print(f"NMI grupos-{ext}: {obs:.3f} (azar ≈ {base:.3f})")
    rev = d.groupby("grupo", observed=True)[["review_overall", "review_taste", "review_aroma"]].median().round(2)
    print("\nValoraciones medianas por grupo:\n" + rev.to_string())
    print("\nEstilos que más aportan a cada grupo:")
    for g in orden:
        top = d[d.grupo == g].estilo.value_counts().head(4)
        print(f"  {g}: " + ", ".join(f"{s} ({c})" for s, c in top.items()))
    print("\nDestacadas por grupo:")
    for g in orden:
        print(f"  {g}: " + ", ".join(d[(d.grupo == g) & (d.destacada != "")].destacada))
    d[["nombre", "cervecera", "estilo", "familia", "abv", "grupo", "destacada", "review_overall"] + P].to_csv(
        ROOT / "data/cervezas_grupos.csv", index=False, encoding="utf-8-sig")

    # --- Fig. 1: elección de k
    t = pd.read_csv(ROOT / "data/seleccion_k.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, titulo, series in [
        (axs[0], "Silueta (más alto = grupos más separados)", [(t.sil_kmeans, "k-means", BLUE), (t.sil_ward, "Ward", ORANGE)]),
        (axs[1], "Estabilidad bootstrap, ARI medio", [(t.estab_kmeans, "k-means", BLUE), (t.estab_ward, "Ward", ORANGE)]),
        (axs[2], "BIC mezcla gaussiana, cov. completa", [(t.bic_full, "cov. completa", BLUE)]),
    ]:
        estilo(ax)
        for y, lab, col in series:
            ax.plot(t.k, y, color=col, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=lab)
        ax.axvline(k, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(titulo, fontsize=9, loc="left")
        ax.set_xlabel("Número de grupos (k)")
        ax.set_xticks(t.k)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Elección de k: siluetas bajas (sabores en continuo); k = {k} es estable y el BIC ya no mejora mucho después",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "fig1_eleccion_k.png", dpi=200)
    plt.close(fig)

    # --- Fig. 2: perfiles de sabor por grupo (divergente: diferencia con la media global, en desviaciones típicas)
    cols = list(prof.columns)
    glob_mean = pd.concat([d[P] * 100, d.abv], axis=1)
    glob_mean.columns = cols
    z = (prof - glob_mean.mean()) / glob_mean.std()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    heatmap(ax, z.values, [[f"{v:.0f}" if c != "ABV (mediana)" else f"{v:.1f} %" for c, v in r.items()] for _, r in prof.iterrows()],
            LinearSegmentedColormap.from_list("div", [RED, MID, BLUE]), -1.8, 1.8,
            [f"{g} (n={n[g]})" for g in orden], cols, lambda v: abs(v) > 1.2)
    fig.text(0.01, 0.02, "Celdas: % medio de los descriptores de sabor (o ABV mediano). Color: diferencia con la media de todas las "
             "cervezas, en desviaciones típicas (azul = más, rojo = menos).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(figs / "fig2_perfiles.png", dpi=200)
    plt.close(fig)

    # --- Fig. 3: cómo se reparten las familias de estilo entre los grupos (% de cada familia)
    ct = pd.crosstab(d.familia, d.grupo, normalize="index").reindex(columns=orden) * 100
    ct = ct.loc[ct.idxmax(axis=1).map(orden.index).sort_values(kind="stable").index]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    heatmap(ax, ct.values, [[f"{v:.0f}" if v >= 1 else "" for v in r] for r in ct.values],
            LinearSegmentedColormap.from_list("seq", [SURFACE] + SEQ), 0, 100,
            [f"{f} (n={(d.familia == f).sum()})" for f in ct.index], [o.replace(" y ", "\ny ") for o in orden], lambda v: v > 55)
    fig.text(0.01, 0.02, "Cada fila suma 100: % de las cervezas de cada familia de estilo que caen en cada grupo de sabor.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(figs / "fig3_familias_vs_grupos.png", dpi=200)
    plt.close(fig)

    # --- Fig. 4: mapa (PCA) en paneles, un grupo resaltado por panel, con las cervezas destacadas
    pca = PCA(2, random_state=SEED).fit(X)
    Z = pca.transform(X)
    feat_names = [ES[c] for c in SABOR] + ["ABV"]
    load = pd.DataFrame(pca.components_.T, index=feat_names, columns=["PC1", "PC2"])
    print("\nPCA: varianza explicada", pca.explained_variance_ratio_.round(2), "\nCargas:\n" + load.round(2).to_string())
    def eje(pc):
        s = load[pc].sort_values()
        return f"← {', '.join(s.index[:2]).lower()}   ·   {', '.join(s.index[-2:][::-1]).lower()} →"
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True)
    for ax, g in zip(axs.flat, orden):
        estilo(ax)
        sel = (d.grupo == g).values
        ax.scatter(Z[~sel, 0], Z[~sel, 1], s=6, color=MUTED, linewidth=0, alpha=0.6, zorder=2)
        ax.scatter(Z[sel, 0], Z[sel, 1], s=9, color=BLUE, linewidth=0, alpha=0.8, zorder=3)
        dd = d[sel & (d.destacada != "").values]
        ax.scatter(Z[dd.index, 0], Z[dd.index, 1], s=34, color=INK, edgecolor=SURFACE, linewidth=1.2, zorder=5)
        ax.set_title(f"{g} (n={n[g]})", fontsize=9, loc="left")
    for ax in axs[1]:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})  {eje('PC1')}", fontsize=7.5)
    for ax in axs[:, 0]:
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})\n{eje('PC2')}", fontsize=7.5)
    fig.suptitle("Mapa de sabores (PCA de las variables del clustering): cada grupo en azul sobre el resto, con cervezas conocidas",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    # Etiquetas al final, con la maquetación ya fijada, para poder separarlas bien
    for ax, g in zip(axs.flat, orden):
        dd = d[(d.grupo == g) & (d.destacada != "")]
        etiquetar(fig, ax, [(Z[i, 0], Z[i, 1]) for i in dd.index], list(dd.destacada))
    fig.savefig(figs / "fig4_mapa.png", dpi=200)
    plt.close(fig)
    print("\nFiguras en", figs)


if __name__ == "__main__":
    if sys.argv[1] == "seleccion":
        seleccion()
    elif sys.argv[1] == "final":
        final(int(sys.argv[2]))
