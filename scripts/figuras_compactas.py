"""Versiones compactas de las figuras del cuerpo del informe, dibujadas a su tamaño real en la página (15 cm de ancho).

Usa los datos ya calculados en data/processed y las asignaciones de Weka; no ajusta ningún modelo nuevo.
Uso: py -3.15 scripts/figuras_compactas.py   ->  figs/report/*_compact.(pdf|png) y report/figures/*_compact.pdf
"""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SABOR = ["Astringency", "Body", "Alcohol", "Bitter", "Sweet", "Sour", "Fruits", "Hoppy", "Spices", "Malty"]
EN = {"Astringency": "astringent", "Body": "full-bodied", "Alcohol": "alcoholic", "Bitter": "bitter", "Sweet": "sweet",
      "Sour": "sour", "Fruits": "fruity", "Hoppy": "hoppy", "Spices": "spiced", "Malty": "malty"}
ES = EN
SURFACE, INK, INK2, GRID, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c3"
BLUE, ORANGE, RED, MID = "#2a78d6", "#eb6834", "#e34948", "#f0efec"
ANCHO = 5.9
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "font.size": 6.5,
    "axes.titlesize": 7, "axes.labelsize": 6.5, "axes.titlelocation": "left", "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.linewidth": 0.6,
})
LINEA = dict(linewidth=1.3, marker="o", markersize=2.8)
DISC = (0, (4, 3))


def guardar(fig, nombre):
    (ROOT / "report/figures").mkdir(parents=True, exist_ok=True)
    for d, ext in ((ROOT / "figs/report", "pdf"), (ROOT / "figs/report", "png"), (ROOT / "report/figures", "pdf")):
        fig.savefig(d / f"{nombre}_compact.{ext}", dpi=250)
    plt.close(fig)


X = pd.read_csv(PROC / "X_clustering.csv").values
ids = pd.read_csv(PROC / "ids.csv", encoding="utf-8-sig", keep_default_na=False)
filtradas = pd.read_csv(ROOT / "data/interim/cervezas_filtradas.csv", encoding="utf-8-sig")
asig = pd.read_csv(ROOT / "weka/results/asignaciones_weka.csv", encoding="utf-8-sig")
PROP = filtradas[SABOR].div(filtradas[SABOR].sum(axis=1), axis=0) * 100
media_global, sd_global = PROP.mean(), PROP.std()

# --- Ward (SciPy): cortes elegidos, k = 3 y k = 5
Z = linkage(X, "ward")
h = Z[::-1, 2]
fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 1.5), gridspec_kw={"width_ratios": [1.7, 1]}, layout="constrained")
with plt.rc_context({"lines.linewidth": 0.8}):
    dendrogram(Z, truncate_mode="lastp", p=30, ax=axs[0], no_labels=True, color_threshold=0,
               above_threshold_color=BLUE, link_color_func=lambda k: BLUE)
axs[0].set(ylabel="Fusion distance", title="Ward dendrogram (last 30 merges)")
axs[0].grid(axis="x", visible=False)
for k in (3, 5):
    corte = (h[k - 2] + h[k - 1]) / 2
    axs[0].axhline(corte, color=ORANGE, linewidth=0.8, linestyle=DISC)
    axs[0].text(axs[0].get_xlim()[1], corte, f" $k$ = {k}", va="center", ha="left", fontsize=6.5, color=INK2)
axs[1].plot(range(1, 16), h[:15], color=BLUE, **LINEA)
axs[1].set(xlabel="Number of clusters after the merge", title="Scree plot", xticks=range(1, 16, 2))
guardar(fig, "fig_k_hierarchical")

# --- k-means: cuatro criterios en una fila
part = pd.read_csv(PROC / "k_seleccion_kmeans.csv", index_col=0)
fig, axs = plt.subplots(1, 4, figsize=(ANCHO, 1.4), layout="constrained")
for ax, col, t in zip(axs, ["J", "silueta", "dist. mín. entre centroides", "grupo más pequeño"],
                      ["$J$ (elbow)", "Average silhouette", "Min. centroid distance", "Smallest cluster (beers)"]):
    ax.plot(part.index, part[col], color=BLUE, **LINEA)
    ax.axvline(6, color=ORANGE, linewidth=0.8, linestyle=DISC)
    ax.set(title=t, xticks=range(2, 13, 2), xlabel="$k$")
axs[0].yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k")
axs[3].set_yscale("log")
axs[3].set_yticks([20, 100, 500], ["20", "100", "500"])
axs[3].minorticks_off()
guardar(fig, "fig_k_partitional")

# --- Mezclas gaussianas
em = pd.read_csv(PROC / "k_seleccion_em.csv")
fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 1.45), layout="constrained")
for cov, col, ax in (("diag", ORANGE, axs[1]), ("full", BLUE, axs[2])):
    g = em[em.covarianza == cov]
    axs[0].errorbar(g.k, g["log-verosimilitud CV"], yerr=g["desv. CV"], color=col, capsize=1.2, elinewidth=0.7,
                    label={"diag": "diagonal", "full": "full"}[cov], **LINEA)
    ax.plot(g.k, g.BIC, color=col, **LINEA)
    ax.plot(g.k[g.BIC.idxmin()], g.BIC.min(), marker="o", markersize=6, markerfacecolor="none", markeredgecolor=INK,
            markeredgewidth=0.8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k")
axs[0].legend(frameon=False, fontsize=6, loc="lower right", title="covariance", title_fontsize=6, borderpad=0)
for ax, t in zip(axs, ["CV log-likelihood (higher is better)", "BIC, diagonal (lower is better)", "BIC, full (lower is better)"]):
    ax.set(title=t, xticks=range(2, 13, 2), xlabel="Number of components")
guardar(fig, "fig_k_probabilistic")


def nombres_grupos(metodo, idioma="en"):
    """Nombre de cada grupo del método: 2 rasgos más por encima de la media (3 si coinciden con otro grupo) + graduación."""
    grupos = sorted(asig[metodo].unique())
    top = {g: ((PROP[(asig[metodo] == g).values].mean() - media_global) / sd_global).sort_values(ascending=False).index[:5]
           for g in grupos}
    n = {g: 2 for g in grupos}
    for _ in range(3):                       # añadir rasgos a los grupos que aún coinciden con otro (hasta 5)
        claves = {g: frozenset(top[g][:n[g]]) for g in grupos}
        cuenta = Counter(claves.values())
        repetidos = [g for g in grupos if cuenta[claves[g]] > 1]
        if not repetidos:
            break
        for g in repetidos:
            n[g] += 1
    dic, sufijo = (ES, (", fuerte", ", ligera")) if idioma == "es" else (EN, (", strong", ", light"))
    y = " y " if idioma == "es" else " & "
    nombres = {}
    for g in grupos:
        rasgos = [dic[t] for t in top[g][: n[g]]]
        nombre = (", ".join(rasgos[:-1]) + y + rasgos[-1]).capitalize()
        abv = filtradas.abv[(asig[metodo] == g).values].median()
        nombres[g] = nombre + (sufijo[0] if abv >= 8 else sufijo[1] if abv <= 5 else "")
    return nombres


# --- Perfil medio de cada grupo de k-means
m = "kmeans_6"
grupos = sorted(asig[m].unique())
nombres = nombres_grupos(m)
perfil = pd.DataFrame({g: PROP[(asig[m] == g).values].mean() for g in grupos}).T
abv = pd.Series({g: filtradas.abv[(asig[m] == g).values].median() for g in grupos})
zz = np.hstack([((perfil - media_global) / sd_global).values,
                ((abv - filtradas.abv.mean()) / filtradas.abv.std()).values[:, None]])
valores = np.hstack([perfil.values, abv.values[:, None]])
fig, ax = plt.subplots(figsize=(ANCHO, 1.85), layout="constrained")
ax.imshow(zz, cmap=LinearSegmentedColormap.from_list("div", [RED, MID, BLUE]), vmin=-1.8, vmax=1.8, aspect="auto")
for i in range(zz.shape[0]):
    for j in range(zz.shape[1]):
        txt = f"{valores[i, j]:.1f}%" if j == zz.shape[1] - 1 else f"{valores[i, j]:.0f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=SURFACE if abs(zz[i, j]) > 1.2 else INK)
ax.xaxis.tick_top()
ax.set_xticks(range(zz.shape[1]), [EN[c].capitalize().replace("-", "-\n") for c in SABOR] + ["ABV"], fontsize=6)
ax.set_yticks(range(len(grupos)), [nombres[g] for g in grupos], fontsize=6.5)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, zz.shape[1]), minor=True)
ax.set_yticks(np.arange(-0.5, len(grupos)), minor=True)
ax.grid(which="minor", color=SURFACE, linewidth=1.2)
ax.tick_params(which="both", length=0)
guardar(fig, "fig_kmeans_profiles")

# --- Mapa de sabores
pca = PCA(2, random_state=0).fit(X)
Z2 = pca.transform(X)
cargas = pd.DataFrame(pca.components_.T, index=[EN[c] for c in SABOR] + ["ABV"], columns=["PC1", "PC2"])


def eje(pc):
    s = cargas[pc].sort_values()
    return f"← {', '.join(s.index[:2])} · {', '.join(s.index[-2:][::-1])} →"


def etiquetar(fig, ax, puntos, textos, iters=600, paso=1.0):
    """Etiquetas junto a sus puntos, separadas verticalmente si se solapan; línea guía si se alejan."""
    kw = dict(textcoords="offset points", fontsize=5.3, color=INK, va="center", zorder=6,
              bbox=dict(boxstyle="round,pad=0.08", fc=SURFACE, ec="none", alpha=0.85))
    x0, x1 = ax.get_xlim()
    izq = [p[0] > x0 + 0.55 * (x1 - x0) for p in puntos]
    anns = [ax.annotate(t, p, xytext=(-3 if l else 3, 0), ha="right" if l else "left", **kw) for p, t, l in zip(puntos, textos, izq)]
    if len(anns) < 2:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    off = [[-3.0 if l else 3.0, 0.0] for l in izq]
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
    for k, (a, o) in enumerate(zip(anns, off)):
        if abs(o[1]) > 4:
            a.remove()
            ax.annotate(textos[k], puntos[k], xytext=(o[0] + (-8 if izq[k] else 8), o[1]), ha="right" if izq[k] else "left",
                        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.4, shrinkA=0, shrinkB=3), **kw)


fig, axs = plt.subplots(2, 3, figsize=(ANCHO, 3.5), sharex=True, sharey=True, layout="constrained")
for ax, g in zip(axs.flat, grupos):
    sel = (asig[m] == g).values
    ax.scatter(*Z2[~sel].T, s=1.5, color=MUTED, linewidth=0, alpha=0.6, zorder=2, rasterized=True)
    ax.scatter(*Z2[sel].T, s=2.5, color=BLUE, linewidth=0, alpha=0.8, zorder=3, rasterized=True)
    d = np.where(sel & (ids.destacada != "").values)[0]
    ax.scatter(*Z2[d].T, s=9, color=INK, edgecolor=SURFACE, linewidth=0.5, zorder=5)
    ax.set_title(f"{nombres[g]} ($n$ = {sel.sum()})", fontsize=6.5)
for ax in axs[1]:
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})  {eje('PC1')}", fontsize=5.5)
for ax in axs[:, 0]:
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})\n{eje('PC2')}", fontsize=5.5)
fig.canvas.draw()
fig.set_layout_engine("none")
for ax, g in zip(axs.flat, grupos):
    d = np.where((asig[m] == g).values & (ids.destacada != "").values)[0]
    etiquetar(fig, ax, [(Z2[i, 0], Z2[i, 1]) for i in d], list(ids.destacada[d]))
guardar(fig, "fig_beer_map")
print("Figuras compactas guardadas")
