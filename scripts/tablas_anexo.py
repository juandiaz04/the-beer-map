"""Genera las tablas LaTeX de los anexos B-E del informe (report/tables/*.tex).

Uso:
    python scripts/tablas_anexo.py

Entradas: weka/results (salidas y asignaciones de Weka), data/processed (matriz, ids y tablas de elección de k del
cuaderno 05) y data/interim (recuentos para los perfiles). Nombres de grupos con la misma regla que el cuaderno 06.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "weka" / "results"
SABOR = ["Astringency", "Body", "Alcohol", "Bitter", "Sweet", "Sour", "Fruits", "Hoppy", "Spices", "Malty"]
EN = {"Astringency": "astringent", "Body": "full-bodied", "Alcohol": "alcoholic", "Bitter": "bitter", "Sweet": "sweet",
      "Sour": "sour", "Fruits": "fruity", "Hoppy": "hoppy", "Spices": "spiced", "Malty": "malty"}

X = pd.read_csv(ROOT / "data/processed/X_clustering.csv").values
ids = pd.read_csv(ROOT / "data/processed/ids.csv", encoding="utf-8-sig", keep_default_na=False)
f = pd.read_csv(ROOT / "data/interim/cervezas_filtradas.csv", encoding="utf-8-sig")
P = f[SABOR].div(f[SABOR].sum(axis=1), axis=0) * 100
asig = pd.read_csv(RES / "asignaciones_weka.csv", encoding="utf-8-sig")


NOMBRE_COMERCIAL = {"Chimay Azul": "Chimay Grande Réserve", "Alhambra 1925": "Alhambra Reserva 1925",
                    "Weihenstephaner Hefe": "Weihenstephaner Hefeweissbier", "Mahou 5 Estrellas": "Mahou Cinco Estrellas"}


def tex(s):
    """Nombre comercial (si la etiqueta interna es abreviada) con los caracteres especiales de LaTeX escapados."""
    s = NOMBRE_COMERCIAL.get(str(s), str(s))
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def nombres(metodo):
    """Misma regla que el cuaderno 06: rasgos más por encima de la media (más si coinciden) + graduación."""
    grupos = sorted(asig[metodo].unique())
    media, sd = P.mean(), P.std()
    top = {g: ((P[(asig[metodo] == g).values].mean() - media) / sd).sort_values(ascending=False).index[:5] for g in grupos}
    n = {g: 2 for g in grupos}
    for _ in range(3):
        claves = {g: frozenset(top[g][:n[g]]) for g in grupos}
        cuenta = Counter(claves.values())
        rep = [g for g in grupos if cuenta[claves[g]] > 1]
        if not rep:
            break
        for g in rep:
            n[g] += 1
    out = {}
    for g in grupos:
        r = [EN[t] for t in top[g][:n[g]]]
        nombre = (", ".join(r[:-1]) + " \\& " + r[-1]).capitalize()
        abv = f.abv[(asig[metodo] == g).values].median()
        out[g] = nombre + (", strong" if abv >= 8 else ", light" if abv <= 5 else "")
    return out


def ejemplos(metodo, g, k=3, min_resenas=200):
    """Cervezas conocidas más cercanas al centroide; si hay menos de 2, se completan con las más representativas."""
    sel = (asig[metodo] == g).values
    c = X[sel].mean(axis=0)[None]
    conocidas = np.where(sel & (ids.destacada != "").values)[0]
    conocidas = conocidas[np.argsort(cdist(X[conocidas], c).ravel())]
    lista = list(ids.destacada[conocidas][:k])
    if len(lista) < 2:
        cand = np.where(sel & (ids.n_resenas >= min_resenas).values & (ids.destacada == "").values)[0]
        cand = cand[np.argsort(cdist(X[cand], c).ravel())]
        lista += list(ids.nombre[cand][: k - len(lista)])
    return ", ".join(tex(x) for x in lista)


# ---------------------------------------------------------------- B. Configuración de Weka
esquemas = {}
for nombre in ["hierarchical_3", "hierarchical_5", "kmeans_6", "em_6", "em_cv_k12"]:
    txt = (RES / nombre).read_text(encoding="utf-8", errors="replace")
    esquemas[nombre] = re.search(r"Scheme:\s+(.*)", txt).group(1).strip()
# Modelos que se ejecutan después: se usa la salida guardada en weka/results si existe y, si no, las opciones previstas
previstos = {f"{e}_5": f'weka.clusterers.HierarchicalClusterer -N 5 -L {e.upper()} -A "weka.core.EuclideanDistance -D -R first-last"'
             for e in ["single", "complete", "average", "centroid"]}
previstos["kmedians"] = ('weka.clusterers.SimpleKMeans -init 1 -max-candidates 100 -periodic-pruning 10000 -min-density 2.0 '
                         '-t1 -1.25 -t2 -1.0 -N 6 -A "weka.core.ManhattanDistance -D -R first-last" -I 500 -O '
                         '-num-slots 1 -S 10')
previstos["farthestfirst_6"] = "weka.clusterers.FarthestFirst -N 6 -S 1"
for nombre, opciones in previstos.items():
    ruta = RES / nombre
    esquemas[nombre] = (re.search(r"Scheme:\s+(.*)", ruta.read_text(encoding="utf-8", errors="replace")).group(1).strip()
                        if ruta.exists() else opciones)


def partir(s, ancho=92):
    """Parte una línea de opciones en trozos que quepan en la página (corta entre opciones)."""
    trozos, linea = [], ""
    for p in re.split(r"(?= -)", s):
        if len(linea) + len(p) > ancho and linea:
            trozos.append(linea)
            linea = "   " + p.strip()
        else:
            linea += p
    trozos.append(linea)
    return "\n".join(trozos)


filas = [
    ("Ward ($k = 3$ and $5$)", r"\texttt{HierarchicalClusterer}; \texttt{linkType} = WARD; \texttt{numClusters} = 3 or 5; Euclidean distance with \texttt{dontNormalize} = True"),
    ("Other linkages ($k = 5$)", r"\texttt{HierarchicalClusterer}; \texttt{linkType} = SINGLE, COMPLETE, AVERAGE or CENTROID; \texttt{numClusters} = 5; same distance as Ward"),
    ("$k$-means ($k = 6$)", r"\texttt{SimpleKMeans}; $k$-means++ initialisation; \texttt{seed} = 10; \texttt{maxIterations} = 500; Euclidean distance with \texttt{dontNormalize} = True; \texttt{preserveInstancesOrder} = True"),
    ("$k$-medians ($k = 6$)", r"\texttt{SimpleKMeans} with \texttt{ManhattanDistance} (\texttt{dontNormalize} = True), which replaces means by medians; other options as in $k$-means; same sum of distances as the best of 20 starts in Python"),
    ("FarthestFirst ($k = 6$)", r"\texttt{FarthestFirst}; \texttt{numClusters} = 6; \texttt{seed} = 1 (variables always rescaled to $[0, 1]$)"),
    ("EM", r"\texttt{EM}; \texttt{numClusters} = $-1$ (10-fold cross-validation, at most 12) or 6; \texttt{numKMeansRuns} = 20; \texttt{maxIterations} = 500; \texttt{minStdDev} = $10^{-6}$; \texttt{seed} = 3"),
    ("Assignments", r"Filter \texttt{AddCluster} applied to each saved model (\texttt{-serialized}) on the input file"),
    ("Probabilities", r"Filter \texttt{ClusterMembership} with \texttt{EM} and the same options; its most likely component matches the saved model for all 2{,}721 beers"),
]
lineas = [r"\begin{table}[ht]", r"  \centering", r"  \caption{Weka 3.9.6 configuration of each model.}", r"  \label{tab:weka}",
          r"  \small", r"  \begin{tabularx}{\textwidth}{lL}", r"    \toprule", r"    Model & Main options \\", r"    \midrule"]
lineas += [f"    {a} & {b} \\\\" for a, b in filas]
lineas += [r"    \bottomrule", r"  \end{tabularx}", r"\end{table}", "", r"Exact option strings, as reported by Weka:", "",
           r"{\scriptsize", r"\begin{verbatim}"]
for nombre, titulo in [("hierarchical_3", "Ward, k = 3"), ("hierarchical_5", "Ward, k = 5"), ("single_5", "Single linkage, k = 5"),
                       ("complete_5", "Complete linkage, k = 5"), ("average_5", "Average linkage, k = 5"),
                       ("centroid_5", "Centroid linkage, k = 5"), ("kmeans_6", "k-means, k = 6"), ("kmedians", "k-medians, k = 6"),
                       ("farthestfirst_6", "FarthestFirst, k = 6"), ("em_6", "EM, k = 6"), ("em_cv_k12", "EM, k by cross-validation")]:
    lineas += [f"# {titulo}", partir(esquemas[nombre]), ""]
lineas += [r"\end{verbatim}", "}"]
(OUT / "appB_weka.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- C. Componentes del EM
m = "em_cv_k12"
nom = nombres(m)
lineas = [r"\begin{table}[ht]", r"  \centering", r"  \caption{The 12 components of the EM model (number of components chosen by 10-fold cross-validation), named from their centroids.}",
          r"  \label{tab:em12}", r"  \small", r"  \begin{tabularx}{\textwidth}{clrrL}", r"    \toprule",
          r"    & Component & $n$ & ABV & Examples \\", r"    \midrule"]
for g in sorted(asig[m].unique()):
    sel = (asig[m] == g).values
    lineas.append(f"    {g} & {nom[g]} & {sel.sum()} & {f.abv[sel].median():.1f} & {ejemplos(m, g)} \\\\")
lineas += [r"    \bottomrule", r"  \end{tabularx}", "", r"  \smallskip",
           r"  \footnotesize Numbering as in Weka's output. ABV: median (\%). Examples: well-known beers closest to the centroid, completed with the most representative beers with at least 200 reviews.",
           r"\end{table}"]
(OUT / "appC_em.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- D. Cervezas conocidas en cada método
metodos = [("hierarchical_3", "Ward ($k=3$)"), ("hierarchical_5", "Ward ($k=5$)"), ("kmeans_6", "$k$-means ($k=6$)")]
noms = {mm: nombres(mm) for mm, _ in metodos}
dest = ids.index[ids.destacada != ""]
tabla = pd.DataFrame({"beer": ids.destacada[dest].values, "abv": ids.abv[dest].values,
                      **{mm: [noms[mm][asig[mm][i]] for i in dest] for mm, _ in metodos},
                      "em": [asig["em_cv_k12"][i] for i in dest], "km": [asig["kmeans_6"][i] for i in dest]})
tabla = tabla.sort_values(["km", "beer"])
lineas = [r"\begin{table}[!ht]", r"  \centering", r"  \caption{Cluster of each well-known beer in every partition.}", r"  \label{tab:beers}",
          r"  \scriptsize", r"  \begin{tabularx}{\linewidth}{lrLLLc}", r"    \toprule",
          r"    Beer & ABV & " + " & ".join(t for _, t in metodos) + r" & EM \\", r"    \midrule"]
km_prev = None
for r in tabla.itertuples():
    if km_prev is not None and r.km != km_prev:
        lineas.append(r"    \addlinespace")
    km_prev = r.km
    lineas.append(f"    {tex(r.beer)} & {r.abv:.1f} & " + " & ".join(getattr(r, mm) for mm, _ in metodos) + f" & {r.em} \\\\")
lineas += [r"    \bottomrule", r"  \end{tabularx}", "", r"  \smallskip",
           r"  \footnotesize Beers grouped by $k$-means cluster. EM: component number (Table~\ref{tab:em12}). ABV in \%.",
           r"\end{table}"]
(OUT / "appD_beers.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- E. Criterios para el número de grupos
PR = ROOT / "data" / "processed"
part = pd.read_csv(PR / "k_seleccion_kmeans.csv", index_col=0)
estab = pd.read_csv(PR / "k_seleccion_estabilidad.csv", index_col=0).iloc[:, 0]
ward = pd.read_csv(PR / "k_seleccion_ward.csv", index_col=0)
enl = pd.read_csv(PR / "k_seleccion_enlaces.csv", index_col=0)
em = pd.read_csv(PR / "k_seleccion_em.csv")

lineas = [r"\begin{table}[ht]", r"  \centering", r"  \caption{$k$-means quality criteria for $k = 2, \dots, 12$ ($k$-means++, 20 starts).}",
          r"  \label{tab:kmeans_k}", r"  \small", r"  \begin{tabular}{rrrrrrrrr}", r"    \toprule",
          r"    $k$ & $J$ & $\Delta J$ (\%) & Sep. & Silh. & CH & DB & Min.\ size & Stab. \\", r"    \midrule"]
for k, r in part.iterrows():
    dj = "--" if pd.isna(r["reducción de J (%)"]) else f"{r['reducción de J (%)']:.1f}"
    st = f"{estab[k]:.2f}" if k in estab.index else "--"
    lineas.append(f"    {k} & {r.J:,.0f} & {dj} & {r['dist. mín. entre centroides']:.2f} & {r.silueta:.3f} & "
                  f"{r['Calinski-Harabasz']:.0f} & {r['Davies-Bouldin']:.3f} & {int(r['grupo más pequeño'])} & {st} \\\\".replace(",", "{,}"))
lineas += [r"    \bottomrule", r"  \end{tabular}", "", r"  \smallskip",
           r"  \footnotesize $\Delta J$: reduction of $J$ with respect to $k-1$. Sep.: minimum distance between centroids. Silh.: average silhouette. CH: Calinski--Harabasz (higher is better). DB: Davies--Bouldin (lower is better). Stab.: bootstrap stability (mean ARI, 30 resamples).",
           r"\end{table}", ""]

lineas += [r"\begin{table}[ht]", r"  \centering", r"  \caption{Hierarchical clustering: Ward fusion distances and cluster sizes for each linkage when cut at six clusters.}",
           r"  \label{tab:ward_k}", r"  \small", r"  \begin{tabular}{rrr@{\hspace{2.5em}}lrrrrrr}", r"    \toprule",
           r"    $k$ & Fusion & Range & Linkage & \multicolumn{6}{c}{Cluster sizes ($k = 6$)} \\", r"    \midrule"]
enl_rows = list(enl.iterrows())
for i, (k, r) in enumerate(ward.loc[2:13].iterrows()):
    izq = f"    {k} & {r.iloc[0]:.2f} & {r.iloc[1]:.2f}"
    if i < len(enl_rows):
        nombre_enl, tam = enl_rows[i]
        der = f" & {nombre_enl.capitalize()} & " + " & ".join(f"{int(v):,}".replace(",", "{,}") for v in tam.values)
    else:
        der = " & & & & & & &"
    lineas.append(izq + der + r" \\")
lineas += [r"    \bottomrule", r"  \end{tabular}", "", r"  \smallskip",
           r"  \footnotesize Fusion: height of the merge that leaves $k$ clusters. Range: interval of heights at which the dendrogram has exactly $k$ clusters (larger = clearer cut).",
           r"\end{table}", ""]

lineas += [r"\begin{table}[ht]", r"  \centering", r"  \caption{Gaussian mixtures: 10-fold cross-validated log-likelihood (mean $\pm$ standard deviation over folds) and BIC.}",
           r"  \label{tab:em_k}", r"  \small", r"  \begin{tabular}{rrrrr}", r"    \toprule",
           r"    & \multicolumn{2}{c}{Diagonal covariance} & \multicolumn{2}{c}{Full covariance} \\",
           r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"    $k$ & CV log-lik. & BIC & CV log-lik. & BIC \\", r"    \midrule"]
for k in sorted(em.k.unique()):
    d = em[(em.k == k) & (em.covarianza == "diag")].iloc[0]
    c = em[(em.k == k) & (em.covarianza == "full")].iloc[0]
    lineas.append(f"    {k} & ${d['log-verosimilitud CV']:.2f} \\pm {d['desv. CV']:.2f}$ & {d.BIC:,.0f} & "
                  f"${c['log-verosimilitud CV']:.2f} \\pm {c['desv. CV']:.2f}$ & {c.BIC:,.0f} \\\\".replace(",", "{,}"))
lineas += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
(OUT / "appE_k.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("Tablas escritas en", OUT, ":", sorted(p.name for p in OUT.glob("*.tex")))
