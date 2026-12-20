"""Siluetas, ARI, tablas y figuras de los métodos añadidos: cinco enlaces, k-medianas y FarthestFirst.

Uso (se puede ejecutar varias veces; usa los modelos que ya existan y dice cuáles faltan):
    py -3.15 scripts/metricas_nuevos_metodos.py

Entrada: los modelos guardados desde el Explorer de Weka en weka/results/ (clic derecho en el resultado > Save model):
    single_5, complete_5, average_5, centroid_5                         HierarchicalClusterer, numClusters = 5
    ward_tree                                                           WARD con numClusters = 1 y printNewick = True
    kmedians_2 ... kmedians_10                                          SimpleKMeans con ManhattanDistance
    kmedians                                                            el k-medianas definitivo (k y semilla elegidos)
    farthestfirst_6                                                     FarthestFirst
Para los demás enlaces el árbol completo de Weka es opcional (single_tree, complete_tree...): si falta, el dendrograma se
dibuja con SciPy, que define igual esos cuatro enlaces, después de comprobar que los cinco grupos coinciden con los de Weka.
Ward sí necesita el árbol de Weka, porque su criterio no es el de SciPy.
Ward, k-means y EM se leen de weka/results/asignaciones_weka.csv, como en el cuaderno 06.

Salida:
    report/figures/fig_linkage_dendrograms.pdf y fig_partitional_maps.pdf (copia en PDF y PNG en figs/report/)
    report/filas_nuevos_metodos.tex               filas listas para pegar en las tablas de main.tex
    weka/results/asignaciones_nuevos_metodos.csv  grupo de cada cerveza en cada modelo nuevo
"""
import argparse
import heapq
import re
import shutil
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description="Métricas, tablas y figuras de los enlaces, k-medianas y FarthestFirst.")
ap.add_argument("--modelos", type=Path, default=ROOT / "weka" / "results", help="carpeta con los .model de Weka")
ap.add_argument("--salida", type=Path, help="escribe todo en esta carpeta en lugar de en el informe (para pruebas)")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

ARFF = ROOT / "weka" / "cervezas_features.arff"
FIGS = [args.salida] if args.salida else [ROOT / "report" / "figures", ROOT / "figs" / "report"]
FILAS = (args.salida or ROOT / "report") / "filas_nuevos_metodos.tex"
CSV = (args.salida or ROOT / "weka" / "results") / "asignaciones_nuevos_metodos.csv"
for p in {*FIGS, FILAS.parent}:
    p.mkdir(parents=True, exist_ok=True)

ENLACES = ["single", "complete", "average", "centroid", "ward"]
KS = range(2, 11)
avisos, faltan = [], []

# ------------------------------------------------------------------------------------------------------------- datos
SABOR = ["Astringency", "Body", "Alcohol", "Bitter", "Sweet", "Sour", "Fruits", "Hoppy", "Spices", "Malty"]
EN = {"Astringency": "astringent", "Body": "full-bodied", "Alcohol": "alcoholic", "Bitter": "bitter", "Sweet": "sweet",
      "Sour": "sour", "Fruits": "fruity", "Hoppy": "hoppy", "Spices": "spiced", "Malty": "malty"}
X = pd.read_csv(ROOT / "data/processed/X_clustering.csv").values
ids = pd.read_csv(ROOT / "data/processed/ids.csv", encoding="utf-8-sig", keep_default_na=False)
f = pd.read_csv(ROOT / "data/interim/cervezas_filtradas.csv", encoding="utf-8-sig")
raw = pd.read_csv(ROOT / "data/raw/beer_profile_and_ratings.csv")      # solo para la valoración media
raw = raw[(raw.number_of_reviews >= 10) & (raw.ABV > 0) & (raw[SABOR].sum(axis=1) >= 50)].reset_index(drop=True)
asig = pd.read_csv(ROOT / "weka/results/asignaciones_weka.csv", encoding="utf-8-sig")
assert len(X) == len(ids) == len(f) == len(raw) == len(asig) and (raw[SABOR].values == f[SABOR].values).all()
P = f[SABOR].div(f[SABOR].sum(axis=1), axis=0) * 100
Zp = (P - P.mean()) / P.std()


# -------------------------------------------------------------------------------------------------------------- Weka
def buscar(patron, carpetas):
    return next((str(x) for c in carpetas for x in sorted(Path(c).glob(patron))), None)


WEKA = [r"C:\Program Files\Weka-3-9-6", *sorted(Path(r"C:\Program Files").glob("Weka-3-*"), reverse=True)]
JAR = buscar("weka.jar", WEKA)
JAVA = buscar("jre/*/bin/java.exe", WEKA) or shutil.which("java")
if not JAR or not JAVA:
    sys.exit("No encuentro Weka en C:\\Program Files\\Weka-3-*: cambia la variable WEKA del script.")


# Nombres alternativos con los que también pueden estar guardados los modelos jerárquicos
ALIAS = {**{f"{e}_5": f"hierarchical_{e}" for e in ENLACES[:-1]}, "ward_tree": "hierarchical_ward"}


def weka(nombre, clase, *extra, opcional=False):
    """Carga un modelo guardado y devuelve lo que Weka escribe (sin reentrenar). None si el modelo no existe."""
    ruta = args.modelos / f"{nombre}.model"
    if not ruta.exists() and nombre in ALIAS:
        ruta = args.modelos / f"{ALIAS[nombre]}.model"
    if not ruta.exists():
        if nombre not in faltan and not opcional:
            faltan.append(nombre)
        return None
    r = subprocess.run([JAVA, "-Xmx700m", "-Xss64m", "-cp", JAR, f"weka.clusterers.{clase}", "-l", str(ruta), "-T", str(ARFF),
                        *extra], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode or "Weka exception" in r.stdout + r.stderr:
        detalle = [x for x in (r.stdout + r.stderr).splitlines() if x.strip() and not x.startswith("\tat")][:3]
        avisos.append(f"{nombre}: Weka no ha podido leer el modelo como {clase} ({' / '.join(detalle)[:200]})")
        return None
    return r.stdout


def grupos(nombre, clase):
    """Grupo (0, 1, ...) de cada cerveza, con la numeración de Weka."""
    txt = weka(nombre, clase, "-p", "0")
    if txt is None:
        return None
    pares = re.findall(r"^(\d+)\s+(\d+)\s*$", txt, flags=re.M)
    if len(pares) != len(X):
        avisos.append(f"{nombre}: Weka asigna {len(pares)} cervezas y deberían ser {len(X)}; ¿se entrenó con otro fichero?")
        return None
    return np.array([int(g) for _, g in pares])


def tamanos(lab):
    return sorted(np.bincount(lab)[np.bincount(lab) > 0], reverse=True)


# ------------------------------------------------------------------------------------------------- árbol completo (Newick)
def arbol(nombre, opcional=False):
    """Matriz de enlaces (formato de SciPy) a partir del árbol que imprime Weka, en el orden en que se fusionó."""
    txt = weka(nombre, "HierarchicalClusterer", opcional=opcional)
    if txt is None:
        return None
    linea = next((x.strip() for x in txt.splitlines() if x.startswith("(")), None)
    if linea is None or txt.count("\nCluster ") > 1:
        avisos.append(f"{nombre}: no contiene el árbol completo; repítelo con numClusters = 1 y printNewick = True")
        return None
    hijos, altura, pila, ultimo, n = {}, [], [], None, 0      # los nodos internos se numeran según se cierran
    for tok in re.findall(r"[(),]|[^(),]+", linea):
        if tok == "(":
            pila.append([])
        elif tok == ")":
            ramas = pila.pop()
            hojas = [l for nodo, l in ramas if nodo is None]
            # la rama de una hoja da la altura exacta; si no hay hojas, altura del hijo + longitud de su rama
            h = hojas[0] if hojas else np.mean([altura[nodo] + l for nodo, l in ramas])
            ultimo = len(altura)
            altura.append(h)
            hijos[ultimo] = [nodo for nodo, _ in ramas]
        elif tok != ",":
            etiqueta, _, largo = tok.rpartition(":")
            largo = float(largo)
            if etiqueta:
                n += 1
                pila[-1].append((None, largo))
            else:
                pila[-1].append((ultimo, largo))
    if n != len(X):
        avisos.append(f"{nombre}: el árbol tiene {n} cervezas y deberían ser {len(X)}")
        return None
    # Orden de fusión: en cada paso, la fusión disponible de menor altura (sirve también si hay inversiones, como en centroid)
    padre = {h: p for p, hs in hijos.items() for h in hs if h is not None}
    pendientes = {p: sum(h is not None for h in hs) for p, hs in hijos.items()}
    cola = [(altura[p], p) for p, c in pendientes.items() if c == 0]
    heapq.heapify(cola)
    Z, nuevo, cuenta, hoja = [], {}, {}, 0
    while cola:
        h, p = heapq.heappop(cola)
        fila, total = [], 0
        for c in hijos[p]:
            if c is None:
                fila.append(hoja)
                hoja += 1
                total += 1
            else:
                fila.append(nuevo[c])
                total += cuenta[c]
        nuevo[p], cuenta[p] = n + len(Z), total
        Z.append([*sorted(fila), h, total])
        if p in padre:
            pendientes[padre[p]] -= 1
            if pendientes[padre[p]] == 0:
                heapq.heappush(cola, (altura[padre[p]], padre[p]))
    return np.array(Z, dtype=float)


def tamanos_corte(Z, k):
    """Tamaños de los grupos al deshacer las k - 1 últimas fusiones."""
    n = len(Z) + 1
    fin = n + len(Z) - (k - 1)
    vivos = {int(c) for z in Z[len(Z) - (k - 1):] for c in z[:2] if c < fin}
    return sorted((int(Z[c - n, 3]) if c >= n else 1 for c in vivos), reverse=True)


def cortar(Z, k):
    """Grupo de cada cerveza al deshacer las k - 1 últimas fusiones (fcluster no sirve si hay inversiones, como en centroid)."""
    n = len(Z) + 1
    grupo = np.arange(n + len(Z))
    for i in range(len(Z) - (k - 1) - 1, -1, -1):
        for c in Z[i, :2].astype(int):
            grupo[c] = grupo[n + i]
    return grupo[:n]


# ------------------------------------------------------------------------------ nombres y ejemplos (reglas de tablas_anexo.py)
NOMBRE_COMERCIAL = {"Chimay Azul": "Chimay Grande Réserve", "Alhambra 1925": "Alhambra Reserva 1925",
                    "Weihenstephaner Hefe": "Weihenstephaner Hefeweissbier", "Mahou 5 Estrellas": "Mahou Cinco Estrellas"}


def tex(s):
    s = NOMBRE_COMERCIAL.get(str(s), str(s))
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def unir(rasgos, abv):
    nombre = (", ".join(rasgos[:-1]) + " & " + rasgos[-1]).capitalize()
    return nombre + (", strong" if abv >= 8 else ", light" if abv <= 5 else "")


def nombres(lab):
    """Dos rasgos más por encima de la media (más si coinciden con otro grupo) y graduación."""
    gs = sorted(set(lab))
    top = {g: Zp[lab == g].mean().sort_values(ascending=False).index[:5] for g in gs}
    n = {g: 2 for g in gs}
    for _ in range(3):
        claves = {g: frozenset(top[g][:n[g]]) for g in gs}
        cuenta = Counter(claves.values())
        rep = [g for g in gs if cuenta[claves[g]] > 1]
        if not rep:
            break
        for g in rep:
            n[g] += 1
    return {g: unir([EN[t] for t in top[g][:n[g]]], f.abv[lab == g].median()) for g in gs}


def ejemplos(lab, g, k=3, min_resenas=200):
    """Cervezas conocidas más cercanas al centro; si hay menos de 2, se completan con las más representativas."""
    sel = lab == g
    c = X[sel].mean(axis=0)[None]
    con = np.where(sel & (ids.destacada != "").values)[0]
    con = con[np.argsort(cdist(X[con], c).ravel())] if len(con) else con
    lista = list(ids.destacada[con][:k])
    if len(lista) < 2:
        cand = np.where(sel & (ids.n_resenas >= min_resenas).values & (ids.destacada == "").values)[0]
        cand = cand[np.argsort(cdist(X[cand], c).ravel())] if len(cand) else cand
        lista += list(ids.nombre[cand][:k - len(lista)])
    return ", ".join(tex(x) for x in lista)


# ------------------------------------------------------------------------------------------------------ lectura y controles
print("Leyendo los modelos de Weka...")
lab = {"ward_3": asig.hierarchical_3.values, "ward_5": asig.hierarchical_5.values, "kmeans_6": asig.kmeans_6.values,
       "em_6": asig.em_6.values, "em_12": asig.em_cv_k12.values}
arboles = {e: arbol(f"{e}_tree", opcional=e != "ward") for e in ENLACES}
de_scipy = []
for e in ENLACES[:-1]:
    lab[f"{e}_5"] = grupos(f"{e}_5", "HierarchicalClusterer")
    if lab[f"{e}_5"] is not None:
        k = len(set(lab[f"{e}_5"]))
        if k != 5:
            avisos.append(f"{e}_5: tiene {k} grupos; numClusters debería ser 5")
        # Estos enlaces están definidos igual en SciPy, así que la partición debe coincidir salvo empates
        Z = linkage(X, e)
        ari = adjusted_rand_score(cortar(Z, k), lab[f"{e}_5"])
        if ari >= 0.95 and arboles[e] is None:
            arboles[e] = Z
            de_scipy.append(e)
        if ari < 0.95:
            avisos.append(f"{e}_5: no coincide con el mismo enlace en SciPy (ARI {ari:.2f}); revisa linkType y dontNormalize = True")

dmin = pdist(X).min()                         # en los cinco enlaces, la primera fusión une las dos cervezas más parecidas
for e, Z in arboles.items():
    if Z is None:
        continue
    if abs(Z[:, 2].min() - dmin) > 0.02 * dmin + 2e-5:
        avisos.append(f"{e}_tree: la primera fusión está a {Z[:, 2].min():.4f} y debería estar a {dmin:.4f}; ¿dontNormalize = True?")
    if lab.get(f"{e}_5") is not None and tamanos_corte(Z, 5) != tamanos(lab[f"{e}_5"]):
        avisos.append(f"{e}_tree y {e}_5 no dan los mismos grupos: {tamanos_corte(Z, 5)} y {tamanos(lab[f'{e}_5'])}")


def suma_manhattan(l):
    return sum(np.abs(X[l == g] - np.median(X[l == g], axis=0)).sum() for g in set(l))


def kmedianas(nombre):
    """Grupos y suma de distancias Manhattan que informa Weka, comprobada con los datos."""
    l = grupos(nombre, "SimpleKMeans")
    if l is None:
        return None, None
    m = re.search(r"Sum of within cluster distances:\s*([\d.Ee+-]+)", weka(nombre, "SimpleKMeans"))
    if m is None:
        avisos.append(f"{nombre}: no es k-medianas; en distanceFunction hay que elegir ManhattanDistance")
        return None, None
    J, propia = float(m.group(1)), suma_manhattan(l)
    if abs(J - propia) > 0.01 * propia:
        avisos.append(f"{nombre}: Weka suma {J:.1f} y con los datos sale {propia:.1f}; ¿dontNormalize = True? No se usa")
        return None, None
    return l, J


kmed = {}
for k in KS:
    l, J = kmedianas(f"kmedians_{k}")
    if l is not None:
        if len(set(l)) != k:
            avisos.append(f"kmedians_{k}: tiene {len(set(l))} grupos en lugar de {k}")
        kmed[k] = {"J": J, "sil": silhouette_score(X, l), "min": min(tamanos(l))}
lab["kmedians"], J_final = kmedianas("kmedians")
k_med = len(set(lab["kmedians"])) if lab["kmedians"] is not None else None
if k_med in kmed and J_final > kmed[k_med]["J"] + 0.01:
    avisos.append(f"kmedians: suma {J_final:.1f}, peor que kmedians_{k_med} ({kmed[k_med]['J']:.1f}); quédate con la menor")

lab["farthestfirst_6"] = grupos("farthestfirst_6", "FarthestFirst")
centros = {}
if lab["farthestfirst_6"] is not None:
    txt = weka("farthestfirst_6", "FarthestFirst")
    for g, vals in re.findall(r"^Cluster (\d+)\s*\n\s+([-\d.Ee ]+)$", txt, flags=re.M):
        d = np.abs(X - np.array([float(v) for v in vals.split()])).max(axis=1)
        centros[int(g)] = int(d.argmin())
        if d.min() > 1e-4:
            avisos.append(f"farthestfirst_6: el centro {g} no coincide con ninguna cerveza del fichero")

lab = {m: l for m, l in lab.items() if l is not None}
sil = {m: silhouette_score(X, l) for m, l in lab.items()}
nuevos = [m for m in lab if m not in ("ward_3", "ward_5", "kmeans_6", "em_6", "em_12")]
if nuevos:
    ids[["nombre", "cervecera"]].assign(**{m: lab[m] for m in nuevos}).to_csv(CSV, index=False, encoding="utf-8-sig")

# -------------------------------------------------------------------------------------------------------- filas para LaTeX
GAP = r"\gap{%s}"
num = lambda v: f"{v:,.0f}".replace(",", "{,}")
lista = lambda l: ", ".join(num(t) for t in tamanos(l))
out = ["% Generado por scripts/metricas_nuevos_metodos.py: no lo edites. Copia cada bloque sobre las filas con huecos de main.tex.",
       "% Lo que sigue entre \\gap{} es un modelo que falta o una valoración tuya.", ""]


def bloque(titulo, filas):
    out.extend([f"% ===== {titulo}", *filas, ""])


mejores = sorted(kmed, key=lambda k: -kmed[k]["sil"])[:2] if len(kmed) == len(KS) else None
bloque("Table tab:k (filas de k-medianas)", [
    rf"    $k$-medians & Elbow of the sum of Manhattan distances & {GAP % 'k'} \\",
    rf"    $k$-medians & Average silhouette (best two) & {', '.join(map(str, mejores)) if mejores else GAP % 'k, k'} \\"])

filas = []
for e in ENLACES[:-1]:
    l = lab.get(f"{e}_5")
    if l is None:
        datos = [GAP % "n, n, n, n, n", GAP % r"\%", GAP % "s"]
    else:
        datos = [lista(l), f"{100 * max(tamanos(l)) / len(X):.0f}", f"{sil[f'{e}_5']:.2f}"]
    filas.append(f"    {e.capitalize()} & {' & '.join(datos)} & {GAP % 'yes/no'} \\\\")
bloque("Table tab:linkage (la fila de Ward no cambia)", filas)

filas = []
for m, nombre in [("kmedians", "$k$-medians"), ("farthestfirst_6", "FarthestFirst")]:
    if m in lab:
        filas.append(f"    {nombre} & {len(set(lab[m]))} & {lista(lab[m])} & {sil[m]:.2f} & "
                     f"{adjusted_rand_score(lab['kmeans_6'], lab[m]):.2f} \\\\")
    else:
        filas.append(f"    {nombre} & {'6' if 'first' in m else GAP % 'k'} & {GAP % 'n, n, n, n, n, n'} & {GAP % 's'} & {GAP % 'x.xx'} \\\\")
bloque("Table tab:partitional (la fila de k-means no cambia)", filas)

k_txt = str(k_med) if k_med else GAP % "k"
orden = [("ward_3", "Ward ($k=3$)"), ("ward_5", "Ward ($k=5$)"), ("complete_5", "Complete ($k=5$)"), ("kmeans_6", "$k$-means ($k=6$)"),
         ("kmedians", f"$k$-medians ($k={k_txt}$)"), ("farthestfirst_6", "FarthestFirst ($k=6$)"), ("em_6", "EM ($k=6$)"), ("em_12", "EM ($k=12$)")]
filas = [rf"    & ($k=3$) & ($k=5$) & ($k=5$) & ($k=6$) & ($k={k_txt}$) & First ($k=6$) & ($k=6$) & ($k=12$) \\", r"    \midrule"]
for i, (a, nombre) in enumerate(orden):
    celdas = [""] * i + ["1"] + [f"{adjusted_rand_score(lab[a], lab[b]):.2f}" if a in lab and b in lab else GAP % "x.xx"
                                 for b, _ in orden[i + 1:]]
    filas.append(f"    {nombre} & {' & '.join(celdas)} \\\\")
bloque("Table tab:ari (segunda línea de la cabecera y todas las filas)", filas)

filas = []
for k in KS:
    if k in kmed:
        red = "--" if k == 2 else f"{100 * (1 - kmed[k]['J'] / kmed[k - 1]['J']):.1f}" if k - 1 in kmed else GAP % r"\%"
        filas.append(f"    {k} & {num(kmed[k]['J'])} & {red} & {kmed[k]['sil']:.3f} & {num(kmed[k]['min'])} \\\\")
    else:
        red = "--" if k == 2 else GAP % r"\%"
        filas.append(f"    {k} & {GAP % 'n'} & {red} & {GAP % 's'} & {GAP % 'n'} \\\\")
bloque("Table tab:kmedians_k", filas)

if "kmedians" in lab:
    l, nom = lab["kmedians"], nombres(lab["kmedians"])
    bloque("Table tab:kmedians (una fila por grupo, numerados como en Weka)", [
        f"    {tex(nom[g])} & {num((l == g).sum())} & {f.abv[l == g].median():.1f} & {raw.review_overall[l == g].median():.2f} & "
        f"{ejemplos(l, g)} \\\\" for g in nom])
if centros:
    l = lab["farthestfirst_6"]
    bloque("Table tab:ff", [
        f"    {g} & {num((l == g).sum())} & {tex(ids.nombre[i])} & {f.abv[i]:.1f} & "
        f"{tex(unir([EN[t] for t in Zp.loc[i].sort_values(ascending=False).index[:2]], f.abv[i]))} \\\\" for g, i in sorted(centros.items())])

texto = []
for e in ENLACES[:-1]:
    if f"{e}_5" in lab:
        t = tamanos(lab[f"{e}_5"])
        texto.append(f"%   {e}: grupo mayor {num(t[0])}, menor {num(t[-1])}")
if "kmedians" in lab:
    texto.append(f"%   k-medians: k = {k_med}, suma {num(J_final)}, ARI con k-means {adjusted_rand_score(lab['kmeans_6'], lab['kmedians']):.2f}, "
                 f"grupo menor {num(min(tamanos(lab['kmedians'])))}")
if centros:
    t = tamanos(lab["farthestfirst_6"])
    texto.append(f"%   FarthestFirst: de {num(t[-1])} a {num(t[0])} cervezas, ARI con k-means "
                 f"{adjusted_rand_score(lab['kmeans_6'], lab['farthestfirst_6']):.2f}")
    texto.append("%   Centros: " + "; ".join(f"{ids.nombre[i]} ({ids.cervecera[i]})" for _, i in sorted(centros.items())))
if texto:
    bloque("Valores para los huecos del texto", texto)
if avisos:
    out[2:2] = ["% REVISA ANTES DE COPIAR:", *[f"%   {a}" for a in avisos], ""]
FILAS.write_text("\n".join(out), encoding="utf-8", newline="\n")

# ---------------------------------------------------------------------------------------------------------------- figuras
SURFACE, INK, INK2, GRID, MUTED, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c3", "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 7,
    "axes.titlesize": 8, "axes.titlelocation": "left", "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
})


def guardar(fig, nombre):
    for c in FIGS:
        for ext in (("pdf",) if c == ROOT / "report" / "figures" else ("pdf", "png")):
            fig.savefig(c / f"{nombre}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {nombre}.pdf")


# 1) Dendrogramas de los cinco enlaces, con el corte en cinco grupos
if all(Z is not None for Z in arboles.values()):
    fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.95))
    for ax, e in zip(axs, ENLACES):
        Z = arboles[e]
        with plt.rc_context({"lines.linewidth": 0.8}):
            dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True, link_color_func=lambda _: BLUE)
        alturas = np.sort(Z[:, 2])[::-1]
        ax.axhline((alturas[3] + alturas[4]) / 2, color=ORANGE, linewidth=0.9)        # corte en cinco grupos
        ax.set_title(e.capitalize())
        ax.grid(axis="x", visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axs[0].set_ylabel("Fusion distance")
    fig.tight_layout(w_pad=0.6)
    guardar(fig, "fig_linkage_dendrograms")

# 2) Mapa de los tres algoritmos particionales: cada columna es el grupo más parecido al de k-means
if "kmedians" in lab and centros:
    pca = PCA(2, random_state=0).fit(X)
    XY = pca.transform(X)
    base = lab["kmeans_6"]
    metodos = [("kmeans_6", "k-means"), ("kmedians", "k-medians"), ("farthestfirst_6", "FarthestFirst")]
    ncol = max(len(set(lab[m])) for m, _ in metodos)
    nom = nombres(base)
    fig, axs = plt.subplots(3, ncol, figsize=(6.9, 3.75), sharex=True, sharey=True, squeeze=False)
    for fila, (m, titulo) in zip(axs, metodos):
        l = lab[m]
        gs = sorted(set(l))
        comunes = np.array([[(np.sum((l == g) & (base == b))) for b in range(6)] for g in gs])
        i, j = linear_sum_assignment(-comunes)           # empareja grupos para que compartan el mayor número de cervezas
        columna = {gs[a]: b for a, b in zip(i, j)}
        libres = iter(c for c in range(ncol) if c not in columna.values())
        for g in gs:
            columna.setdefault(g, next(libres, None))
        por_col = {c: g for g, c in columna.items()}
        for c, ax in enumerate(fila):
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-5, 0, 5])
            ax.set_ylim(XY[:, 1].min() - 0.6, XY[:, 1].max() + 2.9)      # hueco arriba para el recuento
            if c not in por_col:
                ax.set_visible(False)
                continue
            sel = l == por_col[c]
            centro = (XY[centros[por_col[c]]] if m == "farthestfirst_6" else
                      pca.transform((np.median if m == "kmedians" else np.mean)(X[sel], axis=0)[None])[0])
            ax.scatter(*XY[~sel].T, s=1.2, color=MUTED, linewidth=0, rasterized=True)
            ax.scatter(*XY[sel].T, s=1.8, color=BLUE, linewidth=0, rasterized=True, zorder=3)
            ax.scatter(*centro, s=22, color=INK, edgecolor=SURFACE, linewidth=0.9, zorder=5)
            comun = f" ({100 * (base[sel] == c).mean():.0f}%)" if m != "kmeans_6" and c in nom else ""
            ax.text(0.03, 0.97, f"n = {sel.sum():,}{comun}", transform=ax.transAxes, va="top", fontsize=6.5, color=INK2, zorder=6)
        fila[0].set_ylabel(f"{titulo}\nPC2")
    for c in range(ncol):
        axs[0, c].set_title("\n".join(textwrap.wrap(nom[c], 15)) if c in nom else "Extra cluster", fontsize=7)
        axs[-1, c].set_xlabel("PC1")
    fig.tight_layout(w_pad=0.3, h_pad=0.4)
    guardar(fig, "fig_partitional_maps")

# ---------------------------------------------------------------------------------------------------------------- resumen
print(f"Filas para LaTeX: {FILAS}\n")
if nuevos:
    print(pd.DataFrame([{"modelo": m, "k": len(set(lab[m])), "tamaños": ", ".join(map(str, tamanos(lab[m]))), "silueta": round(sil[m], 3),
                         "ARI con k-means": round(adjusted_rand_score(lab["kmeans_6"], lab[m]), 2) + 0.0} for m in nuevos]).to_string(index=False))
if de_scipy:
    print("\nDendrogramas dibujados con SciPy, con los mismos grupos que Weka:", ", ".join(de_scipy))
if faltan:
    print("\nFaltan estos modelos en", args.modelos, ":\n  " + ", ".join(faltan))
print("\n" + ("REVISA:\n  - " + "\n  - ".join(avisos) if avisos else
              "Sin avisos: los modelos encontrados son coherentes con los datos." if nuevos else "Todavía no hay ningún modelo nuevo."))
