# PA3 · Mapa de cervezas por perfil de sabor

Dataset: **Beer Profile and Ratings** (Kaggle). 3.197 cervezas comerciales de 934 cerveceras y 111 estilos,
con datos de BeerAdvocate. Sin valores ausentes declarados.

Pregunta: *¿se pueden agrupar las cervezas por cómo saben, sin usar ninguna etiqueta?*

## Ficheros

| Fichero | Contenido |
|---|---|
| `data/raw/` | Descarga de Kaggle sin tocar (CSV, diccionario de descriptores, listas de nombres) |
| `data/interim/cervezas_filtradas.csv` | Las 2.721 cervezas que pasan el filtro, con sus descriptores |
| `data/processed/` | Matriz del clustering (`X_clustering.csv`), nombres (`ids.csv`) y criterios para elegir k |
| `data/cervezas_destacadas.csv` | 33 cervezas conocidas para señalar en el mapa (incluye 4 españolas) |
| `weka/cervezas_features.arff` | Las 11 variables del clustering para Weka |
| `weka/results/` | Modelos, salidas y asignaciones de Weka |
| `scripts/` | Métricas, tablas y figuras compactas del informe |
| `figs/report/` | Figuras de los cuadernos y del informe |

## Cuadernos (`notebooks/`, kernel Python 3.15; ejecutar en orden)

| Cuaderno | Sección del informe | Genera |
|---|---|---|
| `01_dataset.ipynb` | Data and preprocessing → Dataset | figuras de solapamiento del diccionario y reseñas |
| `02_variable_selection_filtering.ipynb` | → Variable selection and filtering | `data/interim/cervezas_filtradas.csv` |
| `03_transformations.ipynb` | → Transformations | `data/processed/X_clustering.csv`, `ids.csv`, `weka/cervezas_features.arff` (sin etiquetas) |
| `04_distance_measure.ipynb` | Methodology → Distance measure | comparación Minkowski / Aitchison / Mahalanobis |
| `05_number_of_clusters.ipynb` | Methodology → Choosing the number of clusters | dendrograma y scree plot (Ward), codo de J, silueta, separación, EM con CV y BIC, estabilidad; k = 6 (5 igual de defendible) |
| `06_real_beer_examples.ipynb` | Results / Discussion | grupos de cada modelo de Weka nombrados por su centroide y con cervezas reales, mapa de sabores, vecinos más cercanos, probabilidades del EM, plantilla de validación con expertos |
| `07_k_medians_number_of_clusters.ipynb` | Methodology → Number of clusters (*k*-medianas) | codo, silueta, separación, tamaños y estabilidad; propone k = 6 (5 defendible); filas de las tablas `tab:k` y `tab:kmedians_k` |
| `08_correlations_and_robustness.ipynb` | Discussion → qué perfiles son robustos | correlaciones totales y parciales, contraste con datos simulados de igual correlación, `fig_correlations_robustness` |
| `09_variables_and_core_beers.ipynb` | Discussion → qué aporta cada variable; anexo C | varianza explicada por variable y método, *k*-means sin cada variable (300 inicios), `fig_variable_contribution`, `fig_core_border_beers` |

El informe (LaTeX) y la presentación no están en el repositorio. Los cuadernos 08 y 09 y los scripts que preparan figuras y
tablas para el informe las guardan en `report/`, una carpeta local que git ignora y que se crea sola si no existe. Las tablas
de los anexos B–E se generan con `python scripts/tablas_anexo.py` a partir de los resultados de Weka y de las tablas que
guarda el cuaderno 05 en `data/processed/k_seleccion_*.csv`.

Resultados de Weka en `weka/results/`: modelos (`.model`), salidas de texto, `asignaciones_weka.csv` (grupo de cada
cerveza en cada modelo, extraído con `AddCluster`) y `em_cv_k12_probabilidades.csv` (filtro `ClusterMembership`).

Enlaces single, complete, average y centroid, k-medianas y FarthestFirst: guarda los modelos en `weka/results/` con los
nombres que indica la cabecera de `scripts/metricas_nuevos_metodos.py` y ejecuta `py -3.15 scripts/metricas_nuevos_metodos.py`.
Calcula siluetas y ARI, dibuja `fig_linkage_dendrograms` y `fig_partitional_maps`, y escribe en
`report/filas_nuevos_metodos.tex` las filas para las tablas del informe. Avisa si un modelo no cuadra con los datos.

Figuras del informe (PDF y PNG, en inglés) en `figs/report/`.

## Cómo está construido el perfil de sabor

Las 11 variables (Astringency, Body, Alcohol, Bitter, Sweet, Sour, Salty, Fruits, Hoppy, Spices, Malty) son
**recuentos de palabras** de un diccionario (`Beer Descriptors Simplified.xlsx`) en el texto de hasta 25 reseñas por
cerveza. Miden la percepción de los usuarios, no la química.

## Decisiones

- **Min/Max IBU fuera:** son idénticos dentro de cada uno de los 111 estilos (el rango oficial del estilo).
  Usarlos metería el estilo en el clustering de forma indirecta.
- **Salty fuera:** 59 % de ceros, mediana 0.
- **ABV = 0 → ausente** (12 cervezas: lagers ámbar, milds, weizens). Los ABV extremos son reales
  (Schorschbock 57 %, Utopias 28 %): se usa log(ABV).
- **Perfil en proporciones / log-cocientes (CLR)**, no en recuentos: la suma de descriptores depende de cuánto
  texto había (ρ = 0,26 con el nº de reseñas). Se suma 1 a los recuentos antes del logaritmo.
- **Filtro:** ≥ 10 reseñas, ABV conocido y ≥ 50 descriptores → **2.721 cervezas incluidas**.
- **Nombres:** 104 traían la cervecera pegada; corregidos en `nombre`.

## Clustering (Weka 3.9.6)

- **Variables:** CLR de los 10 descriptores + log(ABV), estandarizadas. Ni el estilo ni las valoraciones intervienen en los
  modelos ni en su evaluación.
- **Modelos:** jerárquico (Ward con k = 3 y 5; single, complete, average y centroid con k = 5), *k*-means, *k*-medianas y
  FarthestFirst (k = 6), y EM (k = 6, y 12 por validación cruzada).
- **En Weka:** distancia euclídea (Manhattan en *k*-medianas) con **dontNormalize = True**, porque los datos ya están
  estandarizados. *k*-means: inicialización k-means++, `seed = 10`.
- **Perfiles de *k*-means (k = 6):** ácidas y afrutadas (188), con cuerpo y maltosas (464), especiadas y afrutadas (390),
  lupuladas y amargas (455), alcohólicas y dulces (591) y ligeras (633).
- **Estabilidad:** ARI bootstrap 0,85. Siluetas bajas (≈ 0,18): los sabores forman un continuo, no grupos naturales.
- **Acuerdo con *k*-means (ARI):** *k*-medianas 0,78; EM con k = 6, 0,72; Ward con k = 5, 0,49.
- **Sorpresa explicable:** Corona cae con las lupuladas porque sus reseñas mencionan lima y limón, que cuentan como ácido y
  afrutado.

## Avisos para la interpretación

- **Diccionarios solapados:** Bitter y Hoppy comparten el 58 % de sus palabras (variedades de lúpulo);
  Sweet-Fruity el 40 % y Sour-Fruity el 36 %. Parte de sus correlaciones (Sour-Fruits ρ ≈ 0,85; Bitter-Hoppy ≈ 0,7)
  es un artefacto del diccionario. Valorar fusionar Bitter+Hoppy o dar menos peso a ese par.
- **Muestra equilibrada por estilo** (máx. ~45 cervezas por estilo, las más reseñadas): el tamaño de los grupos
  refleja el muestreo, no el mercado.
- Las valoraciones (`review_*`) no entran en el clustering; sirven para interpretar.
