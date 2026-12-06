# PA3 · Mapa de cervezas por perfil de sabor

Dataset: **Beer Profile and Ratings** (Kaggle). 3.197 cervezas comerciales de 934 cerveceras y 111 estilos,
con datos de BeerAdvocate. Sin valores ausentes declarados.

Pregunta: *¿las cervezas se agrupan por cómo saben, y esos grupos coinciden con su estilo?*

## Ficheros

| Fichero | Contenido |
|---|---|
| `data/raw/` | Descarga de Kaggle sin tocar (CSV, diccionario de descriptores, listas de nombres) |
| `data/estilos_familias.csv` | 111 estilos → 10 familias (etiqueta externa; editable) |
| `data/cervezas_destacadas.csv` | 33 cervezas conocidas para señalar en el mapa (incluye 4 españolas) |
| `data/cervezas_limpio.csv` | Tabla preparada (ver columnas abajo) |
| `scripts/preparar.py` | Genera la tabla preparada: `python scripts/preparar.py` |

## Cuadernos (`notebooks/`, kernel Python 3.15; ejecutar en orden)

| Cuaderno | Sección del informe | Genera |
|---|---|---|
| `01_dataset.ipynb` | Data and preprocessing → Dataset | figuras de solapamiento del diccionario y reseñas |
| `02_variable_selection_filtering.ipynb` | → Variable selection and filtering | `data/interim/cervezas_filtradas.csv` |
| `03_transformations.ipynb` | → Transformations | `data/processed/X_clustering.csv`, `ids.csv`, `weka/cervezas_features.arff` (sin etiquetas) |
| `04_distance_measure.ipynb` | Methodology → Distance measure | comparación Minkowski / Aitchison / Mahalanobis |
| `05_number_of_clusters.ipynb` | Methodology → Choosing the number of clusters | dendrograma y scree plot (Ward), codo de J, silueta, separación, EM con CV y BIC, estabilidad; k = 6 (5 igual de defendible) |
| `06_real_beer_examples.ipynb` | Results / Discussion | grupos de cada modelo de Weka nombrados por su centroide y con cervezas reales, mapa de sabores, vecinos más cercanos, probabilidades del EM, plantilla de validación con expertos |

Resultados de Weka en `weka/results/`: modelos (`.model`), salidas de texto, `asignaciones_weka.csv` (grupo de cada
cerveza en cada modelo, extraído con `AddCluster`) y `em_cv_k12_probabilidades.csv` (filtro `ClusterMembership`).

Figuras para Overleaf (PDF y PNG, en inglés) en `figs/report/`.

## Cómo está construido el perfil de sabor

Las 11 variables (Astringency, Body, Alcohol, Bitter, Sweet, Sour, Salty, Fruits, Hoppy, Spices, Malty) son
**recuentos de palabras** de un diccionario (`Beer Descriptors Simplified.xlsx`) en el texto de hasta 25 reseñas por
cerveza. Miden la percepción de los usuarios, no la química.

## Decisiones

- **Min/Max IBU fuera:** son idénticos dentro de cada uno de los 111 estilos (el rango oficial del estilo).
  Usarlos metería el estilo en el clustering e inflaría el acuerdo con él.
- **Salty fuera:** 59 % de ceros, mediana 0.
- **ABV = 0 → ausente** (12 cervezas: lagers ámbar, milds, weizens). Los ABV extremos son reales
  (Schorschbock 57 %, Utopias 28 %): se usa log(ABV).
- **Perfil en proporciones / log-cocientes (CLR)**, no en recuentos: la suma de descriptores depende de cuánto
  texto había (ρ = 0,26 con el nº de reseñas). Columnas `p_*` (proporciones) y `clr_*` (log-cocientes, +1 a los recuentos).
- **Filtro:** ≥ 10 reseñas, ABV conocido y ≥ 50 descriptores → **2.721 cervezas incluidas** (columna `incluida`).
- **Nombres:** 104 traían la cervecera pegada; corregidos en `nombre`.

## Clustering (`scripts/clustering.py`)

`python scripts/clustering.py seleccion` (métricas k = 2..12 → `data/seleccion_k.csv`) y
`python scripts/clustering.py final 6` (grupos → `data/cervezas_grupos.csv`, figuras en `figs/`).

- **Variables:** CLR de los 10 descriptores + log(ABV), estandarizadas. Estilo, familia y valoraciones quedan fuera.
- **k = 6 con k-means:** estabilidad bootstrap 0,85; sin grupos diminutos (a partir de k = 7 se separa uno de 22);
  el BIC (cov. completa) es casi plano entre 6 y 8 (mínimo en 8). Siluetas bajas (≈ 0,18): los sabores forman un continuo.
- **Robustez:** fusionar Bitter+Hoppy cambia poco los grupos (ARI 0,86). Ward y la mezcla gaussiana coinciden solo en
  parte con k-means (ARI 0,36-0,44), coherente con la estructura débil.
- **Acuerdo con el estilo sin haberlo usado:** NMI con la familia 0,39 (azar ≈ 0,004); con el estilo, 0,36.
- **Grupos:** ácidas y afrutadas (191), afrutadas y especiadas (406), lupuladas y amargas (453), maltosas y ligeras (655),
  con cuerpo y tostadas (448), fuertes y dulces (568).
- **Valoraciones:** el grupo "maltosas y ligeras" (lagers de gran consumo) es el peor valorado (3,67 frente a 3,84-3,94).
- **Sorpresas explicables:** Corona cae con las lupuladas por la lima (lime, lemon, citrus cuentan como ácido y afrutado);
  96 de 400 lagers pálidas también, porque "grassy", "herbal" y "floral" cuentan como lupulado ("skunky" no está en el diccionario).

## Weka (`scripts/exportar_weka.py`)

- `weka/cervezas_clustering.arff`: las 11 variables del clustering ya estandarizadas + `familia` (último atributo,
  nominal, sin tildes). `weka/cervezas_ids.csv`: mismo orden de filas con nombre, estilo y el grupo de Python.
- SimpleKMeans: numClusters = 6, initializationMethod = k-means++, seed = 10, y en distanceFunction
  (EuclideanDistance) **dontNormalize = True**. Cluster mode: *Classes to clusters evaluation* con `familia`.
- Comprobado con Weka 3.9.6: grupos de 188/464/390/455/591/633; ARI con Python 0,95; NMI con la familia 0,39 (igual).
- El "53 % incorrectly clustered" de Weka no es una tasa de error: asigna una sola familia a cada grupo
  y hay 10 familias para 6 grupos.

## Avisos para la interpretación

- **Diccionarios solapados:** Bitter y Hoppy comparten el 58 % de sus palabras (variedades de lúpulo);
  Sweet-Fruity el 40 % y Sour-Fruity el 36 %. Parte de sus correlaciones (Sour-Fruits ρ ≈ 0,85; Bitter-Hoppy ≈ 0,7)
  es un artefacto del diccionario. Valorar fusionar Bitter+Hoppy o dar menos peso a ese par.
- **Muestra equilibrada por estilo** (máx. ~45 cervezas por estilo, las más reseñadas): el tamaño de los grupos
  refleja el muestreo, no el mercado.
- Las valoraciones (`review_*`) no entran en el clustering; sirven para interpretar.
