# Big Data : stockage et chargement adaptatifs de Fashion-MNIST
 
Étude comparative de quatre façons de **stocker** et de **charger** le même jeu de données (Fashion-MNIST, 60 000 images d'entraînement) : **CSV**, **Parquet**, **Binary (shards)** et **Memory Mapping (Mmap)**.
 
> **Question de recherche :** quelle méthode de stockage et de chargement est la plus performante pour Fashion-MNIST, et pourquoi ?
 
**Réponse en une phrase :** **Mmap** offre le meilleur compromis global (démarrage de quelques millisecondes, mémoire indépendante de la taille du dataset, lecture d'une époque aussi rapide que le CSV une fois les pages chargées). CSV et Parquet servent chaque batch plus vite une fois chargés, mais coûtent cher au démarrage et en RAM. Le Binary en shards n'est performant que s'il est lu intelligemment. Détails dans la [section Résultats](#4-résultats-et-conclusion).
 
---
 
## Sommaire
 
1. [Contexte et données](#1-contexte-et-données)
2. [Organisation du travail et contributions](#2-organisation-du-travail-et-contributions)
3. [Les trois parties du projet](#3-les-trois-parties-du-projet)
4. [Résultats et conclusion](#4-résultats-et-conclusion)
5. [Limites des expérimentations](#5-limites-des-expérimentations)
6. [Structure du dépôt](#6-structure-du-dépôt)
7. [Installation et reproduction](#7-installation-et-reproduction)
 
---
 
## 1. Contexte et données
 
| Élément | Valeur |
|---|---|
| Jeu de données | Fashion-MNIST (téléchargé avec Keras) |
| Images d'entraînement | 60 000 |
| Taille d'une image | 28 × 28 pixels, valeurs entières de 0 à 255 (`uint8`) |
| Labels | 1 par image, 10 classes de vêtements (`uint8`) |
| Valeurs manquantes | aucune |
 
Les quatre représentations contiennent **exactement les mêmes données** (vérifié par comparaison avec les tableaux d'origine, voir parties 1, 2 et 3).
 
| Format | Emplacement | Description |
|---|---|---|
| CSV | `data/canonical/fashion_mnist.csv` | une ligne par image : colonnes `pixel_0` à `pixel_783`, puis `label` |
| Parquet | `data/parquet/` | conversion du CSV avec PySpark (4 fichiers) |
| Binary | `data/binary_shard/` | 10 shards de 6 000 images (`train_images_XXX.bin`, `train_labels_XXX.bin`) et un `manifest.json` |
| Mmap | `data/mmap/` | `x_train.npy` et `y_train.npy`, ouverts avec `mmap_mode="r"` |
 
> **Unités.** La partie 1 exprime les tailles en Mo (10⁶ octets) ; la partie 3 en Mio (2²⁰ octets). Exemple : le CSV pèse 133,0 Mo, soit 126,9 Mio.
 
---
 
## 2. Organisation du travail et contributions
 
| Partie | Responsable | Contenu |
|---|---|---|
| **1. Préparation et stockage** | _[à compléter]_ | téléchargement et exploration du dataset, CSV canonique, conversion CSV → Parquet avec PySpark, vérification |
| **2. Représentations et loaders** | _[à compléter]_ | Binary shards, Mmap, les 4 loaders, tests des loaders, premier benchmark |
| **3. Benchmark global, analyse et visualisation** | **Fatima Labreche** ([@LabrecheFatima](https://github.com/LabrecheFatima)) | expérimentation commune aux 4 loaders, graphiques, interprétation, limites, conclusion et recommandations |
 
---
 
## 3. Les trois parties du projet
 
### Partie 1 : préparation des données
 
**Notebook :** `notebooks/bigdataproject.ipynb` · **Scripts :** `download_dataset.py`, `inspect_dataset.py`, `create_canonical.py`, `spark_parquet.py`, `check_parquet.py`
 
1. **Téléchargement** avec Keras, sauvegarde en `data/raw/*.npy` (train et test).
2. **Exploration** : formes `(60000, 28, 28)` et `(60000,)`, types `uint8`, pixels entre 0 et 255, aucune valeur manquante, 10 classes.
3. **Dataset canonique** : images aplaties dans `fashion_mnist.csv` (60 000 lignes, 785 colonnes), source unique de toutes les conversions. Le fichier est versionné avec **Git LFS** (voir `.gitattributes`).
4. **Conversion CSV → Parquet avec PySpark** (Spark 3.5.3, mode local `local[*]`, 3 essais).
5. **Vérification** : les données Parquet sont identiques au CSV et aux `.npy` d'origine (pixels et labels).
 
| Résultat | Valeur |
|---|---|
| Taille du CSV | 133,0 Mo |
| Taille du Parquet | 40,6 Mo (4 fichiers) |
| Temps de conversion (médiane de 3 essais) | 28,1 s (min 25,3 s, max 38,7 s) |
| Données identiques au CSV et aux `.npy` | oui |
 
### Partie 2 : Binary, Mmap, loaders et tests
 
**Notebooks :** `notebooks/partie2_binary_mmap.ipynb`, `notebooks/Loaders/` (un notebook par loader), `notebooks/Test_Loaders/` · **Scripts :** `check_interfaces.py`, `benchmark_loaders.py`, `analyze_results.py`
 
1. **Binary shards** : les 60 000 images sont découpées en 10 shards de 6 000 images (un fichier d'images et un fichier de labels par shard). Un `manifest.json` décrit le dataset et chaque shard. Conversion en 0,145 s.
2. **Mmap** : copie des `.npy` dans `data/mmap/` (0,070 s), ouverts ensuite avec `np.load(..., mmap_mode="r")`.
3. **Validation** : chaque shard et les fichiers Mmap sont identiques aux données d'origine.
4. **Quatre loaders** avec la même interface `load_batch(indices) -> (images[n, 28, 28], labels[n])` :
 
| Loader | Principe |
|---|---|
| `CSVLoader` | lit le CSV avec pandas, garde les images en mémoire sous forme de tableau NumPy |
| `ParquetLoader` | lit le Parquet avec pandas et PyArrow, convertit en `uint8` et libère le DataFrame |
| `BinaryLoader` | retrouve le shard d'une image, relit le shard et en extrait l'image |
| `MmapLoader` | associe les fichiers `.npy` à la mémoire, copie seulement les images demandées |
 
5. **Tests des loaders** : mêmes indices pour tous, vérification des formes `(n, 28, 28)` et `(n,)`, des types, de la correspondance image–label et de l'identité avec les données d'origine (`check_interfaces.py`).
6. **Premier benchmark** : 3 runs, médiane et min–max (`results/run1.csv` à `run3.csv`, `summary_median.csv`, `summary_range.csv`).
 
### Partie 3 : benchmark global, analyse et visualisation
 
**Notebook :** `notebooks/partie3_benchmark_analyse.ipynb` · **Résultats :** `results/partie3/`
 
Le notebook est **autonome** : il contient les loaders, valide leurs résultats, lance les mesures, produit les graphiques et rédige l'interprétation et la conclusion.
 
- **Cinq variantes comparées :** CSV, Parquet, Binary naïf (celui de la partie 2), **Binary ciblé** (variante ajoutée dans la partie 3 : lit seulement les octets des images demandées au lieu de relire le shard entier) et Mmap.
- **Protocole :** un processus Python séparé par mesure (RAM non faussée), cache à chaud (fichiers préchauffés), mêmes indices et même graine pour tous, ordre des loaders mélangé à chaque run, 5 runs (médiane et min–max), 30 mesures par taille de batch.
- **Critères mesurés :**
 
| Critère | Mesure |
|---|---|
| Temps de chargement | temps de construction du loader |
| Mémoire RAM | RSS après démarrage, pic au démarrage, RSS après une époque complète |
| Taille des fichiers | taille sur disque de chaque format |
| Temps de lecture par batch | 32, **100**, 256 et 1 024 images, aléatoires et séquentielles |
| Époque complète | 60 000 images lues par batchs aléatoires de 256 |
| Scalabilité | dataset répété ×1, ×2, ×5, ×10 (jusqu'à 600 000 images) |
 
---
 
## 4. Résultats et conclusion
 
Machine : Windows 11, 16 Go de RAM (15,7 Go utilisables), SSD NVMe 512 Go, 4 cœurs physiques (8 logiques). Valeurs : médiane de 5 runs.
 
### 4.1 Résultats principaux (60 000 images)
 
| Méthode | Taille (Mio) | Démarrage | RAM après démarrage (Mio) | Pic de RAM (Mio) | Batch de 100 images aléatoires | Époque complète |
|---|---:|---:|---:|---:|---:|---:|
| CSV | 126,9 | 8,96 s | 162,5 | 207 | 0,033 ms | 0,019 s |
| Parquet | 38,7 | 1,68 s | 65,1 | 661 | 0,083 ms | 0,044 s |
| Binary naïf | 44,9 | < 1 ms | ≈ 0 | ≈ 0 | 93,6 ms | 13,5 s |
| Binary ciblé | 44,9 | 1 ms | ≈ 0 | ≈ 0 | 19,3 ms | 4,26 s |
| **Mmap** | 44,9 | 3 ms | 0,04 | 0,04 | 0,32 ms | 0,019 s |
 
![Taille des fichiers](results/partie3/figures/fig1_taille_fichiers.png)
 
![Lecture d'un batch de 100 images](results/partie3/figures/fig3_batch_100.png)
 
### 4.2 Scalabilité (×1 à ×10)
 
| Méthode | Pic de RAM de ×1 à ×10 | Démarrage de ×1 à ×10 | Constat |
|---|---|---|---|
| CSV | 208 → 2 018 Mio | 5,9 s → 95 s | croissance proportionnelle de la RAM ; temps irrégulier |
| Parquet | 676 → 6 451 Mio | 1,0 s → 10 s | pic ≈ 15 fois les données (≈ 40 % de la RAM utilisable à ×10) |
| Binary (naïf et ciblé) | ≈ 0 | quelques ms | temps par batch aléatoire en hausse (plus de shards touchés) |
| Mmap | < 0,05 Mio | quelques ms | temps par batch de l'ordre de la milliseconde, stable |
 
![Scalabilité](results/partie3/figures/fig6_scalabilite.png)
 
### 4.3 Interprétation
 
- **CSV** : le texte doit être analysé champ par champ (47 millions de valeurs) et le fichier fait 2,8 fois la taille des données. Très lent au démarrage, mais très rapide ensuite, car tout est en mémoire.
- **Parquet** : très compact (colonnes compressées), mais il faut décompresser et reconstruire les images ligne par ligne ; les pixels sont stockés en entiers 32 bits, d'où un pic de RAM d'environ 15 fois les données.
- **Binary naïf** : bon format, mauvaise lecture : chaque shard touché est relu en entier à chaque batch (forte amplification de lecture).
- **Binary ciblé** : en ne lisant que les octets utiles, le temps par batch est divisé par 5. La lenteur du Binary venait donc surtout de la manière de le lire, pas du format.
- **Mmap** : rien n'est chargé au démarrage ; le système apporte les pages à la demande. Le batch aléatoire est environ 10 fois plus lent que le CSV en mémoire (0,32 ms contre 0,033 ms), mais le démarrage est quasi instantané et la mémoire ne dépend pas de la taille du dataset.
 
| Méthode | Avantages | Inconvénients | Cas d'usage |
|---|---|---|---|
| CSV | lisible partout ; batch le plus rapide une fois chargé | volumineux, démarrage lent, tout en RAM | échange de petits jeux de données |
| Parquet | le plus compact ; typé ; écosystème Spark | pic de RAM élevé ; tout en RAM | stockage et analyse (Spark) |
| Binary (shards) | taille minimale ; se découpe et se distribue | loader à écrire avec soin | gros datasets distribués, lecture séquentielle de shards |
| Mmap | démarrage immédiat ; RAM maîtrisée ; accès direct | fichier local ; dépend du cache du système | entraînement avec mélange ; dataset plus grand que la RAM |
 
### 4.4 Conclusion et recommandations
 
| Situation | Recommandation |
|---|---|
| Entraînement répété sur un dataset local | **Mmap** |
| Dataset plus petit que la RAM, peu de contraintes | **Parquet** ou Mmap ; CSV seulement pour l'échange |
| Dataset volumineux, distribué ou sur stockage réseau | **Binary en shards**, lus en entier et séquentiellement, avec mélange au niveau des shards |
| Stockage, analyse et traitements Big Data (Spark) | **Parquet** |
 
**Leçon principale :** le choix du format compte moins que la manière de le lire. Un format est performant quand son mode d'accès correspond à l'usage : accès aléatoire par image pour l'entraînement, balayage de colonnes pour l'analytique.
 
---
 
## 5. Limites des expérimentations
 
1. **Dataset petit devant la RAM** : même à ×10 (≈ 450 Mio), tout tient en mémoire. L'avantage de Mmap sur un dataset *plus grand que la RAM* est extrapolé, pas observé.
2. **Mesures à chaud sur SSD NVMe** : on mesure le coût logiciel, pas la vitesse du disque. La lecture à froid (cache vidé) n'a pas été mesurée.
3. **Mémoire sous Windows** : on mesure le RSS ; la mémoire partagée n'est pas exposée, donc la « RAM privée » est égale à la RAM totale. Les 46,5 Mio de Mmap après une époque sont des pages du fichier, récupérables par le système.
4. **Variabilité** : machine non isolée, mesures qui varient d'une série à l'autre (jusqu'à un facteur 2 environ, plus pour le CSV). Les conclusions reposent sur des écarts de ×10 à ×1 000 ; les écarts inférieurs à ×2 ne sont pas interprétables.
5. **Scalabilité simulée** : les jeux ×2 à ×10 répètent les mêmes images (3 runs par échelle) ; le démarrage du CSV à ×5 et ×10 est irrégulier, sans cause identifiée.
6. **Époque de Mmap mesurée à chaud** : la première époque est plus lente (de l'ordre de 0,1 s d'après une estimation).
7. **On compare des formats et leurs loaders** : le Binary ciblé est une variante écrite pour cette étude, non optimisée ; d'autres implémentations changeraient les résultats.
8. **Un seul fil d'exécution, pas d'entraînement** : ni lecture parallèle ni `DataLoader`, et le coût de conversion des formats n'est pas compté.
 
Le détail et les chiffres exacts figurent dans la section 10 du notebook de la partie 3.
 
---
 
## 6. Structure du dépôt
 
```text
bigdata-adaptive-data/
├── data/
│   ├── raw/                  # x_train.npy, y_train.npy, x_test.npy, y_test.npy
│   ├── canonical/            # fashion_mnist.csv (Git LFS)
│   ├── parquet/              # fichiers Parquet (conversion PySpark)
│   ├── binary_shard/         # 10 shards .bin + manifest.json
│   └── mmap/                 # x_train.npy, y_train.npy
├── notebooks/
│   ├── bigdataproject.ipynb          # Partie 1 : préparation des données
│   ├── partie2_binary_mmap.ipynb     # Partie 2 : Binary shards et Mmap
│   ├── partie3_benchmark_analyse.ipynb  # Partie 3 : benchmark, analyse, conclusion
│   ├── Loaders/                      # CSV_Loader, Parquet_Loader, Binary_Loader, Mmap_Loader
│   └── Test_Loaders/                 # tests des loaders
├── scripts/
│   ├── download_dataset.py   # téléchargement (Keras) -> data/raw
│   ├── inspect_dataset.py    # dimensions, types, tailles des .npy
│   ├── create_canonical.py   # CSV canonique
│   ├── spark_parquet.py      # conversion CSV -> Parquet (PySpark)
│   ├── check_parquet.py      # vérifie CSV == Parquet
│   ├── check_interfaces.py   # compare l'interface et les valeurs des loaders
│   ├── benchmark_loaders.py  # premier benchmark (partie 2)
│   └── analyze_results.py    # médiane, min-max et graphiques du premier benchmark
├── results/
│   ├── run1.csv, run2.csv, run3.csv, summary_median.csv, summary_range.csv   # partie 2
│   └── partie3/
│       ├── runs_benchmark.csv        # 5 runs du benchmark principal
│       ├── runs_scalabilite.csv      # runs de scalabilité (×1 à ×10)
│       └── figures/                  # fig1 à fig6 (PNG)
├── .gitattributes            # Git LFS
├── .gitignore
└── README.md
```
 
---
 
## 7. Installation et reproduction
 
**Prérequis :** Python 3.13 (testé), Java (pour PySpark), Git et Git LFS.
 
```bash
git clone https://github.com/lynaboumahdi/bigdata-adaptive-data.git
cd bigdata-adaptive-data
git lfs pull                      # récupère le CSV canonique versionné avec Git LFS
 
pip install numpy pandas "pyarrow<26" psutil matplotlib pyspark tensorflow jupyter
```
 
`tensorflow` ne sert qu'au téléchargement du dataset (`download_dataset.py`) ; `pyspark` à la conversion en Parquet.
 
**Ordre d'exécution :**
 
| Étape | Commande ou notebook | Produit |
|---|---|---|
| 1. Télécharger | `python scripts/download_dataset.py` | `data/raw/*.npy` |
| 2. Explorer | `python scripts/inspect_dataset.py` | dimensions, types, tailles |
| 3. CSV canonique | `python scripts/create_canonical.py` | `data/canonical/fashion_mnist.csv` |
| 4. Parquet | `python scripts/spark_parquet.py` | `data/parquet/` |
| 5. Vérifier | `python scripts/check_parquet.py` | CSV et Parquet identiques |
| 6. Binary et Mmap | `notebooks/partie2_binary_mmap.ipynb` | `data/binary_shard/`, `data/mmap/` |
| 7. Benchmark global | `notebooks/partie3_benchmark_analyse.ipynb` (*Run All*) | `results/partie3/` |
 
Le notebook de la partie 3 doit être lancé depuis le dépôt (il retrouve la racine du projet tout seul). Il dure environ 25 à 30 minutes en mode complet (`QUICK = False`), dont la majorité pour la scalabilité (il génère puis supprime des jeux ×2, ×5 et ×10 ; prévoir environ 6 Go d'espace disque libre). `QUICK = True` donne une version réduite pour tester.
 
> Les valeurs de ce README proviennent de l'exécution de référence du notebook de la partie 3. Elles varieront légèrement si le benchmark est relancé (voir les limites).
 
