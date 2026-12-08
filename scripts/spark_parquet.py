"""Conversion CSV -> Parquet avec PySpark (mode local), avec mesure du temps.

Usage (depuis la racine du projet) :
    python scripts/spark_parquet.py
    python scripts/spark_parquet.py --csv CHEMIN.csv --output DOSSIER --essais 5
"""
import argparse
import os
import shutil
import statistics
import time
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=str(ROOT / "data" / "canonical" / "fashion_mnist.csv"))
parser.add_argument("--output", default=str(ROOT / "data" / "parquet"))
parser.add_argument("--essais", type=int, default=3)
args = parser.parse_args()

csv_path = Path(args.csv).expanduser().resolve()
parquet_dir = Path(args.output).expanduser().resolve()

if not csv_path.exists():
    raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

# Une seule session Spark pour tous les essais (le démarrage n'est pas compté)
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("FashionMNIST")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)
print("Version de Spark :", spark.version)
print("CSV    :", csv_path)
print("Sortie :", parquet_dir)

resultats = []
for essai in range(1, args.essais + 1):
    # Repartir d'un dossier vide à chaque essai (évite les doublons)
    shutil.rmtree(parquet_dir, ignore_errors=True)

    t0 = time.perf_counter()
    df = spark.read.csv(csv_path.as_uri(), header=True, inferSchema=True)
    t_lecture = time.perf_counter()
    df.write.mode("overwrite").parquet(parquet_dir.as_uri())
    t_fin = time.perf_counter()

    resultats.append((t_lecture - t0, t_fin - t_lecture, t_fin - t0))
    print(f"Essai {essai} : lecture {resultats[-1][0]:5.1f} s | "
          f"écriture {resultats[-1][1]:5.1f} s | total {resultats[-1][2]:5.1f} s")

# Contrôles (hors chronomètre)
print("\nNombre de lignes     :", df.count())
print("Nombre de colonnes   :", len(df.columns))
print("Nombre de partitions :", df.rdd.getNumPartitions())
spark.stop()

totaux = [r[2] for r in resultats]
print("\n--- Temps de conversion total ---")
print(f"Médiane : {statistics.median(totaux):.1f} s")
print(f"Min     : {min(totaux):.1f} s")
print(f"Max     : {max(totaux):.1f} s")

csv_mo = csv_path.stat().st_size / 1e6
pq_files = list(parquet_dir.glob("*.parquet"))
pq_mo = sum(p.stat().st_size for p in pq_files) / 1e6
print("\n--- Machine et tailles ---")
print("Cœurs CPU :", os.cpu_count())
print(f"CSV       : {csv_mo:.1f} Mo")
print(f"Parquet   : {pq_mo:.1f} Mo ({len(pq_files)} fichiers)")
print("Conversion terminée")
