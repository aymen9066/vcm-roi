# Fichier : partanen/fetch_video.py
# Télécharge les vidéos de test une par une, dans un ordre aléatoire fixe, jusqu'à la limite de temps.
# Un arrêt anticipé garde donc un sous-ensemble représentatif. Usage : python partanen/fetch_video.py --hours 2.5
import argparse
import os
import random
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_dataset import ROOT, URL, RemoteFile
from tracker import TEST


def download_order():
    order = list(TEST)
    random.Random(0).shuffle(order)
    return order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=2.5)
    args = parser.parse_args()
    archive = zipfile.ZipFile(RemoteFile(URL))
    entries = {i.filename: i for i in archive.infolist()}
    start = time.time()
    fetched_bytes = 0
    for seq in download_order():
        entry = entries[f"videos/{seq}_1920x1080_30.yuv"]
        path = os.path.join(ROOT, "videos", f"{seq}.yuv")
        if os.path.exists(path) and os.path.getsize(path) == entry.file_size:
            continue
        elapsed = time.time() - start
        rate = fetched_bytes / elapsed if fetched_bytes else None
        needed = entry.compress_size / rate if rate else 0
        if elapsed + needed > args.hours * 3600:  # cette vidéo ne tiendrait pas dans le budget
            print(f"Budget atteint : arrêt avant {seq}", flush=True)
            continue
        with archive.open(entry) as src, open(path + ".part", "wb") as dst:
            while chunk := src.read(16 * 1024 * 1024):
                dst.write(chunk)
        os.replace(path + ".part", path)
        fetched_bytes += entry.compress_size
        rate = fetched_bytes / (time.time() - start)
        print(f"{seq} : {(time.time() - start) / 60:.0f} min écoulées, {rate / 1e6:.2f} Mo/s", flush=True)
    done = [s for s in TEST if os.path.exists(os.path.join(ROOT, "videos", f"{s}.yuv"))]
    print(f"Terminé : {len(done)}/{len(TEST)} vidéos en {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    main()
