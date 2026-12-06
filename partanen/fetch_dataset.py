# Fichier : partanen/fetch_dataset.py
# Télécharge seulement motion/ et detections/ du jeu de données de Partanen, sans les vidéos.
# L'archive fait 27 Go, mais ces deux dossiers ne pèsent que 90 Mo compressés (11,6 Go une fois extraits).
# Usage : python partanen/fetch_dataset.py
import io
import os
import time
import urllib.request
import zipfile

URL = "https://ultravideo.fi/head_tracking_dataset.zip"
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "head_tracking")
BLOCK = 8 * 1024 * 1024  # taille lue par requête HTTP


class RemoteFile(io.RawIOBase):
    """Fichier distant lu par requêtes Range, avec un bloc en cache pour limiter les requêtes."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(head, timeout=30).headers["Content-Length"])
        self.start, self.block = 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, count=-1):
        count = self.size - self.pos if count < 0 else min(count, self.size - self.pos)
        if count <= 0:
            return b""
        if not self.start <= self.pos < self.start + len(self.block) or count > BLOCK:
            last = min(self.size, self.pos + max(count, BLOCK)) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{last}"})
            for attempt in range(5):  # un long téléchargement doit survivre à une coupure réseau
                try:
                    self.block = urllib.request.urlopen(request, timeout=120).read()
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(30)
            self.start = self.pos
        begin = self.pos - self.start
        data = self.block[begin:begin + count]
        self.pos += len(data)
        return data


def main():
    archive = zipfile.ZipFile(RemoteFile(URL))
    wanted = [i for i in archive.infolist() if not i.is_dir()
              and (i.filename.startswith(("motion/", "detections/")) or i.filename == "readme.txt")]
    for n, entry in enumerate(wanted, 1):
        # On n'écrit que dans le dossier attendu, avec le seul nom de base du fichier
        folder = os.path.dirname(entry.filename)
        path = os.path.join(ROOT, os.path.basename(folder), os.path.basename(entry.filename))
        if os.path.exists(path) and os.path.getsize(path) == entry.file_size:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with archive.open(entry) as src, open(path + ".part", "wb") as dst:
            while chunk := src.read(16 * 1024 * 1024):
                dst.write(chunk)
        os.replace(path + ".part", path)
        if n % 20 == 0:
            print(f"{n}/{len(wanted)}", flush=True)
    print(f"Terminé : {len(wanted)} fichiers dans {ROOT}")


if __name__ == "__main__":
    main()
