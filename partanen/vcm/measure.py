# Fichier : partanen/vcm/measure.py
# Mesure du coût d'une étape : temps réel, temps CPU et énergie RAPL.
#
# Le temps CPU (processus et enfants) reste utilisable si la machine sert à autre chose pendant la mesure.
# L'énergie RAPL couvre tout le processeur, donc aussi les autres applications : elle n'a de sens que machine au calme,
# avec des répétitions. Un test à vide a montré une erreur d'environ 1 W par mesure sur ce portable.
#
# Ce processeur tient environ 25 W en rafale, mais 17 W en moyenne sur 28 s (RAPL, limite longue). Une étape de plus
# de quelques secondes ralentit donc en cours de route : chaque étape mesurée reste courte, avec un repos après.
from dataclasses import dataclass
import glob
import os
import resource
import statistics
import time


class Rapl:
    """Compteur d'énergie du domaine package-0 (processeur et iGPU)."""

    def __init__(self):
        self.path, self.range_uj = None, 0
        for folder in glob.glob("/sys/class/powercap/intel-rapl:*"):
            if open(os.path.join(folder, "name")).read().strip() == "package-0":
                self.path = os.path.join(folder, "energy_uj")
                self.range_uj = int(open(os.path.join(folder, "max_energy_range_uj")).read())
                return
        raise RuntimeError("RAPL inaccessible : sudo chmod -R a+r /sys/class/powercap/intel-rapl*")

    def read_uj(self):
        with open(self.path) as f:
            return int(f.read())

    def joules_since(self, start_uj):
        return ((self.read_uj() - start_uj) % self.range_uj) * 1e-6  # le modulo gère le retour à zéro du compteur


_rapl = None


def rapl():
    """Ouvert à la première mesure : la phase de précision n'a pas besoin de RAPL."""
    global _rapl
    _rapl = _rapl or Rapl()
    return _rapl


@dataclass
class Usage:
    wall_s: float = 0.0
    cpu_s: float = 0.0
    gross_j: float = float("nan")


def _cpu_seconds():
    total = 0.0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):  # enfants : l'encodeur et le décodeur
        usage = resource.getrusage(who)
        total += usage.ru_utime + usage.ru_stime
    return total


class Stage:
    """Bloc mesuré : `with Stage() as stage: ...`, puis stage.usage. energy=False : temps seuls."""

    def __init__(self, energy=False):
        self.energy = energy

    def __enter__(self):
        self._energy = rapl().read_uj() if self.energy else None
        self._wall, self._cpu = time.perf_counter(), _cpu_seconds()
        return self

    def __exit__(self, *_):
        wall, cpu = time.perf_counter() - self._wall, _cpu_seconds() - self._cpu
        self.usage = Usage(wall, cpu, rapl().joules_since(self._energy) if self.energy else float("nan"))


def rest_after(stage, rest_s):
    """Repos aussi long que l'étape, borné : rend au processeur son budget de puissance avant l'étape suivante."""
    time.sleep(min(stage.usage.wall_s, rest_s))


class IdleMeter:
    """Puissance de repos avant chaque mesure. Une valeur très au-dessus des précédentes (machine pas encore au calme,
    comme un premier essai à 8,2 W au lieu de 4,2 W) est remesurée après une pause."""

    def __init__(self, windows=4, window_s=2.0, settle_s=2.0, outlier=1.5, retries=3):
        self.windows, self.window_s, self.settle_s, self.outlier, self.retries = windows, window_s, settle_s, outlier, retries
        self.history = []

    def _once(self):
        time.sleep(self.settle_s)
        powers = []
        for _ in range(self.windows):
            start = rapl().read_uj()
            time.sleep(self.window_s)
            powers.append(rapl().joules_since(start) / self.window_s)
        return statistics.mean(powers), statistics.stdev(powers)

    def measure(self):
        """Renvoie (puissance moyenne en W, écart type, nombre de remesures)."""
        for attempt in range(self.retries + 1):
            mean, std = self._once()
            typical = statistics.median(self.history) if len(self.history) >= 3 else None
            if typical is None or mean <= self.outlier * typical or attempt == self.retries:
                self.history.append(mean)
                return mean, std, attempt
            time.sleep(10)


def machine_load():
    """Charge moyenne sur 1 min, enregistrée avec chaque mesure pour repérer les énergies peu fiables."""
    return os.getloadavg()[0]
