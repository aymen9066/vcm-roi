# Fichier : energy_meter.py
import time
import glob
import os

class HardwareEnergyMeter:
    def __init__(self):
        self.domains = []
        # On cherche le domaine principal "package-0" (CPU + iGPU Intel Iris Xe)
        for path in sorted(glob.glob('/sys/class/powercap/intel-rapl:*')):
            name_file = os.path.join(path, 'name')
            energy_file = os.path.join(path, 'energy_uj')
            max_file = os.path.join(path, 'max_energy_range_uj')
            if os.path.exists(name_file) and os.path.exists(energy_file):
                with open(name_file, 'r') as f:
                    name = f.read().strip()
                # On garde uniquement les packages principaux pour ne pas compter deux fois les sous-domaines
                if name.startswith("package"):
                    with open(max_file, 'r') as f:
                        max_uj = int(f.read().strip())
                    self.domains.append((name, energy_file, max_uj))

        # psys contient déjà le package : on ne l'utilise qu'en secours (évite le double comptage)
        if not self.domains:
            for path in sorted(glob.glob('/sys/class/powercap/intel-rapl:*')):
                try:
                    if open(os.path.join(path, 'name')).read().strip() == "psys":
                        max_uj = int(open(os.path.join(path, 'max_energy_range_uj')).read().strip())
                        self.domains.append(("psys", os.path.join(path, 'energy_uj'), max_uj))
                except OSError:
                    pass

        self.idle_power_w = 0.0

        if not self.domains:
            raise RuntimeError(
                "Capteur Intel RAPL inaccessible. Exécutez : sudo chmod -R a+r /sys/class/powercap/intel-rapl*"
            )

    def _read_energy_uj(self):
        return [int(open(e_file, 'r').read().strip()) for _, e_file, _ in self.domains]

    def measure_block(self, func, *args, **kwargs):
        """Exécute func(*args, **kwargs) et retourne (résultat, durée_sec, énergie_joules)"""
        e_start = self._read_energy_uj()
        t_start = time.perf_counter()

        result = func(*args, **kwargs)

        t_end = time.perf_counter()
        e_end = self._read_energy_uj()

        dt = t_end - t_start
        total_uj = 0
        for i, (_, _, max_uj) in enumerate(self.domains):
            diff = e_end[i] - e_start[i]
            if diff < 0:  # Gestion du débordement de compteur (wrap-around)
                diff += max_uj
            total_uj += diff

        energy_joules = total_uj * 1e-6  # Conversion microjoules -> Joules
        return result, dt, energy_joules


    def measure_idle(self, seconds=10.0):
        """Mesure la puissance de repos (W) du package ; à lancer machine au calme."""
        _, dt, e = self.measure_block(time.sleep, seconds)
        self.idle_power_w = e / dt
        return self.idle_power_w
