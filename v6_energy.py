# -*- coding: utf-8 -*-
"""
v6_energy.py -- VCM-EnergyMap V6 : lecture DIRECTE du compteur d'énergie du CPU (RAPL Package via Windows EMI),
caractérisation de ce compteur, baselines à vide, énergie nette, énergie RAM modélisée, étiquettes de nature.

MODULE INDÉPENDANT : n'importe AUCUN module V3/V4/V4.1/V5/V5.1/V5.2 ni `energy_profiling*`. Il n'utilise CodeCarbon que
pour ses fonctions de lecture EMI (`codecarbon.core.windows_emi`), optionnellement, et pour rien d'autre.

CE QUE CE MODULE MESURE (et ce qu'il ne mesure pas)
  * ENERGIE CPU PACKAGE = différence de deux lectures du compteur d'énergie `RAPL_Package0_PKG` exposé par Windows EMI
    (énergie en pWh, horodatage matériel en unités de 100 ns). C'est un COMPTEUR MATÉRIEL du processeur dont les valeurs
    sont produites par le micrologiciel du CPU : ce n'est PAS une mesure électrique externe (wattmètre) et PAS la
    consommation de la machine entière. Le package inclut cœurs, uncore et GPU intégré ; il exclut DRAM, écran, disque,
    ventilateurs, pertes d'alimentation.
  * PP0 / PP1 / DRAM : lus à part, DIAGNOSTIC SEULEMENT, jamais additionnés au package ni au total.
  * ENERGIE RAM = MODÈLE de puissance constante x durée (CodeCarbon). Jamais une mesure. Net RAM structurellement nul.
  * TOTAL HYBRIDE = CPU PKG (compteur) + RAM (modèle) : toujours nommé « hybride ».
  * ENERGIE NETTE = brute - P_repos x durée. Les valeurs négatives sont CONSERVÉES telles quelles.
  * ENERGIE NON RÉSOLUE : une énergie dont l'incertitude (quantification, péremption du compteur, latence de lecture,
    bruit mesuré) n'est pas compatible avec la tolérance déclarée, ou dont le compteur n'a pas été caractérisé.
    Elle n'est JAMAIS présentée comme une énergie fiable ni redistribuée à d'autres composants.

ORIGINE DES DONNÉES : chaque ligne porte `data_origin` ("hardware_counter" ou "simulated"). Un résultat issu du backend
simulé n'est jamais une mesure.
"""
from __future__ import annotations

import abc
import argparse
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------------------------- constantes / unités
PWH_TO_J = 3.6e-9          # 1 pWh = 1e-12 Wh x 3600 J/Wh
J_TO_PWH = 1.0 / PWH_TO_J
HNS_TO_S = 1e-7            # l'horodatage EMI est exprimé en unités de 100 ns
PKG_CHANNEL = "RAPL_Package0_PKG"

ORIGIN_HW = "hardware_counter"
ORIGIN_SIM = "simulated"
VALIDATION_DEFAULT = "NOT_VALIDATED"

NATURE_CPU = "cpu_package_rapl_counter__firmware_estimate__not_external_wattmeter__not_whole_machine"
NATURE_RAM = "ram_modelled_constant_power__not_measured"
NATURE_NET = "net_computed__gross_minus_idle_power_x_time"
NATURE_HYBRID = "hybrid__cpu_pkg_counter_plus_ram_model"
RAM_NET_NATURE = "structural_zero_constant_power_model"
SCOPE_NOTE = ("CPU package (coeurs + uncore + GPU integre) ; DRAM, ecran, disque, ventilateurs, alimentation exclus ; "
              "valeurs produites par le micrologiciel du CPU, pas par un instrument electrique externe")

ST_RESOLVED = "resolved"
ST_UNRESOLVED = "unresolved"
ST_PENDING = "pending_characterisation"
ST_TOL_UNSET = "tolerance_unset"
ST_INVALID = "invalid_counter"


class BackendUnavailable(RuntimeError):
    """Le backend demandé ne peut pas être utilisé sur cette machine (message explicite)."""


# ----------------------------------------------------------------------------------------------- instantanés
@dataclass
class Snapshot:
    """Une lecture de tous les canaux. `t_before/t_after` : perf_counter autour de la lecture (latence = after - before).
    `counters[canal] = (énergie absolue en pWh, horodatage matériel en 100 ns)`."""
    index: int
    t_before: float
    t_after: float
    counters: Dict[str, Tuple[int, int]]

    @property
    def latency_s(self) -> float:
        return self.t_after - self.t_before

    @property
    def t_mid(self) -> float:
        return 0.5 * (self.t_before + self.t_after)


class CounterBackend(abc.ABC):
    """Source de compteurs. `read()` retourne {canal: (energie_pWh, horodatage_100ns)} pour TOUS les canaux."""
    is_simulated = False

    @abc.abstractmethod
    def channel_names(self) -> List[str]:
        ...

    @abc.abstractmethod
    def read(self) -> Dict[str, Tuple[int, int]]:
        ...

    def describe(self) -> dict:
        return {"backend": type(self).__name__, "is_simulated": self.is_simulated}


class WindowsEmiBackend(CounterBackend):
    """Lecteur réel Windows EMI, via les fonctions de `codecarbon.core.windows_emi` (CodeCarbon 3.3.2 : API privée
    `list_emi_device_paths`, `_read_device_channels`, `_read_device_measurements`). Chaque lecture ouvre, interroge
    puis ferme le périphérique : sa LATENCE est mesurée par `measure_read_latency`, jamais supposée.
    `emi_module` est injectable (tests) ; sans lui, Windows et CodeCarbon sont exigés."""

    REQUIRED = ("list_emi_device_paths", "_read_device_channels", "_read_device_measurements")

    def __init__(self, pkg_channel: str = PKG_CHANNEL, emi_module=None):
        if emi_module is None:
            if not sys.platform.startswith("win"):
                raise BackendUnavailable("Windows EMI exige Windows (sys.platform=%s)" % sys.platform)
            try:
                import codecarbon.core.windows_emi as emi_module   # noqa: PLC0415
            except Exception as e:                                 # noqa: BLE001
                raise BackendUnavailable(f"import de codecarbon.core.windows_emi impossible : {e!r}") from e
        for fn in self.REQUIRED:
            if not callable(getattr(emi_module, fn, None)):
                raise BackendUnavailable(f"API CodeCarbon absente ou différente : {fn} (version non supportée)")
        self._emi = emi_module
        paths = list(emi_module.list_emi_device_paths())
        if not paths:
            raise BackendUnavailable("aucun périphérique EMI présent")
        self._device = None
        self._names: List[str] = []
        seen = []
        for p in paths:
            names = list(emi_module._read_device_channels(p))
            seen.append((p, names))
            if pkg_channel in names:
                self._device, self._names = p, names
                break
        if self._device is None:
            raise BackendUnavailable(f"canal {pkg_channel} introuvable ; canaux vus : {seen}")
        # noms uniques (si doublons : suffixe d'index)
        counts: Dict[str, int] = {}
        keys = []
        for i, n in enumerate(self._names):
            counts[n] = counts.get(n, 0) + 1
            keys.append(n if counts[n] == 1 else f"{n}#{i}")
        self._keys = keys
        self._n = len(self._names)
        self.pkg_channel = pkg_channel

    def channel_names(self) -> List[str]:
        return list(self._keys)

    def read(self) -> Dict[str, Tuple[int, int]]:
        meas = self._emi._read_device_measurements(self._device, self._n)
        if len(meas) < self._n:
            raise RuntimeError(f"lecture EMI incomplète : {len(meas)} canaux sur {self._n}")
        return {k: (int(meas[i][0]), int(meas[i][1])) for i, k in enumerate(self._keys)}

    def describe(self) -> dict:
        d = super().describe()
        d.update({"device_path": self._device, "channels": list(self._keys), "pkg_channel": self.pkg_channel,
                  "api": "codecarbon.core.windows_emi (fonctions privées)"})
        return d


class SimulatedBackend(CounterBackend):
    """Backend SIMULÉ pour les tests : intègre une puissance connue (réglable avec `set_power`) en temps réel, avec une
    granularité de mise à jour (`update_period_s`), une quantification (`quantum_pwh`), une latence de lecture et un bruit
    de lecture optionnels. TOUT résultat issu de ce backend est étiqueté `simulated`."""
    is_simulated = True

    def __init__(self, power_w: float = 5.0, update_period_s: float = 0.0, quantum_pwh: float = 1.0,
                 latency_s: float = 0.0, noise_pwh: float = 0.0, seed: int = 0,
                 channel_scales: Optional[Dict[str, float]] = None, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._t0 = clock()
        self._hist: List[Tuple[float, float, float]] = [(0.0, 0.0, float(power_w))]   # (t, E_pWh_cum, P_W)
        self.update_period_s = float(update_period_s)
        self.quantum_pwh = float(quantum_pwh)
        self.latency_s = float(latency_s)
        self.noise_pwh = float(noise_pwh)
        self._rng = random.Random(seed)
        self.scales = channel_scales or {PKG_CHANNEL: 1.0, "RAPL_Package0_PP0": 0.6, "RAPL_Package0_PP1": 0.1,
                                          "RAPL_Package0_DRAM": 0.15}
        self.n_reads = 0

    def _now(self) -> float:
        return self._clock() - self._t0

    def set_power(self, power_w: float) -> None:
        t = self._now()
        self._hist.append((t, self._energy_at(t), float(power_w)))

    def _energy_at(self, t: float) -> float:
        for ti, ei, pi in reversed(self._hist):
            if ti <= t:
                return ei + pi * (t - ti) * J_TO_PWH
        return 0.0

    def channel_names(self) -> List[str]:
        return list(self.scales)

    def read(self) -> Dict[str, Tuple[int, int]]:
        self.n_reads += 1
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        t = self._now()
        tick = (math.floor(t / self.update_period_s) * self.update_period_s) if self.update_period_s > 0 else t
        e = self._energy_at(tick)
        out = {}
        for name, s in self.scales.items():
            v = e * s
            v = math.floor(v / self.quantum_pwh) * self.quantum_pwh
            if self.noise_pwh > 0:
                v += self._rng.gauss(0.0, self.noise_pwh)
            out[name] = (int(v), int(tick / HNS_TO_S))
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update({"update_period_s": self.update_period_s, "quantum_pwh": self.quantum_pwh,
                  "latency_s": self.latency_s, "noise_pwh": self.noise_pwh,
                  "WARNING": "SIMULATION : aucune de ces valeurs n'est une mesure"})
        return d


class EnergyReader:
    """Prend des instantanés horodatés ; garde les latences de lecture (diagnostic)."""

    def __init__(self, backend: CounterBackend, pkg_channel: str = PKG_CHANNEL,
                 clock: Callable[[], float] = time.perf_counter, keep_latencies: int = 200000):
        names = backend.channel_names()
        if pkg_channel not in names:
            raise BackendUnavailable(f"canal {pkg_channel} absent du backend : {names}")
        self.backend = backend
        self.pkg_channel = pkg_channel
        self.clock = clock
        self.n_snapshots = 0
        self.latencies: Deque[float] = deque(maxlen=keep_latencies)

    @property
    def origin(self) -> str:
        return ORIGIN_SIM if self.backend.is_simulated else ORIGIN_HW

    def snapshot(self) -> Snapshot:
        t0 = self.clock()
        c = self.backend.read()
        t1 = self.clock()
        s = Snapshot(self.n_snapshots, t0, t1, c)
        self.n_snapshots += 1
        self.latencies.append(t1 - t0)
        return s


# ----------------------------------------------------------------------------------------------- différences
@dataclass
class CounterDelta:
    """Différence EXACTE (entiers) entre deux instantanés.
    i0 -> i1 : indices d'instantanés ; fusionnables si contigus.
    """

    i0: int
    i1: int
    d_pwh: int
    d_hns: int
    dt_perf_s: float
    latency_a_s: float
    latency_b_s: float
    diag_d_pwh: Dict[str, int] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Vérifie la validité du delta énergie-temps."""
        invalid_flags = {
            "counter_decreased",
            "timestamp_not_advancing",
        }
        return not any(flag in invalid_flags for flag in self.flags)

    @property
    def e_pkg_j(self) -> float:
        """Énergie CPU Package en joules."""
        return self.d_pwh * PWH_TO_J if self.ok else float("nan")

    @property
    def dt_emi_s(self) -> float:
        """Durée mesurée par l'horodatage EMI."""
        return self.d_hns * HNS_TO_S

    @property
    def p_avg_w(self) -> float:
        """Puissance moyenne CPU Package en watts."""
        if not self.ok or self.dt_emi_s <= 0:
            return float("nan")
        return self.e_pkg_j / self.dt_emi_s

    def diag_j(self) -> Dict[str, float]:
        """Convertit les deltas des canaux diagnostiques en joules."""
        return {
            k: v * PWH_TO_J
            for k, v in self.diag_d_pwh.items()
        }

def delta(a: Snapshot, b: Snapshot, pkg: str = PKG_CHANNEL) -> CounterDelta:
    flags: List[str] = []
    d_pwh = b.counters[pkg][0] - a.counters[pkg][0]
    d_hns = b.counters[pkg][1] - a.counters[pkg][1]
    if d_pwh < 0:
        flags.append("counter_decreased")
    if d_hns <= 0:
        flags.append("timestamp_not_advancing")
    diag = {}
    for name in b.counters:
        if name == pkg or name not in a.counters:
            continue
        dd = b.counters[name][0] - a.counters[name][0]
        diag[name] = dd
        if dd < 0:
            flags.append(f"diag_counter_decreased:{name}")
    return CounterDelta(a.index, b.index, int(d_pwh), int(d_hns), b.t_mid - a.t_mid, a.latency_s, b.latency_s, diag,
                        tuple(flags))


def merge_deltas(parts: Sequence[CounterDelta]) -> CounterDelta:
    """Fusionne des différences CONTIGUËS (i1 de l'une = i0 de la suivante) : l'énergie du groupe est la somme exacte."""
    if not parts:
        raise ValueError("rien à fusionner")
    for p, q in zip(parts[:-1], parts[1:]):
        if p.i1 != q.i0:
            raise ValueError(f"intervalles non contigus : {p.i0}->{p.i1} puis {q.i0}->{q.i1}")
    diag: Dict[str, int] = {}
    for p in parts:
        for k, v in p.diag_d_pwh.items():
            diag[k] = diag.get(k, 0) + v
    flags = tuple(sorted({f for p in parts for f in p.flags}))
    return CounterDelta(parts[0].i0, parts[-1].i1, sum(p.d_pwh for p in parts), sum(p.d_hns for p in parts),
                        sum(p.dt_perf_s for p in parts), parts[0].latency_a_s, parts[-1].latency_b_s, diag, flags)


def verify_partition(total: CounterDelta, parts: Sequence[CounterDelta]) -> dict:
    """Contrôle de cohérence segments / total : égalité EXACTE des entiers (pWh et 100 ns)."""
    s_pwh, s_hns = sum(p.d_pwh for p in parts), sum(p.d_hns for p in parts)
    contiguous = all(p.i1 == q.i0 for p, q in zip(parts[:-1], parts[1:])) and (
        not parts or (parts[0].i0 == total.i0 and parts[-1].i1 == total.i1))
    return {"total_d_pwh": total.d_pwh, "sum_d_pwh": s_pwh, "error_pwh": total.d_pwh - s_pwh,
            "total_d_hns": total.d_hns, "sum_d_hns": s_hns, "error_hns": total.d_hns - s_hns,
            "contiguous": contiguous, "exact": (total.d_pwh == s_pwh and total.d_hns == s_hns and contiguous)}


# ----------------------------------------------------------------------------------------------- caractérisation
def _quantile(v: Sequence[float], q: float) -> float:
    s = sorted(v)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def measure_read_latency(reader: EnergyReader, n: int = 300, warmup: int = 10) -> dict:
    """Latence d'une lecture (perf_counter autour de `read`) sur n lectures consécutives."""
    for _ in range(warmup):
        reader.snapshot()
    lat = [reader.snapshot().latency_s for _ in range(n)]
    return {"n": n, "median_s": statistics.median(lat), "mean_s": statistics.fmean(lat), "p95_s": _quantile(lat, 0.95),
            "max_s": max(lat), "min_s": min(lat)}


def measure_granularity(reader: EnergyReader, duration_s: float = 5.0, max_reads: int = 400000) -> dict:
    """Interroge le compteur en boucle serrée pendant `duration_s` : période de mise à jour (de l'horodatage et de
    l'énergie), fraction de lectures « périmées », plus petit incrément d'énergie non nul (borne de la quantification)."""
    pk = reader.pkg_channel
    t_end = reader.clock() + duration_s
    seq: List[Tuple[int, int]] = []
    while reader.clock() < t_end and len(seq) < max_reads:
        s = reader.snapshot()
        seq.append(s.counters[pk])
    ts_changes = [seq[i][1] for i in range(len(seq)) if i == 0 or seq[i][1] != seq[i - 1][1]]
    ts_intervals = [(b - a) * HNS_TO_S for a, b in zip(ts_changes[:-1], ts_changes[1:])]
    e_change_times = [seq[i][1] for i in range(1, len(seq)) if seq[i][0] != seq[i - 1][0]]
    e_intervals = [(b - a) * HNS_TO_S for a, b in zip(e_change_times[:-1], e_change_times[1:]) if b > a]
    steps = [seq[i][0] - seq[i - 1][0] for i in range(1, len(seq)) if seq[i][0] != seq[i - 1][0]]
    pos = [x for x in steps if x > 0]
    stale = sum(1 for i in range(1, len(seq)) if seq[i][1] == seq[i - 1][1]) / max(1, len(seq) - 1)
    return {"n_reads": len(seq), "duration_s": duration_s,
            "timestamp_update_period_s": statistics.median(ts_intervals) if ts_intervals else float("nan"),
            "energy_update_period_s": statistics.median(e_intervals) if e_intervals else float("nan"),
            "n_distinct_timestamps": len(ts_changes), "n_energy_updates": len(steps),
            "stale_read_fraction": stale,
            "min_positive_step_pwh": min(pos) if pos else float("nan"),
            "median_step_pwh": statistics.median(pos) if pos else float("nan"),
            "n_negative_steps": sum(1 for x in steps if x < 0)}


def busy_wait(seconds: float, clock: Callable[[], float] = time.perf_counter) -> None:
    end = clock() + seconds
    while clock() < end:
        pass


def measure_noise(reader: EnergyReader, durations_s: Sequence[float], reps: int = 6,
                  load: Optional[Callable[[float], None]] = None, sleep: Callable[[float], None] = time.sleep,
                  label: str = "idle") -> dict:
    """Bruit de l'énergie mesurée à DURÉE MESURÉE DONNÉE, pour une charge constante (repos par défaut, ou `load`).

    Sur `reps` fenêtres répétées de chaque durée, on calcule le RÉSIDU r_i = E_i - P_moy x dt_i (P_moy = ΣE/Σdt, dt_i mesuré
    par l'horloge du compteur) et son écart-type. Raison : la durée réelle de `sleep(T)` fluctue (sous Windows la résolution
    de timer par défaut est d'environ 15 ms) et E = P x dt varie donc avec elle ; cette variation n'est pas du bruit de
    mesure puisque la durée d'un segment est elle-même mesurée par l'horloge du compteur. `std_e_raw_j` (écart-type brut de E,
    gigue de durée incluse) et `std_dt_s` sont conservés pour la transparence.
    Ajustement : var(résidu) = s0^2 + (s1*T)^2 (s0 en J, s1 en W)."""
    work = load or sleep
    rows = []
    for T in durations_s:
        es, ps, dts = [], [], []
        for _ in range(reps):
            a = reader.snapshot()
            work(T)
            b = reader.snapshot()
            d = delta(a, b, reader.pkg_channel)
            if d.ok and d.d_hns > 0:
                es.append(d.e_pkg_j)
                ps.append(d.p_avg_w)
                dts.append(d.dt_emi_s)
        if len(es) >= 2:
            p_mean = sum(es) / sum(dts)
            resid = [e - p_mean * dt for e, dt in zip(es, dts)]
            rows.append({"T_s": float(T), "n": len(es), "mean_dt_emi_s": statistics.fmean(dts),
                         "std_dt_s": statistics.stdev(dts), "mean_e_j": statistics.fmean(es),
                         "std_e_j": statistics.stdev(resid), "std_e_raw_j": statistics.stdev(es),
                         "mean_p_w": statistics.fmean(ps), "std_p_w": statistics.stdev(ps)})
    fit = {"s0_j": None, "s1_w": None, "note": "ajustement impossible (moins de 2 durées valides)"}
    if len(rows) >= 2:
        # moindres carrés sur var = a + b*T^2 (a,b >= 0)
        xs = [(1.0, r["mean_dt_emi_s"] ** 2) for r in rows]
        ys = [r["std_e_j"] ** 2 for r in rows]
        sxx = sum(x[0] * x[0] for x in xs); sxz = sum(x[0] * x[1] for x in xs); szz = sum(x[1] * x[1] for x in xs)
        sy = sum(ys); szy = sum(x[1] * y for x, y in zip(xs, ys))
        det = sxx * szz - sxz * sxz
        a = b = 0.0
        if abs(det) > 1e-30:
            a = (sy * szz - sxz * szy) / det
            b = (sxx * szy - sxz * sy) / det
        a, b = max(a, 0.0), max(b, 0.0)
        fit = {"s0_j": math.sqrt(a), "s1_w": math.sqrt(b),
               "note": "var(résidu de E à dt mesuré) = s0^2 + (s1*T)^2, coefficients bornés à >= 0 ; condition '%s'" % label}
    return {"condition": label, "reps": reps, "per_duration": rows, "fit": fit}


@dataclass
class CounterCharacterization:
    """Caractérisation du compteur sur CETTE machine. Sans elle, aucune énergie n'est déclarée « résolue »."""
    created: str
    backend: dict
    is_simulated: bool
    read_latency: dict
    granularity: dict
    noise: List[dict]
    environment: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "CounterCharacterization":
        return CounterCharacterization(d["created"], d["backend"], d["is_simulated"], d["read_latency"],
                                       d["granularity"], d["noise"], d.get("environment", {}), d.get("notes", []))

    def adequacy(self) -> dict:
        """La caractérisation est-elle UTILISABLE pour déclarer une énergie résolue ? Sinon : `pending_characterisation`.
        Inadéquate si : compteur non monotone observé (le plus petit incrément n'est alors plus fiable), période de mise à
        jour non estimée, ou bruit non ajusté."""
        reasons = []
        g = self.granularity
        if g.get("n_negative_steps", 0) > 0:
            reasons.append(f"compteur NON monotone observé ({g['n_negative_steps']} décréments) : plus petit incrément non fiable")
        per = g.get("energy_update_period_s")
        if per is None or not math.isfinite(per):
            per = g.get("timestamp_update_period_s")
        if per is None or not math.isfinite(per):
            reasons.append("période de mise à jour du compteur non estimée")
        if not any((c.get("fit") or {}).get("s0_j") is not None for c in self.noise):
            reasons.append("bruit non ajusté (moins de 2 durées valides)")
        return {"ok": not reasons, "reasons": reasons}

    def save(self, path: str) -> None:
        d = self.to_json()
        d["adequacy"] = self.adequacy()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def load(path: str) -> "CounterCharacterization":
        with open(path, encoding="utf-8") as f:
            return CounterCharacterization.from_json(json.load(f))


def environment_info() -> dict:
    info = {"platform": platform.platform(), "python": sys.version.split()[0], "machine": platform.machine(),
            "processor": platform.processor(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import importlib.metadata as imd
        info["codecarbon"] = imd.version("codecarbon")
    except Exception:                                                       # noqa: BLE001
        info["codecarbon"] = None
    try:
        import psutil
        info["cpu_count_logical"] = psutil.cpu_count(True)
        info["cpu_count_physical"] = psutil.cpu_count(False)
        info["cpu_percent_1s"] = psutil.cpu_percent(interval=1.0)
        b = psutil.sensors_battery()
        info["battery"] = None if b is None else {"percent": b.percent, "power_plugged": b.power_plugged}
    except Exception:                                                       # noqa: BLE001
        pass
    if sys.platform.startswith("win"):
        try:
            import subprocess
            r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10)
            info["power_scheme"] = r.stdout.strip()
        except Exception:                                                   # noqa: BLE001
            pass
    return info


def characterise(reader: EnergyReader, *, latency_n: int = 300, granularity_s: float = 5.0,
                 noise_durations_s: Sequence[float] = (0.5, 1.0, 2.0, 5.0), noise_reps: int = 6,
                 with_load: bool = False, sleep: Callable[[float], None] = time.sleep) -> CounterCharacterization:
    """Caractérise latence, granularité et bruit (au repos, et sous charge si `with_load`). Machine au repos exigée."""
    lat = measure_read_latency(reader, latency_n)
    gran = measure_granularity(reader, granularity_s)
    noise = [measure_noise(reader, noise_durations_s, noise_reps, None, sleep, "idle")]
    if with_load:
        noise.append(measure_noise(reader, noise_durations_s, noise_reps, busy_wait, sleep, "load_1_thread_busy_wait"))
    notes = ["Caractérisation à machine au repos (bruit) ; la charge ne couvre qu'un thread si with_load.",
             "Le bruit sous la charge VCM réelle peut être différent : à recaractériser avec le pilote."]
    if gran.get("n_negative_steps", 0) > 0:
        notes.append(f"ALERTE : {gran['n_negative_steps']} décréments du compteur observés : à investiguer avant toute mesure.")
    if reader.backend.is_simulated:
        notes.insert(0, "SIMULATION : cette caractérisation ne décrit aucun matériel réel.")
    return CounterCharacterization(time.strftime("%Y-%m-%d %H:%M:%S"), reader.backend.describe(),
                                   reader.backend.is_simulated, lat, gran, noise, environment_info(), notes)


# ----------------------------------------------------------------------------------------------- résolution
class ResolutionModel:
    """Décide si une énergie de segment est « résolue » à partir de la caractérisation MESURÉE du compteur.
    incertitude u_E = sqrt(u_quant^2 + u_péremption^2 + u_latence^2 + u_bruit(T)^2), avec P = E/T :
      u_quant      = quantum / sqrt(6)           (deux lectures quantifiées, incrément non nul minimal mesuré = borne)
      u_péremption = P x période_MAJ / sqrt(6)   (valeur lue = dernière mise à jour du compteur, âge uniforme)
      u_latence    = P x latence_p95 / sqrt(6)   (instant de lecture incertain de la latence)
      u_bruit(T)   = sqrt(s0^2 + (s1 T)^2)       (écart-type mesuré sur fenêtres répétées, max sur les conditions)
    Composantes partiellement redondantes avec le bruit mesuré : l'estimation est CONSERVATRICE.
    Statut : pending_characterisation (pas de caractérisation), tolerance_unset (u_rel calculée mais tolérance non
    déclarée), resolved / unresolved (u_rel <= tolérance ou non), invalid_counter (compteur décroissant).
    Une caractérisation INADÉQUATE (compteur non monotone, période non estimée, bruit non ajusté : `adequacy()`) donne
    pending_characterisation : aucune énergie n'est alors déclarée résolue.
    La tolérance relative n'est PAS fixée ici : elle doit être déclarée à partir des résultats de la pilote."""

    def __init__(self, characterization: Optional[CounterCharacterization] = None,
                 rel_tolerance: Optional[float] = None):
        self.ch = characterization
        self.rel_tolerance = rel_tolerance

    def _noise_terms(self, dt: float) -> float:
        best = 0.0
        for cond in (self.ch.noise if self.ch else []):
            f = cond.get("fit", {})
            if f.get("s0_j") is not None:
                best = max(best, math.sqrt(f["s0_j"] ** 2 + (f["s1_w"] * dt) ** 2))
        return best

    def uncertainty_j(self, e_j: float, dt_s: float) -> Optional[float]:
        if self.ch is None or not (dt_s > 0) or not self.ch.adequacy()["ok"]:
            return None
        g, lat = self.ch.granularity, self.ch.read_latency
        p = max(e_j, 0.0) / dt_s
        q = g.get("min_positive_step_pwh")
        q_j = (q * PWH_TO_J) if (q is not None and math.isfinite(q)) else 0.0
        period = g.get("energy_update_period_s")
        if period is None or not math.isfinite(period):
            period = g.get("timestamp_update_period_s") or 0.0
            period = period if math.isfinite(period) else 0.0
        lat95 = lat.get("p95_s") or 0.0
        parts = [q_j / math.sqrt(6.0), p * period / math.sqrt(6.0), p * lat95 / math.sqrt(6.0), self._noise_terms(dt_s)]
        return math.sqrt(sum(x * x for x in parts))

    def assess(self, delta_: CounterDelta) -> dict:
        if not delta_.ok or delta_.d_hns <= 0:
            return {"status": ST_INVALID, "u_e_j": None, "u_rel": None}
        u = self.uncertainty_j(delta_.e_pkg_j, delta_.dt_emi_s)
        if u is None:
            return {"status": ST_PENDING, "u_e_j": None, "u_rel": None}
        u_rel = u / abs(delta_.e_pkg_j) if delta_.e_pkg_j else float("inf")
        if self.rel_tolerance is None:
            return {"status": ST_TOL_UNSET, "u_e_j": u, "u_rel": u_rel}
        return {"status": ST_RESOLVED if u_rel <= self.rel_tolerance else ST_UNRESOLVED, "u_e_j": u, "u_rel": u_rel}


# ----------------------------------------------------------------------------------------------- baseline, net, RAM
@dataclass
class IdleWindow:
    e_pkg_j: float
    dt_emi_s: float
    dt_perf_s: float
    p_w: float
    discarded: bool
    flags: Tuple[str, ...] = ()


@dataclass
class IdleBaseline:
    """Baseline à vide mesurée par la MÊME méthode que les mesures. P_repos = ΣE / ΣT (énergie-pondérée) sur les
    fenêtres retenues ; les fenêtres de chauffe sont conservées mais écartées. Toutes les fenêtres sont enregistrées."""
    windows: List[IdleWindow]
    window_s: float
    origin: str

    @property
    def kept(self) -> List[IdleWindow]:
        return [w for w in self.windows if not w.discarded and w.dt_emi_s > 0 and not w.flags]

    @property
    def p_idle_w(self) -> float:
        k = self.kept
        t = sum(w.dt_emi_s for w in k)
        return sum(w.e_pkg_j for w in k) / t if t > 0 else float("nan")

    @property
    def p_idle_std_w(self) -> float:
        ps = [w.p_w for w in self.kept]
        return statistics.stdev(ps) if len(ps) > 1 else float("nan")

    @property
    def n(self) -> int:
        return len(self.kept)

    def to_rows(self) -> List[dict]:
        return [dict(i=i, **asdict(w), origin=self.origin) for i, w in enumerate(self.windows)]


def measure_idle(reader: EnergyReader, window_s: float = 10.0, n_windows: int = 5, warmup_windows: int = 1,
                 sleep: Callable[[float], None] = time.sleep) -> IdleBaseline:
    wins: List[IdleWindow] = []
    for i in range(warmup_windows + n_windows):
        a = reader.snapshot()
        sleep(window_s)
        b = reader.snapshot()
        d = delta(a, b, reader.pkg_channel)
        wins.append(IdleWindow(d.e_pkg_j, d.dt_emi_s, d.dt_perf_s, d.p_avg_w, i < warmup_windows, d.flags))
    return IdleBaseline(wins, window_s, reader.origin)


def net_energy_j(e_gross_j: float, dt_s: float, p_idle_w: float) -> float:
    """E_net = E_brute - P_repos x T. Aucune troncature : le résultat peut être NÉGATIF et l'est conservé."""
    return e_gross_j - p_idle_w * dt_s


@dataclass
class RamModel:
    """Énergie RAM MODÉLISÉE (puissance constante x durée). Valeur de puissance fournie ou lue de CodeCarbon."""
    power_w: float
    source: str

    def energy_j(self, dt_s: float) -> float:
        return self.power_w * dt_s

    @staticmethod
    def from_codecarbon(tracking_mode: str = "machine") -> Optional["RamModel"]:
        """Meilleur effort : puissance du modèle RAM de CodeCarbon, ou None si l'API diffère (aucune valeur inventée)."""
        try:
            from codecarbon.external.ram import RAM                          # noqa: PLC0415
            r = RAM(tracking_mode=tracking_mode)
            return RamModel(float(r.total_power().W), "codecarbon.external.ram.RAM.total_power (modèle)")
        except Exception:                                                    # noqa: BLE001
            return None


def describe_energy(d: CounterDelta, *, origin: str, baseline: Optional[IdleBaseline] = None,
                    resolution: Optional[ResolutionModel] = None, ram: Optional[RamModel] = None,
                    validation_status: str = VALIDATION_DEFAULT) -> dict:
    """Ligne d'énergie standard pour un intervalle (segment, bloc, image). Distingue explicitement : CPU PKG (compteur),
    net (calculé), RAM (modèle), hybride, non résolu. Les valeurs négatives du net sont conservées."""
    res = resolution.assess(d) if resolution else ResolutionModel(None).assess(d)
    status = res["status"]
    e, dt = d.e_pkg_j, d.dt_emi_s
    sim = (origin == ORIGIN_SIM)
    row = {
        "time_emi_s": dt, "time_perf_s": d.dt_perf_s,
        "energy_cpu_pkg_gross_j": e, "power_cpu_pkg_avg_w": d.p_avg_w,
        "energy_resolution_status": status, "energy_u_j": res["u_e_j"], "energy_u_rel": res["u_rel"],
        "energy_reportable": status == ST_RESOLVED,
        "energy_class": ("simulated_" if sim else "") + {
            ST_RESOLVED: "cpu_pkg_rapl_counter_resolved", ST_UNRESOLVED: "UNRESOLVED",
            ST_PENDING: "pending_characterisation", ST_TOL_UNSET: "resolution_unassessed_tolerance_unset",
            ST_INVALID: "invalid_counter"}[status],
        "nature_cpu": NATURE_CPU, "scope_note": SCOPE_NOTE, "data_origin": origin,
        "validation_status": validation_status, "counter_flags": ";".join(d.flags),
    }
    if baseline is not None and baseline.n > 0 and d.ok and d.d_hns > 0:
        p0 = baseline.p_idle_w
        net = net_energy_j(e, dt, p0)
        row.update({"energy_cpu_pkg_net_j": net, "power_cpu_pkg_net_avg_w": net / dt, "p_idle_w_used": p0,
                    "idle_n_windows": baseline.n, "idle_std_w": baseline.p_idle_std_w, "net_status": "computed",
                    "nature_net": NATURE_NET})
        if res["u_e_j"] is not None:
            sd = baseline.p_idle_std_w
            u_idle = dt * (sd / math.sqrt(baseline.n)) if (baseline.n > 1 and math.isfinite(sd)) else 0.0
            row["energy_net_u_j"] = math.sqrt(res["u_e_j"] ** 2 + u_idle ** 2)
    else:
        row.update({"energy_cpu_pkg_net_j": None, "power_cpu_pkg_net_avg_w": None, "p_idle_w_used": None,
                    "net_status": "no_baseline", "nature_net": NATURE_NET})
    if ram is not None and dt > 0:
        e_ram = ram.energy_j(dt)
        row.update({"energy_ram_modelled_j": e_ram, "ram_power_model_w": ram.power_w, "ram_model_source": ram.source,
                    "energy_ram_net_j": 0.0, "ram_net_nature": RAM_NET_NATURE, "nature_ram": NATURE_RAM,
                    "energy_total_hybrid_j": e + e_ram if d.ok else float("nan"), "nature_hybrid": NATURE_HYBRID})
    else:
        row.update({"energy_ram_modelled_j": None, "ram_power_model_w": None, "energy_total_hybrid_j": None,
                    "nature_ram": NATURE_RAM})
    for k, v in d.diag_j().items():
        row["diag_" + k.replace("RAPL_Package0_", "").lower() + "_j"] = v      # diagnostic uniquement (hors totaux)
    return row


# ----------------------------------------------------------------------------------------------- CLI
def _make_backend(kind: str) -> CounterBackend:
    if kind == "windows":
        return WindowsEmiBackend()
    if kind == "sim":
        return SimulatedBackend(power_w=4.0, update_period_s=0.005, quantum_pwh=2000.0, latency_s=0.0005,
                                noise_pwh=3000.0)
    raise SystemExit(f"backend inconnu : {kind}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VCM-EnergyMap V6 : diagnostic du compteur d'énergie (latence, granularité, bruit)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose", help="caractérise le compteur (machine AU REPOS) et écrit les résultats bruts")
    d.add_argument("--backend", choices=["windows", "sim"], default="windows")
    d.add_argument("--out", required=True, help="dossier NOUVEAU (refuse un dossier non vide)")
    d.add_argument("--latency-n", type=int, default=300)
    d.add_argument("--granularity-s", type=float, default=5.0)
    d.add_argument("--noise-durations", default="0.5,1,2,5")
    d.add_argument("--noise-reps", type=int, default=6)
    d.add_argument("--with-load", action="store_true", help="ajoute le bruit sous charge (1 thread, boucle active)")
    s = sub.add_parser("selftest", help="exécute la caractérisation sur le backend SIMULÉ (aucune mesure réelle)")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        a = ap.parse_args(["diagnose", "--backend", "sim", "--out", os.path.join(os.getcwd(), "_v6_selftest_sim_out"),
                           "--granularity-s", "1", "--noise-durations", "0.1,0.2,0.4", "--noise-reps", "4"])
    out = a.out
    if os.path.exists(out) and os.listdir(out):
        print(f"[REFUSÉ] {out} existe et n'est pas vide : aucun écrasement", file=sys.stderr)
        return 2
    try:
        backend = _make_backend(a.backend)
    except BackendUnavailable as e:
        print(f"[BACKEND INDISPONIBLE] {e}", file=sys.stderr)
        return 3
    os.makedirs(out, exist_ok=True)
    reader = EnergyReader(backend)
    print(f"Backend : {backend.describe()}")
    print("La machine doit être AU REPOS (aucune autre expérience, branchée secteur, applications fermées).")
    ch = characterise(reader, latency_n=a.latency_n, granularity_s=a.granularity_s,
                      noise_durations_s=[float(x) for x in a.noise_durations.split(",")], noise_reps=a.noise_reps,
                      with_load=a.with_load)
    ch.save(os.path.join(out, "counter_characterisation.json"))
    print("latence de lecture :", ch.read_latency)
    print("granularité        :", ch.granularity)
    for n in ch.noise:
        print("bruit              :", n["condition"], n["fit"])
    adq = ch.adequacy()
    print("adéquation         :", "OK" if adq["ok"] else "INADÉQUATE -> " + "; ".join(adq["reasons"]))
    print("Écrit :", os.path.join(out, "counter_characterisation.json"))
    if backend.is_simulated:
        print("RAPPEL : backend SIMULÉ -> ceci n'est PAS une caractérisation de votre matériel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
