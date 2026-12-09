# -*- coding: utf-8 -*-
"""
v6_simulation.py -- COMPOSANTS SIMULÉS pour les tests de V6. AUCUNE valeur produite ici n'est une mesure.

`SimulatedCodec` reproduit la STRUCTURE D'APPELS du codec réel (noms de stages, accumulateurs `prof.add` des boucles
entrelacées, ordre I/P/p_order) d'après `base_codec.py` et `entropy_codec.py`, avec des durées courtes et une puissance
simulée connue par composant (`SimulatedBackend.set_power`). Il permet de tester la chaîne complète
(profileur -> segments -> composants -> énergies) contre une vérité terrain connue, sans le vrai codec, sans torch et sans EMI.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import v6_energy as E

DEFAULT_POWER_W: Dict[str, float] = {
    "align": 3.0, "analysis": 9.0, "hyper_analysis": 8.0, "z_quantize": 4.0, "z_pmf": 4.5, "z_coding": 4.0, "cond_net": 7.0,
    "y_quantize": 5.0, "loop": 6.0, "synthesis": 10.0, "crop_clamp": 3.0, "motion_estimation": 11.0, "motion_compensation": 9.0,
    "motion_prediction": 7.5, "glue": 2.5,
}


class SimulatedCodec:
    """mode = 'enc' ou 'dec'. Reproduit la logique p_order de base_codec.py : p_order=1 à chaque image I ; +1 après chaque P ;
    `motion_prediction` n'existe que si p_order > 1."""

    def __init__(self, mode: str, backend: E.SimulatedBackend, stage_s: float = 0.02, loop_s: float = 0.08,
                 powers: Optional[Dict[str, float]] = None, extra_stage: Optional[str] = None):
        assert mode in ("enc", "dec")
        self.mode, self.backend = mode, backend
        self.stage_s, self.loop_s = stage_s, loop_s
        self.powers = dict(DEFAULT_POWER_W, **(powers or {}))
        self.extra_stage = extra_stage                  # stage supplémentaire inconnu (test des composants « non mappés »)
        self._p_order = 1
        self.truth: List[Tuple[str, float, float, float]] = []      # (nom, watts, t0, t1) en perf_counter

    # -- primitives
    def _stage(self, prof, name: str, kind: str, dur: Optional[float] = None) -> None:
        w = self.powers[kind]
        self.backend.set_power(w)
        t0 = time.perf_counter()
        with prof.stage(name):
            time.sleep(self.stage_s if dur is None else dur)
        self.truth.append((name, w, t0, time.perf_counter()))
        self.backend.set_power(self.powers["glue"])

    def _loop(self, prof, adds: Tuple[Tuple[str, float], ...]) -> None:
        """Boucle entrelacée : AUCUN stage ; les temps des sous-opérations sont ajoutés après coup (comme le codec réel)."""
        w = self.powers["loop"]
        self.backend.set_power(w)
        t0 = time.perf_counter()
        time.sleep(self.loop_s)
        t1 = time.perf_counter()
        for name, frac in adds:
            prof.add(name, self.loop_s * frac)
        self.truth.append(("loop", w, t0, t1))
        self.backend.set_power(self.powers["glue"])

    # -- branches
    def _enc_branch(self, prof, tag: str) -> None:
        self._stage(prof, f"{tag}_analysis", "analysis")
        self._stage(prof, f"{tag}_hyper_analysis", "hyper_analysis")
        self._stage(prof, f"{tag}_z_quantize", "z_quantize")
        self._stage(prof, f"{tag}_z_pmf", "z_pmf")
        self._stage(prof, f"{tag}_z_rangecode", "z_coding")
        self._stage(prof, f"{tag}_cond_net", "cond_net")
        self._stage(prof, f"{tag}_y_quantize", "y_quantize")
        if tag == "I":
            self._loop(prof, (("I_y_context_net", 0.5), ("I_y_pmf", 0.25), ("I_y_rangecode", 0.15)))
        else:
            self._loop(prof, ((f"{tag}_y_pmf", 0.5), (f"{tag}_y_rangecode", 0.4)))
        self._stage(prof, f"{tag}_synthesis", "synthesis")

    def _dec_branch(self, prof, tag: str) -> None:
        self._stage(prof, f"{tag}_z_pmf", "z_pmf")
        self._stage(prof, f"{tag}_z_rangedecode", "z_coding")
        self._stage(prof, f"{tag}_z_dequantize", "z_quantize")
        self._stage(prof, f"{tag}_cond_net", "cond_net")
        if tag == "I":
            self._loop(prof, (("I_y_context_net", 0.5), ("I_y_pmf", 0.25), ("I_y_rangedecode", 0.15)))
        else:
            self._loop(prof, ((f"{tag}_y_pmf", 0.5), (f"{tag}_y_rangedecode", 0.4)))
            self._stage(prof, f"{tag}_y_dequantize", "y_quantize")
        self._stage(prof, f"{tag}_synthesis", "synthesis")

    # -- images
    def encode_frame(self, idx: int, gop: int, prof) -> None:
        if idx % gop == 0:
            self._p_order = 1
            self._stage(prof, "align", "align")
            self._enc_branch(prof, "I")
            if self.extra_stage:
                self._stage(prof, self.extra_stage, "glue")
            self._stage(prof, "crop_clamp", "crop_clamp")
            return
        self._stage(prof, "align", "align")
        self._stage(prof, "motion_estimation", "motion_estimation")
        if self._p_order > 1:
            self._stage(prof, "motion_prediction", "motion_prediction")
        self._enc_branch(prof, "M")
        self._stage(prof, "motion_compensation", "motion_compensation")
        self._enc_branch(prof, "R")
        self._stage(prof, "crop_clamp", "crop_clamp")
        self._p_order += 1

    def decode_frame(self, idx: int, gop: int, prof) -> None:
        if idx % gop == 0:
            self._p_order = 1
            self._dec_branch(prof, "I")
            self._stage(prof, "crop_clamp", "crop_clamp")
            return
        self._stage(prof, "align", "align")
        if self._p_order > 1:
            self._stage(prof, "motion_prediction", "motion_prediction")
        self._dec_branch(prof, "M")
        self._stage(prof, "motion_compensation", "motion_compensation")
        self._dec_branch(prof, "R")
        self._stage(prof, "crop_clamp", "crop_clamp")
        self._p_order += 1


def make_reader(power_w: float = 2.0, update_period_s: float = 0.0005, quantum_pwh: float = 20.0,
                latency_s: float = 0.0002, noise_pwh: float = 0.0, seed: int = 0):
    """Lecteur SIMULÉ prêt à l'emploi : (backend, reader)."""
    be = E.SimulatedBackend(power_w=power_w, update_period_s=update_period_s, quantum_pwh=quantum_pwh,
                            latency_s=latency_s, noise_pwh=noise_pwh, seed=seed)
    return be, E.EnergyReader(be)
