"""Composite multi-objective reward for RL fine-tuning of the diffusion model.

Design: every objective is a `RewardComponent` that maps a batch of RDKit Mols
(+ optional protein context) to a float per molecule in a *fixed, known range*
(mostly [0, 1], higher is better). Components fall into two categories:

  1. Deterministic, RDKit-only components (QED, Lipinski, logP window, TPSA,
     internal diversity). These are real, exact computations -- no placeholders.
  2. Learned/external components (binding affinity surrogate, ADMET classifiers,
     patent-novelty search, retrosynthesis feasibility). These are defined as
     abstract interfaces (`BindingAffinityPredictor`, `ADMETPredictor`, ...).
     Without a configured backend they raise `PredictorNotConfiguredError`
     rather than silently returning a fabricated score -- callers must either
     supply a trained checkpoint / API key, or explicitly exclude that
     objective from the active weight set.

`CompositeReward` combines whichever components are configured into a single
scalar via user-specified weights (a "target profile"), and `pareto_front_ranks`
offers a weight-free alternative (non-dominated sorting) for exploring
trade-offs instead of collapsing them to one number.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class PredictorNotConfiguredError(RuntimeError):
    """Raised when an RL reward objective needs a learned/external predictor
    that hasn't been supplied, instead of silently returning a fake score."""


# ---------------------------------------------------------------------------
# Deterministic RDKit-based components
# ---------------------------------------------------------------------------

def qed_reward(mols: list) -> np.ndarray:
    from rdkit.Chem import QED

    return np.array([QED.qed(m) if m is not None else 0.0 for m in mols], dtype=np.float32)


def lipinski_reward(mols: list) -> np.ndarray:
    """1.0 minus 0.25 per Lipinski Rule-of-Five violation (MW>500, logP>5,
    HBD>5, HBA>10) -- i.e. 1.0 for zero violations, 0.0 for four."""
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    scores = []
    for m in mols:
        if m is None:
            scores.append(0.0)
            continue
        violations = 0
        violations += Descriptors.MolWt(m) > 500
        violations += Crippen.MolLogP(m) > 5
        violations += Lipinski.NumHDonors(m) > 5
        violations += Lipinski.NumHAcceptors(m) > 10
        scores.append(1.0 - 0.25 * violations)
    return np.array(scores, dtype=np.float32)


def logp_window_reward(mols: list, lo: float = 1.0, hi: float = 3.5) -> np.ndarray:
    """Reward peaks at 1.0 inside [lo, hi] (a common oral-bioavailability
    window) and decays linearly outside it."""
    from rdkit.Chem import Crippen

    scores = []
    for m in mols:
        if m is None:
            scores.append(0.0)
            continue
        logp = Crippen.MolLogP(m)
        if lo <= logp <= hi:
            scores.append(1.0)
        else:
            dist = (lo - logp) if logp < lo else (logp - hi)
            scores.append(float(max(0.0, 1.0 - dist / 3.0)))
    return np.array(scores, dtype=np.float32)


def internal_diversity_penalty(mols: list) -> np.ndarray:
    """Per-molecule penalty for being highly similar (Tanimoto, Morgan r=2) to
    others in the same batch -- discourages mode collapse. Returns values in
    [0, 1], where 1.0 means "maximally distinct from the rest of the batch"."""
    from rdkit import DataStructs
    from rdkit.Chem import AllChem

    fps = []
    for m in mols:
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None)

    n = len(fps)
    scores = np.ones(n, dtype=np.float32)
    for i in range(n):
        if fps[i] is None:
            scores[i] = 0.0
            continue
        sims = []
        for j in range(n):
            if i == j or fps[j] is None:
                continue
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
        if sims:
            scores[i] = 1.0 - float(np.mean(sims))
    return scores


# ---------------------------------------------------------------------------
# Learned / external component interfaces (require configuration)
# ---------------------------------------------------------------------------

class BindingAffinityPredictor(ABC):
    """Surrogate pKd/pIC50 predictor, e.g. a GNINA CNN score head or an
    EquiBind-style pose+affinity model, run against a fixed pocket."""

    @abstractmethod
    def predict(self, mols: list, pocket_pdb_path: str) -> np.ndarray:
        """Return predicted binding affinity reward in [0, 1] per molecule."""


class ADMETPredictor(ABC):
    """One or more trained ADMET classifiers/regressors (hERG, CYP450, Ames,
    hepatotoxicity, BBB permeability, solubility, PPB). Implementations should
    wrap local models (preferred, for reproducibility) or a documented remote
    API such as ADMETLab 2.0."""

    @abstractmethod
    def predict(self, mols: list) -> dict[str, np.ndarray]:
        """Return a dict of endpoint name -> array of scores in [0, 1]
        (higher = more favorable) per molecule."""


class UnconfiguredBindingAffinityPredictor(BindingAffinityPredictor):
    def predict(self, mols: list, pocket_pdb_path: str) -> np.ndarray:
        raise PredictorNotConfiguredError(
            "No binding-affinity surrogate is configured. Train/point to a "
            "GNINA CNN-score or EquiBind-style model and pass it as "
            "`binding_affinity_predictor=` to CompositeReward, or drop "
            "`binding_affinity` from RewardWeights."
        )


class UnconfiguredADMETPredictor(ADMETPredictor):
    def predict(self, mols: list) -> dict[str, np.ndarray]:
        raise PredictorNotConfiguredError(
            "No ADMET predictor is configured. Point `admet_predictor=` at a "
            "local classifier (see pocketdiffugen.analysis.admet) or a "
            "documented ADMETLab 2.0 API wrapper, or drop `admet` from "
            "RewardWeights."
        )


# ---------------------------------------------------------------------------
# Weighting & combination
# ---------------------------------------------------------------------------

@dataclass
class RewardWeights:
    """A user-specified "target profile". Any weight set to 0 disables that
    objective (and its predictor need not be configured)."""

    qed: float = 1.0
    lipinski: float = 1.0
    logp_window: float = 0.5
    diversity: float = 0.5
    synthetic_accessibility: float = 1.0
    binding_affinity: float = 0.0
    admet: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    def normalized(self) -> dict[str, float]:
        d = {k: v for k, v in self.__dict__.items() if k != "extra" and v != 0.0}
        d.update({k: v for k, v in self.extra.items() if v != 0.0})
        total = sum(abs(v) for v in d.values()) or 1.0
        return {k: v / total for k, v in d.items()}


@dataclass
class CompositeReward:
    weights: RewardWeights
    binding_affinity_predictor: BindingAffinityPredictor | None = None
    admet_predictor: ADMETPredictor | None = None
    sa_scorer: object | None = None  # pocketdiffugen.synthesis.sa_score.SAScorer

    def __call__(self, mols: list, pocket_pdb_path: str | None = None) -> dict[str, np.ndarray]:
        w = self.weights.normalized()
        components: dict[str, np.ndarray] = {}

        if "qed" in w:
            components["qed"] = qed_reward(mols)
        if "lipinski" in w:
            components["lipinski"] = lipinski_reward(mols)
        if "logp_window" in w:
            components["logp_window"] = logp_window_reward(mols)
        if "diversity" in w:
            components["diversity"] = internal_diversity_penalty(mols)
        if "synthetic_accessibility" in w:
            if self.sa_scorer is None:
                raise PredictorNotConfiguredError(
                    "synthetic_accessibility weight > 0 but no `sa_scorer` was "
                    "provided. Pass pocketdiffugen.synthesis.sa_score.SAScorer()."
                )
            # SAScorer returns 1 (easy) - 10 (hard); rescale to a [0, 1] reward
            # (higher = more synthesizable) to match every other component.
            raw_sa = self.sa_scorer.batch_score(mols)
            components["synthetic_accessibility"] = np.clip(1.0 - (raw_sa - 1.0) / 9.0, 0.0, 1.0)
        if "binding_affinity" in w:
            predictor = self.binding_affinity_predictor or UnconfiguredBindingAffinityPredictor()
            components["binding_affinity"] = predictor.predict(mols, pocket_pdb_path)
        if "admet" in w:
            predictor = self.admet_predictor or UnconfiguredADMETPredictor()
            admet_scores = predictor.predict(mols)
            components["admet"] = np.mean(np.stack(list(admet_scores.values()), axis=0), axis=0)

        total = np.zeros(len(mols), dtype=np.float32)
        for name, weight in w.items():
            if name in components:
                total += weight * components[name]
        components["total"] = total
        return components


def pareto_front_ranks(objective_matrix: np.ndarray) -> np.ndarray:
    """Non-dominated sorting. `objective_matrix`: (N, M), higher-is-better on
    every column. Returns an int array of front indices per molecule (0 = the
    Pareto-optimal front, 1 = the next front once the first is removed, ...).
    """
    n = objective_matrix.shape[0]
    remaining = set(range(n))
    ranks = np.full(n, -1, dtype=int)
    front = 0
    while remaining:
        current_front = []
        for i in remaining:
            dominated = False
            for j in remaining:
                if i == j:
                    continue
                if np.all(objective_matrix[j] >= objective_matrix[i]) and np.any(
                    objective_matrix[j] > objective_matrix[i]
                ):
                    dominated = True
                    break
            if not dominated:
                current_front.append(i)
        for i in current_front:
            ranks[i] = front
            remaining.remove(i)
        front += 1
    return ranks
