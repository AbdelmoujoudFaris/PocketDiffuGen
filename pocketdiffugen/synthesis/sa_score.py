"""Synthetic accessibility scoring.

Backends, in preference order:
  1. `sascorer` (Ertl & Schuffenhauer, 2009) if the user has installed RDKit's
     Contrib `SA_Score` module (ships with RDKit's source tree, not always
     with the pip wheel) -- gives the standard 1 (easy) - 10 (hard) score.
  2. SYBA (Voršilák et al., 2020), if the `syba` package is installed.
  3. A dependency-light heuristic fallback based on RDKit descriptors
     (ring complexity, stereocenters, macrocycles, size), rescaled to the same
     1-10 range. This is a coarse proxy, NOT the published SAscore -- it exists
     so the pipeline always produces *some* synthesizability signal even
     without the optional fragment-contribution data files, and is clearly
     labelled as such in its output.

Call `SAScorer().batch_score(mols)` to get an array of scores; lower is more
synthesizable in every backend (matching the original SAscore convention).
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class SAScorer:
    def __init__(self, backend: str = "auto") -> None:
        self.backend = self._resolve_backend(backend)

    def _resolve_backend(self, backend: str) -> str:
        if backend != "auto":
            return backend
        try:
            import sascorer  # type: ignore  # noqa: F401

            return "sascorer"
        except ImportError:
            pass
        try:
            import syba  # type: ignore  # noqa: F401

            return "syba"
        except ImportError:
            pass
        logger.warning(
            "Neither the RDKit Contrib `sascorer` nor `syba` is installed; "
            "falling back to a heuristic synthesizability proxy. For "
            "publication-quality SA scores, install RDKit's Contrib/SA_Score "
            "module (see docs/getting_started.md)."
        )
        return "heuristic"

    def score(self, mol) -> float:
        if mol is None:
            return 10.0  # worst score for an undecodable/invalid molecule
        if self.backend == "sascorer":
            import sascorer  # type: ignore

            return float(sascorer.calculateScore(mol))
        if self.backend == "syba":
            from syba.syba import SybaClassifier  # type: ignore

            if not hasattr(self, "_syba_model"):
                self._syba_model = SybaClassifier()
                self._syba_model.fitDefaultScore()
            # SYBA scores are "higher = more synthesizable"; invert & rescale
            # onto the same 1-10 (lower is better) convention as SAscore.
            raw = self._syba_model.predict(mol=mol)
            return float(np.clip(5.5 - raw / 20.0, 1.0, 10.0))
        return self._heuristic_score(mol)

    def _heuristic_score(self, mol) -> float:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        n_atoms = mol.GetNumHeavyAtoms()
        n_rings = rdMolDescriptors.CalcNumRings(mol)
        n_stereo = len(list(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)))
        n_macrocycles = sum(1 for r in mol.GetRingInfo().AtomRings() if len(r) > 8)
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        frac_csp3 = rdMolDescriptors.CalcFractionCSP3(mol)

        complexity = (
            0.02 * n_atoms
            + 0.35 * n_rings
            + 0.45 * n_stereo
            + 1.2 * n_macrocycles
            + 0.8 * n_spiro
            + 0.8 * n_bridgehead
            - 0.5 * frac_csp3  # more sp3 (less flat/aromatic-heavy) is mildly easier
        )
        return float(np.clip(1.0 + complexity, 1.0, 10.0))

    def batch_score(self, mols: list) -> np.ndarray:
        return np.array([self.score(m) for m in mols], dtype=np.float32)
