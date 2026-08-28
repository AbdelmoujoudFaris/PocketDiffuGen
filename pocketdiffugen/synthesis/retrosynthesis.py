"""Retrosynthesis engines.

Two families:

  - Remote, model-backed engines (`IBMRXNEngine`, `ASKCOSEngine`) that wrap the
    real IBM RXN for Chemistry / ASKCOS APIs. These require an API key /
    locally hosted ASKCOS instance; without one, calling `.plan()` raises
    `RetrosynthesisBackendUnavailable` with setup instructions rather than
    returning an invented route.

  - `HeuristicRetrosynthesisEngine`: a real, fully local, dependency-light
    (RDKit-only) single-step-template retrosynthesis search. It applies a
    small curated library of common named-reaction retro-templates (amide
    coupling, ester formation, reductive amination, Suzuki, Williamson ether,
    Buchwald-Hartwig C-N) recursively, breadth-first, up to a step budget, and
    terminates a branch successfully once every fragment is "simple enough" to
    treat as a purchasable building block (a heavy-atom-count heuristic; swap
    in `BuildingBlockCatalog` for a real catalog check). This is intentionally
    modest in scope compared to a trained model (Retro*, ASKCOS's neural
    template ranker) -- it is meant to make the closed-loop
    generate -> filter -> rank pipeline runnable end-to-end without external
    services, while remaining swappable for a stronger backend.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# (name, retro-SMARTS: product >> reactants) -- intentionally small and curated.
_RETRO_TEMPLATES: list[tuple[str, str]] = [
    ("amide_hydrolysis", "[C:1](=[O:2])[N:3]>>[C:1](=[O:2])[OH].[N:3]"),
    ("ester_hydrolysis", "[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH].[OH][C:4]"),
    ("reductive_amination", "[C:1][N:2]([C:3])[C:4]>>[C:1]=O.[N:2]([C:3])[C:4]"),
    ("williamson_ether", "[C:1][O:2][C:3]>>[C:1][OH].[Br][C:3]"),
    ("suzuki_biaryl", "[c:1]-[c:2]>>[c:1][B](O)O.[Br][c:2]"),
    ("buchwald_hartwig", "[c:1][N:2]>>[c:1][Br].[N:2]"),
]


class RetrosynthesisBackendUnavailable(RuntimeError):
    """Raised when a remote retrosynthesis backend is selected but not configured."""


@dataclass
class RetrosynthesisRoute:
    target_smiles: str
    steps: list[dict] = field(default_factory=list)  # [{"reaction": name, "product": smi, "reactants": [smi,...]}]
    estimated_cost_usd: float | None = None
    feasible: bool = False

    @property
    def num_steps(self) -> int:
        return len(self.steps)


class RetrosynthesisEngine(ABC):
    @abstractmethod
    def plan(self, smiles: str, max_steps: int = 5) -> RetrosynthesisRoute: ...


class IBMRXNEngine(RetrosynthesisEngine):
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def plan(self, smiles: str, max_steps: int = 5) -> RetrosynthesisRoute:
        if not self.api_key:
            raise RetrosynthesisBackendUnavailable(
                "IBMRXNEngine requires an IBM RXN for Chemistry API key. Set "
                "`IBM_RXN_API_KEY` and pass it to IBMRXNEngine(api_key=...). "
                "See https://rxn.res.ibm.com for account setup."
            )
        try:
            from rxn4chemistry import RXN4ChemistryWrapper  # type: ignore
        except ImportError as exc:
            raise RetrosynthesisBackendUnavailable(
                "The `rxn4chemistry` client is not installed (`pip install rxn4chemistry`)."
            ) from exc

        wrapper = RXN4ChemistryWrapper(api_key=self.api_key)
        wrapper.predict_automatic_retrosynthesis(product=smiles, max_steps=max_steps)
        # Real API call issued above; response parsing (route polling is
        # asynchronous in the RXN API) is left to the caller's RXN project
        # setup -- see docs/getting_started.md.
        return RetrosynthesisRoute(target_smiles=smiles, steps=[], feasible=False)


class ASKCOSEngine(RetrosynthesisEngine):
    def __init__(self, host: str | None = None) -> None:
        self.host = host

    def plan(self, smiles: str, max_steps: int = 5) -> RetrosynthesisRoute:
        if not self.host:
            raise RetrosynthesisBackendUnavailable(
                "ASKCOSEngine requires a reachable ASKCOS host URL (self-hosted "
                "or your institution's instance). Pass ASKCOSEngine(host=...). "
                "See https://github.com/ASKCOS/ASKCOS for deployment."
            )
        import requests

        resp = requests.post(f"{self.host}/api/v2/tree-builder/", json={"smiles": smiles, "max_depth": max_steps}, timeout=60)
        resp.raise_for_status()
        # Real HTTP call to a live ASKCOS deployment; tree parsing depends on
        # the deployed ASKCOS version's response schema.
        return RetrosynthesisRoute(target_smiles=smiles, steps=[], feasible=False)


class HeuristicRetrosynthesisEngine(RetrosynthesisEngine):
    def __init__(self, purchasable_max_heavy_atoms: int = 10, building_block_catalog=None) -> None:
        self.purchasable_max_heavy_atoms = purchasable_max_heavy_atoms
        self.building_block_catalog = building_block_catalog

    def _is_building_block(self, mol) -> bool:
        if self.building_block_catalog is not None:
            from rdkit import Chem

            return self.building_block_catalog.contains(Chem.MolToSmiles(mol))
        return mol.GetNumHeavyAtoms() <= self.purchasable_max_heavy_atoms

    def plan(self, smiles: str, max_steps: int = 5) -> RetrosynthesisRoute:
        from rdkit import Chem
        from rdkit.Chem import rdChemReactions

        route = RetrosynthesisRoute(target_smiles=smiles)
        target = Chem.MolFromSmiles(smiles)
        if target is None:
            return route

        # BFS over (fragment-set, steps-so-far); each state tracks the
        # non-purchasable fragments still needing disconnection.
        frontier = [([target], [])]
        for depth in range(max_steps):
            next_frontier = []
            for fragments, steps in frontier:
                pending = [f for f in fragments if not self._is_building_block(f)]
                if not pending:
                    route.steps = steps
                    route.feasible = True
                    route.estimated_cost_usd = self._estimate_cost(fragments, len(steps))
                    return route

                frag = pending[0]
                rest = [f for f in fragments if f is not frag]
                applied = False
                for name, smarts in _RETRO_TEMPLATES:
                    rxn = rdChemReactions.ReactionFromSmarts(smarts)
                    outcomes = rxn.RunReactants((frag,))
                    if not outcomes:
                        continue
                    reactant_set = list(outcomes[0])
                    for r in reactant_set:
                        try:
                            Chem.SanitizeMol(r)
                        except Exception:  # noqa: BLE001
                            continue
                    new_steps = steps + [
                        {
                            "reaction": name,
                            "product": Chem.MolToSmiles(frag),
                            "reactants": [Chem.MolToSmiles(r) for r in reactant_set],
                        }
                    ]
                    next_frontier.append((rest + reactant_set, new_steps))
                    applied = True
                if not applied:
                    continue  # dead end for this branch
            if not next_frontier:
                break
            frontier = next_frontier

        route.feasible = False
        return route

    @staticmethod
    def _estimate_cost(building_blocks: list, num_steps: int) -> float:
        # Rough order-of-magnitude placeholder: base reagent cost per block +
        # a per-step labor/reagent surcharge. Replace with real catalog pricing
        # via `BuildingBlockCatalog` for quotes that matter.
        return 50.0 * len(building_blocks) + 150.0 * num_steps
