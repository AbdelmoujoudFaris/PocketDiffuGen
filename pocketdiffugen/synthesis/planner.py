"""SynthesisPlanner: the closed-loop bridge between generation and real-world
feasibility described in the project design -- every generated molecule is
scored for synthetic accessibility AND given a concrete proposed
retrosynthetic route *before* it is allowed onto the candidate list.

A molecule passes (`PlannerVerdict.accepted = True`) only if:
    SAscore < sa_threshold   AND   a route of <= max_steps steps was found.
"""
from __future__ import annotations

from dataclasses import dataclass

from pocketdiffugen.synthesis.retrosynthesis import RetrosynthesisEngine, RetrosynthesisRoute
from pocketdiffugen.synthesis.sa_score import SAScorer


@dataclass
class PlannerVerdict:
    smiles: str
    sa_score: float
    route: RetrosynthesisRoute
    accepted: bool
    reason: str


class SynthesisPlanner:
    def __init__(
        self,
        retro_engine: RetrosynthesisEngine,
        sa_scorer: SAScorer | None = None,
        sa_threshold: float = 4.5,
        max_steps: int = 5,
    ) -> None:
        self.retro_engine = retro_engine
        self.sa_scorer = sa_scorer or SAScorer()
        self.sa_threshold = sa_threshold
        self.max_steps = max_steps

    def evaluate(self, mol) -> PlannerVerdict:
        from rdkit import Chem

        if mol is None:
            return PlannerVerdict("", 10.0, RetrosynthesisRoute(""), False, "invalid molecule")

        smiles = Chem.MolToSmiles(mol)
        sa = self.sa_scorer.score(mol)
        if sa >= self.sa_threshold:
            return PlannerVerdict(smiles, sa, RetrosynthesisRoute(smiles), False, f"SAscore {sa:.2f} >= {self.sa_threshold}")

        route = self.retro_engine.plan(smiles, max_steps=self.max_steps)
        if not route.feasible or route.num_steps > self.max_steps:
            return PlannerVerdict(smiles, sa, route, False, "no retrosynthetic route <= max_steps found")

        return PlannerVerdict(smiles, sa, route, True, "passed SA and retrosynthesis filters")

    def filter_candidates(self, mols: list) -> tuple[list[PlannerVerdict], list[PlannerVerdict]]:
        """Returns (accepted, rejected) verdicts for a batch of RDKit Mols."""
        verdicts = [self.evaluate(m) for m in mols]
        accepted = [v for v in verdicts if v.accepted]
        rejected = [v for v in verdicts if not v.accepted]
        return accepted, rejected
