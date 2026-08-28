from rdkit import Chem

from pocketdiffugen.synthesis.planner import SynthesisPlanner
from pocketdiffugen.synthesis.retrosynthesis import HeuristicRetrosynthesisEngine
from pocketdiffugen.synthesis.sa_score import SAScorer


def test_heuristic_retro_finds_route_for_simple_amide(benzamide_mol):
    # benzoic acid (9 heavy atoms) and aniline (7) are the two disconnection
    # products; threshold=9 lets both count as purchasable building blocks.
    engine = HeuristicRetrosynthesisEngine(purchasable_max_heavy_atoms=9)
    route = engine.plan(Chem.MolToSmiles(benzamide_mol), max_steps=3)
    assert route.feasible
    assert route.num_steps >= 1
    assert route.steps[0]["reaction"] == "amide_hydrolysis"


def test_heuristic_retro_gives_up_within_step_budget():
    # aromatic ring alone has no matching disconnection template and isn't a
    # trivially small building block under a very strict size cutoff
    engine = HeuristicRetrosynthesisEngine(purchasable_max_heavy_atoms=0)
    route = engine.plan("c1ccccc1", max_steps=2)
    assert route.feasible is False


def test_synthesis_planner_accepts_easy_molecule(benzamide_mol):
    planner = SynthesisPlanner(
        retro_engine=HeuristicRetrosynthesisEngine(purchasable_max_heavy_atoms=9),
        sa_scorer=SAScorer(backend="heuristic"),
        sa_threshold=6.0,
        max_steps=3,
    )
    verdict = planner.evaluate(benzamide_mol)
    assert verdict.accepted
    assert verdict.route.num_steps <= 3


def test_synthesis_planner_rejects_invalid_molecule():
    planner = SynthesisPlanner(retro_engine=HeuristicRetrosynthesisEngine())
    verdict = planner.evaluate(None)
    assert not verdict.accepted


def test_filter_candidates_splits_accepted_and_rejected(benzamide_mol):
    planner = SynthesisPlanner(
        retro_engine=HeuristicRetrosynthesisEngine(purchasable_max_heavy_atoms=9),
        sa_scorer=SAScorer(backend="heuristic"),
        sa_threshold=6.0,
    )
    accepted, rejected = planner.filter_candidates([benzamide_mol, None])
    assert len(accepted) == 1
    assert len(rejected) == 1
