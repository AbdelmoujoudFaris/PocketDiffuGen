"""Novelty & IP analysis: Bemis-Murcko scaffold extraction/novelty (exact,
RDKit-only) and patent-conflict screening against SureChEMBL (a real API call
requiring network access; there is no offline SureChEMBL mirror bundled here).
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def murcko_scaffold(mol) -> str | None:
    from rdkit.Chem import MolToSmiles
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return MolToSmiles(scaffold)
    except Exception:  # noqa: BLE001
        return None


def scaffold_novelty(mols: list, reference_mols: list) -> dict:
    """Fraction of generated scaffolds absent from the reference (e.g. training)
    set's scaffold pool, plus the full per-molecule scaffold list."""
    gen_scaffolds = [murcko_scaffold(m) for m in mols]
    ref_scaffolds = {murcko_scaffold(m) for m in reference_mols} - {None}

    valid = [s for s in gen_scaffolds if s is not None]
    novel = [s for s in valid if s not in ref_scaffolds]
    novelty_fraction = len(novel) / len(valid) if valid else 0.0

    return {
        "scaffolds": gen_scaffolds,
        "n_unique_scaffolds": len(set(valid)),
        "scaffold_novelty_fraction": novelty_fraction,
    }


def patent_novelty_search(smiles: str, surechembl_api_url: str | None = None, timeout: float = 30.0) -> dict:
    """Fingerprint/substructure search against SureChEMBL to flag potential IP
    conflicts. Makes a real HTTP request to SureChEMBL's public search API --
    requires network access. Without a configured URL, raises rather than
    silently reporting "no conflicts found" (a false negative would be worse
    than an explicit error here).
    """
    if surechembl_api_url is None:
        raise RuntimeError(
            "patent_novelty_search requires `surechembl_api_url` (SureChEMBL's "
            "public REST search endpoint, https://www.surechembl.org/). This "
            "makes a live network call and is not cached/mocked, since a "
            "stale or fabricated patent-conflict result could be actively "
            "misleading for IP decisions."
        )
    import requests

    resp = requests.get(surechembl_api_url, params={"query": smiles}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    hits = data.get("results", data.get("hits", []))
    return {"smiles": smiles, "n_hits": len(hits), "hits": hits}
