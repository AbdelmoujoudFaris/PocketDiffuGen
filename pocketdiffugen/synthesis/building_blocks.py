"""Starting-material availability lookup against a purchasable building-block
catalog (e.g. a local ZINC "in-stock" subset or a MolPort export).

Two modes:
  - Local catalog: pass a CSV/text file of canonical SMILES (one per line, or
    a "smiles" column) exported from ZINC/MolPort/Enamine; lookups are exact
    canonical-SMILES set membership (fast, offline, reproducible).
  - Remote API: `MolPortAPICatalog` wraps MolPort's real search API; requires
    an API key and network access, and raises clearly if not configured.
"""
from __future__ import annotations

from pathlib import Path


class BuildingBlockCatalog:
    def __init__(self, smiles_file: str | Path | None = None) -> None:
        self._set: set[str] = set()
        if smiles_file is not None:
            self.load(smiles_file)

    def load(self, smiles_file: str | Path) -> None:
        from rdkit import Chem

        path = Path(smiles_file)
        with open(path, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if lines and lines[0].lower() in ("smiles", "canonical_smiles"):
            lines = lines[1:]
        for line in lines:
            smi = line.split(",")[0].split()[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                self._set.add(Chem.MolToSmiles(mol))

    def contains(self, smiles: str) -> bool:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        return Chem.MolToSmiles(mol) in self._set

    def __len__(self) -> int:
        return len(self._set)


class MolPortAPICatalog:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def contains(self, smiles: str) -> bool:
        if not self.api_key:
            raise RuntimeError(
                "MolPortAPICatalog requires an API key. Set it via "
                "MolPortAPICatalog(api_key=...), or use the offline "
                "`BuildingBlockCatalog` with a downloaded MolPort/ZINC export."
            )
        import requests

        resp = requests.get(
            "https://api.molport.com/api/chemical-search/search",
            params={"apikey": self.api_key, "structure": smiles, "searchtype": 4},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return bool(data.get("Molecules"))
