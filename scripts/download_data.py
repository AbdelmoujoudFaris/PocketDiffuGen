"""Dataset download helpers.

Both CrossDocked2020 and PDBbind are large, license-gated datasets that
cannot be silently re-hosted or auto-downloaded by this script -- it prints
the real, current instructions/links and (for ChEMBL, which is open) performs
a real download.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path
from urllib.request import urlretrieve

CHEMBL_SQL_DUMP_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_35_chemreps.txt.gz"
)


def download_chembl_smiles(out_path: str) -> None:
    """Downloads ChEMBL's plain SMILES + ID representation file (small,
    no license gate) and decompresses it. Update `CHEMBL_SQL_DUMP_URL` if
    a newer ChEMBL release has moved the file."""
    out_path = Path(out_path)
    gz_path = out_path.with_suffix(out_path.suffix + ".gz")
    print(f"Downloading {CHEMBL_SQL_DUMP_URL} ...")
    urlretrieve(CHEMBL_SQL_DUMP_URL, gz_path)
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink()
    print(f"Wrote {out_path}")


def print_crossdocked_instructions() -> None:
    print(
        "CrossDocked2020 (Francoeur et al., 2020) is distributed by the gnina "
        "project and is large (~50 GB types files + structures). Instructions:\n"
        "  https://github.com/gnina/models/tree/master/data/CrossDocked2020\n"
        "After downloading, point `scripts/preprocess_dataset.py --dataset crossdocked2020` "
        "at the extracted directory."
    )


def print_pdbbind_instructions() -> None:
    print(
        "PDBbind requires free academic registration before download:\n"
        "  http://www.pdbbind.org.cn/download.php\n"
        "After downloading the 'general set' + 'refined set', point "
        "`scripts/preprocess_dataset.py --dataset pdbbind` at the extracted directory."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["chembl", "crossdocked2020", "pdbbind"], required=True)
    parser.add_argument("--out", default="data/raw/chembl_smiles.txt", help="Output path (chembl only).")
    args = parser.parse_args()

    if args.dataset == "chembl":
        download_chembl_smiles(args.out)
    elif args.dataset == "crossdocked2020":
        print_crossdocked_instructions()
    elif args.dataset == "pdbbind":
        print_pdbbind_instructions()
