"""Chemical-space projections (UMAP/t-SNE) and lightweight structure/pose
rendering helpers used by the HTML report.
"""
from __future__ import annotations

import base64
from io import BytesIO

import numpy as np


def morgan_fingerprint_matrix(mols: list, n_bits: int = 2048) -> np.ndarray:
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray

    mat = np.zeros((len(mols), n_bits), dtype=np.float32)
    for i, m in enumerate(mols):
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        ConvertToNumpyArray(fp, arr)
        mat[i] = arr
    return mat


def chemical_space_projection(
    generated_mols: list,
    reference_mols: list | None = None,
    method: str = "umap",
    random_state: int = 0,
) -> dict[str, np.ndarray]:
    """Project generated (+ optional reference) molecules into 2D. Returns
    {"generated_xy": (N,2), "reference_xy": (M,2) or None}."""
    all_mols = generated_mols + (reference_mols or [])
    fps = morgan_fingerprint_matrix(all_mols)

    if method == "umap":
        import umap

        reducer = umap.UMAP(random_state=random_state)
    elif method == "tsne":
        from sklearn.manifold import TSNE

        reducer = TSNE(random_state=random_state, init="pca")
    else:
        raise ValueError(f"Unknown projection method: {method}")

    coords = reducer.fit_transform(fps)
    n_gen = len(generated_mols)
    return {
        "generated_xy": coords[:n_gen],
        "reference_xy": coords[n_gen:] if reference_mols else None,
    }


def mol_to_svg_base64(mol, size: tuple[int, int] = (300, 300)) -> str:
    """2D depiction as a base64-encoded SVG data URI, embeddable directly in
    an HTML report with no external image files."""
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D

    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    if mol is not None:
        Draw.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def property_histogram_png_base64(values: np.ndarray, title: str, xlabel: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.hist(values, bins=30)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def pose_viewer_html(protein_pdb_path: str, ligand_pdbqt_or_sdf_path: str) -> str:
    """A self-contained NGL Viewer HTML snippet for a docked pose, loading both
    files as inline data (via NGL's `addStructure` from Blob) so the report
    stays a single portable HTML file. Requires the NGL.js library, referenced
    via CDN -- viewing this HTML offline needs network access for that script."""
    with open(protein_pdb_path, encoding="utf-8") as fh:
        protein_data = fh.read()
    with open(ligand_pdbqt_or_sdf_path, encoding="utf-8") as fh:
        ligand_data = fh.read()

    protein_b64 = base64.b64encode(protein_data.encode("utf-8")).decode("ascii")
    ligand_ext = "sdf" if ligand_pdbqt_or_sdf_path.endswith(".sdf") else "pdb"
    ligand_b64 = base64.b64encode(ligand_data.encode("utf-8")).decode("ascii")

    return f"""
<div id="ngl-viewport" style="width:500px; height:400px;"></div>
<script src="https://cdn.jsdelivr.net/npm/ngl@2.0.0-dev.39/dist/ngl.js"></script>
<script>
  var stage = new NGL.Stage("ngl-viewport");
  var protBlob = new Blob([atob("{protein_b64}")], {{type: "text/plain"}});
  var ligBlob = new Blob([atob("{ligand_b64}")], {{type: "text/plain"}});
  stage.loadFile(protBlob, {{ext: "pdb"}}).then(function (comp) {{
    comp.addRepresentation("cartoon", {{color: "chainid"}});
  }});
  stage.loadFile(ligBlob, {{ext: "{ligand_ext}"}}).then(function (comp) {{
    comp.addRepresentation("licorice");
    comp.autoView();
  }});
</script>
"""
