# PocketDiffuGEN

3D pocket-conditioned equivariant diffusion for target-specific de novo drug design, with a closed-loop synthesis-feasibility planner and a comprehensive preclinical analysis pipeline.

See the [project README](https://github.com/AbdelmoujoudFaris/PocketDiffuGen#readme) for the full overview, or jump straight to:

- [Architecture](architecture.md) — how the diffusion model, RL fine-tuning, and synthesis planner fit together
- [Getting Started](getting_started.md) — installation, external tool setup, first end-to-end run
- [Benchmarks](benchmarks.md) — how to run real, reproducible comparisons against baselines
- [API Reference](api_reference.md) — generated from docstrings

!!! note "What's implemented vs. what needs your compute"
    Every module in this repository is real, working code with unit tests. What it does **not** include: pre-trained model checkpoints, or filled-in benchmark numbers against DrugGEN/Pocket2Mol/TargetDiff. Producing either requires GPU training on CrossDocked2020/PDBbind, which is outside the scope of a documentation repository. See the README's "Honesty notes" section for the precise boundary.
