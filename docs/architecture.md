# Architecture

## Overview

```mermaid
flowchart TB
    subgraph Input
        PDB[Protein structure<br/>PDB / AlphaFold model]
    end

    PDB --> PD[Pocket detection]
    PD --> FEAT[Pocket featurization]
    FEAT --> PE[PocketEncoder]
    PE --> DIFF[EquivariantDiffusionModel]
    NOISE[Gaussian noise] --> DIFF
    DIFF --> SAMPLER[DiffusionSampler]
    SAMPLER --> DECODE[decode_to_mols]
    DECODE --> PLANNER[SynthesisPlanner]
    PLANNER --> ANALYSIS[Analysis suite]
    ANALYSIS --> REPORT[HTML report]
```

## Pocket encoding

`pocketdiffugen.models.pocket_encoder.PocketEncoder` consumes a protein pocket's atoms (element one-hot, residue one-hot, optionally an ESM-2 embedding broadcast per residue) and 3D coordinates. It runs a plain (non-generative) `EGNN` stack over a k-NN graph and returns per-atom scalar embeddings (rotation/translation invariant, since only scalar outputs are read) plus the original coordinates.

## The diffusion model

`pocketdiffugen.models.equivariant_diffusion.EquivariantDiffusionModel` denoises a ligand's atom types and 3D coordinates jointly, conditioned on the fixed pocket embedding, using a continuous-time variance-preserving cosine schedule (`DiffusionSchedule`). The denoiser runs a single `EGNN` over the union graph of {noisy ligand atoms} ∪ {pocket context atoms}; pocket nodes pass messages but are never updated, which keeps the whole system equivariant to a rigid transform of the pocket+ligand frame.

Classifier-free guidance (`pocketdiffugen.models.guidance.classifier_free_guidance`) is implemented by replacing the pocket embedding with a learned null token with some probability during training, then combining conditional and unconditional predictions at sampling time: `eps = (1+w) * eps_cond - w * eps_uncond`.

## Sampling and RL fine-tuning

`pocketdiffugen.generation.sampler.DiffusionSampler` implements the standard DDPM/"Variational Diffusion Models" posterior directly in terms of the schedule's cumulative `alpha_bar(t)`. For RL fine-tuning, the sampler can record every intermediate latent state during a frozen rollout (`record_states=True`); a separate `score_trajectory` pass re-evaluates the log-probability of each *fixed* transition under the current (updating) model parameters. This DDPO-style split (Black et al., 2023) is what makes the PPO-clipped surrogate in `pocketdiffugen.training.rl_finetune.ReinforceFineTuner` valid across multiple gradient steps on the same batch of trajectories — it does not resample a fresh, independent trajectory for the "current policy" side of the ratio.

## Composite reward

`pocketdiffugen.training.reward.CompositeReward` combines whichever reward components are configured: RDKit-exact ones (QED, Lipinski, logP window, internal diversity) always work; learned ones (binding affinity, ADMET) require a configured predictor and raise `PredictorNotConfiguredError` otherwise. `pareto_front_ranks` offers a weight-free alternative (non-dominated sorting) for exploring trade-offs directly instead of collapsing them into one scalar.

## SynthesisPlanner

`pocketdiffugen.synthesis.planner.SynthesisPlanner` accepts a molecule only if its SAscore is below a threshold **and** a retrosynthetic route of bounded length was found. `HeuristicRetrosynthesisEngine` is a local, dependency-light single-step-template search (amide/ester hydrolysis, reductive amination, Williamson ether, Suzuki, Buchwald-Hartwig) that terminates once every fragment is "simple enough" (a heavy-atom-count heuristic, or a real `BuildingBlockCatalog` lookup). Stronger backends (`IBMRXNEngine`, `ASKCOSEngine`) wrap the real APIs and require credentials/a hosted instance.

## Feedback loop

`pocketdiffugen.feedback.assay_feedback` closes the loop: `AssayFeedbackStore` accumulates real experimental results (IC50, toxicity, solubility); `SurrogateAffinityModel` (RandomForest on Morgan fingerprints) refits on that accumulated data and implements the same `BindingAffinityPredictor` interface the RL reward expects — so real wet-lab data directly shapes what the next generation batch optimizes for.
