# Agent Instructions: IG-DYNOTEARS

This repository implements IG-DYNOTEARS only.

## Do

- Keep the package name `ig_dynotears`.
- Keep the core estimator self-contained; do not depend on `causalnex`.
- Preserve the Gaussian v0 objective, Fisher-weighted L1 and Fisher edge strength.
- Keep CausalDynamics and TimeGraph benchmark runners as CLI modules.
- Add tests for every behavioral change.

## Do not

- Do not reintroduce IG-SMAP-CD, S-map, SPD-state covariance geometry or BCI-specific workflows as core logic.
- Do not implement IG-DBN-CD unless explicitly requested later.
- Do not use PNG graph files as benchmark ground truth.
- Do not claim that the method handles hidden confounding.

## Validation commands

```bash
python -m pytest
python -m ig_dynotears.experiments.smoke
python -m ig_dynotears.experiments.run_causaldynamics --help
python -m ig_dynotears.experiments.run_timegraph --help
```
