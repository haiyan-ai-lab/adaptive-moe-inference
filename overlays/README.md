# Deltafin Kimi K3 overlays

This directory publishes reproducible Deltafin deltas without vendoring full
upstream checkouts.

## Provenance

- Project license: Apache-2.0; see the repository root `LICENSE`.
- Upstream: <https://github.com/gavamedia/deltafin>
- Overlay bases:

  | Overlay | Public base commit | Scope |
  |---|---|---|
  | `deltafin-exact` | `905d8ed145776a75e08344094dc5ed819dca775f` | legacy exact handoff snapshot |
  | `deltafin-pruning` | `905d8ed145776a75e08344094dc5ed819dca775f` | legacy structural68 handoff snapshot plus DSpark integration |
  | `deltafin-native-structural68` | `f590b7d3b7f0643998008aebf979a6f42c7fba59` | native target and DSpark bridge delta |
- Exact source snapshot commit: `0519f636b641ed9d14b602a2ef5e423360812313` (local checkpoint; audit identifier only).
- Pruning source snapshot commit: `c7a020cff09024ee590a53a5ab9698377cb77fd0` (local checkpoint; audit identifier only).
- Both base `LICENSE` snapshots are preserved as `LICENSE.deltafin` and
  `LICENSE.deltafin-native`; `docs/THIRD_PARTY_NOTICES.md` is this release's
  provenance note.
- Exact file counts, source patch hashes and sanitization notes are recorded in `manifest.json`.

The source machine was not modified while taking the two legacy snapshots. The
native overlay was developed in an isolated worktree and validated separately.
Model weights, expert files, virtual environments, raw benchmark directories,
private service information and machine-specific paths are intentionally
excluded.

The release-specific provenance note documents the source and exclusion boundary of the imported material. It does not designate MIT as this repository's project license.

## Reconstruct a checkout

The public base commit is available from GitHub by SHA but is no longer on the current `main` reference chain, so an explicit fetch is required. The checked-in helper performs clone, fetch, checkout, overlay application and final tree-hash verification:

```bash
python3 tools/reconstruct_deltafin_overlay.py deltafin-exact /tmp/deltafin-exact
python3 tools/reconstruct_deltafin_overlay.py deltafin-pruning /tmp/deltafin-pruning
python3 tools/reconstruct_deltafin_overlay.py deltafin-native-structural68 /tmp/deltafin-native-structural68
```

The equivalent manual sequence for either overlay is:

```bash
git clone --no-checkout https://github.com/gavamedia/deltafin.git TARGET
git -C TARGET fetch origin BASE_COMMIT
git -C TARGET checkout --detach BASE_COMMIT
rsync -a overlays/OVERLAY/ TARGET/
```

Choose `BASE_COMMIT` from the table above. The helper is authoritative if a
future overlay records deleted paths because it applies them before verifying
the final tree hash.

Set `DELTAFIN_PYTHON` to the target environment's Python executable before
running shell entrypoints. The repository does not supply model weights. The
measured Spark stack for the Python structural68 + DSpark result is recorded
in [`../reports/v0.4/environment.json`](../reports/v0.4/environment.json).

On the locked DGX Spark image, NVCC is installed outside the default non-login `PATH`; build the native CUDA backend from a reconstructed checkout with:

```bash
NVCC=/usr/local/cuda/bin/nvcc python3 tools/build_native.py --cuda=on
```

## Evidence status

The included baseline summaries and quality oracles in the two legacy
overlays came from the handoff working trees. They are useful for locating and
repeating experiments, but remain `handoff candidate` evidence until the
corresponding raw events, environment lock and model manifest are revalidated
under this repository's benchmark contract.

The native structural68 overlay includes source and contract tests. Those
tests establish the active physical-layer roster, fail-closed state
transactions and the optional bridge boundary. They do not by themselves
establish full-model correctness or performance; those claims require the
separately recorded full-model run. K3 and K3-DSpark checkpoints are external.

Private absolute paths were changed to relative paths or environment-controlled Python selection. Deployment-specific protected processes are supplied through `DELTAFIN_PROTECTED_PROCESS_PATTERN` for shell launchers and `DELTAFIN_PROTECTED_PROCESS_MARKERS` for Python guards; no private process name is embedded in the public defaults. The unsanitized source snapshot is retained locally only and is identified by hashes in `manifest.json`.
