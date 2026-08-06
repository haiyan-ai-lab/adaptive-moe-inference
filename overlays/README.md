# Deltafin Kimi K3 overlays

This directory freezes the Kimi K3 files changed or added during the Spark handoff without vendoring two full copies of Deltafin.

## Provenance

- Project license: Apache-2.0; see the repository root `LICENSE`.
- Upstream: <https://github.com/gavamedia/deltafin>
- Public base commit: `905d8ed145776a75e08344094dc5ed819dca775f` for both overlays.
- Exact source snapshot commit: `0519f636b641ed9d14b602a2ef5e423360812313` (local checkpoint; audit identifier only).
- Pruning source snapshot commit: `c7a020cff09024ee590a53a5ab9698377cb77fd0` (local checkpoint; audit identifier only).
- The exact base `LICENSE` is preserved as `LICENSE.deltafin`; `docs/THIRD_PARTY_NOTICES.md` is this release's provenance note.
- Exact file counts, source patch hashes and sanitization notes are recorded in `manifest.json`.

The source machine was not modified while taking the snapshot. Model weights, expert files, virtual environments, raw benchmark directories, private service information and machine-specific paths are intentionally excluded.

The release-specific provenance note documents the source and exclusion boundary of the imported material. It does not designate MIT as this repository's project license.

## Reconstruct a checkout

The public base commit is available from GitHub by SHA but is no longer on the current `main` reference chain, so an explicit fetch is required. The checked-in helper performs clone, fetch, checkout, overlay application and final tree-hash verification:

```bash
python3 tools/reconstruct_deltafin_overlay.py deltafin-exact /tmp/deltafin-exact
python3 tools/reconstruct_deltafin_overlay.py deltafin-pruning /tmp/deltafin-pruning
```

The equivalent manual sequence for either overlay is:

```bash
git clone --no-checkout https://github.com/gavamedia/deltafin.git TARGET
git -C TARGET fetch origin 905d8ed145776a75e08344094dc5ed819dca775f
git -C TARGET checkout --detach 905d8ed145776a75e08344094dc5ed819dca775f
rsync -a overlays/OVERLAY/ TARGET/
```

Set `DELTAFIN_PYTHON` to the target environment's Python executable before running shell entrypoints. The measured DGX Spark CUDA/PyTorch/Python stack and dependency versions are pinned in [`../environment-lock.json`](../environment-lock.json) and can be checked offline from the repository root with `"$DELTAFIN_PYTHON" tools/verify_environment.py`. Model weights use the checkpoint and revision named in that lock.

On the locked DGX Spark image, NVCC is installed outside the default non-login `PATH`; build the native CUDA backend from a reconstructed checkout with:

```bash
NVCC=/usr/local/cuda/bin/nvcc python3 tools/build_native.py --cuda=on
```

## Evidence status

The included baseline summaries and quality oracles came from the handoff working trees. They are useful for locating and repeating experiments, but remain `handoff candidate` evidence until the corresponding raw events, environment lock and model manifest are revalidated under this repository's benchmark contract.

Private absolute paths were changed to relative paths or environment-controlled Python selection. Deployment-specific protected processes are supplied through `DELTAFIN_PROTECTED_PROCESS_PATTERN` for shell launchers and `DELTAFIN_PROTECTED_PROCESS_MARKERS` for Python guards; no private process name is embedded in the public defaults. The unsanitized source snapshot is retained locally only and is identified by hashes in `manifest.json`.
