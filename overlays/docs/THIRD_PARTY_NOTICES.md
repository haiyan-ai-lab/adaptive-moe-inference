# Third-party provenance for the published overlays

This release-specific note describes only the material represented by the three
published overlays. It is not a snapshot of a later Deltafin notice file and
does not replace any upstream license.

## Deltafin

The legacy exact and pruning overlays are derived from
[gavamedia/deltafin](https://github.com/gavamedia/deltafin) at public base
[`905d8ed145776a75e08344094dc5ed819dca775f`](https://github.com/gavamedia/deltafin/tree/905d8ed145776a75e08344094dc5ed819dca775f).
The native structural68 overlay is derived from public base
[`f590b7d3b7f0643998008aebf979a6f42c7fba59`](https://github.com/gavamedia/deltafin/tree/f590b7d3b7f0643998008aebf979a6f42c7fba59).
Deltafin's MIT terms and accompanying notices are preserved byte-for-byte for
both bases in [`LICENSE.deltafin`](../LICENSE.deltafin) and
[`LICENSE.deltafin-native`](../LICENSE.deltafin-native). Exact reconstruction
metadata is recorded in [`manifest.json`](../manifest.json).

## flash-linear-attention semantics

The preserved Deltafin license credits `flash-linear-attention` for the
pure-PyTorch FLA semantics used by the reconstructed base checkout:
[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
Copyright 2023–2026 Songlin Yang, Yu Zhang and Zhiyuan Li, MIT License.

## Moonshot Kimi K3 external materials

Deltafin setup code references Moonshot Kimi K3 modeling files, tokenizer data
and weights obtained separately from Git. This repository does not distribute
those model files or weights. Users who obtain them must review and comply with
the [Moonshot Kimi K3 license](https://huggingface.co/moonshotai/Kimi-K3/blob/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721/LICENSE).

## Inferact Kimi K3 DSpark external materials

The optional native bridge can load
[`Inferact/Kimi-K3-DSpark`](https://huggingface.co/Inferact/Kimi-K3-DSpark/tree/cf6b8244620e7ea4b0651d214f28e89eac75bed6)
at revision `cf6b8244620e7ea4b0651d214f28e89eac75bed6`. The checkpoint is
licensed separately under its published Kimi K3 License. No DSpark weight,
configuration, tokenizer or model-card file is included here.

## Native build dependencies

The native overlay contains Rust and C++ source derived from the pinned
Deltafin base and project-authored bridge changes. Building it requires an
operator-supplied Rust/Cargo toolchain, PyTorch/LibTorch and CUDA environment.
Those toolchains and binary distributions remain external and retain their own
licenses.

## Explicit exclusions

This public overlay package does not include any model checkpoint, model
weight, virtual environment, LibTorch binary, CUDA toolkit binary or compiled
native artifact. Source reconstruction does not itself establish that an
arbitrary machine can reproduce the GB10 full-model measurement unchanged.
