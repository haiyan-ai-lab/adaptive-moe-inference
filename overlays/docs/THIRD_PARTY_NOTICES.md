# Third-party provenance for the published overlays

This release-specific note describes only the material represented by the two
published overlays. It is not a snapshot of a later Deltafin notice file and
does not replace any upstream license.

## Deltafin

The overlays are derived from [gavamedia/deltafin](https://github.com/gavamedia/deltafin)
at public base commit
[`905d8ed145776a75e08344094dc5ed819dca775f`](https://github.com/gavamedia/deltafin/tree/905d8ed145776a75e08344094dc5ed819dca775f).
Deltafin is licensed under the MIT terms and notices preserved byte-for-byte in
[`overlays/LICENSE.deltafin`](../LICENSE.deltafin). The pinned upstream
[README](https://github.com/gavamedia/deltafin/blob/905d8ed145776a75e08344094dc5ed819dca775f/README.md)
and [optimization notes](https://github.com/gavamedia/deltafin/blob/905d8ed145776a75e08344094dc5ed819dca775f/OPTIMIZATIONS.md)
provide the reconstruction context.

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

## Explicit exclusions

This public overlay package does not include any model checkpoint, Rust/Cargo
workspace or LibTorch native runtime. Claims about those components from later
Deltafin revisions are not part of this release provenance record.
