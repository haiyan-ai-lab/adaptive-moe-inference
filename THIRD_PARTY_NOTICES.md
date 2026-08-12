# Third-Party Notices

This project is distributed under the Apache License 2.0. This file records the provenance and required attribution of included third-party material; it is not the project license.

## Deltafin

Files under `overlays/deltafin-exact/`, `overlays/deltafin-pruning/` and
`overlays/deltafin-native-structural68/` are derived from
[gavamedia/deltafin](https://github.com/gavamedia/deltafin).

- Copyright: 2026 GAVAMEDIA Corporation
- Upstream license form: MIT license with flash-linear-attention and Kimi K3 notices
- Base commits and snapshot hashes: [`overlays/manifest.json`](overlays/manifest.json)
- Upstream license at the legacy base: [`overlays/LICENSE.deltafin`](overlays/LICENSE.deltafin)
- Upstream license at the native base: [`overlays/LICENSE.deltafin-native`](overlays/LICENSE.deltafin-native)
- Release-specific provenance note: [`overlays/docs/THIRD_PARTY_NOTICES.md`](overlays/docs/THIRD_PARTY_NOTICES.md)

Both upstream `LICENSE` snapshots are preserved byte-for-byte. The native
structural68 overlay combines modified upstream files with project-authored
implementation and tests. The upstream MIT terms remain attached to derived
material; this project's original contributions are provided under
Apache-2.0. Neither notice changes the repository-level project license.

## Moonshot Kimi K3

The handoff code references Moonshot Kimi K3 model metadata, weights and modeling material obtained outside Git. No `k3pkg/`, `k3-meta/`, `fla/`, model-weight or checkpoint directory is included in this repository. Users who obtain those external materials must review and comply with the [Moonshot Kimi K3 license](https://huggingface.co/moonshotai/Kimi-K3/blob/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721/LICENSE). The release-specific boundary is recorded in the provenance note linked above.

## Inferact Kimi K3 DSpark

The structural68 speculative-decoding path can use the external
[`Inferact/Kimi-K3-DSpark`](https://huggingface.co/Inferact/Kimi-K3-DSpark/tree/cf6b8244620e7ea4b0651d214f28e89eac75bed6)
checkpoint at revision `cf6b8244620e7ea4b0651d214f28e89eac75bed6`.
Its published `LICENSE` is the Kimi K3 License and identifies Moonshot AI as
the copyright holder. This repository does not redistribute that checkpoint,
its weights or its model-card files. Users must obtain them separately and
comply with the applicable license terms.
