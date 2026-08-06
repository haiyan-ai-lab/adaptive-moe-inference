# Third-Party Notices

This project is distributed under the Apache License 2.0. This file records the provenance and required attribution of included third-party material; it is not the project license.

## Deltafin

Files under `overlays/deltafin-exact/` and `overlays/deltafin-pruning/` are derived from [gavamedia/deltafin](https://github.com/gavamedia/deltafin).

- Copyright: 2026 GAVAMEDIA Corporation
- Upstream license form: MIT license with flash-linear-attention and Kimi K3 notices
- Base commits and snapshot hashes: [`overlays/manifest.json`](overlays/manifest.json)
- Exact upstream base license and notices: [`overlays/LICENSE.deltafin`](overlays/LICENSE.deltafin)
- Release-specific provenance note: [`overlays/docs/THIRD_PARTY_NOTICES.md`](overlays/docs/THIRD_PARTY_NOTICES.md)

The exact upstream `LICENSE` from base commit `905d8ed145776a75e08344094dc5ed819dca775f` is preserved locally. Its presence does not change the repository-level project license from Apache-2.0.

## Moonshot Kimi K3

The handoff code references Moonshot Kimi K3 model metadata, weights and modeling material obtained outside Git. No `k3pkg/`, `k3-meta/`, `fla/`, model-weight or checkpoint directory is included in this repository. Users who obtain those external materials must review and comply with the [Moonshot Kimi K3 license](https://huggingface.co/moonshotai/Kimi-K3/blob/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721/LICENSE). The release-specific boundary is recorded in the provenance note linked above.
