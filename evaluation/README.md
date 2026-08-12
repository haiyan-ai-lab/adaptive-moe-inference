# structural68 + DSpark evaluation

The scripts in [`spark/`](spark/) run an explicit P0/P1 comparison:

- P0: the existing Python structural68 row-INT8 path with DSpark disabled.
- P1: the same target path with the optional native K3-DSpark bridge enabled.

P1 is performance-qualified only when its completion token IDs match P0 and
all resource, backend and diagnostic gates pass. The published measurement
scope and results are in
[`../reports/v0.4/python-structural68-dspark.md`](../reports/v0.4/python-structural68-dspark.md).

The paired runner defaults to the qualified measurement configuration:
`K3_DSPARK_TARGET_COMMIT=row-exact-T`, `K3_ROW_EXACT_T=1` and
`K3_KDA_RECURRENT_T=1`. It also requires exact P0/P1 Token IDs, zero runtime
disables and the system-level no-swap-growth gate; these qualification rules
cannot be relaxed in this publication runner. The runtime itself remains
conservative and does not load DSpark unless `K3_UAG_DRAFT=native-dspark` plus
the external bridge and checkpoint paths are explicitly supplied.

The qualified performance prompt is published at
[`prompts/math-short.prompt.txt`](prompts/math-short.prompt.txt). The release
runner sets `K3_SPEC_AUDIT=0`; manual runs must set the same value for a
comparable performance measurement because the runtime's conservative `auto`
mode enables diagnostic auditing whenever speculative decoding is active.

Credentials, model paths and raw events remain deliberately absent from Git.
Supply them through the documented environment variables and retain raw
evidence under an ignored local directory. The K3 and K3-DSpark checkpoints
must be obtained separately under their respective licenses.
