# Contributing

**English** | [简体中文](CONTRIBUTING.zh-CN.md)

Thank you for contributing to this project. Before submitting code or documentation, verify that the change is suitable for public release, reproducible, and free of credentials or internal data.

Except for third-party material with clearly identified provenance, submitting an original contribution means that you agree to provide it under the Apache License 2.0.

## Working practices

1. Keep each change focused on one clear purpose; do not mix in unrelated formatting or opportunistic refactoring.
2. Capture a baseline before optimizing. Compare the result using the same data, concurrency, sampling parameters, and statistical method.
3. Include tests for code changes, raw measurements and reproduction commands for performance changes, and link and fact checks for documentation changes.
4. Experiments must state the hardware, software versions, model and weight format, inference parameters, input distribution, warm-up procedure, and measurement window.
5. Third-party code, models, data, and images must identify their source, version, and license. Do not submit material whose redistribution rights have not been established.
6. Update `environment-lock.json` whenever the runtime environment changes. Commit only allowlisted fields and verification results, never raw environment dumps.

## Commit convention

Use Conventional Commits:

```text
<type>(optional-scope): <imperative summary>
```

Common types:

- `feat`: new capability
- `fix`: bug fix
- `perf`: performance improvement supported by measurements
- `refactor`: internal change with no intended external behavior change
- `test`: tests and benchmarks
- `docs`: documentation and technical reports
- `build` / `ci`: build and continuous-integration changes
- `chore`: other maintenance

Examples:

```text
perf(runtime): reduce scheduler overhead at batch size 8
docs(report): add reproducible baseline methodology
```

The commit body should explain why the change is needed. Performance commits must also include the test environment, before-and-after measurements, and quality-regression results. Do not hide failed experiments merely to create a clean history; record their findings in experiment logs or report appendices.

## Pull request checklist

- The scope and motivation are clear.
- Tests or verification steps are reproducible.
- The change contains no `.env.local`, password, token, private key, internal address, or private-session content.
- No unauthorized operations were performed on private infrastructure,
  services or storage.
- Performance claims come from measurements and state their statistical method and uncertainty.
- Related documentation, change records, and technical reports are updated.
