# Security Policy

**English** | [简体中文](SECURITY.zh-CN.md)

## Supported versions

This repository does not currently maintain a separate versioned release line. Security fixes target the latest code on the default `main` branch; older commits are not maintained separately.

| Version | Support status |
|---|---|
| Latest `main` | Supported |
| Older commits | No separate maintenance |

## Secrets and private infrastructure

Real credentials must be kept only in local files ignored by Git. Never commit usernames or passwords, access keys, cookies, private keys, raw private-session transcripts, customer data, or configuration sufficient to reconstruct private infrastructure.

If a secret ever enters Git, treat it as compromised even if the file is later deleted: rotate the credential immediately and remove it from the entire Git history rather than adding only a deletion commit.

## Reporting a vulnerability

Report vulnerabilities through GitHub's [private security advisory form](https://github.com/haiyan-ai-lab/adaptive-moe-inference/security/advisories/new). Do not publish exploitable details or credentials in a public issue. Avoid public disclosure until risk assessment and remediation are complete.

Include the affected version or commit, reproduction conditions, potential impact, and suggested mitigations. Do not attach real keys, customer data, or unnecessary details about internal environments. Reports are welcome in English or Simplified Chinese.
