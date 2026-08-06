# Security Policy

## Secrets and private infrastructure

真实凭据只能保存在 Git 忽略的本地文件中。禁止提交账号密码、访问密钥、Cookie、私钥、内部会话原文、客户数据或足以还原私人基础设施的配置。

如果秘密曾进入 Git，即使随后删除文件，也应视为已经泄露：立即轮换凭据，并从整个 Git 历史中清理，而不是只增加一次删除提交。

## Reporting a vulnerability

请使用 GitHub 的[私密安全公告入口](https://github.com/haiyan-ai-lab/adaptive-moe-inference/security/advisories/new)报告漏洞，不要在公开 Issue 中发布可利用细节或凭据。在完成风险评估和修复前，请避免公开披露。

报告时请提供受影响版本、复现条件、潜在影响和建议缓解方式；请勿附带真实密钥、客户数据或不必要的内部环境信息。
