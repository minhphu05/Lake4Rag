# Security Policy

## Supported Versions

Lake4Rag follows [SemVer](https://semver.org/). Until we cut a 1.0 release, only the **latest minor version** receives fixes.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | yes                |
| < 0.1   | no                 |

## Reporting a Vulnerability

Please **do not open a public GitHub issue** for security problems.

Report security issues privately via one of:

1. GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability) on this repository (preferred), or
2. Email **security@lake4rag.dev** with subject `[SECURITY] <short summary>`.

A maintainer will acknowledge your report within **72 hours** and provide a more detailed response within **7 days** indicating the next steps.

## What to include

To help us triage quickly, please include as much of the following as you can:

- A clear description of the issue and its potential impact.
- Steps to reproduce (a minimal reproducer is gold).
- The Lake4Rag version, Python version, OS, and any relevant optional extras (`pgvector`, `mongodb`, `qdrant`, etc.).
- Whether the issue affects the core engine, a specific sink, or an optional integration.

## Disclosure timeline

We follow a **coordinated disclosure** model:

1. You report the issue privately.
2. We confirm and develop a fix.
3. A patched release is published on PyPI.
4. We publish a [GitHub Security Advisory](https://github.com/lake4rag/lake4rag/security/advisories) crediting the reporter (unless anonymity is requested).
5. After ~14 days we may publish a more detailed write-up.

If a fix is not feasible within 90 days of the initial report, we will work with you on an extended timeline and discuss any necessary public mitigations.

## Scope

In scope:

- The `lake4rag` Python package and all first-party sinks / parsers / embedders.
- Documentation that could mislead users into insecure configurations.
- The example pipelines under `examples/`.

Out of scope:

- Vulnerabilities in third-party dependencies — please report those upstream. We will, however, bump the affected dependency promptly.
- Misuse of credentials supplied by the user (e.g. leaking your own connection string in logs you chose to print).

## Hall of fame

We are happy to publicly credit researchers who responsibly disclose security issues. Add yourself in your report if you would like to be listed in `SECURITY-THANKS.md` after the fix ships.
