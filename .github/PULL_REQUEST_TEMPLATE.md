<!--
Thanks for contributing to Lake4Rag!
Please fill in this template so reviewers can move quickly.
-->

## Summary

<!-- 1-3 sentences. What does this PR do, and why? -->

## Type of change

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing behaviour to change)
- [ ] Documentation only
- [ ] CI / tooling

## Related issues

<!-- e.g. "Fixes #123" or "Refs #456" -->

## Test plan

<!-- How did you verify this works? Commands, screenshots, links to runs. -->

- [ ] `pre-commit run --all-files` is green
- [ ] `pytest -m "not integration"` is green locally
- [ ] Added / updated tests for new behaviour
- [ ] Added / updated docs (`docs/`, `README.md`, `CHANGELOG.md`)

## Checklist

- [ ] PR title follows [Conventional Commits](https://www.conventionalcommits.org/) (e.g. `feat(sinks): add WeaviateSink`)
- [ ] Public APIs have Google-style docstrings
- [ ] No row-by-row Python loops over Polars DataFrames
- [ ] New optional dependencies are gated behind an extra in `pyproject.toml`
- [ ] `CHANGELOG.md` updated under `## [Unreleased]`

## Notes for reviewers

<!-- Anything reviewers should pay extra attention to? Trade-offs you considered? -->
