# Semantic Versioning Strategy for Lake4Rag

> **Verdict:** Lake4Rag follows **SemVer 2.0.0** strictly **after 1.0**.
> The Lake4Rag pre-1.0 phase is intentionally short: alpha (`0.1.x`)
> for the first 3 months → beta (`0.5.x`) once the public API is
> frozen → `1.0.0` GA the moment we commit to that API. **Public API
> means anything documented in the API reference and anything
> reachable via `from lake4rag import …`** — internals (`_private`,
> `lake4rag._internal.*`) are *never* under SemVer.

---

## 1. The SemVer 2.0.0 Spec — One Page

Given a version `MAJOR.MINOR.PATCH`:

| Bump   | Meaning                                                                     | When to use it                                                          |
| ------ | --------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| MAJOR  | **Backwards-incompatible** API changes                                      | Removing a public function, changing a function's signature, renaming a config key, raising a previously-silently-handled error |
| MINOR  | **Backwards-compatible** new functionality                                  | New parser, new sink, new optional parameter with a default, new entry-point group |
| PATCH  | **Backwards-compatible** bug fixes and *internal* refactors                 | Fixing a chunker overlap bug, perf improvement, dependency upgrade that doesn't change behavior |

Pre-release identifiers append after a `-`:

```
0.1.0-alpha.1     # very early
0.5.0-beta.3      # API frozen, hardening
1.0.0-rc.1        # release candidate
1.0.0             # GA
```

Build metadata appears after a `+` (rare; ignored for precedence):

```
1.2.3+sha.5114f85
```

> Source: [SemVer 2.0.0 official spec](https://semver.org/).

### Precedence rule (the one most people get wrong)

`1.0.0-alpha < 1.0.0-alpha.1 < 1.0.0-alpha.beta < 1.0.0-beta < 1.0.0-beta.2 < 1.0.0-beta.11 < 1.0.0-rc.1 < 1.0.0`

**Pre-release versions sort *before* the non-pre-release.** A user with
a `>=1.0.0` constraint will *not* receive `1.0.0-rc.1`. That is the
whole point of pre-release identifiers.

---

## 2. The Pre-1.0 Conundrum (and Why It's Not a Free-For-All)

The SemVer spec famously says:

> *"Major version zero (0.y.z) is for initial development. Anything MAY
>  change at any time. The public API SHOULD NOT be considered stable."*

In practice, ecosystems have evolved a softer convention that we
recommend Lake4Rag adopt:

| Phase       | Range          | Rules of engagement                                                       |
| ----------- | -------------- | ------------------------------------------------------------------------- |
| **alpha**   | `0.1.x – 0.4.x` | API is fluid. Breaking changes in any release. Document in CHANGELOG.    |
| **beta**    | `0.5.x – 0.9.x` | API is *frozen for the public surface*. Breaking changes only on MINOR bumps (`0.6.0`, `0.7.0`). PATCH (`0.5.1`) is **never** breaking. |
| **GA**      | `1.0.0+`       | Strict SemVer. Breaking ⇒ MAJOR.                                          |

This soft convention is the same one used by HTTPX, Poetry, Polars
(pre-1.0), and Pydantic v1.

> Source: [PEP 440 — Version identification and dependency specification](https://peps.python.org/pep-0440/),
> [python-semver docs](https://python-semver.readthedocs.io/en/latest/).

---

## 3. Lake4Rag Roadmap to 1.0

| Version           | Tagline                                  | Required for release                                                                |
| ----------------- | ---------------------------------------- | ----------------------------------------------------------------------------------- |
| `0.1.0-alpha.1`   | "Hello, world"                           | Bronze→Silver→Gold pipeline runs on local files; pgvector sink works                |
| `0.2.0`           | "BYOP wired"                             | Entry-point plugin discovery; `BaseParser`/`BaseEmbedder`/`BaseSink` contracts ABI-stable from here on |
| `0.3.0`           | "S3 + cloud"                             | S3 ingestor; CDF-based incremental sync; CLI                                        |
| `0.4.0`           | "Three real sinks"                       | pgvector + Qdrant + Milvus all integration-tested in CI                             |
| `0.5.0-beta.1`    | "API freeze"                             | Public API documented, deprecation policy adopted, CHANGELOG complete               |
| `0.5.x → 0.9.x`   | "Hardening"                              | Bug fixes, perf, real-world feedback. **No public API changes.**                    |
| `1.0.0-rc.1`      | "Last call"                              | Two-week public RC window. Only critical bugfixes accepted.                         |
| `1.0.0`           | "GA"                                     | Production-ready. SLA: deprecations supported for 2 minor versions.                 |

**Cadence target:** alpha = "as fast as we can ship usefully", beta =
"4-week minor releases", post-1.0 = "6-week minor releases, patch as
needed".

---

## 4. What Counts as a "Breaking Change"

This is the most important table in this whole document. *Memorize it.*

### Breaking (⇒ MAJOR after 1.0; MINOR during beta)

- Removing or renaming a public function/class/method.
- Removing or renaming a public parameter, even with a deprecation warning.
- Changing the *type* of a public parameter or return value.
- Adding a *required* parameter to a public function.
- Removing or renaming a YAML config key.
- Removing or renaming an entry-point group (e.g., `lake4rag.sinks`).
- Tightening type narrowing in a way that previously-working
  third-party plugins now fail at import.
- Raising an exception in a code path that previously returned a value
  (or vice versa).
- Bumping `requires-python` (e.g., dropping Python 3.10 support).
- Changing the on-disk schema of Bronze/Silver/Gold tables in a
  non-additive way.
- Changing the wire schema we send to a vector store (different
  embedding column name, different distance metric default, …).

### Non-breaking (⇒ MINOR)

- Adding a new public function, class, or method.
- Adding an *optional* parameter (with a sensible default) to a public function.
- Adding a new YAML config key (with a sensible default).
- Adding a new entry-point group.
- Adding a new field to a Pydantic model with a default.
- New Bronze/Silver/Gold *columns*, additive only.
- New optional dependency / extra.

### Non-breaking (⇒ PATCH)

- Internal refactor with no observable behavior change.
- Bug fix that aligns behavior with documented contract.
- Performance improvement.
- Doc-only change.
- Pinning a transitive dep more loosely.

### Special cases

- **Security fix.** Bump PATCH (or MINOR if it requires a behavior
  change) and mark `[SECURITY]` in CHANGELOG. Backport to the latest
  two MINOR series.
- **Behavior change that's "obviously wrong before"** (e.g., `chunker
  was silently dropping the last chunk`). Bump PATCH but loudly
  document it. This *is* a behavior change but the contract was
  always intended to be otherwise.

---

## 5. Deprecation Policy

The contract Lake4Rag offers users post-1.0:

> *We support deprecated APIs for **at minimum two MINOR versions**
> after the deprecation announcement. Removal happens in a MAJOR
> release.*

Concretely, if `lake4rag.sinks.legacy_pg` is deprecated in `1.4.0`:

1. **`1.4.0`** — `legacy_pg` still works; emits `DeprecationWarning`
   with a clear migration message. Marked `Deprecated` in API docs.
2. **`1.5.0`, `1.6.0`** — same; warning continues.
3. **`2.0.0`** — `legacy_pg` may be removed.

### Mechanically — how to deprecate

```python
# src/lake4rag/sinks/legacy_pg.py
import warnings

from lake4rag.sinks.pgvector import PgVectorSink

class LegacyPgSink(PgVectorSink):
    """Deprecated alias for PgVectorSink.

    .. deprecated:: 1.4
       Use :class:`lake4rag.sinks.pgvector.PgVectorSink` directly.
       This alias will be removed in 2.0.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LegacyPgSink is deprecated since Lake4Rag 1.4 and will be "
            "removed in 2.0. Use lake4rag.sinks.pgvector.PgVectorSink instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
```

For *function parameter* deprecations, prefer the
[`typing_extensions.deprecated`](https://docs.python.org/3/library/warnings.html#warnings.deprecated)
decorator (Python 3.13+) or `warnings.warn(stacklevel=2)`.

### Tracking deprecations

Keep `docs/deprecations.md` as a living document:

```md
# Deprecations

## Removed
| Symbol                   | Deprecated in | Removed in | Replacement                                |
| ------------------------ | ------------- | ---------- | ------------------------------------------ |
| `lake4rag.legacy_pg`     | 1.4.0         | 2.0.0      | `lake4rag.sinks.pgvector.PgVectorSink`     |

## Active deprecations
| Symbol                   | Deprecated in | Planned removal | Replacement                                |
| ------------------------ | ------------- | --------------- | ------------------------------------------ |
| `Pipeline.run_sync()`    | 1.6.0         | 2.0.0           | `Pipeline.run()` (now async-by-default)    |
```

---

## 6. Pre-Release Suffixes — alpha / beta / rc

Use them. They're cheap, they signal intent, and they let users
opt-in:

```bash
# user wants stable
pip install lake4rag                 # gets latest stable

# user wants to preview the next release
pip install --pre lake4rag           # gets 1.0.0-rc.1 if newer than 0.9.x

# user explicitly wants a specific pre-release
pip install lake4rag==1.0.0rc1
```

uv, Poetry, and pip all respect SemVer pre-release semantics.

### When to cut a pre-release

| Suffix    | Trigger                                                          |
| --------- | ---------------------------------------------------------------- |
| `alpha.N` | Anytime during pre-1.0 if you want feedback on a *fluid* API      |
| `beta.N`  | API frozen, but expecting bugs / perf work                       |
| `rc.N`    | "We think this is shippable; please try it." 1–2 weeks of soak.  |

Don't combine — `1.0.0-beta.3-rc.1` is not a thing.

---

## 7. Git Tagging Strategy

```
v0.1.0-alpha.1
v0.1.0-alpha.2
v0.2.0
...
v0.5.0-beta.1
v0.5.0
...
v1.0.0-rc.1
v1.0.0
v1.0.1
v1.1.0
```

Rules:

- **Always prefix with `v`.** This is the `setuptools-scm` convention
  and what `astral-sh/setup-uv` and most CI tooling expects.
- **Annotated tags only.** `git tag -a v1.0.0 -m "Lake4Rag 1.0.0"`.
  Lightweight tags lose metadata.
- **Sign tags.** `git tag -s v1.0.0 -m "Lake4Rag 1.0.0"` (requires GPG key).
  This goes in CONTRIBUTING.md and SECURITY.md.
- **GitHub Releases mirror the tag.** Auto-generate release notes from
  CHANGELOG. Mark "pre-release" for any tag with a `-` suffix.

---

## 8. Mechanizing Version Bumps with `uv`

uv supports SemVer-style version manipulation directly:

```bash
uv version --bump patch         # 1.2.3 → 1.2.4
uv version --bump minor         # 1.2.3 → 1.3.0
uv version --bump major         # 1.2.3 → 2.0.0
uv version --bump prerelease    # 1.0.0-rc.1 → 1.0.0-rc.2
uv version 1.0.0-rc.1           # set explicitly
```

These edit `[project].version` in `pyproject.toml` *and* refresh
`uv.lock`. Commit the result.

For a fully-automated release, a `make release MINOR=true` target:

```makefile
release:
	@if [ "$$(git status --porcelain)" ]; then echo "tree dirty"; exit 1; fi
	uv version --bump $(LEVEL)
	NEW_VER=$$(uv version --short)
	git add pyproject.toml uv.lock
	git commit -m "chore: release v$$NEW_VER"
	git tag -s -a "v$$NEW_VER" -m "Lake4Rag v$$NEW_VER"
	git push origin main "v$$NEW_VER"
	# the publish.yml workflow is triggered by the tag
```

---

## 9. CHANGELOG ↔ SemVer

Every release **must** have a `CHANGELOG.md` entry. The structure
mirrors SemVer categories:

```md
## [1.4.0] - 2026-08-15

### Added
- New `QdrantSink` with cloud-mode support.

### Changed
- Increased default `chunk_size` from 400 to 512.  *(non-breaking, governed by config)*

### Deprecated
- `LegacyPgSink` — use `PgVectorSink`. Will be removed in 2.0.

### Fixed
- `RecursiveChunker` no longer drops trailing whitespace-only chunks.

### Security
- Bumped `httpx` to 0.28 (CVE-2026-XXXXX).
```

[Keep a Changelog](https://keepachangelog.com/) is the canonical format.

---

## 10. Detecting Accidental Breakage in CI

Manual SemVer discipline is fallible. Automate it:

### `pyright --verifytypes`

Catches public-API type changes:

```bash
pyright --verifytypes lake4rag --ignoreexternal
```

### `griffe-check`

[griffe](https://mkdocstrings.github.io/griffe/) can compare the
public API surface between two refs:

```bash
griffe check lake4rag --against v1.3.0 --against-path /tmp/old/src --search src
# exits non-zero if there's a breaking change
```

We wire this into PR CI: any breaking change must be accompanied by
a `MAJOR-bump` label, otherwise CI fails.

### `tox` matrix against the *previous* major

We keep a job that installs the latest 1.x release alongside the
current main and runs a small smoke test from the older test suite
against the new code. Catches API drift before a release goes out.

---

## 11. The "0.x is forever" Anti-Pattern

Don't be the project that's stuck on `0.99.0` for three years. Cutting
1.0 is a **commitment**, not a marketing event. The criteria:

- Public API has been stable for ≥3 minor releases.
- Documentation matches reality, including a Concepts section.
- Two third-party adopters in production (or at least loud
  prototypes) so we know we haven't shipped anti-ergonomic APIs.
- Deprecation policy is documented (this file).
- CHANGELOG is complete back to `0.1.0`.

**If those are checked, ship 1.0.** The library is more credible at
1.0 than at 0.97.

---

## 12. References

- [Semantic Versioning 2.0.0 — semver.org](https://semver.org/)
- [PEP 440 — Version identification](https://peps.python.org/pep-0440/)
- [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
- [python-semver library](https://python-semver.readthedocs.io/)
- [PyPI version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/)
- [griffe — API diff for Python](https://mkdocstrings.github.io/griffe/)
- [setuptools-scm — derive versions from git tags](https://setuptools-scm.readthedocs.io/)
- [pyright --verifytypes docs](https://microsoft.github.io/pyright/#/type-stubs?id=verifying-type-completeness)

---

## 13. Lake4Rag Action Items

1. Adopt the **alpha → beta → 1.0** roadmap above and publish it as a
   pinned GitHub issue (`Roadmap to 1.0`). Visibility builds trust.
2. Set up `griffe check` + `pyright --verifytypes` as required CI
   checks the moment we cut `0.5.0-beta.1`. Manual SemVer discipline
   doesn't scale.
3. Adopt **Keep a Changelog** format and enforce a `CHANGELOG.md` diff
   in every PR via a CI lint (e.g., `changelog-enforcer` action).
4. Use `uv version --bump` + a tagged release as the *only* sanctioned
   release path. No manual `pyproject.toml` edits at the eleventh hour.
5. Document the deprecation policy *prominently* in `docs/policies/`
   from day 1 — enterprise adopters read this before they pip install.
