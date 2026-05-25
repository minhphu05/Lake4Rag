# MkDocs Material — Documentation Site for Lake4Rag

> **Verdict:** Use **MkDocs Material** + **mkdocstrings-python** + **mike**.
> It's the de facto standard for modern Python OSS docs (Pydantic, FastAPI,
> Polars, Hatch, uv, Typer, Rich) — fast, gorgeous, low friction, and the
> docstring-driven API reference removes the "docs vs code drift" problem.

---

## 1. Why MkDocs Material vs Sphinx vs Docusaurus

| Criterion                | **MkDocs Material**            | Sphinx + RTD               | Docusaurus 3                  |
| ------------------------ | ------------------------------ | -------------------------- | ----------------------------- |
| Markdown-native          | ✅ Pure CommonMark + Pymdown   | ❌ ReStructuredText (RST)  | ✅ MDX                         |
| Setup time               | **5 minutes**                  | 30+ minutes                | 20+ minutes                   |
| Visual quality OOTB      | **Best in class**              | Dated                      | Modern but generic            |
| Python API auto-docs     | mkdocstrings (Google/NumPy/PEP257) | autodoc (mature)       | Manual / external             |
| Dark mode                | ✅ One-click                   | Plugin-dependent           | ✅                             |
| Search quality           | Lunr — instant client-side     | Server-side, slower        | Algolia (paid for many)       |
| Code copy buttons        | ✅                             | Plugin                     | ✅                             |
| Versioned docs           | `mike` plugin                  | RTD-managed                | `versions.json`               |
| Nav structure            | YAML-driven (predictable)      | TOC-tree directives        | Sidebars JS                   |
| Hosting                  | GitHub Pages (free)            | RTD (free for OSS)         | GitHub Pages / Vercel         |
| Theme contributors       | Squidfunk (single core dev)    | Many                       | Meta-backed                   |
| Best fit                 | **Library docs**               | Heavy academic / Sphinx eco | App / SaaS marketing+docs    |

**For Lake4Rag** — a Python data-engineering library — MkDocs Material is
the obvious choice, matching what every comparable project uses.

> Source: <https://squidfunk.github.io/mkdocs-material/>

---

## 2. Complete `mkdocs.yml`

```yaml
# ===========================================================================
# Lake4Rag — MkDocs Material configuration
# ===========================================================================
site_name: Lake4Rag
site_description: High-performance, stateful RAG data pipelines on the Lakehouse.
site_url: https://lake4rag.github.io/lake4rag/
site_author: The Lake4Rag Authors
copyright: Copyright &copy; 2026 The Lake4Rag Authors. Apache License 2.0.

repo_name: lake4rag/lake4rag
repo_url: https://github.com/lake4rag/lake4rag
edit_uri: edit/main/docs/

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
theme:
  name: material
  custom_dir: docs/overrides
  language: en
  logo: assets/logo.svg
  favicon: assets/favicon.svg
  font:
    text: Inter
    code: JetBrains Mono
  icon:
    repo: fontawesome/brands/github
    edit: material/file-document-edit-outline
    view: material/file-eye-outline

  palette:
    # Light mode
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: deep purple
      accent: indigo
      toggle:
        icon: material/weather-night
        name: Switch to dark mode
    # Dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: deep purple
      accent: indigo
      toggle:
        icon: material/weather-sunny
        name: Switch to light mode

  features:
    # Navigation
    - navigation.instant            # SPA-style page loads
    - navigation.instant.progress
    - navigation.tracking           # update URL with active anchor
    - navigation.tabs               # top-level tabs
    - navigation.tabs.sticky
    - navigation.sections           # group expanded by default
    - navigation.path               # breadcrumb
    - navigation.indexes            # section landing pages (index.md)
    - navigation.top                # back-to-top button
    - navigation.footer             # prev/next links

    # Search
    - search.suggest
    - search.highlight
    - search.share

    # Content
    - content.code.copy
    - content.code.annotate
    - content.code.select
    - content.tabs.link
    - content.tooltips
    - content.action.edit
    - content.action.view

    # Header
    - header.autohide

# ---------------------------------------------------------------------------
# Plugins
# ---------------------------------------------------------------------------
plugins:
  - search:
      separator: '[\s\-,:!=\[\]()"`/]+|\.(?!\d)|&[lg]t;|(?!\b)(?=[A-Z][a-z])'

  # mkdocstrings — auto API docs from docstrings
  - mkdocstrings:
      default_handler: python
      handlers:
        python:
          paths: [src]
          inventories:
            - https://docs.python.org/3/objects.inv
            - https://docs.pola.rs/api/python/stable/objects.inv
            - https://delta-io.github.io/delta-rs/objects.inv
            - https://docs.pydantic.dev/latest/objects.inv
          options:
            # Docstring style
            docstring_style: google
            docstring_section_style: table
            merge_init_into_class: true
            # Members
            show_root_heading: true
            show_root_full_path: false
            show_root_members_full_path: false
            show_object_full_path: false
            show_category_heading: true
            show_if_no_docstring: false
            inherited_members: false
            members_order: source
            group_by_category: true
            # Signatures
            show_signature: true
            show_signature_annotations: true
            separate_signature: true
            line_length: 88
            signature_crossrefs: true
            # Source
            show_source: true
            # Heading levels
            heading_level: 2
            show_symbol_type_heading: true
            show_symbol_type_toc: true

  # Auto-generate API reference pages from src/lake4rag tree
  - gen-files:
      scripts:
        - docs/gen_ref_pages.py

  # Build a navigable index from the generated pages
  - literate-nav:
      nav_file: SUMMARY.md
  - section-index

  # Versioned docs (latest, dev, v0.1, v0.2, …)
  - mike:
      alias_type: symlink
      canonical_version: latest

  # Better git "Last updated" line
  - git-revision-date-localized:
      enable_creation_date: true
      type: timeago

  # Social cards (auto-generates OG images)
  - social:
      cards_layout_options:
        background_color: "#673ab7"
        color: "#ffffff"

# ---------------------------------------------------------------------------
# Markdown extensions
# ---------------------------------------------------------------------------
markdown_extensions:
  # Python Markdown
  - abbr
  - admonition
  - attr_list
  - def_list
  - footnotes
  - md_in_html
  - tables
  - toc:
      permalink: "¶"
      toc_depth: 3

  # Pymdown extensions
  - pymdownx.arithmatex:
      generic: true
  - pymdownx.betterem
  - pymdownx.caret
  - pymdownx.details
  - pymdownx.emoji:
      emoji_index: !!python/name:material.extensions.emoji.twemoji
      emoji_generator: !!python/name:material.extensions.emoji.to_svg
  - pymdownx.highlight:
      anchor_linenums: true
      line_spans: __span
      pygments_lang_class: true
  - pymdownx.inlinehilite
  - pymdownx.keys
  - pymdownx.mark
  - pymdownx.smartsymbols
  - pymdownx.snippets:
      base_path: ["docs/snippets"]
      check_paths: true
  - pymdownx.superfences:
      custom_fences:
        - name: mermaid
          class: mermaid
          format: !!python/name:pymdownx.superfences.fence_code_format
  - pymdownx.tabbed:
      alternate_style: true
      slugify: !!python/object/apply:pymdownx.slugs.slugify
        kwds: { case: lower }
  - pymdownx.tasklist:
      custom_checkbox: true
  - pymdownx.tilde

# ---------------------------------------------------------------------------
# Extra
# ---------------------------------------------------------------------------
extra:
  version:
    provider: mike
    default: latest
  social:
    - { icon: fontawesome/brands/github,    link: https://github.com/lake4rag/lake4rag }
    - { icon: fontawesome/brands/python,    link: https://pypi.org/project/lake4rag/ }
    - { icon: fontawesome/brands/discord,   link: https://discord.gg/lake4rag }
    - { icon: fontawesome/brands/x-twitter, link: https://x.com/lake4rag }
  analytics:
    provider: plausible            # privacy-friendly; or use 'google'
    domain: lake4rag.github.io
    feedback:
      title: Was this page helpful?
      ratings:
        - { icon: material/emoticon-happy-outline, name: This page was helpful, data: 1, note: "Thanks!" }
        - { icon: material/emoticon-sad-outline,   name: This page could be improved, data: 0, note: "Thanks! Please [open an issue](https://github.com/lake4rag/lake4rag/issues/new?labels=docs)." }

extra_css:
  - stylesheets/extra.css

extra_javascript:
  - javascripts/mathjax.js
  - https://polyfill.io/v3/polyfill.min.js?features=es6
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
nav:
  - Home: index.md
  - Concepts:
      - concepts/index.md
      - The Medallion Architecture: concepts/medallion.md
      - Stateful RAG via CDF: concepts/stateful-rag.md
      - BYOP — Bring Your Own X: concepts/byop.md
      - Lakehouse Foundations: concepts/lakehouse.md
  - Guide:
      - guide/index.md
      - Quickstart: guide/quickstart.md
      - Pipeline Configuration: guide/pipeline.md
      - Parsers: guide/parsers.md
      - Chunkers: guide/chunkers.md
      - Embedders: guide/embedders.md
      - Sinks: guide/sinks.md
      - Storage Backends: guide/storage.md
      - Incremental Sync: guide/incremental.md
      - Observability: guide/observability.md
      - Deployment: guide/deployment.md
  - Tutorials:
      - tutorials/index.md
      - RAG over Vietnamese Law Documents: tutorials/vietnamese-law.md
      - 100M Wikipedia Chunks → pgvector: tutorials/wikipedia-pgvector.md
      - Real-time CDC → Qdrant: tutorials/cdc-qdrant.md
      - Custom Embedder Plugin: tutorials/custom-embedder.md
  - API Reference: reference/
  - Roadmap: roadmap.md
  - Contributing:
      - contributing/index.md
      - Development Setup: contributing/setup.md
      - Code Style: contributing/style.md
      - DCO Sign-off: contributing/dco.md
      - Writing Plugins: contributing/plugins.md
  - Blog:
      - blog/index.md

watch:
  - src/lake4rag
```

> Sources:
> - MkDocs Material — <https://squidfunk.github.io/mkdocs-material/>
> - mkdocstrings-python — <https://mkdocstrings.github.io/python/>
> - mkdocs-gen-files — <https://oprypin.github.io/mkdocs-gen-files/>
> - mkdocs-literate-nav — <https://oprypin.github.io/mkdocs-literate-nav/>
> - mike — <https://github.com/jimporter/mike>

---

## 3. Auto-Generated API Reference — `docs/gen_ref_pages.py`

This script walks `src/lake4rag/**/*.py` at build time and emits one
mkdocstrings-driven page per module, plus a `SUMMARY.md` that
`literate-nav` reads.

```python
"""Generate API reference pages by walking src/lake4rag/."""
from pathlib import Path

import mkdocs_gen_files

SRC_ROOT = Path("src")
PKG_ROOT = SRC_ROOT / "lake4rag"

nav = mkdocs_gen_files.Nav()

for path in sorted(PKG_ROOT.rglob("*.py")):
    module_path = path.relative_to(SRC_ROOT).with_suffix("")
    doc_path = path.relative_to(PKG_ROOT).with_suffix(".md")
    full_doc_path = Path("reference", doc_path)

    parts = tuple(module_path.parts)

    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")
    elif parts[-1].startswith("_"):
        continue   # skip _version, _internal, etc.

    nav[parts[1:]] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(parts)
        fd.write(f"# `{ident}`\n\n")
        fd.write(f"::: {ident}\n")

    mkdocs_gen_files.set_edit_path(full_doc_path, path)

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
```

Result: `https://lake4rag.github.io/lake4rag/latest/reference/sinks/pgvector/`
renders the full `PgVectorSink` class documentation with type-checked
signatures, source links, and cross-references to Polars, Pydantic, and
Delta-rs.

---

## 4. `docs/index.md` — Landing Page Template

```markdown
---
hide:
  - navigation
  - toc
---

# Lake4Rag

<div class="hero" markdown>

**High-performance, stateful RAG data pipelines on the Lakehouse.**

Polars + delta-rs · Medallion architecture · Bring Your Own Parser/Embedder/Sink

[Get started in 60 seconds](guide/quickstart.md){ .md-button .md-button--primary }
[GitHub](https://github.com/lake4rag/lake4rag){ .md-button }
[PyPI](https://pypi.org/project/lake4rag/){ .md-button }

</div>

---

## Why Lake4Rag?

<div class="grid cards" markdown>

-   :material-rocket-launch: **Rust-fast**

    Polars + delta-rs all the way down. Process millions of chunks/min on a laptop.

-   :material-database-sync: **Stateful**

    Delta Change Data Feed makes incremental sync to your vector DB trivial.

-   :material-puzzle: **Pluggable**

    BYOP — every parser, embedder, and sink is a drop-in plugin.

-   :material-shield-check: **Apache 2.0**

    No CLAs, no surprises, no vendor lock-in.

</div>

## Quickstart

```bash
pip install "lake4rag[pdf,openai,pgvector]"
```

```python
from lake4rag import Pipeline

pipe = Pipeline.from_yaml("pipeline.yaml")
pipe.run()                       # full ingest
pipe.sync_incremental()          # delta to your vector DB
```

[See the full guide →](guide/quickstart.md)
```

---

## 5. Sample Concept Page — `docs/concepts/medallion.md`

```markdown
# The Medallion Architecture

Lake4Rag organizes RAG data into three progressive layers — **Bronze**,
**Silver**, **Gold** — borrowed from the Databricks medallion pattern.

```mermaid
flowchart LR
    src[(Source<br/>PDFs, HTML, …)] --> B[🥉 Bronze<br/>raw, append-only]
    B --> S[🥈 Silver<br/>cleaned + chunked]
    S --> G[🥇 Gold<br/>chunks + embeddings]
    G -. CDF .-> VDB[(Vector DB<br/>pgvector / Qdrant / …)]
```

| Layer  | Schema                                                  | Idempotent? | Stateful? |
| ------ | ------------------------------------------------------- | ----------- | --------- |
| Bronze | `(doc_id, source, raw_bytes, ingested_at, ...)`         | ✅          | append    |
| Silver | `(chunk_id, parent_doc_id, text, tokens, hash, ...)`    | ✅          | upsert    |
| Gold   | `(chunk_id, embedding, model, model_version, ...)`      | ✅          | upsert    |

[Learn more →](../guide/pipeline.md)
```

---

## 6. `docs/overrides/main.html` — Theme Override Hook

```html
{% extends "base.html" %}

{% block announce %}
  <p>
    🚧 Lake4Rag is in <strong>alpha</strong> — APIs may change.
    Star us on <a href="https://github.com/lake4rag/lake4rag">GitHub</a>!
  </p>
{% endblock %}
```

---

## 7. `docs/stylesheets/extra.css`

```css
/* Hero */
.hero {
  text-align: center;
  padding: 4rem 1rem;
  background: linear-gradient(135deg, #673ab7 0%, #3f51b5 100%);
  color: white;
  border-radius: 0.5rem;
  margin-bottom: 2rem;
}
.hero .md-button {
  margin: 0.25rem;
}

/* mkdocstrings tweaks */
.doc-heading {
  font-family: "JetBrains Mono", monospace;
}
.doc-symbol-class { color: var(--md-primary-fg-color); }
.doc-symbol-method { color: #00897b; }
.doc-symbol-attribute { color: #6a1b9a; }

/* Make grid cards equal-height */
.grid.cards > * {
  display: flex;
  flex-direction: column;
}
```

---

## 8. Local Development

```bash
# Install + serve with live reload
uv sync --extra docs
uv run mkdocs serve  # http://127.0.0.1:8000

# Strict build (matches CI)
uv run mkdocs build --strict

# Versioned deploy locally (rare)
uv run mike deploy 0.2.0 latest --update-aliases
uv run mike serve
```

---

## 9. Versioned Docs Workflow with `mike`

| Branch / Tag        | mike command                                  | Resulting URL                    |
| ------------------- | --------------------------------------------- | -------------------------------- |
| `main` push         | `mike deploy --push --update-aliases dev`     | `/dev/`                          |
| Tag `v0.2.0`        | `mike deploy --push --update-aliases 0.2 latest` | `/0.2/` + `/latest/` alias    |
| Tag `v1.0.0`        | `mike deploy --push --update-aliases 1.0 latest` | `/1.0/` + `/latest/` alias    |
| Default for visitors| `mike set-default --push latest`              | `/` redirects to `/latest/`      |
| Retire `v0.1`       | `mike retitle --push 0.1 "0.1 (unsupported)"` | `/0.1/` shown as deprecated       |

This gives Lake4Rag the same UX as Pydantic, FastAPI, and uv — a version
selector in the header that lets users pin to the docs of the version
they're using.

> Source: <https://github.com/jimporter/mike>

---

## 10. Recommended Docs Information Architecture (IA)

Mirror the [Diátaxis](https://diataxis.fr/) framework — the four-quadrant
model used by Django, Cloudflare, and Datasette docs:

| Mode               | Purpose                            | Lake4Rag section            |
| ------------------ | ---------------------------------- | --------------------------- |
| **Tutorials**      | Learning by doing                  | `tutorials/`                |
| **How-to guides**  | Solving a specific problem         | `guide/`                    |
| **Reference**      | Looking things up (auto-gen)       | `reference/`                |
| **Explanation**    | Understanding (whys, concepts)     | `concepts/`                 |

This separation prevents the most common docs anti-pattern: a single
`README.md` that tries to be all four things at once.

> Source: <https://diataxis.fr/>

---

## Sources

- MkDocs Material — <https://squidfunk.github.io/mkdocs-material/>
- mkdocstrings-python — <https://mkdocstrings.github.io/python/>
- mkdocstrings-python configuration — <https://mkdocstrings.github.io/python/usage/configuration/general/>
- mkdocs-gen-files — <https://oprypin.github.io/mkdocs-gen-files/>
- mkdocs-literate-nav — <https://oprypin.github.io/mkdocs-literate-nav/>
- mkdocs-section-index — <https://oprypin.github.io/mkdocs-section-index/>
- mike (versioning) — <https://github.com/jimporter/mike>
- Diátaxis docs framework — <https://diataxis.fr/>
- Pymdown Extensions — <https://facelessuser.github.io/pymdown-extensions/>
