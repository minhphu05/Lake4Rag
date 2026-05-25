# Apache License 2.0 — Complete Compliance Guide for Lake4Rag

> **Verdict:** Apache 2.0 is the right license for Lake4Rag. It is permissive,
> patent-friendly, enterprise-trusted, and aligns with the dominant license used
> by our underlying ecosystem (Polars, Delta Lake, Arrow, OpenLineage, etc.).
> **However:** if Lake4Rag depends on **PyMuPDF** (AGPL-3.0) at the core, we
> must move PyMuPDF to an **optional extra** and never `import` it from default
> code paths — otherwise we contaminate the licensing posture for downstream
> commercial users.

---

## 1. The Canonical `LICENSE` File

Place this file **verbatim** at the top level of the repository as
`LICENSE` (no extension, exactly this filename — ASF preference).

```
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2026 Lake4Rag Authors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

> Source: <https://www.apache.org/licenses/LICENSE-2.0.txt>

---

## 2. The `NOTICE` File — Required, Not Optional

Per ASF policy, **every Apache 2.0 distribution must include a NOTICE file**
in the same directory as `LICENSE`. The NOTICE file is *not* the place for
the license text; it is the place for **attribution** that travels with the
software.

### Minimum `NOTICE` for Lake4Rag

```
Lake4Rag
Copyright 2026 The Lake4Rag Authors

This product includes software developed at
The Lake4Rag Project (https://github.com/lake4rag/lake4rag).

----------------------------------------------------------------------
This product bundles Apache Arrow's Python wheels through PyArrow,
which is Copyright (c) The Apache Software Foundation, licensed under
the Apache License, Version 2.0.

This product depends on Delta Lake (delta-rs), which is Copyright
the Delta Lake Project Authors, licensed under the Apache License,
Version 2.0.

This product depends on Polars, which is Copyright the Polars
Contributors, licensed under the MIT License (no NOTICE bubbling
required for permissive MIT-licensed dependencies).
```

### Rules of Thumb

| Situation                                                      | NOTICE Action                                       |
| -------------------------------------------------------------- | --------------------------------------------------- |
| Pulling in another **Apache 2.0** dep that ships its own NOTICE | **Bubble up** the relevant lines into your NOTICE   |
| Pulling in **MIT / BSD** deps                                   | No NOTICE entry required (ship their LICENSE files) |
| Pulling in **MPL / EPL / LGPL** deps                            | NOTICE entry + ship their LICENSE files             |
| **Distributing source** (no binary bundle)                      | NOTICE only needs your own attribution lines        |
| **Distributing wheels** that bundle native libs                 | NOTICE must list every bundled lib                  |

> Source: <https://infra.apache.org/licensing-howto.html>

---

## 3. Source File Headers (Apache "Short Header")

Apply this header to **every original** source file you author. The Apache
Software Foundation's `src-headers` policy is explicit: **the header itself
should NOT include a copyright notice**. Copyright lives in the NOTICE file.

### Python (`.py`)

```python
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

### Rust (`.rs`)

```rust
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
```

### YAML / TOML (`.yaml`, `.toml`, `Dockerfile`)

```yaml
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
```

### Markdown (`.md`)

For docs we usually skip the header, but if it is a generated/reusable
template, prepend an HTML comment:

```markdown
<!--
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
-->
```

### Automate It With `apache-skywalking-eyes` (Recommended)

Add this `.licenserc.yaml` at the repo root and run via pre-commit / CI:

```yaml
header:
  license:
    spdx-id: Apache-2.0
    copyright-owner: The Lake4Rag Authors
    content: |
      Licensed under the Apache License, Version 2.0 (the "License");
      you may not use this file except in compliance with the License.
      You may obtain a copy of the License at

          http://www.apache.org/licenses/LICENSE-2.0

      Unless required by applicable law or agreed to in writing, software
      distributed under the License is distributed on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
      See the License for the specific language governing permissions and
      limitations under the License.

  paths:
    - "src/**/*.py"
    - "tests/**/*.py"
    - ".github/workflows/*.yml"

  paths-ignore:
    - "**/*.md"
    - "**/__init__.py"   # keep dunder files clean
    - "**/.venv/**"
    - "dist/**"
    - "build/**"

  comment: on-failure   # add headers automatically
```

Then in CI:

```yaml
- name: Check license headers
  uses: apache/skywalking-eyes/header@v0.6.0
```

> Source: <https://www-eu.apache.org/legal/src-headers.html>

---

## 4. The Patent Grant — Why Enterprises Love Apache 2.0

Section 3 of Apache 2.0 contains an **explicit, irrevocable patent license**
from every contributor — with a **defensive termination clause**: if you sue
anyone for patent infringement claiming the software infringes, your patent
license terminates.

### Why This Matters for Lake4Rag

1. **Corporate adoption is friction-free.** Legal teams at Fortune 500 companies
   pre-approve Apache 2.0 in their OSPO policies; MIT/BSD often require a
   one-off review because they are *silent* on patents.
2. **Defensive moat.** Big contributors (Microsoft, AWS, Databricks, Snowflake)
   cannot quietly file submarine patents on contributions and then sue users
   later — their grant is irrevocable and the lawsuit triggers termination
   against themselves.
3. **No "patent troll" exposure** for downstream commercial users.

This is *the* reason ML/data infrastructure projects (TensorFlow, Kubernetes,
Apache Arrow, Delta Lake, Iceberg, OpenLineage, Airflow, Beam, Spark, Kafka)
are nearly all Apache 2.0.

> Source: <https://www.apache.org/licenses/LICENSE-2.0> §3

---

## 5. State Changes Documentation Requirement

Section 4(b) requires **modified files to carry prominent notices stating
that you changed the files**. This applies when **forking** another Apache
2.0 project.

### How to comply (when forking, e.g. delta-rs internals):

```python
# Modifications copyright 2026 The Lake4Rag Authors.
# Original file from delta-rs (https://github.com/delta-io/delta-rs),
# Copyright Delta Lake Project Authors, Apache License 2.0.
# Changes: ported batched CDF reader to Polars LazyFrame API.
```

For brand-new files you wrote from scratch, **no state-change notice is
needed** — only the standard Apache header.

---

## 6. License Compatibility Matrix

| Dependency License | Can Lake4Rag Depend On It? | Notes                                                               |
| ------------------ | -------------------------- | ------------------------------------------------------------------- |
| MIT                | Yes                        | Ship their LICENSE; no NOTICE entry required                        |
| BSD-2 / BSD-3      | Yes                        | Ship their LICENSE; BSD-4 ("advertising clause") needs NOTICE       |
| ISC                | Yes                        | Treat like MIT                                                      |
| Apache-2.0         | Yes (preferred)            | Bubble up their NOTICE attribution                                  |
| MPL-2.0            | Yes (file-level copyleft)  | Keep MPL files separate; ship their LICENSE                         |
| LGPL-2.1 / LGPL-3  | **Conditional**            | OK if dynamically linked; static linking pulls LGPL into your code  |
| EPL-2.0            | **Conditional**            | Weak copyleft; usually OK if you can keep boundaries clean          |
| **GPL-2.0**        | **NO**                     | Patent-clause incompatible per ASF policy                           |
| GPL-3.0            | **One-way only**           | Apache code can flow *into* GPL-3 projects, not the other direction |
| **AGPL-3.0**       | **NO** (see below)         | Network copyleft poisons SaaS deployments                           |
| SSPL / BUSL / ELv2 | **NO**                     | Non-OSI-approved "source-available" — ASF Category-X                |

> Source: <https://apache.org/legal/resolved> (the canonical "Category A / B / X" list)
> Source: <https://apache.org/licenses/GPL-compatibility.html>

---

## 7. ⚠️ AGPL Incompatibility — The PyMuPDF Problem

### The Risk

Lake4Rag's parser layer wants to read PDFs. `PyMuPDF` is the fastest and most
accurate option — but it is **AGPL-3.0** licensed.

**Per ASF Category-X policy, AGPL-3.0 dependencies are forbidden in Apache 2.0
distributions**, with one narrow exception: AGPL code can be an **optional
runtime dependency** that the user explicitly opts into, as long as:

1. The dependency is **not bundled** in your wheel.
2. The dependency is **not required** for any default code path.
3. The dependency is documented as an **opt-in extra**.
4. The user understands that installing the AGPL extra activates AGPL terms
   for their derived work.

### How Lake4Rag Already Does This Correctly

```toml
# pyproject.toml — PyMuPDF is an OPTIONAL extra, NOT a default dep
[project.optional-dependencies]
pdf = ["PyMuPDF>=1.23.0"]      # ⚠️ AGPL-3.0 — see docs/licensing.md
```

```python
# src/lake4rag/parsers/pdf.py
try:
    import fitz  # PyMuPDF
except ImportError as exc:
    raise ImportError(
        "PDF parsing requires the optional 'pdf' extra:\n"
        "    pip install lake4rag[pdf]\n"
        "Note: PyMuPDF is AGPL-3.0. If you distribute a derived work\n"
        "(including SaaS), AGPL terms apply to your code."
    ) from exc
```

### Recommended Alternatives (if AGPL is unacceptable to a user)

| Alternative   | License    | Trade-off                                      |
| ------------- | ---------- | ---------------------------------------------- |
| `pypdfium2`   | Apache-2.0 | Google's PDFium — fast, permissive, **best**   |
| `pypdf`       | BSD-3      | Pure Python, slower, no OCR                    |
| `pdfplumber`  | MIT        | Great for tables, slower                       |
| `marker`      | GPL-3      | High-quality but still copyleft                |
| `unstructured` | Apache-2.0 | Heavy dependency tree                         |

**Recommendation:** ship `pypdfium2` as the **default** PDF parser
(`lake4rag[pdf]`), and offer `lake4rag[pdf-mupdf]` as an opt-in for
users who knowingly accept AGPL.

---

## 8. CLA vs DCO — How to Accept Contributions

### Option A — DCO (Recommended for Lake4Rag)

The **Developer Certificate of Origin** is a one-line legal affirmation
made by signing each commit:

```bash
git commit -s -m "Add pgvector COPY upsert path"
# automatically appends:
# Signed-off-by: Jane Doe <jane@example.com>
```

**Why DCO over CLA in 2025–2026:**

- **Spring** moved Spring Framework, Boot, and Security to DCO in Jan 2025.
- **OpenStack** voted to replace CLA with DCO, effective July 1, 2025.
- **Linux Kernel** has used DCO since 2004 — the original model.
- **Lower contributor friction:** no clicking corporate forms, no waiting for
  legal review on a 50-line typo PR.
- **Equally protective in practice:** a `Signed-off-by` is a legally binding
  affirmation of the rights granted in the project's license.

**Enforcement** is automatic via the [DCO GitHub App](https://github.com/apps/dco)
which fails CI on unsigned commits.

> Source: <https://developercertificate.org/>
> Source: <https://spring.io/blog/2025/01/06/hello-dco-goodbye-cla-simplifying-contributions-to-spring>
> Source: <https://governance.openstack.org/tc/resolutions/20250520-replace-the-cla-with-dco-for-all-contributions.html>

### Option B — CLA (Required only if pursuing ASF incubation)

The Apache Software Foundation **does** require an Individual CLA (ICLA) and
Corporate CLA (CCLA) for committers to ASF-graduated projects. If Lake4Rag
ever applies for ASF incubation (see file `12-community-building.md`), CLAs
become mandatory.

**Tooling:** [CLA Assistant Lite](https://github.com/cla-assistant/github-action)
gates PRs on a CLA-signed bot comment.

### `Lake4Rag/.github/dco.yml`

```yaml
require:
  members: true   # require Signed-off-by even from maintainers
```

### `Lake4Rag/CONTRIBUTING.md` — DCO section

```markdown
## Developer Certificate of Origin

We use a [Developer Certificate of Origin (DCO)](https://developercertificate.org/)
to certify the provenance of contributions. By signing off on your commits, you
affirm that you have the right to submit the contribution under the project's
Apache 2.0 license.

Sign your commits with `git commit -s`. CI will fail on unsigned commits.
If you forgot to sign, amend with: `git commit --amend --signoff`.
```

---

## 9. Following the ASF Pattern (Even Without Incubation)

Even if Lake4Rag never joins the Apache Software Foundation, we benefit from
mimicking ASF conventions because they are **the de facto standard** in the
data-engineering ecosystem (Arrow, Iceberg, Spark, Airflow, Beam, Kafka,
Flink, Hudi, Druid…). Adoption from those communities is easier when our
repo "looks Apache."

| ASF Convention                                       | Should Lake4Rag Adopt?                                |
| ---------------------------------------------------- | ----------------------------------------------------- |
| `LICENSE` + `NOTICE` at root                         | **Yes**                                                |
| Apache short header on source files                  | **Yes**                                                |
| `KEYS` file (PGP signing keys)                       | Optional — only when we sign release artifacts         |
| `.asf.yaml` for repo settings                        | No (ASF infra only)                                    |
| Mailing lists (dev@, users@)                         | No — use GitHub Discussions instead                    |
| ASF Way: consensus voting (`+1`, `+0`, `-1`)         | Adopt for major design decisions                       |
| Lazy consensus (silence = approval after 72h)        | **Yes** — great default for non-controversial PRs      |
| Quarterly board reports                              | No (ASF only)                                          |
| Trademark filings                                    | Defer until v1.0 + significant adoption                |

---

## 10. Compliance Checklist (Day-1)

- [ ] `LICENSE` file at repo root (verbatim Apache 2.0 text)
- [ ] `NOTICE` file at repo root (project + bundled-dep attributions)
- [ ] Apache short header on every `.py`, `.rs`, `.yml` file authored by us
- [ ] `.licenserc.yaml` + `apache/skywalking-eyes` in CI
- [ ] `dco.yml` + DCO GitHub App enabled
- [ ] `CONTRIBUTING.md` documents the DCO sign-off requirement
- [ ] `pyproject.toml` declares `license = { text = "Apache-2.0" }` and the
      SPDX classifier `"License :: OSI Approved :: Apache Software License"`
- [ ] AGPL deps (PyMuPDF) live **only** in optional `[project.optional-dependencies]`
- [ ] `docs/licensing.md` explains the AGPL caveat to end-users
- [ ] `pip-licenses` or `pip-audit` runs in CI to catch new transitive AGPL deps

---

## Sources

- Apache License, Version 2.0 — <https://www.apache.org/licenses/LICENSE-2.0>
- Apache License, Version 2.0 (plain-text) — <https://www.apache.org/licenses/LICENSE-2.0.txt>
- Applying the Apache License — <https://www.apache.org/legal/apply-license>
- Assembling LICENSE and NOTICE files — <https://infra.apache.org/licensing-howto.html>
- ASF Source Header Policy — <https://www-eu.apache.org/legal/src-headers.html>
- ASF 3rd-Party License Policy (Category A/B/X) — <https://apache.org/legal/resolved>
- Apache 2.0 vs GPL Compatibility — <https://apache.org/licenses/GPL-compatibility.html>
- Developer Certificate of Origin — <https://developercertificate.org/>
- Spring → DCO migration (2025) — <https://spring.io/blog/2025/01/06/hello-dco-goodbye-cla-simplifying-contributions-to-spring>
- OpenStack → DCO migration (2025) — <https://governance.openstack.org/tc/resolutions/20250520-replace-the-cla-with-dco-for-all-contributions.html>
- DCO is not a CLA — <https://writing.kemitchell.com/2021/07/02/DCO-Not-CLA>
- CERN OSPO DCO/CLA guidance — <https://ospo.docs.cern.ch/recommendations/CLAs-and-DCOs/>
