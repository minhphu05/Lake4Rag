# Copyright 2026 Lake4Rag Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# See LICENSE file in the project root.
"""Language-aware code chunker.

Inspired by LangChain's ``RecursiveCharacterTextSplitter.from_language(...)``
but built on top of Lake4Rag's existing :class:`RecursiveCharacterChunker`
(which is fully Polars-vectorised). The big idea: source-code files have
their own *natural* boundaries -- ``class`` / ``def`` / ``func`` / ``fn`` --
that produce far better RAG chunks than splitting on blank lines.

Lake4Rag ships separators for **25+ languages** out of the box. Use the
:class:`Language` enum and the :func:`get_separators_for_language`
helper to construct a language-aware ``RecursiveCharacterChunker`` in
one line::

    from lake4rag.chunkers import RecursiveCharacterChunker, Language

    chunker = RecursiveCharacterChunker.from_language(
        Language.PYTHON, chunk_size=512, chunk_overlap=64
    )

The actual splitting is still vectorised over Polars DataFrames in the
parent class -- this module is just the language registry.
"""

from __future__ import annotations

from enum import Enum


class Language(str, Enum):
    """Source-code languages with predefined recursive separators."""

    CPP = "cpp"
    GO = "go"
    JAVA = "java"
    KOTLIN = "kotlin"
    JS = "js"
    TS = "ts"
    PHP = "php"
    PROTO = "proto"
    PYTHON = "python"
    RST = "rst"
    RUBY = "ruby"
    RUST = "rust"
    SCALA = "scala"
    SWIFT = "swift"
    MARKDOWN = "markdown"
    LATEX = "latex"
    HTML = "html"
    SOL = "sol"
    CSHARP = "csharp"
    COBOL = "cobol"
    C = "c"
    LUA = "lua"
    PERL = "perl"
    HASKELL = "haskell"
    ELIXIR = "elixir"
    POWERSHELL = "powershell"
    SQL = "sql"
    YAML = "yaml"


def get_separators_for_language(language: Language) -> list[str]:
    """Return ordered separators tuned for ``language``.

    The list goes from "biggest semantic boundary" (a class / function
    definition) down to "smallest fallback" (single character). The
    recursive chunker tries each in turn until chunks fit ``chunk_size``.

    The lists are adapted from LangChain's
    `RecursiveCharacterTextSplitter.get_separators_for_language` (also
    Apache 2.0) but kept in this module so users don't pull in
    LangChain just to chunk code.
    """
    separators: dict[Language, list[str]] = {
        Language.CPP: [
            "\nclass ",
            "\nvoid ",
            "\nint ",
            "\nfloat ",
            "\ndouble ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.C: [
            "\nstruct ",
            "\nvoid ",
            "\nint ",
            "\nfloat ",
            "\ndouble ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.CSHARP: [
            "\nclass ",
            "\npublic ",
            "\nprotected ",
            "\nprivate ",
            "\nstatic ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.GO: [
            "\nfunc ",
            "\nvar ",
            "\nconst ",
            "\ntype ",
            "\nif ",
            "\nfor ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.JAVA: [
            "\nclass ",
            "\npublic ",
            "\nprotected ",
            "\nprivate ",
            "\nstatic ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.KOTLIN: [
            "\nclass ",
            "\nfun ",
            "\nval ",
            "\nvar ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nwhen ",
            "\nelse ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.JS: [
            "\nfunction ",
            "\nconst ",
            "\nlet ",
            "\nvar ",
            "\nclass ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.TS: [
            "\nenum ",
            "\ninterface ",
            "\nnamespace ",
            "\ntype ",
            "\nclass ",
            "\nfunction ",
            "\nconst ",
            "\nlet ",
            "\nvar ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.PHP: [
            "\nfunction ",
            "\nclass ",
            "\nif ",
            "\nforeach ",
            "\nwhile ",
            "\ndo ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.PROTO: [
            "\nmessage ",
            "\nservice ",
            "\nenum ",
            "\noption ",
            "\nimport ",
            "\nsyntax ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.PYTHON: [
            "\nclass ",
            "\ndef ",
            "\n\tdef ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.RST: [
            "\n=+\n",
            "\n-+\n",
            "\n\\*+\n",
            "\n\n.. *\n\n",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.RUBY: [
            "\ndef ",
            "\nclass ",
            "\nif ",
            "\nunless ",
            "\nwhile ",
            "\nfor ",
            "\ndo ",
            "\nbegin ",
            "\nrescue ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.RUST: [
            "\nfn ",
            "\nconst ",
            "\nlet ",
            "\nif ",
            "\nwhile ",
            "\nfor ",
            "\nloop ",
            "\nmatch ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.SCALA: [
            "\nclass ",
            "\nobject ",
            "\ndef ",
            "\nval ",
            "\nvar ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nmatch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.SWIFT: [
            "\nfunc ",
            "\nclass ",
            "\nstruct ",
            "\nenum ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\ndo ",
            "\nswitch ",
            "\ncase ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.MARKDOWN: [
            "\n#{1,6} ",
            "```\n",
            "\n\\*\\*\\*+\n",
            "\n---+\n",
            "\n___+\n",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.LATEX: [
            "\n\\\\chapter{",
            "\n\\\\section{",
            "\n\\\\subsection{",
            "\n\\\\subsubsection{",
            "\n\\\\begin{enumerate}",
            "\n\\\\begin{itemize}",
            "\n\\\\begin{quote}",
            "\n\\\\begin{equation}",
            "\n\\\\begin{align}",
            "\n\\\\begin{verbatim}",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.HTML: [
            "<body",
            "<div",
            "<p",
            "<br",
            "<li",
            "<h1",
            "<h2",
            "<h3",
            "<h4",
            "<h5",
            "<h6",
            "<span",
            "<table",
            "<tr",
            "<td",
            "<th",
            "<ul",
            "<ol",
            "<header",
            "<footer",
            "<nav",
            "<head",
            "<style",
            "<script",
            "<meta",
            "<title",
            "",
        ],
        Language.SOL: [
            "\npragma ",
            "\nusing ",
            "\ncontract ",
            "\ninterface ",
            "\nlibrary ",
            "\nfunction ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.COBOL: [
            "\nIDENTIFICATION DIVISION.",
            "\nENVIRONMENT DIVISION.",
            "\nDATA DIVISION.",
            "\nPROCEDURE DIVISION.",
            "\nWORKING-STORAGE SECTION.",
            "\nLINKAGE SECTION.",
            "\nFILE SECTION.",
            "\nINPUT-OUTPUT SECTION.",
            "\nPERFORM ",
            "\nIF ",
            "\nELSE ",
            "\nMOVE ",
            "\nADD ",
            "\nSUBTRACT ",
            "\nMULTIPLY ",
            "\nDIVIDE ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.LUA: [
            "\nlocal ",
            "\nfunction ",
            "\nif ",
            "\nfor ",
            "\nwhile ",
            "\nrepeat ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.PERL: [
            "\nsub ",
            "\npackage ",
            "\nuse ",
            "\nrequire ",
            "\nif ",
            "\nfor ",
            "\nforeach ",
            "\nwhile ",
            "\nuntil ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.HASKELL: [
            "\nmodule ",
            "\nimport ",
            "\ndata ",
            "\nnewtype ",
            "\ntype ",
            "\nclass ",
            "\ninstance ",
            "\nif ",
            "\nlet ",
            "\nwhere ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.ELIXIR: [
            "\ndef ",
            "\ndefp ",
            "\ndefmodule ",
            "\ndefprotocol ",
            "\ndefmacro ",
            "\ndefmacrop ",
            "\nif ",
            "\nunless ",
            "\ncase ",
            "\ncond ",
            "\nwith ",
            "\nfor ",
            "\ndo ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.POWERSHELL: [
            "\nfunction ",
            "\nfilter ",
            "\nclass ",
            "\nif ",
            "\nelseif ",
            "\nelse ",
            "\nforeach ",
            "\nfor ",
            "\nwhile ",
            "\ndo ",
            "\nswitch ",
            "\ntrap ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.SQL: [
            "\nSELECT ",
            "\nFROM ",
            "\nWHERE ",
            "\nGROUP BY ",
            "\nHAVING ",
            "\nORDER BY ",
            "\nLIMIT ",
            "\nUNION ",
            "\nINSERT ",
            "\nUPDATE ",
            "\nDELETE ",
            "\nMERGE ",
            "\nCREATE ",
            "\nALTER ",
            "\nDROP ",
            "\nWITH ",
            "\n\n",
            "\n",
            " ",
            "",
        ],
        Language.YAML: [
            "\n---\n",  # YAML doc separator
            "\n\n",
            "\n",
            " ",
            "",
        ],
    }

    if language not in separators:
        raise ValueError(
            f"No predefined separators for language={language!r}. "
            f"Supported: {[lang.value for lang in separators]}"
        )
    return separators[language]


__all__ = ["Language", "get_separators_for_language"]
