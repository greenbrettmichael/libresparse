#!/usr/bin/env python3
"""Generate searchable VitePress API reference pages for the C/C++ and Python bindings.

Parses:
  - ``capi/include/libresparse.h`` (C99 / C++11 ABI header with Doxygen comments)
  - ``python/src/*.rs`` (PyO3 bindings, including ``define_direct_solver!`` expansion)
  - ``python/python/libresparse/__init__.py`` (package docstring, ``__all__``, ``from_dlpack``)

Emits:
  - ``docs/api-c/index.md``
  - ``docs/api-c/core-and-dense.md``
  - ``docs/api-c/sparse-and-solvers.md``
  - ``docs/api-c/spectral-complex-opt.md``
  - ``docs/api-python/index.md``
  - ``docs/api-python/core-and-solvers.md``
  - ``docs/api-python/advanced-and-distributed.md``

Stdlib-only (Python 3.10+). Invoked both locally and in ``.github/workflows/pages.yml``
prior to ``vitepress build``.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
C_HEADER = REPO_ROOT / "capi" / "include" / "libresparse.h"
PY_SRC_DIR = REPO_ROOT / "python" / "src"
PY_INIT = REPO_ROOT / "python" / "python" / "libresparse" / "__init__.py"
DOCS_API_C = REPO_ROOT / "docs" / "api-c"
DOCS_API_PY = REPO_ROOT / "docs" / "api-python"


# =============================================================================
# Shared Markdown / VitePress Utilities
# =============================================================================

def escape_vue_markdown(text: str) -> str:
    """Escape Vue-template-sensitive tokens outside code fences and inline code."""
    lines = text.splitlines()
    out: List[str] = []
    in_fence = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        # Split on inline backtick code spans so we don't touch code inside `...`
        parts = re.split(r"(`[^`]*`)", line)
        new_parts: List[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                new_parts.append(part)
            else:
                p = part
                # Convert bare URL autolinks <https://...> to markdown links
                p = re.sub(r"<(https?://[^>\s]+)>", r"[\1](\1)", p)
                # Escape mustache braces
                p = p.replace("{{", "&#123;&#123;").replace("}}", "&#125;&#125;")
                # Escape angle-bracketed type/placeholder tokens like <T>, <R, E>, <dir>
                # that Vue's template compiler would treat as HTML/component tags.
                p = re.sub(r"<([A-Za-z_][^<>\n]*)>", r"&lt;\1&gt;", p)
                new_parts.append(p)
        out.append("".join(new_parts))
    return "\n".join(out)


def md_table_cell(text: str) -> str:
    """Format a string safely inside a Markdown table cell."""
    t = " ".join(text.split())
    t = escape_vue_markdown(t)
    t = t.replace("|", "\\|")
    return t


def slugify_heading(text: str) -> str:
    """Match VitePress/markdown-it heading anchor slug (hyphens for spaces/underscores/punctuation)."""
    s = text.lower()
    s = re.sub(r"`+", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


# =============================================================================
# C / C++ Header Parser & Markdown Emitter
# =============================================================================

@dataclass
class CParam:
    name: str
    direction: str
    desc: str


@dataclass
class CDoc:
    summary: str = ""
    body: str = ""
    params: List[CParam] = field(default_factory=list)
    returns: str = ""
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    see_also: List[str] = field(default_factory=list)
    extra_sections: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class CDefine:
    name: str
    value: str
    enum_type: Optional[str]
    doc: str
    section: str


@dataclass
class CEnumType:
    name: str
    underlying: str
    doc: CDoc
    constants: List[CDefine] = field(default_factory=list)
    section: str = ""


@dataclass
class COpaqueHandle:
    name: str
    struct_tag: str
    doc: CDoc
    section: str


@dataclass
class CStructField:
    decl: str
    name: str
    doc: str


@dataclass
class CStructType:
    name: str
    doc: CDoc
    fields: List[CStructField]
    raw_decl: str
    section: str


@dataclass
class CFuncPtrTypedef:
    name: str
    doc: CDoc
    raw_decl: str
    section: str


@dataclass
class CFunction:
    name: str
    signature: str
    doc: CDoc
    section: str
    subsection: str


def clean_doxygen_inline(text: str) -> str:
    """Convert inline Doxygen tags into clean Markdown."""
    # Replace ::symbol() or ::symbol with `symbol()` / `symbol`
    text = re.sub(r"::([A-Za-z_][A-Za-z0-9_]*\(\))", r"`\1`", text)
    text = re.sub(r"::([A-Za-z_][A-Za-z0-9_]*)", r"`\1`", text)
    # Replace @ref / @c / @p / @a tokens
    text = re.sub(r"@(?:ref|c|p|a)\s+([A-Za-z_][A-Za-z0-9_]*\(\)?)", r"`\1`", text)
    text = re.sub(r"\\(?:ref|c|p|a)\s+([A-Za-z_][A-Za-z0-9_]*\(\)?)", r"`\1`", text)
    # Replace @b word with **word**
    text = re.sub(r"@b\s+([A-Za-z0-9_\-]+)", r"**\1**", text)
    return text


def strip_doxygen_comment(raw: str) -> List[str]:
    """Strip /** ... */ markers and leading ' * ' prefixes."""
    s = raw.strip()
    if s.startswith("/**<"):
        s = s[4:]
    elif s.startswith("/**"):
        s = s[3:]
    elif s.startswith("/*!"):
        s = s[3:]
    if s.endswith("*/"):
        s = s[:-2]
    lines: List[str] = []
    for line in s.splitlines():
        l = line.strip()
        if l.startswith("*"):
            l = l[1:]
            if l.startswith(" "):
                l = l[1:]
        lines.append(l.rstrip())
    # Trim leading/trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def parse_doxygen_doc(raw: Optional[str]) -> CDoc:
    """Parse a Doxygen /** ... */ comment into structured CDoc fields."""
    doc = CDoc()
    if not raw:
        return doc
    lines = strip_doxygen_comment(raw)
    if not lines:
        return doc

    body_lines: List[str] = []
    current_kind: Optional[str] = None
    current_buf: List[str] = []
    current_meta: Tuple[str, str] = ("", "")

    def flush() -> None:
        nonlocal current_kind, current_buf, current_meta
        if current_kind is None:
            return
        joined = clean_doxygen_inline("\n".join(current_buf).strip())
        if current_kind == "body":
            body_lines.append(joined)
        elif current_kind == "param":
            doc.params.append(CParam(name=current_meta[0], direction=current_meta[1], desc=joined))
        elif current_kind == "return":
            doc.returns = (doc.returns + " " + joined).strip() if doc.returns else joined
        elif current_kind == "note":
            doc.notes.append(joined)
        elif current_kind == "warning":
            doc.warnings.append(joined)
        elif current_kind == "see":
            doc.see_also.append(joined)
        elif current_kind == "par":
            doc.extra_sections.append((current_meta[0], joined))
        current_kind = None
        current_buf = []
        current_meta = ("", "")

    for line in lines:
        # Skip @file header tag
        if line.startswith("@file"):
            continue
        m_brief = re.match(r"^@brief\s+(.*)$", line)
        if m_brief:
            flush()
            current_kind = "body"
            current_buf = [m_brief.group(1)]
            continue
        m_param = re.match(r"^@param(?:\[([^\]]+)\])?\s+([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$", line)
        if m_param:
            flush()
            current_kind = "param"
            current_meta = (m_param.group(2), m_param.group(1) or "")
            current_buf = [m_param.group(3)] if m_param.group(3) else []
            continue
        m_ret = re.match(r"^@returns?\s+(.*)$", line)
        if m_ret:
            flush()
            current_kind = "return"
            current_buf = [m_ret.group(1)]
            continue
        m_note = re.match(r"^@note\s+(.*)$", line)
        if m_note:
            flush()
            current_kind = "note"
            current_buf = [m_note.group(1)]
            continue
        m_warn = re.match(r"^@warning\s+(.*)$", line)
        if m_warn:
            flush()
            current_kind = "warning"
            current_buf = [m_warn.group(1)]
            continue
        m_see = re.match(r"^@see\s+(.*)$", line)
        if m_see:
            flush()
            current_kind = "see"
            current_buf = [m_see.group(1)]
            continue
        m_par = re.match(r"^@par\s+(.*)$", line)
        if m_par:
            flush()
            current_kind = "par"
            current_meta = (m_par.group(1).strip().rstrip(":"), "")
            current_buf = []
            continue

        if current_kind is None:
            current_kind = "body"
            current_buf = [line]
        else:
            current_buf.append(line)

    flush()
    full_body = "\n\n".join(b for b in body_lines if b).strip()
    if full_body:
        paras = re.split(r"\n\s*\n", full_body, maxsplit=1)
        doc.summary = paras[0].strip()
        if len(paras) > 1:
            doc.body = paras[1].strip()
    return doc


def parse_struct_fields(body_text: str) -> List[CStructField]:
    """Parse fields and their Doxygen comments inside a C struct body."""
    fields: List[CStructField] = []
    # Tokenize comments and lines inside struct { ... }
    pos = 0
    n = len(body_text)
    pending_doc: Optional[str] = None
    buf = ""
    while pos < n:
        if body_text.startswith("/**", pos):
            end = body_text.find("*/", pos + 3)
            if end == -1:
                break
            comment = body_text[pos : end + 2]
            if comment.startswith("/**<") and fields:
                trailing = clean_doxygen_inline(" ".join(strip_doxygen_comment(comment)))
                if trailing:
                    fields[-1].doc = (fields[-1].doc + " " + trailing).strip()
            else:
                pending_doc = comment
            pos = end + 2
        elif body_text.startswith("/*", pos):
            end = body_text.find("*/", pos + 2)
            if end == -1:
                break
            pos = end + 2
        elif body_text.startswith("//", pos):
            end = body_text.find("\n", pos + 2)
            pos = n if end == -1 else end + 1
        elif body_text[pos] == ";":
            decl = " ".join(buf.strip().split())
            buf = ""
            if decl:
                # Extract field name (handles array brackets or function pointers)
                m_fp = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", decl)
                if m_fp:
                    fname = m_fp.group(1)
                else:
                    no_arr = re.sub(r"\[[^\]]*\]", "", decl).strip()
                    m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", no_arr)
                    fname = m_name.group(1) if m_name else decl
                doc_text = clean_doxygen_inline(" ".join(strip_doxygen_comment(pending_doc))) if pending_doc else ""
                fields.append(CStructField(decl=decl, name=fname, doc=doc_text))
                pending_doc = None
            pos += 1
        else:
            buf += body_text[pos]
            pos += 1
    return fields


@dataclass
class CHeaderData:
    file_doc: CDoc
    enums: List[CEnumType]
    opaque_handles: List[COpaqueHandle]
    structs: List[CStructType]
    func_ptrs: List[CFuncPtrTypedef]
    loose_defines: List[CDefine]
    functions: List[CFunction]
    section_order: List[str]


def parse_c_header(path: Path) -> CHeaderData:
    """Parse capi/include/libresparse.h into structured API items."""
    text = path.read_text(encoding="utf-8")
    n = len(text)
    pos = 0

    file_doc = CDoc()
    enums: List[CEnumType] = []
    enum_map: Dict[str, CEnumType] = {}
    opaque_handles: List[COpaqueHandle] = []
    structs: List[CStructType] = []
    func_ptrs: List[CFuncPtrTypedef] = []
    loose_defines: List[CDefine] = []
    functions: List[CFunction] = []
    section_order: List[str] = []

    current_section = "General"
    current_subsection = ""
    pending_doc: Optional[str] = None
    first_doc_seen = False

    def set_section(title: str) -> None:
        nonlocal current_section, current_subsection
        clean = " ".join(title.split())
        if clean:
            current_section = clean
            current_subsection = ""
            if clean not in section_order:
                section_order.append(clean)

    while pos < n:
        # Skip whitespace
        if text[pos].isspace():
            pos += 1
            continue

        # Block comments
        if text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            if end == -1:
                break
            raw = text[pos : end + 2]
            pos = end + 2
            if raw.startswith("/**") and not raw.startswith("/***"):
                if not first_doc_seen and "@file" in raw:
                    file_doc = parse_doxygen_doc(raw)
                    first_doc_seen = True
                    pending_doc = None
                else:
                    first_doc_seen = True
                    pending_doc = raw
            else:
                # Check for section banner (====) or subsection banner (----)
                inner_lines = [l.strip(" /*") for l in raw[2:-2].splitlines()]
                non_empty = [l for l in inner_lines if l]
                if any("====" in l for l in non_empty):
                    title_lines = [l.strip("= -") for l in non_empty if not set(l) <= set("= -*")]
                    if title_lines:
                        set_section(" ".join(title_lines))
                    pending_doc = None
                elif any("----" in l for l in non_empty):
                    title_lines = [l.strip("- =") for l in non_empty if not set(l) <= set("- =*")]
                    if title_lines:
                        current_subsection = " ".join(title_lines)
                    pending_doc = None
                elif len(non_empty) == 1 and len(non_empty[0]) < 100 and not non_empty[0].startswith("extern"):
                    # Single-line sub-heading comment like /* Topology & MPI discovery */
                    # Only adopt if it isn't a trailing comment and doesn't look like code
                    if pending_doc is None and not any(ch in non_empty[0] for ch in ";{}"):
                        current_subsection = non_empty[0]
            continue

        # Line comments
        if text.startswith("//", pos):
            end = text.find("\n", pos + 2)
            pos = n if end == -1 else end + 1
            continue

        # Preprocessor directives
        if text[pos] == "#":
            # Read full directive (handling line continuations)
            start = pos
            while pos < n:
                nl = text.find("\n", pos)
                if nl == -1:
                    pos = n
                    break
                if nl > 0 and text[nl - 1] == "\\":
                    pos = nl + 1
                else:
                    pos = nl + 1
                    break
            directive = text[start:pos].strip()
            m_def = re.match(r"^#\s*define\s+(LS_[A-Z0-9_]+)\s+(.+)$", directive)
            if m_def:
                cname = m_def.group(1)
                cval = " ".join(m_def.group(2).split())
                if cname != "LS_API":
                    m_cast = re.match(r"^\(\((ls_[a-z0-9_]+_t)\)\s*([^)]+)\)$", cval)
                    enum_ty = m_cast.group(1) if m_cast else None
                    val_disp = m_cast.group(2).strip() if m_cast else cval
                    doc_str = clean_doxygen_inline(" ".join(strip_doxygen_comment(pending_doc))) if pending_doc else ""
                    item = CDefine(name=cname, value=val_disp, enum_type=enum_ty, doc=doc_str, section=current_section)
                    if enum_ty and enum_ty in enum_map:
                        enum_map[enum_ty].constants.append(item)
                    else:
                        loose_defines.append(item)
            pending_doc = None
            continue

        # extern "C" { or closing }
        if text.startswith('extern "C"', pos):
            brace = text.find("{", pos)
            pos = brace + 1 if brace != -1 else pos + 10
            pending_doc = None
            continue
        if text[pos] == "}":
            pos += 1
            pending_doc = None
            continue

        # typedef declarations
        if re.match(r"typedef\b", text[pos:]):
            start = pos
            depth = 0
            while pos < n:
                ch = text[pos]
                if text.startswith("/*", pos):
                    end = text.find("*/", pos + 2)
                    pos = n if end == -1 else end + 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                elif ch == ";" and depth == 0:
                    pos += 1
                    break
                pos += 1
            decl = text[start:pos].strip()
            doc_obj = parse_doxygen_doc(pending_doc)
            pending_doc = None

            # Case 1: typedef struct { ... } ls_foo_t; (or typedef struct ls_foo { ... } ls_foo_t;)
            if "{" in decl and "}" in decl:
                lbrace = decl.find("{")
                rbrace = decl.rfind("}")
                tail = decl[rbrace + 1 :].strip().rstrip(";").strip()
                m_tname = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", tail)
                tname = m_tname.group(1) if m_tname else tail
                fields = parse_struct_fields(decl[lbrace + 1 : rbrace])
                # Build clean raw declaration without comments for code block
                clean_raw = re.sub(r"/\*[\s\S]*?\*/", "", decl)
                clean_raw = "\n".join(l.rstrip() for l in clean_raw.splitlines() if l.strip())
                structs.append(CStructType(name=tname, doc=doc_obj, fields=fields, raw_decl=clean_raw, section=current_section))
                continue

            # Case 2: Function pointer typedef: typedef ret (*ls_foo_fn)(...);
            m_fp = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", decl)
            if m_fp:
                fp_name = m_fp.group(1)
                func_ptrs.append(CFuncPtrTypedef(name=fp_name, doc=doc_obj, raw_decl=decl, section=current_section))
                continue

            # Case 3: Opaque handle forward declaration: typedef struct ls_foo ls_foo_t;
            m_opaque = re.match(r"^typedef\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$", " ".join(decl.split()))
            if m_opaque:
                opaque_handles.append(COpaqueHandle(
                    name=m_opaque.group(2),
                    struct_tag=m_opaque.group(1),
                    doc=doc_obj,
                    section=current_section,
                ))
                continue

            # Case 4: Fixed-width descriptor enum / scalar typedef: typedef int32_t ls_foo_t;
            m_scalar = re.match(r"^typedef\s+(.+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$", " ".join(decl.split()))
            if m_scalar:
                etype = CEnumType(
                    name=m_scalar.group(2),
                    underlying=m_scalar.group(1),
                    doc=doc_obj,
                    section=current_section,
                )
                enums.append(etype)
                enum_map[etype.name] = etype
                continue
            continue

        # LS_API function declarations
        if re.match(r"LS_API\b", text[pos:]):
            start = pos
            while pos < n and text[pos] != ";":
                if text.startswith("/*", pos):
                    end = text.find("*/", pos + 2)
                    pos = n if end == -1 else end + 2
                else:
                    pos += 1
            if pos < n and text[pos] == ";":
                pos += 1
            raw_sig = text[start:pos].strip()
            # Clean internal comments and normalize spacing slightly while keeping multiline readable
            sig_clean = re.sub(r"/\*[\s\S]*?\*/", "", raw_sig).strip()
            # Extract function name (identifier immediately before the first '(')
            m_fn = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig_clean)
            fn_name = m_fn.group(1) if m_fn else "unknown"
            doc_obj = parse_doxygen_doc(pending_doc)
            pending_doc = None
            functions.append(CFunction(
                name=fn_name,
                signature=sig_clean,
                doc=doc_obj,
                section=current_section,
                subsection=current_subsection,
            ))
            continue

        # Unknown token: advance past current line
        nl = text.find("\n", pos)
        pos = n if nl == -1 else nl + 1
        pending_doc = None

    return CHeaderData(
        file_doc=file_doc,
        enums=enums,
        opaque_handles=opaque_handles,
        structs=structs,
        func_ptrs=func_ptrs,
        loose_defines=loose_defines,
        functions=functions,
        section_order=section_order,
    )


def route_c_section(section: str) -> str:
    """Map a C header section title to one of the 4 VitePress C API pages."""
    s = section.lower()
    if "status codes" in s or "diagnostics" in s:
        return "index"
    if any(k in s for k in [
        "gpu execution context",
        "gpu vector",
        "dense matrix",
        "strided-batched",
        "blas level",
        "dense direct solvers",
        "mixed-precision iterative refinement",
        "hardware tensor core",
    ]):
        return "core-and-dense"
    if any(k in s for k in [
        "sparse csr matrix",
        "sparse direct solvers",
        "preconditioners, csr transpose",
        "bsr, qrcp",
        "generic sparse operations",
        "specialized gpu sparse formats",
    ]):
        return "sparse-and-solvers"
    return "spectral-complex-opt"


def render_c_doc(doc: CDoc) -> List[str]:
    """Render a parsed CDoc into clean Markdown lines."""
    lines: List[str] = []
    if doc.summary:
        lines.append(escape_vue_markdown(doc.summary))
        lines.append("")
    if doc.body:
        lines.append(escape_vue_markdown(doc.body))
        lines.append("")
    if doc.params:
        lines.append("**Parameters**")
        lines.append("")
        for p in doc.params:
            dir_badge = f" *({p.direction})*" if p.direction else ""
            desc = escape_vue_markdown(" ".join(p.desc.split()))
            lines.append(f"- `{p.name}`{dir_badge} — {desc}")
        lines.append("")
    if doc.returns:
        lines.append(f"**Returns:** {escape_vue_markdown(' '.join(doc.returns.split()))}")
        lines.append("")
    for title, content in doc.extra_sections:
        lines.append(f"**{escape_vue_markdown(title)}**")
        lines.append("")
        lines.append(escape_vue_markdown(content))
        lines.append("")
    for note in doc.notes:
        lines.append(f"::: info Note\n{escape_vue_markdown(note)}\n:::")
        lines.append("")
    for warn in doc.warnings:
        lines.append(f"::: warning Warning\n{escape_vue_markdown(warn)}\n:::")
        lines.append("")
    if doc.see_also:
        refs = ", ".join(escape_vue_markdown(s) for s in doc.see_also)
        lines.append(f"**See also:** {refs}")
        lines.append("")
    return lines


def render_c_function(fn: CFunction) -> List[str]:
    """Render a single C LS_API function block."""
    lines: List[str] = [
        f"### `{fn.name}`",
        "",
        "```c",
        fn.signature,
        "```",
        "",
    ]
    lines.extend(render_c_doc(fn.doc))
    return lines


def emit_c_docs(data: CHeaderData) -> Dict[str, int]:
    """Write all 4 VitePress C/C++ API reference pages and return symbol counts."""
    DOCS_API_C.mkdir(parents=True, exist_ok=True)

    # Partition functions by target page, preserving header section order
    page_sections: Dict[str, Dict[str, List[CFunction]]] = {
        "index": {},
        "core-and-dense": {},
        "sparse-and-solvers": {},
        "spectral-complex-opt": {},
    }
    for fn in data.functions:
        target = route_c_section(fn.section)
        page_sections[target].setdefault(fn.section, []).append(fn)

    # 1. docs/api-c/index.md
    idx: List[str] = [
        "---",
        "outline: [2, 3]",
        "---",
        "",
        "# C / C++ API Reference",
        "",
        f"Complete reference generated directly from [`capi/include/libresparse.h`](https://github.com/greenbrettmichael/libresparse/blob/main/capi/include/libresparse.h): **{len(data.functions)}** exported `LS_API` functions, **{len(data.enums)}** fixed-width descriptor enums, **{len(data.opaque_handles)}** opaque handles, **{len(data.structs)}** POD configuration/report structs, and **{len(data.func_ptrs)}** callback typedefs.",
        "",
        "> Looking for build instructions, CMake / `pkg-config` integration, or a step-by-step quickstart? See the [C / C++ ABI Guide](/bindings/c-cpp).",
        "",
        "## Reference Sections",
        "",
        "| Page | Coverage | Functions |",
        "| --- | --- | ---: |",
        f"| [Overview, Status & Types](/api-c/) | Status codes, diagnostics, enums, opaque handles, POD structs & callbacks | {sum(len(v) for v in page_sections['index'].values())} |",
        f"| [Core, Dense, Batched & Tensor Cores](/api-c/core-and-dense) | Contexts, vectors, dense & batched BLAS/LAPACK, iterative refinement, Tensor Cores | {sum(len(v) for v in page_sections['core-and-dense'].values())} |",
        f"| [Sparse, Direct, Banded & Krylov](/api-c/sparse-and-solvers) | CSR/BSR/SELL-C-σ/Blocked-ELL, SpBLAS, multifrontal direct, banded, preconditioners, Krylov | {sum(len(v) for v in page_sections['sparse-and-solvers'].values())} |",
        f"| [Spectral, Complex, Opt & Multi-GPU](/api-c/spectral-complex-opt) | Complex algebra, matrix functions, control, NLLS/JFNK/ADMM, Nyström, ID/CUR, tensors, trace, multi-GPU | {sum(len(v) for v in page_sections['spectral-complex-opt'].values())} |",
        "",
        "## ABI Conventions",
        "",
    ]
    if data.file_doc.summary:
        idx.append(escape_vue_markdown(data.file_doc.summary))
        idx.append("")
    if data.file_doc.body:
        idx.append(escape_vue_markdown(data.file_doc.body))
        idx.append("")

    # Status codes & diagnostic functions
    idx.append("## Status Codes & Diagnostics")
    idx.append("")
    status_enum = next((e for e in data.enums if e.name == "ls_status_t"), None)
    if status_enum:
        idx.extend(render_c_doc(status_enum.doc))
        idx.append("| Constant | Value | Meaning |")
        idx.append("| --- | ---: | --- |")
        for c in status_enum.constants:
            idx.append(f"| `{c.name}` | `{c.value}` | {md_table_cell(c.doc)} |")
        idx.append("")

    for sec_fns in page_sections["index"].values():
        for fn in sec_fns:
            idx.extend(render_c_function(fn))

    # Fixed-width descriptor enums (excluding ls_status_t already shown above)
    idx.append("## Descriptor Enums & Constants")
    idx.append("")
    for e in data.enums:
        if e.name == "ls_status_t":
            continue
        idx.append(f"### `{e.name}`")
        idx.append("")
        idx.append(f"```c\ntypedef {e.underlying} {e.name};\n```")
        idx.append("")
        idx.extend(render_c_doc(e.doc))
        if e.constants:
            idx.append("| Constant | Value | Description |")
            idx.append("| --- | ---: | --- |")
            for c in e.constants:
                idx.append(f"| `{c.name}` | `{c.value}` | {md_table_cell(c.doc)} |")
            idx.append("")

    # Opaque handles table
    idx.append("## Opaque Handles")
    idx.append("")
    idx.append("All opaque handles are heap-allocated GPU or solver objects owned by the caller and released via their matching `ls_*_destroy()` function (passing `NULL` is always a safe no-op).")
    idx.append("")
    idx.append("| Handle Typedef | Description |")
    idx.append("| --- | --- |")
    for h in data.opaque_handles:
        desc = h.doc.summary
        if h.doc.body:
            desc = (desc + " " + h.doc.body).strip()
        idx.append(f"| `{h.name}` | {md_table_cell(desc)} |")
    idx.append("")

    # Callback function pointer typedefs
    if data.func_ptrs:
        idx.append("## Callback Function Pointer Typedefs")
        idx.append("")
        for fp in data.func_ptrs:
            idx.append(f"### `{fp.name}`")
            idx.append("")
            idx.append("```c")
            idx.append(fp.raw_decl)
            idx.append("```")
            idx.append("")
            idx.extend(render_c_doc(fp.doc))

    # POD configuration & report structs
    idx.append("## POD Configuration & Report Structs")
    idx.append("")
    for st in data.structs:
        idx.append(f"### `{st.name}`")
        idx.append("")
        idx.extend(render_c_doc(st.doc))
        if st.fields:
            idx.append("| Field | Declaration | Description |")
            idx.append("| --- | --- | --- |")
            for f in st.fields:
                idx.append(f"| `{f.name}` | `{md_table_cell(f.decl)}` | {md_table_cell(f.doc)} |")
            idx.append("")
        else:
            idx.append("```c")
            idx.append(st.raw_decl)
            idx.append("```")
            idx.append("")

    (DOCS_API_C / "index.md").write_text("\n".join(idx).rstrip() + "\n", encoding="utf-8")

    # 2–4. Categorized C function reference pages
    page_meta = {
        "core-and-dense": (
            "Core, Dense, Batched & Tensor Cores (C / C++)",
            "GPU execution contexts, vectors, column-major dense and strided-batched matrices, BLAS/LAPACK kernels, mixed-precision iterative refinement, and hardware Tensor Core routines.",
        ),
        "sparse-and-solvers": (
            "Sparse Formats, Direct, Banded & Krylov Solvers (C / C++)",
            "CSR, BSR, SELL-C-σ, and Blocked-ELL sparse formats; SpBLAS; sparse multifrontal direct solvers (Cholesky, LDLᵀ, LU, QR); banded direct solvers; GPU preconditioners (AMG, Schwarz, ILU/IC, SPAI, Jacobi); and iterative Krylov solvers.",
        ),
        "spectral-complex-opt": (
            "Spectral, Complex, Optimization, Tensors & Multi-GPU (C / C++)",
            "Complex dense/sparse/spectral solvers, matrix functions and control equations, 64-bit CSR and zero-copy GPU interop, nonlinear optimization (LM, Dogleg, JFNK, Anderson, ADMM), randomized Nyström/ID/CUR, tensor decompositions, stochastic trace estimation, and multi-GPU / distributed solvers.",
        ),
    }

    for slug, (title, lead) in page_meta.items():
        sec_map = page_sections[slug]
        total_fns = sum(len(v) for v in sec_map.values())
        lines: List[str] = [
            "---",
            "outline: [2, 3]",
            "---",
            "",
            f"# {title}",
            "",
            f"{lead} (**{total_fns}** functions.)",
            "",
        ]
        # Section quick table of contents
        if len(sec_map) > 1:
            lines.append("## Sections on This Page")
            lines.append("")
            for sec_title, fns in sec_map.items():
                clean_sec = escape_vue_markdown(sec_title)
                anchor = slugify_heading(sec_title)
                unit = "function" if len(fns) == 1 else "functions"
                lines.append(f"- [{clean_sec}](#{anchor}) ({len(fns)} {unit})")
            lines.append("")

        for sec_title, fns in sec_map.items():
            anchor = slugify_heading(sec_title)
            lines.append(f"## {escape_vue_markdown(sec_title)} {{#{anchor}}}")
            lines.append("")
            for fn in fns:
                lines.extend(render_c_function(fn))

        (DOCS_API_C / f"{slug}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    return {
        "functions": len(data.functions),
        "enums": len(data.enums),
        "opaque_handles": len(data.opaque_handles),
        "structs": len(data.structs),
        "func_ptrs": len(data.func_ptrs),
    }


# =============================================================================
# Python (PyO3 + __init__.py) Parser & Markdown Emitter
# =============================================================================

@dataclass
class PyField:
    name: str
    py_type: str
    doc: str


@dataclass
class PyMethod:
    name: str
    kind: str  # "new", "staticmethod", "getter", "method"
    signature: str
    doc: str


@dataclass
class PyClass:
    py_name: str
    rust_name: str
    source_file: str
    doc: str
    fields: List[PyField] = field(default_factory=list)
    methods: List[PyMethod] = field(default_factory=list)


@dataclass
class PyFunction:
    py_name: str
    source_file: str
    signature: str
    doc: str


def rust_type_to_py(rust_ty: str) -> str:
    """Convert common PyO3 Rust field/return types to readable Python types."""
    t = rust_ty.strip()
    if t.startswith("Option<") and t.endswith(">"):
        inner = rust_type_to_py(t[7:-1])
        return f"{inner} | None"
    if t.startswith("Vec<") and t.endswith(">"):
        inner = rust_type_to_py(t[4:-1])
        return f"list[{inner}]"
    mapping = {
        "bool": "bool",
        "usize": "int",
        "isize": "int",
        "i32": "int",
        "i64": "int",
        "u32": "int",
        "u64": "int",
        "f32": "float",
        "f64": "float",
        "String": "str",
        "&str": "str",
    }
    if t in mapping:
        return mapping[t]
    if t.startswith("Py") and len(t) > 2 and t[2].isupper():
        return t[2:]
    return t


def normalize_py_signature(sig: str) -> str:
    """Clean a PyO3 signature attribute into idiomatic Python."""
    s = " ".join(sig.split())
    # Replace Rust booleans used as default values
    s = re.sub(r"(=\s*)true\b", r"\1True", s)
    s = re.sub(r"(=\s*)false\b", r"\1False", s)
    return s


def rust_params_to_py_sig(params_str: str, drop_self: bool = True) -> str:
    """Fallback signature builder from Rust fn(...) parameter list when no #[pyo3(signature)] exists."""
    # Split top-level commas (respecting <...> and (...))
    parts: List[str] = []
    depth = 0
    cur = []
    for ch in params_str:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())

    out: List[str] = []
    for p in parts:
        if not p:
            continue
        if drop_self and re.match(r"^(&\s*(mut\s+)?)?self\b", p):
            continue
        # Drop py: Python<'_> or _py: Python<'_>
        if re.search(r":\s*Python\b", p):
            continue
        # Strip leading mut
        p_clean = re.sub(r"^mut\s+", "", p)
        if ":" in p_clean:
            name, ty = p_clean.split(":", 1)
            name = name.strip().lstrip("_") or name.strip()
            ty = ty.strip()
            if ty.startswith("Option<"):
                out.append(f"{name}=None")
            else:
                out.append(name)
        else:
            out.append(p_clean)
    return ", ".join(out)


def find_matching_delim(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Find matching closing delimiter, respecting string literals and comments."""
    n = len(text)
    depth = 0
    pos = open_pos
    in_str = False
    while pos < n:
        ch = text[pos]
        if in_str:
            if ch == "\\" and pos + 1 < n:
                pos += 2
                continue
            if ch == '"':
                in_str = False
            pos += 1
            continue
        if text.startswith("//", pos):
            nl = text.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
            continue
        if text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
            continue
        if ch == '"':
            in_str = True
            pos += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def parse_rust_attributes_and_doc(lines: List[str], item_line_idx: int) -> Tuple[str, List[str]]:
    """Walk backwards from item_line_idx to gather contiguous doc comments (///) and #[...] attributes."""
    attrs: List[str] = []
    doc_lines: List[str] = []
    i = item_line_idx - 1
    while i >= 0:
        s = lines[i].strip()
        if not s:
            # Stop if we already collected doc lines and hit blank line before another doc
            # Actually attributes and doc comments in Rust can be separated by blank lines rarely,
            # but stopping on blank line if we haven't seen an open attribute is safe.
            if doc_lines or attrs:
                # Check if line above blank is still part of the same doc/attr block? Usually no.
                break
            i -= 1
            continue
        if s.startswith("///"):
            content = s[3:]
            if content.startswith(" "):
                content = content[1:]
            doc_lines.append(content)
            i -= 1
            continue
        if s.startswith("#["):
            attrs.append(s)
            i -= 1
            continue
        # Handle multi-line attribute closing line like `)]` or `))]`
        if s.endswith("]") and not s.endswith(";"):
            # Walk back until matching #[
            buf = [s]
            j = i - 1
            found = False
            while j >= 0:
                sj = lines[j].strip()
                buf.append(sj)
                if sj.startswith("#["):
                    found = True
                    break
                j -= 1
            if found:
                attrs.append(" ".join(reversed(buf)))
                i = j - 1
                continue
        break
    doc_lines.reverse()
    attrs.reverse()
    return "\n".join(doc_lines).strip(), attrs


def extract_pyo3_attr_parts(attrs: List[str]) -> Tuple[Optional[str], Optional[str], bool, bool, bool, bool]:
    """Return (pyo3_name, pyo3_signature, is_new, is_static, is_getter, is_pyfunction)."""
    py_name: Optional[str] = None
    py_sig: Optional[str] = None
    is_new = False
    is_static = False
    is_getter = False
    is_pyfn = False

    for a in attrs:
        if a == "#[new]":
            is_new = True
        elif a == "#[staticmethod]":
            is_static = True
        elif a == "#[getter]" or a.startswith("#[getter("):
            is_getter = True
        elif a == "#[pyfunction]" or a.startswith("#[pyfunction("):
            is_pyfn = True

        # Extract name = "..." from #[pyclass(name = "...")] or #[pyo3(name = "...")]
        m_name = re.search(r'\bname\s*=\s*"([^"]+)"', a)
        if m_name:
            py_name = m_name.group(1)

        # Extract signature = (...) with balanced parentheses
        m_sig = re.search(r"\bsignature\s*=\s*\(", a)
        if m_sig:
            open_p = m_sig.end() - 1
            close_p = find_matching_delim(a, open_p, "(", ")")
            if close_p != -1:
                py_sig = normalize_py_signature(a[open_p + 1 : close_p])

    return py_name, py_sig, is_new, is_static, is_getter, is_pyfn


def expand_direct_solver_macro(source: str) -> str:
    """Expand define_direct_solver!(...) invocations in python/src/lib.rs into concrete Rust items."""
    m_def = re.search(r"macro_rules!\s+define_direct_solver\s*\{", source)
    if not m_def:
        return source
    brace_start = source.find("{", m_def.start())
    brace_end = find_matching_delim(source, brace_start, "{", "}")
    if brace_end == -1:
        return source
    macro_body_full = source[brace_start + 1 : brace_end]
    # Extract the expansion template after `=> {`
    m_arrow = re.search(r"=>\s*\{", macro_body_full)
    if not m_arrow:
        return source
    tpl_open = macro_body_full.find("{", m_arrow.start())
    tpl_close = find_matching_delim(macro_body_full, tpl_open, "{", "}")
    template = macro_body_full[tpl_open + 1 : tpl_close]

    # Remove the macro definition itself so we don't parse `$py_name` as a real class
    cleaned = source[: m_def.start()] + source[brace_end + 1 :]

    # Find and expand all define_direct_solver!(...) calls
    expanded_blocks: List[str] = []
    pos = 0
    while True:
        m_call = re.search(r"define_direct_solver!\s*\(", cleaned[pos:])
        if not m_call:
            break
        abs_start = pos + m_call.start()
        open_p = pos + m_call.end() - 1
        close_p = find_matching_delim(cleaned, open_p, "(", ")")
        if close_p == -1:
            break
        args_raw = cleaned[open_p + 1 : close_p]
        # Extract first two args ($py_name, $py_str) and whether `lowp = true` is present
        m_args = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\"([^\"]+)\"", args_raw)
        if m_args:
            py_ident = m_args.group(1)
            py_str = m_args.group(2)
            has_lowp = "lowp" in args_raw
            inst = template
            inst = inst.replace("$py_name", py_ident)
            inst = inst.replace("$py_str", f'"{py_str}"')
            # Handle $( ... )? optional lowp block
            def repl_opt(m: re.Match) -> str:
                return m.group(1) if has_lowp else ""
            inst = re.sub(r"\$\(\s*([\s\S]*?)\s*\)\?", repl_opt, inst)
            expanded_blocks.append(inst)
        # Replace call + trailing semicolon with expanded text
        after = close_p + 1
        if after < len(cleaned) and cleaned[after] == ";":
            after += 1
        cleaned = cleaned[:abs_start] + "\n" + (expanded_blocks[-1] if expanded_blocks else "") + "\n" + cleaned[after:]
        pos = abs_start + (len(expanded_blocks[-1]) if expanded_blocks else 0) + 2

    return cleaned


def parse_python_rs_file(path: Path) -> Tuple[List[PyClass], List[PyFunction]]:
    """Parse #[pyclass], #[pymethods], and #[pyfunction] items from a PyO3 Rust source file."""
    raw = path.read_text(encoding="utf-8")
    if path.name == "lib.rs":
        raw = expand_direct_solver_macro(raw)

    lines = raw.splitlines()
    # Map character offset -> 0-based line index
    line_starts: List[int] = []
    off = 0
    for l in lines:
        line_starts.append(off)
        off += len(l) + 1

    def offset_to_line(pos: int) -> int:
        # Binary search
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi

    classes: Dict[str, PyClass] = {}
    class_order: List[str] = []
    functions: List[PyFunction] = []

    # 1. Find all `struct Foo { ... }` with `#[pyclass...]`
    for m in re.finditer(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", raw, re.MULTILINE):
        line_idx = offset_to_line(m.start())
        doc, attrs = parse_rust_attributes_and_doc(lines, line_idx)
        if not any(a.startswith("#[pyclass") for a in attrs):
            continue
        rust_name = m.group(1)
        py_name, _, _, _, _, _ = extract_pyo3_attr_parts(attrs)
        py_name = py_name or rust_name
        body_open = m.end() - 1
        body_close = find_matching_delim(raw, body_open, "{", "}")
        body_text = raw[body_open + 1 : body_close] if body_close != -1 else ""
        body_lines = body_text.splitlines()

        # Parse #[pyo3(get)] fields
        fields: List[PyField] = []
        for fi, fl in enumerate(body_lines):
            fm = re.match(r"^\s*(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,]+),?\s*$", fl)
            if not fm:
                continue
            fdoc, fattrs = parse_rust_attributes_and_doc(body_lines, fi)
            if any("get" in a and "pyo3" in a for a in fattrs):
                fields.append(PyField(
                    name=fm.group(1),
                    py_type=rust_type_to_py(fm.group(2)),
                    doc=fdoc,
                ))

        cls = PyClass(
            py_name=py_name,
            rust_name=rust_name,
            source_file=path.name,
            doc=doc,
            fields=fields,
        )
        classes[rust_name] = cls
        class_order.append(rust_name)

    # 2. Find all `#[pymethods] impl Foo { ... }`
    for m in re.finditer(r"^\s*impl\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", raw, re.MULTILINE):
        line_idx = offset_to_line(m.start())
        _, attrs = parse_rust_attributes_and_doc(lines, line_idx)
        if not any(a.startswith("#[pymethods") for a in attrs):
            continue
        rust_name = m.group(1)
        if rust_name not in classes:
            continue
        cls = classes[rust_name]
        body_open = m.end() - 1
        body_close = find_matching_delim(raw, body_open, "{", "}")
        if body_close == -1:
            continue
        impl_text = raw[body_open + 1 : body_close]
        impl_lines = impl_text.splitlines()
        impl_line_starts: List[int] = []
        ioff = 0
        for il in impl_lines:
            impl_line_starts.append(ioff)
            ioff += len(il) + 1

        def impl_off_to_line(pos: int) -> int:
            lo, hi = 0, len(impl_line_starts) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if impl_line_starts[mid] <= pos:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return hi

        # Walk top-level `fn ...` inside impl block (brace depth == 0)
        pos = 0
        depth = 0
        in_str = False
        ilen = len(impl_text)
        while pos < ilen:
            ch = impl_text[pos]
            if in_str:
                if ch == "\\" and pos + 1 < ilen:
                    pos += 2
                    continue
                if ch == '"':
                    in_str = False
                pos += 1
                continue
            if impl_text.startswith("//", pos):
                nl = impl_text.find("\n", pos + 2)
                pos = ilen if nl == -1 else nl + 1
                continue
            if impl_text.startswith("/*", pos):
                end = impl_text.find("*/", pos + 2)
                pos = ilen if end == -1 else end + 2
                continue
            if ch == '"':
                in_str = True
                pos += 1
                continue
            if ch == "{":
                depth += 1
                pos += 1
                continue
            if ch == "}":
                depth -= 1
                pos += 1
                continue
            if depth == 0:
                m_fn = re.match(r"(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", impl_text[pos:])
                if m_fn:
                    fn_line = impl_off_to_line(pos)
                    mdoc, mattrs = parse_rust_attributes_and_doc(impl_lines, fn_line)
                    fn_rust_name = m_fn.group(1)
                    open_p = pos + m_fn.end() - 1
                    close_p = find_matching_delim(impl_text, open_p, "(", ")")
                    params_raw = impl_text[open_p + 1 : close_p] if close_p != -1 else ""
                    py_mname, py_sig, is_new, is_static, is_getter, _ = extract_pyo3_attr_parts(mattrs)
                    final_name = py_mname or fn_rust_name
                    sig = py_sig if py_sig is not None else rust_params_to_py_sig(params_raw, drop_self=True)
                    if is_new:
                        kind = "new"
                    elif is_getter:
                        kind = "getter"
                    elif is_static:
                        kind = "staticmethod"
                    else:
                        kind = "method"
                    cls.methods.append(PyMethod(name=final_name, kind=kind, signature=sig, doc=mdoc))
                    # Advance past parameter list so we skip function body cleanly
                    pos = close_p + 1 if close_p != -1 else pos + m_fn.end()
                    continue
            pos += 1

    # 3. Find all top-level `#[pyfunction]` functions
    for m in re.finditer(r"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", raw, re.MULTILINE):
        line_idx = offset_to_line(m.start())
        fdoc, fattrs = parse_rust_attributes_and_doc(lines, line_idx)
        py_fname, py_sig, _, _, _, is_pyfn = extract_pyo3_attr_parts(fattrs)
        if not is_pyfn:
            continue
        final_name = py_fname or m.group(1)
        open_p = m.end() - 1
        close_p = find_matching_delim(raw, open_p, "(", ")")
        params_raw = raw[open_p + 1 : close_p] if close_p != -1 else ""
        sig = py_sig if py_sig is not None else rust_params_to_py_sig(params_raw, drop_self=False)
        functions.append(PyFunction(
            py_name=final_name,
            source_file=path.name,
            signature=sig,
            doc=fdoc,
        ))

    return [classes[k] for k in class_order], functions


def format_numpydoc_to_markdown(doc: str) -> str:
    """Convert NumPyDoc / reST-flavored docstrings into clean VitePress Markdown."""
    if not doc.strip():
        return ""
    lines = doc.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)
    current_section: Optional[str] = None
    in_example_code = False

    def close_example() -> None:
        nonlocal in_example_code
        if in_example_code:
            out.append("```")
            out.append("")
            in_example_code = False

    def convert_inline_rst(s: str) -> str:
        # Convert ``code`` to `code`
        return re.sub(r"``([^`]+)``", r"`\1`", s)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Detect NumPyDoc underlined heading:
        # Title
        # -----
        if (
            i + 1 < n
            and stripped
            and not stripped.startswith(">>>")
            and not stripped.startswith("-")
            and re.match(r"^-{3,}\s*$", lines[i + 1].strip())
        ):
            close_example()
            current_section = stripped
            out.append(f"**{escape_vue_markdown(convert_inline_rst(stripped))}**")
            out.append("")
            i += 2
            continue

        # Examples section: wrap >>> doctest blocks in ```python fences
        if current_section and current_section.lower().startswith("example"):
            if stripped.startswith(">>>") or stripped.startswith("...") or in_example_code:
                if not in_example_code:
                    out.append("```python")
                    in_example_code = True
                if not stripped:
                    close_example()
                else:
                    out.append(line)
                i += 1
                continue

        # Structured NumPyDoc field lists in Parameters / Returns / Raises / Attributes
        if current_section and current_section.lower() in {"parameters", "returns", "raises", "attributes", "fields"}:
            # Header line of an entry is non-indented and non-empty
            if line and not line[0].isspace():
                header = convert_inline_rst(stripped)
                # Collect indented description lines
                desc_lines: List[str] = []
                j = i + 1
                while j < n:
                    nxt = lines[j]
                    if not nxt.strip():
                        # Peek ahead: if next non-empty line is indented, keep paragraph break
                        k = j + 1
                        while k < n and not lines[k].strip():
                            k += 1
                        if k < n and lines[k].startswith("    "):
                            desc_lines.append("")
                            j += 1
                            continue
                        break
                    if nxt.startswith("    ") or nxt.startswith("\t"):
                        desc_lines.append(nxt[4:] if nxt.startswith("    ") else nxt[1:])
                        j += 1
                    else:
                        break
                # Format entry
                if " : " in header:
                    pname, ptype = header.split(" : ", 1)
                    head_md = f"- **`{pname.strip()}`** (*{escape_vue_markdown(ptype.strip())}*)"
                else:
                    head_md = f"- **`{escape_vue_markdown(header)}`**"

                if desc_lines:
                    # Check if desc contains sub-bullets
                    cleaned_desc: List[str] = []
                    for dl in desc_lines:
                        dl_c = escape_vue_markdown(convert_inline_rst(dl))
                        if dl_c.lstrip().startswith("- "):
                            cleaned_desc.append("  " + dl_c.lstrip())
                        elif dl_c == "":
                            cleaned_desc.append("")
                        else:
                            cleaned_desc.append("  " + dl_c)
                    if len(cleaned_desc) == 1 and not cleaned_desc[0].lstrip().startswith("- "):
                        out.append(f"{head_md} — {cleaned_desc[0].strip()}")
                    else:
                        out.append(f"{head_md} — {cleaned_desc[0].strip()}" if cleaned_desc[0] and not cleaned_desc[0].lstrip().startswith("- ") else head_md)
                        start_idx = 1 if (cleaned_desc[0] and not cleaned_desc[0].lstrip().startswith("- ")) else 0
                        for dl in cleaned_desc[start_idx:]:
                            out.append(dl)
                else:
                    out.append(head_md)
                i = j
                continue
            elif not stripped:
                out.append("")
                i += 1
                continue

        # Default prose / bullet line
        out.append(escape_vue_markdown(convert_inline_rst(line)))
        i += 1

    close_example()
    # Collapse excessive blank lines
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return result


def parse_py_init(path: Path) -> Tuple[str, List[str], Dict[str, PyFunction]]:
    """Extract module docstring, __all__, and pure-Python functions from python/python/libresparse/__init__.py."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    mod_doc = ast.get_docstring(tree) or ""
    all_names: List[str] = []
    py_funcs: Dict[str, PyFunction] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_names = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            doc = ast.get_docstring(node) or ""
            sig = ast.unparse(node.args)
            py_funcs[node.name] = PyFunction(
                py_name=node.name,
                source_file="__init__.py",
                signature=sig,
                doc=doc,
            )

    if "from_dlpack" not in py_funcs:
        raise RuntimeError("Could not find from_dlpack in __init__.py")
    return mod_doc, all_names, py_funcs


def parse_dlpack_overview(path: Path) -> str:
    """Extract the module-level //! overview from python/src/dlpack.rs."""
    lines: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("//!"):
            c = line[3:]
            if c.startswith(" "):
                c = c[1:]
            lines.append(c)
        elif lines:
            break
    text = "\n".join(lines).strip()
    # Demote ## headings to ### so they nest under ## DLPack v1.0 Interoperability
    text = re.sub(r"^## ", "### ", text, flags=re.MULTILINE)
    # Clean intra-rustdoc links [`Foo`] -> `Foo`
    text = re.sub(r"\[`([^`]+)`\]", r"`\1`", text)
    return escape_vue_markdown(text)


def render_py_class(cls: PyClass) -> List[str]:
    """Render a Python class with its constructor, properties, and methods."""
    lines: List[str] = [f"### `class {cls.py_name}`", ""]

    # Show constructor signature first if #[new] exists
    ctor = next((m for m in cls.methods if m.kind == "new"), None)
    if ctor:
        lines.append("```python")
        lines.append(f"{cls.py_name}({ctor.signature})")
        lines.append("```")
        lines.append("")

    if cls.doc:
        lines.append(format_numpydoc_to_markdown(cls.doc))
        lines.append("")

    if ctor and ctor.doc:
        lines.append(f"#### `{cls.py_name}.__init__`")
        lines.append("")
        lines.append(format_numpydoc_to_markdown(ctor.doc))
        lines.append("")

    # Properties: #[pyo3(get)] fields + #[getter] methods
    getters = [m for m in cls.methods if m.kind == "getter"]
    if cls.fields or getters:
        lines.append("**Properties & Attributes**")
        lines.append("")
        lines.append("| Attribute | Type / Kind | Description |")
        lines.append("| --- | --- | --- |")
        for f in cls.fields:
            lines.append(f"| `{f.name}` | `{f.py_type}` | {md_table_cell(format_numpydoc_to_markdown(f.doc))} |")
        for g in getters:
            # Use first paragraph of getter docstring in table
            g_first = g.doc.strip().split("\n\n")[0] if g.doc.strip() else ""
            lines.append(f"| `{g.name}` | property | {md_table_cell(format_numpydoc_to_markdown(g_first))} |")
        lines.append("")

    # Methods (staticmethods & instance methods; omit trivial __repr__ noise unless documented substantially)
    methods = [
        m for m in cls.methods
        if m.kind in ("staticmethod", "method") and m.name != "__repr__"
    ]
    if methods:
        for m in methods:
            lines.append(f"#### `{cls.py_name}.{m.name}`")
            lines.append("")
            lines.append("```python")
            if m.kind == "staticmethod":
                lines.append("@staticmethod")
                lines.append(f"def {m.name}({m.signature})")
            else:
                self_sig = f"self, {m.signature}" if m.signature else "self"
                lines.append(f"def {m.name}({self_sig})")
            lines.append("```")
            lines.append("")
            if m.doc:
                lines.append(format_numpydoc_to_markdown(m.doc))
                lines.append("")

    return lines


def render_py_function(fn: PyFunction) -> List[str]:
    """Render a top-level Python function."""
    lines: List[str] = [
        f"### `{fn.py_name}`",
        "",
        "```python",
        f"libresparse.{fn.py_name}({fn.signature})",
        "```",
        "",
    ]
    if fn.doc:
        lines.append(format_numpydoc_to_markdown(fn.doc))
        lines.append("")
    return lines


PY_LAYOUT: Dict[str, List[Tuple[str, List[str]]]] = {
    "core-and-solvers": [
        (
            "Execution Context & GPU Containers",
            [
                "Context",
                "available_backends",
                "active_flavor",
                "installed_flavors",
                "DeviceVec",
                "DenseMatrix",
                "from_dlpack",
            ],
        ),
        ("Sparse Matrix Formats", ["CsrMatrix", "SellCsMatrix", "BlockedEllMatrix"]),
        ("Sparse Direct Solvers", ["SparseCholesky", "SparseLdlt", "SparseLu", "SparseQr"]),
        ("GPU Preconditioners", ["Preconditioner"]),
        ("Iterative Krylov Solvers", ["SolveReport", "pcg", "gmres", "bicgstab", "minres", "nystrom_pcg"]),
    ],
    "advanced-and-distributed": [
        (
            "Spectral & Randomized Decompositions",
            ["lobpcg", "rsvd", "NystromResult", "nystrom_approx", "IdResult", "CurResult", "interpolative_decomp", "cur_decomp"],
        ),
        (
            "Stochastic Trace & Diagonal Estimation",
            ["TraceResult", "XTraceDiagResult", "hutchpp_trace", "hutchpp_trace_fun", "hutchpp_trace_expmv", "xtrace", "xtrace_diag"],
        ),
        (
            "Tensor Decompositions",
            ["DenseTensor", "TuckerResult", "CpResult", "TtResult", "hosvd", "tucker_hooi", "cp_als", "tt_svd", "tt_round", "mttkrp"],
        ),
        (
            "Nonlinear Solvers & Optimization",
            [
                "NllsReport", "nlls_lm_solve", "nlls_dogleg_solve", "eval_robust_loss_and_weights",
                "JfnkReport", "jfnk_solve",
                "AndersonReport", "AndersonAccelerator",
                "AdmmQpReport", "AdmmQpSolver",
            ],
        ),
        (
            "Tensor Cores & Mixed Precision",
            [
                "TensorCoreCapabilities", "RefinementReport",
                "tensor_core_capabilities", "supports_tensor_core",
                "gemm_mixed", "csr_spmm_mixed", "csr_sddmm_mixed",
                "mixed_precision_dense_cholesky_lowp_solve",
                "mixed_precision_dense_lu_lowp_solve",
                "mixed_precision_sparse_cholesky_lowp_solve",
                "mixed_precision_sparse_lu_lowp_solve",
            ],
        ),
        (
            "Multi-GPU & Distributed Linear Algebra",
            [
                "cuda_device_count", "cuda_peer_matrix", "mpi_is_available",
                "MultiGpuContext", "MultiGpuSparseCholesky", "MultiGpuSparseLdlt", "MultiGpuSparseLu",
                "mg_csr_spmv", "mg_csr_spmm", "mg_pcg_solve", "mg_gmres_solve", "mg_bicgstab_solve",
            ],
        ),
    ],
}


def emit_python_docs() -> Dict[str, int]:
    """Parse all Python bindings and emit the 3 VitePress Python API reference pages."""
    DOCS_API_PY.mkdir(parents=True, exist_ok=True)

    mod_doc, raw_exports, py_init_funcs = parse_py_init(PY_INIT)
    all_exports = [s for s in raw_exports if not (s.startswith("__") and s.endswith("__"))]
    dlpack_overview = parse_dlpack_overview(PY_SRC_DIR / "dlpack.rs")

    classes_by_name: Dict[str, PyClass] = {}
    funcs_by_name: Dict[str, PyFunction] = dict(py_init_funcs)

    for rs_path in sorted(PY_SRC_DIR.glob("*.rs")):
        cls_list, fn_list = parse_python_rs_file(rs_path)
        for c in cls_list:
            classes_by_name[c.py_name] = c
        for f in fn_list:
            funcs_by_name[f.py_name] = f

    # Verify 100% coverage of __all__
    parsed_names = set(classes_by_name.keys()) | set(funcs_by_name.keys())
    missing = sorted(set(all_exports) - parsed_names)
    if missing:
        raise RuntimeError(f"Python symbols in __all__ missing from parser output: {missing}")

    # Verify 100% of __all__ is routed in PY_LAYOUT
    routed: Dict[str, Tuple[str, str]] = {}
    for page_slug, sections in PY_LAYOUT.items():
        for sec_title, syms in sections:
            for s in syms:
                routed[s] = (page_slug, sec_title)
    unrouted = sorted(set(all_exports) - set(routed.keys()))
    if unrouted:
        raise RuntimeError(f"Python symbols in __all__ missing from PY_LAYOUT: {unrouted}")

    # 1. docs/api-python/index.md
    idx: List[str] = [
        "---",
        "outline: [2, 3]",
        "---",
        "",
        "# Python API Reference",
        "",
        f"Complete reference generated directly from the PyO3 bindings (`python/src/*.rs`) and `libresparse/__init__.py`: **{len(classes_by_name)}** classes and **{len(funcs_by_name)}** functions (**{len(all_exports)}** total public symbols in `__all__`).",
        "",
        "> Looking for installation (`maturin`), SciPy / PyTorch / CuPy workflows, or quickstart recipes? See the [Python & Zero-Copy DLPack Guide](/bindings/python).",
        "",
        "## Module Overview",
        "",
        format_numpydoc_to_markdown(mod_doc),
        "",
        "## DLPack v1.0 Zero-Copy Interoperability",
        "",
        dlpack_overview,
        "",
        "## Complete Symbol Index",
        "",
        "| Symbol | Kind | Section |",
        "| --- | --- | --- |",
    ]
    for sym in sorted(all_exports, key=lambda s: s.lower()):
        page_slug, sec_title = routed[sym]
        if sym in classes_by_name:
            kind = "class"
            anchor = slugify_heading(f"class {sym}")
        else:
            kind = "function"
            anchor = slugify_heading(sym)
        idx.append(f"| [`{sym}`](/api-python/{page_slug}#{anchor}) | {kind} | {sec_title} |")
    idx.append("")

    (DOCS_API_PY / "index.md").write_text("\n".join(idx).rstrip() + "\n", encoding="utf-8")

    # 2–3. Categorized Python reference pages
    py_page_meta = {
        "core-and-solvers": (
            "Core, Sparse Formats, Direct Solvers, Preconditioners & Krylov (Python)",
            "GPU execution contexts, DLPack-enabled containers, sparse matrix formats (`CSR`, `SELL-C-σ`, `Blocked-ELL`), analyze-once/refactorize-many direct solvers, GPU preconditioners, and Krylov iterative solvers.",
        ),
        "advanced-and-distributed": (
            "Spectral, Tensors, Optimization, Tensor Cores & Multi-GPU (Python)",
            "Eigensolvers, randomized SVD/Nyström/ID/CUR, stochastic trace & diagonal estimation, dense tensor decompositions (Tucker, CP, TT), nonlinear least-squares / JFNK / Anderson / ADMM optimization, mixed-precision Tensor Cores, and multi-GPU / distributed solvers.",
        ),
    }

    for page_slug, (title, lead) in py_page_meta.items():
        sections = PY_LAYOUT[page_slug]
        total_syms = sum(len(syms) for _, syms in sections)
        lines: List[str] = [
            "---",
            "outline: [2, 3]",
            "---",
            "",
            f"# {title}",
            "",
            f"{lead} (**{total_syms}** public symbols.)",
            "",
            "## Sections on This Page",
            "",
        ]
        for sec_title, syms in sections:
            anchor = slugify_heading(sec_title)
            unit = "symbol" if len(syms) == 1 else "symbols"
            lines.append(f"- [{sec_title}](#{anchor}) ({len(syms)} {unit})")
        lines.append("")

        for sec_title, syms in sections:
            anchor = slugify_heading(sec_title)
            lines.append(f"## {sec_title} {{#{anchor}}}")
            lines.append("")
            for sym in syms:
                if sym in classes_by_name:
                    lines.extend(render_py_class(classes_by_name[sym]))
                else:
                    lines.extend(render_py_function(funcs_by_name[sym]))

        (DOCS_API_PY / f"{page_slug}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    return {
        "classes": len(classes_by_name),
        "functions": len(funcs_by_name),
        "all_exports": len(all_exports),
    }


def main() -> int:
    # Sanity-count raw LS_API declarations in libresparse.h
    raw_c = C_HEADER.read_text(encoding="utf-8")
    raw_ls_api_count = len(re.findall(r"^\s*LS_API\b", raw_c, re.MULTILINE))

    c_data = parse_c_header(C_HEADER)
    c_stats = emit_c_docs(c_data)

    if c_stats["functions"] != raw_ls_api_count:
        print(
            f"ERROR: Parsed {c_stats['functions']} LS_API functions, "
            f"but raw header contains {raw_ls_api_count} LS_API declarations!",
            file=sys.stderr,
        )
        return 1

    py_stats = emit_python_docs()

    print(
        f"Generated C/C++ API docs: {c_stats['functions']} functions, "
        f"{c_stats['enums']} enums, {c_stats['opaque_handles']} opaque handles, "
        f"{c_stats['structs']} POD structs, {c_stats['func_ptrs']} callback typedefs."
    )
    print(
        f"Generated Python API docs: {py_stats['classes']} classes, "
        f"{py_stats['functions']} functions ({py_stats['all_exports']} / {py_stats['all_exports']} __all__ exports)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
