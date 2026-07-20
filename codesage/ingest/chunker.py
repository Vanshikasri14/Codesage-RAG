"""
AST-aware code chunker.

Why chunk by AST boundary instead of fixed token windows?
Fixed-size chunking (e.g. "every 500 tokens") cuts functions in half at
arbitrary points: a chunk can start mid-loop with no idea what function it
belongs to, and a single logical unit (a function's signature, body, and
docstring) can be split across two chunks that get embedded and retrieved
independently. For code Q&A, the unit a developer actually asks about
("what does calculate_pnl() do?") is a function, method, or class — so
making that the retrieval unit means each chunk is a complete, self
-contained answer to the questions it's likely to match. The tradeoff: a
handful of very large functions become very large chunks (flagged via
MAX_CHUNK_LINES in config.py rather than force-split, since splitting a
function body arbitrarily reintroduces the exact problem we're avoiding),
and this only works where tree-sitter has a grammar for the language.

This module walks each file's syntax tree and emits one Chunk per:
  - top-level function (`def foo():`, `function foo() {}`, or a top-level
    `const foo = () => {}`)
  - class ("header" chunk: signature + docstring only, no method bodies —
    see _python_class_chunks / _js_class_chunks for why)
  - method inside a class (its own chunk, tagged with parent_class)
  - TypeScript interface / type alias
  - one "module" chunk per file holding whatever's left at the top level
    (imports, constants, `if __name__ == "__main__":` blocks, standalone
    comments, ...) so nothing is silently dropped. This is also what
    happens to an entire file that has no functions/classes at all (a
    config script, a constants file): it becomes one whole-file chunk.

Known limitations (acceptable for v1): nested functions/classes are left
inside their parent chunk rather than split out further, to avoid
over-fragmenting retrieval into tiny pieces; class-level field
declarations aren't captured as their own chunks (only in the class
header's byte range, for Python, if they precede the docstring — which
they never do — so in practice: not captured at all). Both are easy to
extend later if eval numbers show they matter.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser

# --- language setup ----------------------------------------------------

# extension -> (compiled grammar, human-readable language name)
_LANGUAGES: dict[str, tuple[Language, str]] = {
    ".py": (Language(tspython.language()), "python"),
    ".ts": (Language(tsts.language_typescript()), "typescript"),
    ".tsx": (Language(tsts.language_tsx()), "tsx"),
    ".js": (Language(tsjs.language()), "javascript"),
    ".jsx": (Language(tsjs.language()), "javascript"),
}

_PARSERS: dict[str, Parser] = {ext: Parser(lang) for ext, (lang, _name) in _LANGUAGES.items()}


@dataclass
class Chunk:
    file_path: str              # relative to repo root, forward slashes
    language: str                 # "python" | "typescript" | "tsx" | "javascript"
    chunk_type: str               # "function" | "method" | "class" | "type" | "module"
    name: str                      # def/class/type name, or "<module>" for leftovers
    parent_class: str | None       # set only when chunk_type == "method"
    start_line: int                # 1-indexed, inclusive
    end_line: int                   # 1-indexed, inclusive
    docstring: str | None            # leading docstring/comment, if any
    code: str                         # exact source text for this chunk


def chunk_file(path: Path, repo_root: Path) -> list[Chunk]:
    """Parse one file and return its chunks. Returns [] for unreadable/unsupported files."""
    ext = path.suffix
    if ext not in _LANGUAGES:
        return []

    try:
        source = path.read_bytes()
    except OSError:
        return []

    _language, language_name = _LANGUAGES[ext]
    tree = _PARSERS[ext].parse(source)
    rel_path = path.relative_to(repo_root).as_posix()

    if language_name == "python":
        return _chunk_python(tree.root_node, source, rel_path)
    return _chunk_js_like(tree.root_node, source, rel_path, language_name)


# --- shared helpers ----------------------------------------------------

def _text(source: bytes, node: Node) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _line_range(node: Node) -> tuple[int, int]:
    return node.start_point[0] + 1, node.end_point[0] + 1


def _make_module_chunk(
    leftover_nodes: list[Node], source: bytes, rel_path: str, language_name: str
) -> Chunk | None:
    """Bundle top-level statements that aren't a function/class/type into one chunk.

    We slice out just these nodes' source text (skipping over the function/
    class code sitting between them) so imports, constants, and script-level
    logic stay searchable without duplicating chunks we already made.
    """
    if not leftover_nodes:
        return None
    code = "\n".join(_text(source, n) for n in leftover_nodes)
    start_line = leftover_nodes[0].start_point[0] + 1
    end_line = leftover_nodes[-1].end_point[0] + 1
    return Chunk(
        file_path=rel_path,
        language=language_name,
        chunk_type="module",
        name="<module>",
        parent_class=None,
        start_line=start_line,
        end_line=end_line,
        docstring=None,
        code=code,
    )


# --- Python ----------------------------------------------------------

def _python_docstring(body: Node, source: bytes) -> tuple[str | None, int]:
    """Return (docstring text, byte offset just past it) for a def/class body.

    A Python docstring is the first statement in a body if it's a bare
    string expression. The end offset lets callers extend a class "header"
    chunk to include it.
    """
    if not body.children:
        return None, body.start_byte
    first = body.children[0]
    if first.type == "expression_statement" and first.children and first.children[0].type == "string":
        raw = _text(source, first.children[0])
        return _clean_python_docstring(raw), first.end_byte
    return None, body.start_byte


def _clean_python_docstring(raw: str) -> str:
    text = raw.strip()
    for quote in ('"""', "'''", '"', "'"):
        if text.startswith(quote) and text.endswith(quote) and len(text) >= 2 * len(quote):
            return text[len(quote):-len(quote)].strip()
    return text


def _chunk_python(root: Node, source: bytes, rel_path: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    leftovers: list[Node] = []

    for node in root.children:
        target = node.children[-1] if node.type == "decorated_definition" else node

        if target.type == "function_definition":
            chunks.append(_python_function_chunk(node, target, source, rel_path, parent_class=None))
        elif target.type == "class_definition":
            chunks.extend(_python_class_chunks(node, target, source, rel_path))
        else:
            leftovers.append(node)

    module_chunk = _make_module_chunk(leftovers, source, rel_path, "python")
    if module_chunk:
        chunks.append(module_chunk)
    return chunks


def _python_function_chunk(
    outer: Node, func: Node, source: bytes, rel_path: str, parent_class: str | None
) -> Chunk:
    """`outer` is the node whose range we report (includes decorators, if any)."""
    name_node = func.child_by_field_name("name")
    body = func.child_by_field_name("body")
    docstring = _python_docstring(body, source)[0] if body else None
    start_line, end_line = _line_range(outer)
    return Chunk(
        file_path=rel_path,
        language="python",
        chunk_type="method" if parent_class else "function",
        name=_text(source, name_node) if name_node else "<anonymous>",
        parent_class=parent_class,
        start_line=start_line,
        end_line=end_line,
        docstring=docstring,
        code=_text(source, outer),
    )


def _python_class_chunks(outer: Node, cls: Node, source: bytes, rel_path: str) -> list[Chunk]:
    name_node = cls.child_by_field_name("name")
    class_name = _text(source, name_node) if name_node else "<anonymous>"
    body = cls.child_by_field_name("body")

    if body is None:
        docstring, header_end_byte = None, outer.end_byte
    else:
        docstring, header_end_byte = _python_docstring(body, source)
    start_line, _ = _line_range(outer)
    header_end_line = source[:header_end_byte].count(b"\n") + 1

    header_chunk = Chunk(
        file_path=rel_path,
        language="python",
        chunk_type="class",
        name=class_name,
        parent_class=None,
        start_line=start_line,
        end_line=header_end_line,
        docstring=docstring,
        code=source[outer.start_byte:header_end_byte].decode("utf-8", errors="replace"),
    )

    method_chunks: list[Chunk] = []
    if body is not None:
        for member in body.children:
            target = member.children[-1] if member.type == "decorated_definition" else member
            if target.type == "function_definition":
                method_chunks.append(
                    _python_function_chunk(member, target, source, rel_path, parent_class=class_name)
                )
            # Nested classes and plain field assignments are intentionally
            # left uncaptured as separate chunks (see module docstring).

    return [header_chunk, *method_chunks]


# --- TypeScript / TSX / JavaScript ----------------------------------------

_JS_FUNCTION_TYPES = {"function_declaration"}
_JS_CLASS_TYPES = {"class_declaration"}
_JS_TYPE_TYPES = {"interface_declaration", "type_alias_declaration"}


def _js_unwrap_export(node: Node) -> Node:
    """`export function foo() {}` / `export default class {}` -> the inner declaration."""
    if node.type != "export_statement":
        return node
    inner = node.child_by_field_name("declaration")
    return inner if inner is not None else node


def _js_arrow_const(node: Node) -> tuple[Node, Node | None] | None:
    """Match `const foo = (...) => {...}` (or a plain function expression).

    Returns (declarator_node, name_node) if `node` is a single-declarator
    lexical_declaration whose value is a function, else None.
    """
    if node.type != "lexical_declaration":
        return None
    declarators = [c for c in node.children if c.type == "variable_declarator"]
    if len(declarators) != 1:
        return None
    declarator = declarators[0]
    value = declarator.child_by_field_name("value")
    if value is None or value.type not in ("arrow_function", "function_expression"):
        return None
    return declarator, declarator.child_by_field_name("name")


def _js_is_chunkable_declaration(node: Node) -> bool:
    inner = _js_unwrap_export(node)
    if inner.type in _JS_FUNCTION_TYPES or inner.type in _JS_CLASS_TYPES or inner.type in _JS_TYPE_TYPES:
        return True
    return _js_arrow_const(inner) is not None


def _js_leading_comment(node: Node, source: bytes) -> str | None:
    """A `//` or `/** */` comment on the line(s) directly above `node`, if any."""
    prev = node.prev_sibling
    if prev is None or prev.type != "comment":
        return None
    if node.start_point[0] - prev.end_point[0] > 1:
        return None  # blank line between comment and node: not attached
    return _clean_js_comment(_text(source, prev))


def _clean_js_comment(raw: str) -> str:
    text = raw.strip()
    if text.startswith("/*"):
        text = text[2:-2] if text.endswith("*/") else text[2:]
        lines = [line.strip().lstrip("*").strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line)
    if text.startswith("//"):
        return text[2:].strip()
    return text


def _chunk_js_like(root: Node, source: bytes, rel_path: str, language_name: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    leftovers: list[Node] = []

    for node in root.children:
        if node.type == "comment":
            # A comment directly above a chunkable declaration gets picked up
            # as that declaration's docstring (see _js_leading_comment) — skip
            # it here so it isn't duplicated into the module chunk too.
            nxt = node.next_sibling
            attached = (
                nxt is not None
                and nxt.start_point[0] - node.end_point[0] <= 1
                and _js_is_chunkable_declaration(nxt)
            )
            if not attached:
                leftovers.append(node)
            continue

        inner = _js_unwrap_export(node)
        arrow_match = _js_arrow_const(inner)

        if inner.type in _JS_FUNCTION_TYPES:
            chunks.append(_js_function_chunk(node, inner, source, rel_path, language_name, parent_class=None))
        elif inner.type in _JS_CLASS_TYPES:
            chunks.extend(_js_class_chunks(node, inner, source, rel_path, language_name))
        elif inner.type in _JS_TYPE_TYPES:
            chunks.append(_js_type_chunk(node, inner, source, rel_path, language_name))
        elif arrow_match:
            declarator, name_node = arrow_match
            chunks.append(_js_arrow_chunk(node, declarator, name_node, source, rel_path, language_name))
        else:
            leftovers.append(node)

    module_chunk = _make_module_chunk(leftovers, source, rel_path, language_name)
    if module_chunk:
        chunks.append(module_chunk)
    return chunks


def _js_function_chunk(
    outer: Node, func: Node, source: bytes, rel_path: str, language_name: str, parent_class: str | None
) -> Chunk:
    name_node = func.child_by_field_name("name")
    start_line, end_line = _line_range(outer)
    return Chunk(
        file_path=rel_path,
        language=language_name,
        chunk_type="method" if parent_class else "function",
        name=_text(source, name_node) if name_node else "<anonymous>",
        parent_class=parent_class,
        start_line=start_line,
        end_line=end_line,
        docstring=_js_leading_comment(outer, source),
        code=_text(source, outer),
    )


def _js_arrow_chunk(
    outer: Node, declarator: Node, name_node: Node | None, source: bytes, rel_path: str, language_name: str
) -> Chunk:
    start_line, end_line = _line_range(outer)
    return Chunk(
        file_path=rel_path,
        language=language_name,
        chunk_type="function",
        name=_text(source, name_node) if name_node else "<anonymous>",
        parent_class=None,
        start_line=start_line,
        end_line=end_line,
        docstring=_js_leading_comment(outer, source),
        code=_text(source, outer),
    )


def _js_type_chunk(outer: Node, decl: Node, source: bytes, rel_path: str, language_name: str) -> Chunk:
    name_node = decl.child_by_field_name("name")
    start_line, end_line = _line_range(outer)
    return Chunk(
        file_path=rel_path,
        language=language_name,
        chunk_type="type",
        name=_text(source, name_node) if name_node else "<anonymous>",
        parent_class=None,
        start_line=start_line,
        end_line=end_line,
        docstring=_js_leading_comment(outer, source),
        code=_text(source, outer),
    )


def _js_class_chunks(
    outer: Node, cls: Node, source: bytes, rel_path: str, language_name: str
) -> list[Chunk]:
    name_node = cls.child_by_field_name("name")
    class_name = _text(source, name_node) if name_node else "<anonymous>"
    body = cls.child_by_field_name("body")

    # Header chunk: everything through the class body's opening brace, e.g.
    # `export class Widget extends Base {`. Unlike Python, TS/JS docstrings
    # (JSDoc) live *above* the class as a leading comment, not inside the
    # body, so we reuse the same leading-comment lookup used for functions
    # instead of scanning the body for a docstring statement.
    start_line, _ = _line_range(outer)
    header_end_byte = body.start_byte + 1 if body is not None else outer.end_byte
    header_end_line = source[:header_end_byte].count(b"\n") + 1

    header_chunk = Chunk(
        file_path=rel_path,
        language=language_name,
        chunk_type="class",
        name=class_name,
        parent_class=None,
        start_line=start_line,
        end_line=header_end_line,
        docstring=_js_leading_comment(outer, source),
        code=source[outer.start_byte:header_end_byte].decode("utf-8", errors="replace"),
    )

    method_chunks: list[Chunk] = []
    if body is not None:
        for member in body.children:
            if member.type == "method_definition":
                method_chunks.append(
                    _js_function_chunk(member, member, source, rel_path, language_name, parent_class=class_name)
                )
            # Field declarations and nested classes are intentionally left
            # uncaptured as separate chunks (see module docstring).

    return [header_chunk, *method_chunks]
