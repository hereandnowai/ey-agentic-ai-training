"""
Count the REAL lines of code in every lesson file, and write CODE-STATS.md.

WHAT COUNTS AS A LINE OF CODE
    Counted      a line with executable Python on it, even if it also has a
                 trailing comment  ->  x = 1  # set x
    Not counted  blank lines
    Not counted  comment-only lines            ->  # like this one
    Not counted  docstrings and module-level string literals

HOW, AND WHY IT IS NOT A GREP
    Naively skipping lines that start with "#" gets this wrong: a "#" inside a
    string is not a comment, and a triple-quoted docstring spans many lines that
    start with neither "#" nor code. So we use Python's own `tokenize` module —
    the same one the interpreter uses — to find the exact spans of COMMENT and
    docstring tokens, blank them out, and count what is left.

    For notebooks we do the same over the source of every CODE cell; markdown
    cells are documentation and are reported separately.

Usage:  python scripts/count_lines.py
"""

import io
import json
import pathlib
import tokenize

ROOT = pathlib.Path(__file__).resolve().parent.parent


def count_python(source: str) -> int:
    """Lines containing real code, ignoring comments, blanks and docstrings."""
    lines = source.split("\n")
    drop = set()                                        # line numbers to blank out (1-based)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        #  Unparseable source: fall back to the simple rule rather than crashing.
        return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))

    previous = tokenize.INDENT                          # a STRING here means a docstring
    for token in tokens:
        kind, _text, (start_row, _), (end_row, _), _ = token

        if kind == tokenize.COMMENT:
            #  Only drop the line if the comment is the ONLY thing on it.
            if lines[start_row - 1].strip().startswith("#"):
                drop.add(start_row)

        elif kind == tokenize.STRING and previous in (
            tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL,
        ):
            #  A string in statement position is a docstring, not an expression.
            for row in range(start_row, end_row + 1):
                drop.add(row)

        if kind not in (tokenize.NL, tokenize.COMMENT):
            previous = kind

    return sum(
        1 for number, text in enumerate(lines, start=1)
        if text.strip() and number not in drop
    )


def count_notebook(path: pathlib.Path):
    """
    Return (code lines, doc lines, total source lines) for a notebook.

    Measured the same way as a .py file so the two are comparable:
      code  = executable lines inside code cells
      doc   = markdown cell lines PLUS comment-only lines inside code cells
      total = every non-empty source line across all cells

    We deliberately do NOT use the .ipynb file's own line count as the total —
    that is the length of the JSON wrapper (often 10x the real content) and
    would make notebooks look enormous next to scripts.
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_lines = doc_lines = total_lines = 0
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", []))
        rows = [ln for ln in source.split("\n") if ln.strip()]
        total_lines += len(rows)
        if cell.get("cell_type") == "code":
            code_lines += count_python(source)
            doc_lines += sum(1 for ln in rows if ln.strip().startswith("#"))
        elif cell.get("cell_type") == "markdown":
            doc_lines += len(rows)
    return code_lines, doc_lines, total_lines


def count_file(path: pathlib.Path):
    """Return (code lines, doc lines, total lines) for a lesson file."""
    if path.suffix == ".ipynb":
        return count_notebook(path)
    text = path.read_text(encoding="utf-8")
    rows = [ln for ln in text.split("\n") if ln.strip()]   # ignore blank lines
    code = count_python(text)
    comments = sum(1 for ln in rows if ln.strip().startswith("#"))
    return code, comments, len(rows)


#  Which folders make up the course, and what to call them in the report.
TOPICS = [
    ("Day 1", "NLP and Text Processing", "day_01/01_nlp_and_text_processing"),
    ("Day 1", "Data Ingestion and Processing", "day_01/02_data_ingestion_and_processing"),
    ("Day 2", "Introduction to Language Models", "day_02/01_introduction_to_language_models"),
]

SUPPORTING = [                                          # not lessons, but part of the project
    "observability/__init__.py",
    "check_openrouter.py",
    "scripts/py_to_notebook.py",
    "scripts/count_lines.py",
]


def main():
    rows, totals = [], {}

    for day, topic, folder in TOPICS:
        directory = ROOT / folder
        if not directory.exists():
            continue
        files = sorted(
            p for p in directory.iterdir()
            if p.suffix in (".py", ".ipynb") and not p.name.startswith(".")
        )
        for path in files:
            code, docs, total = count_file(path)
            rows.append((day, topic, path.name, code, docs, total))
            totals[day] = totals.get(day, 0) + code

    lines = []
    lines.append("# Code Statistics")
    lines.append("")
    lines.append("Lines of **executable code** in every lesson file — excluding blank lines,")
    lines.append("comment-only lines, and docstrings. A line with code *and* a trailing")
    lines.append("comment counts once, as code.")
    lines.append("")
    lines.append("Notebooks are measured over their cell *source*, not the JSON wrapper, so")
    lines.append("they are directly comparable with the `.py` lessons. \"Total non-blank\" is")
    lines.append("code plus documentation, excluding empty lines.")
    lines.append("")
    lines.append("Counted with Python's own `tokenize` module rather than by pattern matching,")
    lines.append("so a `#` inside a string is not mistaken for a comment and multi-line")
    lines.append("docstrings are excluded properly. Regenerate with:")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run python scripts/count_lines.py")
    lines.append("```")
    lines.append("")

    current_day = current_topic = None
    for day, topic, name, code, docs, total in rows:
        if day != current_day:
            lines.append("")
            lines.append(f"## {day}")
            current_day, current_topic = day, None
        if topic != current_topic:
            lines.append("")
            lines.append(f"### {topic}")
            lines.append("")
            lines.append("| File | Lines of code | Comment / markdown lines | Total non-blank |")
            lines.append("|---|---:|---:|---:|")
            current_topic = topic
        lines.append(f"| `{name}` | {code:,} | {docs:,} | {total:,} |")

        is_last = (rows.index((day, topic, name, code, docs, total)) == len(rows) - 1)
        next_topic = None if is_last else rows[rows.index((day, topic, name, code, docs, total)) + 1][1]
        if next_topic != topic:
            sub = [r for r in rows if r[0] == day and r[1] == topic]
            lines.append(f"| **{len(sub)} files** | **{sum(r[3] for r in sub):,}** "
                         f"| **{sum(r[4] for r in sub):,}** | **{sum(r[5] for r in sub):,}** |")

    lines.append("")
    lines.append("## Summary by day")
    lines.append("")
    lines.append("| Day | Files | Lines of code |")
    lines.append("|---|---:|---:|")
    for day in dict.fromkeys(r[0] for r in rows):
        day_rows = [r for r in rows if r[0] == day]
        lines.append(f"| {day} | {len(day_rows)} | {sum(r[3] for r in day_rows):,} |")
    lines.append(f"| **Total** | **{len(rows)}** | **{sum(r[3] for r in rows):,}** |")

    support = []
    for relative in SUPPORTING:
        path = ROOT / relative
        if path.exists():
            code, docs, total = count_file(path)
            support.append((relative, code, docs, total))
    if support:
        lines.append("")
        lines.append("## Supporting code (not lessons)")
        lines.append("")
        lines.append("| File | Lines of code | Comment lines | Total lines |")
        lines.append("|---|---:|---:|---:|")
        for relative, code, docs, total in support:
            lines.append(f"| `{relative}` | {code:,} | {docs:,} | {total:,} |")
        lines.append(f"| **{len(support)} files** | **{sum(s[1] for s in support):,}** "
                     f"| **{sum(s[2] for s in support):,}** | **{sum(s[3] for s in support):,}** |")

    lines.append("")
    output = ROOT / "CODE-STATS.md"
    output.write_text("\n".join(lines), encoding="utf-8")

    print(f"  wrote {output.name}")
    print(f"  {len(rows)} lesson files, {sum(r[3] for r in rows):,} lines of code")


if __name__ == "__main__":
    main()
