"""
Convert a teaching .py lesson into a Jupyter notebook.

The lesson files have a consistent shape, which is what makes this reliable:

    # ====...       banner header  -> one markdown cell
    # ----...
    #  PART N - ...  section header -> markdown cell, then a code cell
    # ----...
    <code with inline comments>
    # ====...
    #  KEY TAKEAWAY  -> markdown cell
    # ->  ...        output summary -> folded into the takeaway cell

Inline `# ...` comments on code lines are LEFT ALONE — they are the whole
teaching device and belong in the code cells.

Usage:  python scripts/py_to_notebook.py <file.py> [<file.py> ...]
"""

import pathlib
import re
import sys

import nbformat as nbf

RULE = re.compile(r"^#\s*[=\-]{20,}\s*$")          # a banner or divider line
PART = re.compile(r"^#\s{2}(PART .*|KEY TAKEAWAY.*)$")   # a section title inside a banner

#  A notebook kernel has no __file__ — it is defined only when Python runs a
#  script. Notebooks instead run with the notebook's own folder as the working
#  directory, so relative paths are the correct equivalent. Without this
#  rewrite every lesson that loads a data file dies on the first cell.
FILE_PATH_REWRITES = [
    ('pathlib.Path(__file__).resolve().parents[2]', 'pathlib.Path.cwd().resolve().parents[2]'),
    ('pathlib.Path(__file__).parent', 'pathlib.Path.cwd()'),
]


def strip_comment_block(lines):
    """Turn a run of '# ...' lines into plain markdown text."""
    out = []
    for line in lines:
        if RULE.match(line):                       # drop the ==== and ---- rules
            continue
        text = re.sub(r"^#\s?", "", line).rstrip()  # remove the leading '# '
        out.append(text)
    while out and not out[0].strip():              # trim leading blanks
        out.pop(0)
    while out and not out[-1].strip():             # trim trailing blanks
        out.pop()
    return "\n".join(out)


def to_markdown(text, level=2):
    """Format a comment block as markdown, promoting its first line to a heading."""
    lines = text.split("\n")
    if not lines:
        return ""
    head, *rest = lines
    body = "\n".join(rest).strip("\n")
    # Indented sub-blocks read better as fenced text than as broken markdown.
    if body:
        return f"{'#' * level} {head.strip()}\n\n```\n{body}\n```"
    return f"{'#' * level} {head.strip()}"


#  Jupyter renders a DataFrame as a real HTML table, but only through `display()`
#  (or as a cell's final expression). Our lessons call `print(df)` in the MIDDLE
#  of a cell, between explanatory messages, so we rewrite exactly those calls to
#  `display(df)` — rich tables where there is data, ordinary prints elsewhere.
#  `display` is provided automatically inside an IPython kernel; no import needed.
#  Guard: anything containing a quote or an f-string is a MESSAGE, not data, and
#  must keep printing.
PRINTED_FRAME = re.compile(r"""^(\s*)print\(([A-Za-z_][\w\.\[\]\(\)\s,=:'"-]*)\)(\s*#.*)?$""")


def render_frames(code: str) -> str:
    """Rewrite `print(<data>)` as `display(<data>)` so tables render as tables."""
    out = []
    for line in code.split("\n"):
        match = PRINTED_FRAME.match(line)
        if not match:
            out.append(line)
            continue
        indent, inner, comment = match.group(1), match.group(2).strip(), match.group(3) or ""
        #  Only the START of the expression tells us whether it is a message.
        #  Quotes INSIDE are ordinary column access, e.g. df["month"] — which is
        #  exactly the data we most want rendered as a table.
        if inner.startswith(("f'", 'f"', "'", '"')):
            out.append(line)                       # a message, not data
            continue
        out.append(f"{indent}display({inner}){comment}")
        continue
    return "\n".join(out)


def show_figures(code: str) -> str:
    """Display matplotlib figures inline rather than only writing them to disk."""
    #  A script forces the "Agg" backend so it can draw without a window (right
    #  for SSH and CI). In a notebook that same setting suppresses the inline
    #  image — the figure is written to disk and nothing appears. Drop it.
    code = "\n".join(ln for ln in code.split("\n")
                     if 'os.environ["MPLBACKEND"]' not in ln)
    if "fig.savefig" not in code:
        return code
    #  plt.close() frees the figure, which is right for a script but stops a
    #  notebook rendering it. Drop that line and end the cell with the figure.
    kept = [ln for ln in code.split("\n") if not ln.strip().startswith("plt.close(")]
    return "\n".join(kept) + "\n\nfig                                                    # draw it inline here too"


def convert(path: pathlib.Path) -> pathlib.Path:
    lines = path.read_text(encoding="utf-8").split("\n")
    cells, buffer, mode = [], [], None                # mode: "comment" or "code"

    def flush():
        """Emit whatever is in the buffer as the appropriate cell type."""
        nonlocal buffer, mode
        if not buffer:
            return
        if mode == "comment":
            text = strip_comment_block(buffer)
            if text.strip():
                first = text.split("\n", 1)[0]
                level = 1 if cells == [] else 2       # the banner is the title
                cells.append(nbf.v4.new_markdown_cell(to_markdown(text, level)))
        else:
            code = "\n".join(buffer).strip("\n")
            for old, new in FILE_PATH_REWRITES:     # make paths work in a kernel
                code = code.replace(old, new)
            code = render_frames(code)              # let DataFrames draw as real tables
            code = show_figures(code)               # and show plots inline
            if code.strip():
                cells.append(nbf.v4.new_code_cell(code))
        buffer, mode = [], None

    i = 0
    while i < len(lines):
        line = lines[i]

        # A banner/divider starts a comment block: consume until the block ends.
        if RULE.match(line):
            flush()
            block, i = [], i + 1
            while i < len(lines):
                if RULE.match(lines[i]):
                    # A closing rule ends the block unless a PART title follows.
                    if i + 1 < len(lines) and PART.match(lines[i + 1]):
                        i += 1
                        continue
                    i += 1
                    break
                if not lines[i].startswith("#"):
                    break
                block.append(lines[i])
                i += 1
            buffer, mode = block, "comment"
            flush()
            continue

        # Trailing "# -> ..." summary lines become one markdown cell.
        if line.startswith("# ->"):
            flush()
            block = []
            while i < len(lines) and (lines[i].startswith("# ->") or lines[i].startswith("#    ")):
                block.append(re.sub(r"^#\s?", "", lines[i]).rstrip())
                i += 1
            cells.append(nbf.v4.new_markdown_cell(
                "### What this notebook produced\n\n```\n" + "\n".join(block) + "\n```"))
            continue

        if mode != "code":
            flush()
            mode = "code"
        buffer.append(line)
        i += 1

    flush()

    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {                 # so Jupyter picks the right kernel
        "display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}

    out = path.with_suffix(".ipynb")
    nbf.write(notebook, str(out))
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = pathlib.Path(arg)
        out = convert(p)
        nb = nbf.read(str(out), as_version=4)
        md = sum(1 for c in nb.cells if c.cell_type == "markdown")
        code = sum(1 for c in nb.cells if c.cell_type == "code")
        print(f"  {p.name:<48} -> {out.name}  ({md} markdown + {code} code cells)")
