"""Assemble the teaching notebook from text and code kept in separate files.

Each section NN_name has two files:

    notebook_src/text/NN_name.md   prose (Markdown) — edit this to change the words
    notebook_src/code/NN_name.py   code cells, each starting with a line  "# %% <name>"

Inside the Markdown file three directives (HTML comments, so they are invisible in
any Markdown preview) control the layout:

    <!-- code: name -->     insert the code cell called "name" from the matching .py file
    <!-- cell -->           start a new Markdown cell
    <!-- include: path -->  paste in another Markdown file (path relative to the .md file)

Images: reference them as usual, ``![caption](../images/figure.png)`` or
``<img src="../images/figure.png" width="400">`` (paths relative to the .md file,
so they also preview in an editor). Local images are embedded in the notebook as
cell attachments, so they display in Jupyter, Colab and GitHub with no extra files.
Web images (http/https) are left as links.

Sections are concatenated in file-name order. Every code cell must be used exactly once.

    python build_notebook.py                   # write Gravity_Inversion_Demo.ipynb
    python build_notebook.py --execute         # ...and run every code cell (in-process IPython)
    python build_notebook.py --execute-kernel  # ...run through a real Jupyter kernel (nbclient)

Why two ways to execute? nbclient occasionally misses the "idle" message after a
cell that displays ipywidgets and then silently waits for the full per-cell timeout
before moving on (a race in the headless client; real Jupyter/VS Code front-ends
are unaffected). ``--execute`` avoids the messaging layer entirely by running the
cells in an in-process IPython shell, so it is fast and deterministic.
"""

import argparse
import base64
import mimetypes
import pathlib
import re
import sys

import nbformat

ROOT = pathlib.Path(__file__).parent
TEXT = ROOT / "notebook_src" / "text"
CODE = ROOT / "notebook_src" / "code"
OUT = ROOT / "Gravity_Inversion_Demo.ipynb"

DIRECTIVE = re.compile(r"^\s*<!--\s*(code|cell|include)\s*:?\s*(.*?)\s*-->\s*$")
CODE_HEADER = re.compile(r"^# %%\s*(\S.*?)\s*$")
MD_IMAGE = re.compile(r"(!\[[^\]]*\]\()\s*([^)\s]+)(\s*(?:\"[^\"]*\")?\s*\))")
HTML_IMAGE = re.compile(r"(<img\b[^>]*?\bsrc\s*=\s*[\"'])([^\"']+)([\"'])", re.IGNORECASE)


def embed_images(text, base_dir):
    """Replace local image paths with cell attachments. Returns (text, attachments)."""
    attachments = {}

    def attach(path_str):
        if re.match(r"^(https?:|data:|attachment:)", path_str):
            return path_str
        path = (base_dir / path_str).resolve()
        if not path.exists():
            raise FileNotFoundError(f"image not found: {path_str} (looked for {path})")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        name = path.name
        k = 2
        while name in attachments and attachments[name]["path"] != path:
            name, k = f"{path.stem}_{k}{path.suffix}", k + 1
        attachments[name] = {"path": path, "mime": mime}
        return f"attachment:{name}"

    text = MD_IMAGE.sub(lambda m: m.group(1) + attach(m.group(2)) + m.group(3), text)
    text = HTML_IMAGE.sub(lambda m: m.group(1) + attach(m.group(2)) + m.group(3), text)
    data = {name: {a["mime"]: base64.b64encode(a["path"].read_bytes()).decode("ascii")}
            for name, a in attachments.items()}
    return text, data


def read_code_cells(path):
    """Split a percent-format .py file into {name: source}."""
    cells, name, lines = {}, None, []
    if not path.exists():
        return cells
    for line in path.read_text().splitlines():
        m = CODE_HEADER.match(line)
        if m:
            if name is not None:
                cells[name] = "\n".join(lines).strip("\n")
            name, lines = m.group(1), []
            if name in cells:
                raise ValueError(f"{path.name}: duplicate code cell name {name!r}")
        elif name is not None:
            lines.append(line)
        elif line.strip() and not line.startswith("#"):
            raise ValueError(f"{path.name}: code before the first '# %% name' header")
    if name is not None:
        cells[name] = "\n".join(lines).strip("\n")
    return cells


def expand_includes(path, text):
    out = []
    for line in text.splitlines():
        m = DIRECTIVE.match(line)
        if m and m.group(1) == "include":
            inc = (path.parent / m.group(2)).resolve()
            out.append(expand_includes(inc, inc.read_text()))
        else:
            out.append(line)
    return "\n".join(out)


def section_cells(md_path):
    """Return a list of nbformat cells for one section."""
    code = read_code_cells(CODE / (md_path.stem + ".py"))
    used = set()
    cells, buf = [], []

    def flush():
        text = "\n".join(buf).strip("\n")
        if text.strip():
            text, attachments = embed_images(text, md_path.parent)
            cell = nbformat.v4.new_markdown_cell(text)
            if attachments:
                cell["attachments"] = attachments
            cells.append(cell)
        buf.clear()

    for line in expand_includes(md_path, md_path.read_text()).splitlines():
        m = DIRECTIVE.match(line)
        if m and m.group(1) == "cell":
            flush()
        elif m and m.group(1) == "code":
            flush()
            name = m.group(2)
            if name not in code:
                raise KeyError(f"{md_path.name}: no code cell named {name!r} in code/{md_path.stem}.py")
            if name in used:
                raise ValueError(f"{md_path.name}: code cell {name!r} used twice")
            used.add(name)
            cells.append(nbformat.v4.new_code_cell(code[name]))
        else:
            buf.append(line)
    flush()
    unused = set(code) - used
    if unused:
        raise ValueError(f"code/{md_path.stem}.py: cells never placed in the text: {sorted(unused)}")
    return cells


def build():
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    md_files = sorted(TEXT.glob("[0-9][0-9]_*.md"))
    orphans = {p.stem for p in CODE.glob("[0-9][0-9]_*.py")} - {p.stem for p in md_files}
    if orphans:
        raise ValueError(f"code files with no matching text/*.md: {sorted(orphans)}")
    for md_path in md_files:
        nb.cells.extend(section_cells(md_path))
    nbformat.write(nb, OUT)
    print(f"wrote {OUT.name} ({len(nb.cells)} cells)")
    return OUT


def execute(path):
    """Run every code cell in an in-process IPython shell; stop at the first error."""
    import os
    import time

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell

    os.chdir(ROOT)
    shell = InteractiveShell.instance()
    nb = nbformat.read(path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    t_start = time.time()
    for k, cell in enumerate(code_cells, 1):
        t = time.time()
        source = cell.source.replace("%matplotlib inline", "")      # we use Agg here
        result = shell.run_cell(source, silent=True)
        plt.close("all")
        first = cell.source.strip().splitlines()[0][:60] if cell.source.strip() else ""
        print(f"[{k:2d}/{len(code_cells)}] {time.time() - t:5.1f} s  {first}", flush=True)
        if not result.success:
            err = result.error_in_exec or result.error_before_exec
            raise RuntimeError(f"code cell {k} failed: {err!r}")
    print(f"executed OK: {len(code_cells)} code cells in {time.time() - t_start:.0f} s")


def execute_kernel(path, timeout=180):
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    print("executed OK (kernel)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="run all code cells in-process")
    ap.add_argument("--execute-kernel", action="store_true", help="run through a Jupyter kernel (nbclient)")
    args = ap.parse_args()
    out = build()
    try:
        if args.execute:
            execute(out)
        if args.execute_kernel:
            execute_kernel(out)
    except Exception as exc:          # noqa: BLE001 - report and fail
        print(exc)
        sys.exit(1)
