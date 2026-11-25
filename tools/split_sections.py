"""One-off migration: notebook_src/NN_name.py (CELLS = [...]) -> text/NN_name.md + code/NN_name.py.

    python tools/split_sections.py notebook_src/05_mcmc.py [...]

Code cells are named after the first function they call (made unique), so the
Markdown reads e.g.  <!-- code: mcmc_explorer -->.
"""

import importlib.util
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT = ROOT / "notebook_src" / "text"
CODE = ROOT / "notebook_src" / "code"


def name_for(source, taken):
    # name the cell after the last function it calls (usually the explorer it shows)
    base = "setup"
    for line in source.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "%", "!", "import ", "from ")):
            continue
        calls = [c for c in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", s)
                 if c not in ("print", "dict", "zip", "len", "range")]
        if calls and not s.startswith(("ax.", "fig.", "plt.")):
            base = calls[0]
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    taken.add(name)
    return name


def split(path):
    path = pathlib.Path(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md_parts, code_parts, taken, prev = [], [], set(), None
    for kind, source in mod.CELLS:
        source = source.strip("\n")
        if kind == "md":
            if prev == "md":
                md_parts.append("<!-- cell -->")
            md_parts.append(source)
        else:
            name = name_for(source, taken)
            md_parts.append(f"<!-- code: {name} -->")
            code_parts.append(f"# %% {name}\n{source}\n")
        prev = kind
    (TEXT / f"{path.stem}.md").write_text("\n\n".join(md_parts) + "\n")
    (CODE / f"{path.stem}.py").write_text("\n\n".join(code_parts))
    print(f"{path.name}: {sum(k == 'md' for k, _ in mod.CELLS)} md, {len(code_parts)} code -> text/, code/")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        split(p)
