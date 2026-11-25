"""Tests for build_notebook.py (the text + code -> .ipynb assembler). Never executes the notebook."""

import base64
import collections

import nbformat
import pytest

import build_notebook as bn

# 1x1 transparent PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """An empty notebook_src layout; build() writes into tmp_path."""
    text, code, images = tmp_path / "text", tmp_path / "code", tmp_path / "images"
    for d in (text, code, images):
        d.mkdir()
    monkeypatch.setattr(bn, "TEXT", text)
    monkeypatch.setattr(bn, "CODE", code)
    monkeypatch.setattr(bn, "OUT", tmp_path / "out.ipynb")
    return tmp_path


def write(path, content):
    path.write_text(content.lstrip("\n"))


# -- the real notebook sources ---------------------------------------------
def test_real_sources_build_valid_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(bn, "OUT", tmp_path / "nb.ipynb")
    out = bn.build()
    nb = nbformat.read(out, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) > 0


def test_real_code_cells_each_placed_exactly_once(tmp_path, monkeypatch):
    monkeypatch.setattr(bn, "OUT", tmp_path / "nb.ipynb")
    nb = nbformat.read(bn.build(), as_version=4)
    placed = collections.Counter(c.source for c in nb.cells if c.cell_type == "code")
    for py in sorted(bn.CODE.glob("[0-9][0-9]_*.py")):
        assert (bn.TEXT / (py.stem + ".md")).exists(), f"code/{py.name} has no matching text/{py.stem}.md"
        for name, src in bn.read_code_cells(py).items():
            assert placed[src] >= 1, f"{py.name}:{name} not in the notebook"


# -- directive handling, using a sandbox ------------------------------------
def test_basic_layout(sandbox):
    write(bn.TEXT / "00_a.md", """
# Title
Some prose.
<!-- code: first -->
More prose.
<!-- cell -->
A second markdown cell.
<!-- code: second -->
""")
    write(bn.CODE / "00_a.py", """
# %% first
x = 1
# %% second
print(x)
""")
    nb = nbformat.read(bn.build(), as_version=4)
    nbformat.validate(nb)
    kinds = [c.cell_type for c in nb.cells]
    assert kinds == ["markdown", "code", "markdown", "markdown", "code"]
    assert nb.cells[1].source == "x = 1"
    assert nb.cells[4].source == "print(x)"


def test_sections_in_file_name_order(sandbox):
    write(bn.TEXT / "01_b.md", "second\n")
    write(bn.TEXT / "00_a.md", "first\n")
    nb = nbformat.read(bn.build(), as_version=4)
    assert [c.source for c in nb.cells] == ["first", "second"]


def test_missing_code_name(sandbox):
    write(bn.TEXT / "00_a.md", "<!-- code: nope -->\n")
    write(bn.CODE / "00_a.py", "# %% yes\nx = 1\n")
    with pytest.raises(KeyError, match="nope"):
        bn.build()


def test_duplicated_placement(sandbox):
    write(bn.TEXT / "00_a.md", "<!-- code: c -->\n<!-- code: c -->\n")
    write(bn.CODE / "00_a.py", "# %% c\nx = 1\n")
    with pytest.raises(ValueError, match="used twice"):
        bn.build()


def test_unused_code_cell(sandbox):
    write(bn.TEXT / "00_a.md", "<!-- code: c -->\n")
    write(bn.CODE / "00_a.py", "# %% c\nx = 1\n# %% orphan\ny = 2\n")
    with pytest.raises(ValueError, match="orphan"):
        bn.build()


def test_duplicate_code_cell_name(sandbox):
    write(bn.TEXT / "00_a.md", "<!-- code: c -->\n")
    write(bn.CODE / "00_a.py", "# %% c\nx = 1\n# %% c\ny = 2\n")
    with pytest.raises(ValueError, match="duplicate"):
        bn.build()


def test_missing_image(sandbox):
    write(bn.TEXT / "00_a.md", "![fig](../images/missing.png)\n")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        bn.build()


def test_local_images_become_attachments_web_images_untouched(sandbox):
    (sandbox / "images" / "fig.png").write_bytes(PNG)
    write(bn.TEXT / "00_a.md", """
![local](../images/fig.png)
<img src="../images/fig.png" width="100">
![web](https://example.org/pic.png)
""")
    nb = nbformat.read(bn.build(), as_version=4)
    nbformat.validate(nb)
    cell = nb.cells[0]
    assert "attachment:fig.png" in cell.source
    assert 'src="attachment:fig.png"' in cell.source
    assert "https://example.org/pic.png" in cell.source
    assert "../images/fig.png" not in cell.source
    assert list(cell.attachments) == ["fig.png"]
    assert base64.b64decode(cell.attachments["fig.png"]["image/png"]) == PNG


def test_include(sandbox):
    (bn.TEXT / "parts").mkdir()
    write(bn.TEXT / "parts" / "aside.md", "Included aside text.\n")
    write(bn.TEXT / "00_a.md", "Before.\n<!-- include: parts/aside.md -->\nAfter.\n")
    nb = nbformat.read(bn.build(), as_version=4)
    assert nb.cells[0].source == "Before.\nIncluded aside text.\nAfter."


def test_code_before_first_header_is_rejected(sandbox):
    write(bn.TEXT / "00_a.md", "text\n")
    write(bn.CODE / "00_a.py", "x = 1\n# %% c\ny = 2\n")
    with pytest.raises(ValueError, match="before the first"):
        bn.build()


def test_orphan_code_file_without_text_is_rejected(sandbox):
    write(bn.TEXT / "00_a.md", "text\n")
    write(bn.CODE / "01_lonely.py", "# %% c\nx = 1\n")
    with pytest.raises(ValueError, match="01_lonely"):
        bn.build()
