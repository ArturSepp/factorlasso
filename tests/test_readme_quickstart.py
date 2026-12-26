"""Keep the README, its output and the Colab copy tied to one runnable example."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "readme_quickstart.py"
NOTEBOOK = SCRIPT.with_name("readme_quickstart_colab.ipynb")


@pytest.fixture
def checker(monkeypatch):
    """Use the same excerpt rules as the article checks."""
    monkeypatch.syspath_prepend(str(ROOT))
    from tools import check_docs

    return check_docs


def test_readme_python_blocks(checker, capsys):
    """Every block is an excerpt and the blocks run together in a fresh namespace."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = checker.python_blocks(readme)
    assert blocks and not any(fragment for _, _, fragment in blocks)
    assert not checker.check_code_excerpts(readme, SCRIPT.read_text(encoding="utf-8"), SCRIPT.name)
    lines = [line for _, body, _ in blocks for line in body]
    assert len(lines) <= 25
    exec("\n".join(lines), {})
    assert capsys.readouterr().out.strip()


def test_readme_output(capsys):
    """Check spacing, row order and values against the script's printed table."""
    quickstart = (ROOT / "README.md").read_text(encoding="utf-8").split(
        "## Five-minute quickstart\n", 1
    )[1].split("\n## ", 1)[0]
    table = quickstart.split("```text\n", 1)[1].split("\n```", 1)[0]
    runpy.run_path(str(SCRIPT), run_name="__main__")
    actual = capsys.readouterr().out.splitlines()
    assert [line.rstrip() for line in table.splitlines()] == [line.rstrip() for line in actual]


def test_colab_excerpts(checker):
    """Check the notebook without installing packages or requiring a notebook runner."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    title, install, version, *body = notebook["cells"]
    assert title["cell_type"] == "markdown"
    assert "".join(title["source"]).startswith("# ")
    assert "".join(install["source"]).strip() == "%pip install -q factorlasso"
    assert "print(factorlasso.__version__)" in "".join(version["source"])
    for cell in (install, version, *body):
        assert cell["cell_type"] == "code"
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
    script = SCRIPT.read_text(encoding="utf-8")
    assert body
    for cell in body:
        block = "```python\n" + "".join(cell["source"]).rstrip("\n") + "\n```"
        assert not checker.check_code_excerpts(block, script, SCRIPT.name)
    assert "".join("".join(cell["source"]) for cell in body) == script
