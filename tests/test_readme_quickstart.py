import re
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "readme.md"


def _quickstart_blocks():
    section = README.read_text(encoding="utf-8").split("## Quickstart\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)


def test_readme_quickstart_runs(tmp_path, monkeypatch):
    # The blocks share one namespace, as in a session, and write their checkpoints under tmp_path
    monkeypatch.chdir(tmp_path)
    blocks = _quickstart_blocks()
    assert len(blocks) == 2
    namespace = {}
    for block in blocks:
        exec(compile(block, str(README), "exec"), namespace)
    assert list(namespace["clf"].predict(["a fun movie with superb acting"])) == [1]
    assert namespace["y_prob"].shape == (20, 2)
    assert namespace["trainer"].calibrated_model is not None
