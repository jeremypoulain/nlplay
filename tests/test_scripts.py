"""Wiring and behavior of the training scripts under scripts/.

The scripts are examples, not a package: most logic sits in __main__ blocks or module-level training code
that cannot be imported or run here (it downloads datasets and trains). Where a function is importable
cleanly it is exercised below on tiny synthetic data; the remaining checks read the script source as an
AST, because the alternative -- running a training script -- is exactly what must not happen in tests.
"""
import ast
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _tree(name):
    return ast.parse((SCRIPTS / name).read_text(encoding="utf-8"))


def _calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if called == name:
                yield node


def _assignment_attrs(tree, target):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            return {n.attr for n in ast.walk(node.value) if isinstance(n, ast.Attribute)}
    raise AssertionError(f"no assignment to {target}")


def _module_from_path(name, filename):
    # The scripts are not installed as a package, so load the module by path (its nlplay imports resolve
    # through the installed library) instead of relying on the repository root being on sys.path.
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    # The scripts configure logging at import time (logging.basicConfig at module scope): undo any
    # handler or level it installs so importing here cannot leak into later tests in the same worker.
    root_logger = logging.getLogger()
    handlers, level = root_logger.handlers[:], root_logger.level
    try:
        spec.loader.exec_module(module)
    finally:
        root_logger.handlers[:] = handlers
        root_logger.setLevel(level)
    return module


def _embedding_module():
    return _module_from_path("embedding_search_script_under_test", "embedding_search_script.py")


class _FakeEncoder:
    def __init__(self):
        self.calls = 0

    def fit_transform(self, X):
        self.calls += 1
        return np.full((len(X), 3), 1.0, dtype=np.float32)

    def transform(self, X):
        return np.full((len(X), 3), 2.0, dtype=np.float32)


def _fake_args(**overrides):
    args = SimpleNamespace(model="FakeModel", max_length=None, truncate_dim=None, dtype="float32")
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


# -- benchmark_script.py -----------------------------------------------------------------------------

def test_benchmark_script_imports_fasttext_wrapper_at_module_scope():
    tree = _tree("benchmark_script.py")
    imported = {
        alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom) and node.module
        for alias in [a for a in node.names if a.name == "FastTextClassifier"]
        if node.module.endswith("skl_fasttext")
    }
    assert imported == {"FastTextClassifier"}
    # Nothing in the benchmark may import the wrapper lazily: the native dependency stays deferred
    # inside FastTextClassifier itself, so this import must not load it.
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; import scripts.benchmark_script as m; "
         "assert hasattr(m, 'FastTextClassifier'); assert 'fasttext' not in sys.modules"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert result.returncode == 0


def test_benchmark_script_separates_checkpoints_by_tokenizer():
    tree = _tree("benchmark_script.py")
    (call,) = list(_calls(tree, "run_torch"))
    folder = next(kw.value for kw in call.keywords if kw.arg == "model_output_folder")
    assert "encoder_name" in {n.id for n in ast.walk(folder) if isinstance(n, ast.Name)}


# -- optuna_search_script.py -------------------------------------------------------------------------

def test_optuna_default_study_name_carries_the_monitor():
    attrs = _assignment_attrs(_tree("optuna_search_script.py"), "study_name")
    # args.study_name (explicit, kept) or the default built from model, tokenizer and monitor
    assert {"study_name", "model", "tokenizer", "monitor"} <= attrs


def test_optuna_final_retraining_uses_the_searched_monitor():
    (call,) = list(_calls(_tree("optuna_search_script.py"), "run_torch"))
    monitor = next(kw.value for kw in call.keywords if kw.arg == "monitor")
    assert isinstance(monitor, ast.Attribute) and monitor.attr == "monitor"


# -- embedding_search_script.py ----------------------------------------------------------------------

def test_embedding_study_name_carries_cv_and_seed():
    attrs = _assignment_attrs(_tree("embedding_search_script.py"), "study_name")
    assert {"model", "max_length", "truncate_dim", "dtype", "cv", "seed"} <= attrs


def test_potion_encoder_receives_the_requested_token_cap():
    module = _embedding_module()
    capped = module.make_encoder(_fake_args(model="Potion-8M", max_length=128))
    assert capped.max_length == 128
    # Neighbouring defaults keep working: no cap requested means the encoder default of 512, not no cap.
    default = module.make_encoder(_fake_args(model="Potion-8M"))
    assert default.max_length == 512
    truncated = module.make_encoder(_fake_args(model="Potion-8M", truncate_dim=32))
    assert (truncated.truncate_dim, truncated.max_length) == (32, 512)


def test_encode_cached_rebuilds_incomplete_files(tmp_path, monkeypatch):
    module = _embedding_module()
    fake = _FakeEncoder()
    monkeypatch.setattr(module, "make_encoder", lambda args: fake)
    args = _fake_args()
    train, test = module.encode_cached(args, ["a", "b"], ["c"], str(tmp_path))
    assert fake.calls == 1 and train.shape == (2, 3) and test.shape == (1, 3)

    # A save interrupted mid-write (the failure this guards against) leaves a truncated array behind.
    (tmp_path / next(p.name for p in tmp_path.glob("*_test.npy"))).write_bytes(b"bad")
    train, test = module.encode_cached(args, ["a", "b"], ["c"], str(tmp_path))
    assert fake.calls == 2 and train.shape == (2, 3) and test.shape == (1, 3)

    # Neighbouring behaviour: a complete cache is read, not re-encoded.
    module.encode_cached(args, ["a", "b"], ["c"], str(tmp_path))
    assert fake.calls == 2


def test_encode_cached_failed_save_publishes_nothing(tmp_path, monkeypatch):
    module = _embedding_module()
    fake = _FakeEncoder()
    monkeypatch.setattr(module, "make_encoder", lambda args: fake)

    def failing_save(file, *args, **kwargs):
        # Write a partial payload, like a disk filling up mid-save, wherever the caller aimed it.
        if hasattr(file, "write"):
            file.write(b"partial")
        else:
            Path(file).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        module.encode_cached(_fake_args(), ["a"], ["b"], str(tmp_path))
    assert list(tmp_path.iterdir()) == []


# -- seeding before model construction ---------------------------------------------------------------

@pytest.mark.parametrize("script, model_class", [
    ("ettin_train_script.py", "EttinClassifier"),
    ("mingru_train_script.py", "MinGRUClassifier"),
    ("qrnn_train_script.py", "QRNN"),
])
def test_scripts_seed_before_constructing_the_model(script, model_class):
    tree = _tree(script)
    imported = {
        alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom) and node.module
        and node.module.endswith("models.pytorch.utils")
        for alias in node.names
    }
    assert "set_seed" in imported
    seed_lines = [call.lineno for call in _calls(tree, "set_seed")]
    model_lines = [call.lineno for call in _calls(tree, model_class)]
    assert seed_lines and model_lines and min(seed_lines) < min(model_lines)
    # The trainer still seeds for the training randomness itself.
    (train,) = list(_calls(tree, "train_evaluate"))
    assert any(kw.arg == "seed" for kw in train.keywords)


# -- tokenization independent of the preprocessed cache ----------------------------------------------

DS_GENERATOR_SCRIPTS = [
    "attconv_train_script.py", "custom_rnn_train_script.py", "dan_train_script.py", "dpcnn_train_script.py",
    "exam_train_script.py", "ft_train_script.py", "leam_train_script.py", "mlp_train_script.py",
    "rcnn_train_script.py", "rnn_train_script.py", "srupp_train_script.py", "swem_train_script.py",
    "textcnn_train_script.py",
]


@pytest.mark.parametrize("script", DS_GENERATOR_SCRIPTS)
def test_ds_generator_scripts_pin_the_punctuation_tokenizer(script):
    (call,) = list(_calls(_tree(script), "from_csv"))
    keyword = next(kw for kw in call.keywords if kw.arg == "punctuation_tokenizer")
    assert isinstance(keyword.value, ast.Constant) and keyword.value.value is True


# -- empty cached documents ---------------------------------------------------------------------------

@pytest.mark.parametrize("script", [
    "skl_sgdlinear_train_script.py", "skl_usif_train_script.py",
    "skl_fasttext_train_script.py", "skl_nbsvm_train_script.py",
])
def test_sklearn_scripts_fill_empty_cached_documents(script):
    tree = _tree(script)
    fills = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fillna"]
    # Both partitions: the train documents and the test documents, neither may reach a vectorizer as NaN.
    assert len(fills) >= 2
