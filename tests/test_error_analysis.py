import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import nlplay.experiments.error_analysis as error_analysis
from nlplay.experiments import (
    CrossValidationResult,
    accuracy_by_length,
    confused_pairs,
    explore,
    label_issues,
    overlapping_classes,
    prediction_table,
    prediction_table_from_cv,
    sequence_stats,
    truncation_impact,
)
from nlplay.features.sequence_encoders import WordEncoder


def _base_kwargs():
    return dict(
        texts=["good film", "bad dull film", "unknown words here", "good", "bad film long text here now"],
        labels=[1, 0, 1, 0, 1],
        proba=np.array([[0.2, 0.8], [0.7, 0.3], [0.6, 0.4], [0.45, 0.55], [0.3, 0.7]]),
        class_names=["neg", "pos"],
        lengths=[2, 3, 3, 1, 6],
        max_len=4,
        truncating="pre",
        n_unknown=[0, 1, 3, 0, 2],
        fold_of=[0, 1, 0, 1, 2],
        embeddings=[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]],
    )


def _table(**overrides):
    kwargs = _base_kwargs()
    kwargs.update(overrides)
    return prediction_table(**kwargs)


def test_reexports_are_the_error_analysis_objects():
    assert prediction_table is error_analysis.prediction_table
    assert prediction_table_from_cv is error_analysis.prediction_table_from_cv
    assert sequence_stats is error_analysis.sequence_stats
    assert confused_pairs is error_analysis.confused_pairs
    assert accuracy_by_length is error_analysis.accuracy_by_length
    assert truncation_impact is error_analysis.truncation_impact
    assert label_issues is error_analysis.label_issues
    assert overlapping_classes is error_analysis.overlapping_classes
    assert explore is error_analysis.explore


def test_importing_experiments_does_not_import_error_analysis_or_explore_deps():
    code = (
        "import sys; import nlplay.experiments; "
        "print(sorted(m for m in ('nlplay.experiments.error_analysis', 'cleanlab', 'embedding_atlas') "
        "if m in sys.modules))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"


def test_prediction_table_every_column():
    table = _table()
    assert table.columns.tolist() == [
        "text", "label", "pred", "label_name", "pred_name", "correct", "confidence", "second_pred",
        "margin", "loss", "proba", "n_tokens", "truncated", "tokens_lost", "n_unknown", "unknown_rate",
        "fold", "embedding",
    ]
    assert table["pred"].tolist() == [1, 0, 0, 1, 1]
    assert table["label_name"].tolist() == ["pos", "neg", "pos", "neg", "pos"]
    assert table["pred_name"].tolist() == ["pos", "neg", "neg", "pos", "pos"]
    assert table["correct"].tolist() == [True, True, False, False, True]
    assert table["confidence"].tolist() == pytest.approx([0.8, 0.7, 0.6, 0.55, 0.7])
    assert table["second_pred"].tolist() == [0, 1, 1, 0, 0]
    assert table["margin"].tolist() == pytest.approx([0.6, 0.4, 0.2, 0.1, 0.4])
    true_proba = [0.8, 0.7, 0.4, 0.45, 0.7]
    assert table["loss"].tolist() == pytest.approx([-np.log(p) for p in true_proba])
    np.testing.assert_allclose(np.array(table["proba"].tolist()), _base_kwargs()["proba"])
    assert table["n_tokens"].tolist() == [2, 3, 3, 1, 6]
    assert table["truncated"].tolist() == [False, False, False, False, True]
    assert table["tokens_lost"].tolist() == [0, 0, 0, 0, 2]
    assert table["n_unknown"].tolist() == [0, 1, 3, 0, 2]
    assert table["unknown_rate"].tolist() == pytest.approx([0.0, 1 / 3, 1.0, 0.0, 2 / 6])
    assert table["fold"].tolist() == [0, 1, 0, 1, 2]
    assert table["embedding"].tolist() == _base_kwargs()["embeddings"]


def test_prediction_table_loss_is_clipped_like_sklearn_log_loss():
    table = prediction_table(["a", "b"], [1, 0], np.array([[1.0, 0.0], [0.0, 1.0]]))
    expected = -np.log(np.finfo(float).eps)
    assert table["loss"].tolist() == pytest.approx([expected, expected])
    assert table["confidence"].tolist() == [1.0, 1.0]
    assert table["margin"].tolist() == [1.0, 1.0]


def test_prediction_table_omits_columns_without_inputs():
    minimal = prediction_table(["a", "b"], [0, 1], np.array([[0.9, 0.1], [0.2, 0.8]]))
    assert minimal.columns.tolist() == [
        "text", "label", "pred", "correct", "confidence", "second_pred", "margin", "loss", "proba",
    ]

    lengths_only = prediction_table(["a", "b"], [0, 1], [[0.9, 0.1], [0.2, 0.8]], lengths=[3, 1])
    assert "n_tokens" in lengths_only and "truncated" not in lengths_only
    assert "tokens_lost" not in lengths_only and "unknown_rate" not in lengths_only

    unknown_only = prediction_table(["a", "b"], [0, 1], [[0.9, 0.1], [0.2, 0.8]], n_unknown=[1, 0])
    assert "n_unknown" in unknown_only and "unknown_rate" not in unknown_only and "n_tokens" not in unknown_only

    truncated = _table(n_unknown=None)
    assert "truncated" in truncated and "n_unknown" not in truncated and "unknown_rate" not in truncated
    assert "label_name" not in _table(class_names=None)


def test_prediction_table_validation_errors():
    base = _base_kwargs()
    cases = [
        (dict(texts=base["texts"][:3]), "proba has 5 rows"),
        (dict(labels=base["labels"][:4]), "labels has 4 entries"),
        (dict(proba=base["proba"][:4]), "proba has 4 rows"),
        (dict(proba=np.array([0.5, 0.5])), "two-dimensional"),
        (dict(proba=np.ones((5, 1))), "at least 2 columns"),
        (dict(proba=np.array([[0.5, 0.6]] * 5)), "must sum to 1"),
        (dict(proba=np.array([[1.1, -0.1]] * 5)), r"\[0, 1\]"),
        (dict(proba=np.array([[np.nan, 1.0]] * 5)), "finite"),
        (dict(labels=[1, 0, 1, 0, 2]), r"\[0, 2\)"),
        (dict(labels=[1, 0, 1, 0, -1]), "labels must be >= 0"),
        (dict(labels=[1, 0, 1, 0, 0.5]), "labels must contain integers"),
        (dict(class_names=["neg"]), "class_names has 1 entry"),
        (dict(lengths=[1, 2]), "lengths has 2 entries"),
        (dict(lengths=[2, 3, 3, 1, -1]), "lengths must be >= 0"),
        (dict(n_unknown=[0, 9, 0, 0, 0]), "n_unknown cannot exceed lengths"),
        (dict(n_unknown=[0, 1]), "n_unknown has 2 entries"),
        (dict(max_len=-1), "max_len must be a non-negative integer"),
        (dict(max_len=1.5), "max_len must be a non-negative integer"),
        (dict(max_len=True), "max_len must be a non-negative integer"),
        (dict(truncating="middle"), 'truncating must be "pre" or "post"'),
        (dict(fold_of=[0, 1]), "fold_of has 2 entries"),
        (dict(embeddings=[[0.0, 1.0]] * 4), "embeddings has 4 entries"),
        (dict(embeddings=[[0.0], [1.0], [2.0], [3.0], [np.inf]]), "non-finite"),
        (dict(texts="one text"), "not a single string"),
    ]
    for overrides, match in cases:
        kwargs = _base_kwargs()
        kwargs.update(overrides)
        with pytest.raises(ValueError, match=match):
            prediction_table(**kwargs)


def test_sequence_stats_with_a_word_encoder():
    encoder = WordEncoder().fit(["good bad film", "good story"])
    lengths, n_unknown = sequence_stats(encoder, ["good unknown film", "", "bad bad unknown unknown"])
    assert lengths.tolist() == [3, 0, 4]
    assert n_unknown.tolist() == [1, 0, 2]
    with pytest.raises(RuntimeError, match="fitted"):
        sequence_stats(WordEncoder(), ["unfitted"])


def test_sequence_stats_with_a_byte_bpe_encoder_has_no_unknowns():
    pytest.importorskip("tokenizers")
    from nlplay.features.sequence_encoders import ByteBPEEncoder

    encoder = ByteBPEEncoder(vocab_size=64, min_frequency=1).fit(["good bad film story"] * 20)
    lengths, n_unknown = sequence_stats(encoder, ["good film", ""])
    assert lengths.tolist() == [len(token) for token in encoder.encode(["good film", ""])]
    assert n_unknown.tolist() == [0, 0]


def test_prediction_table_from_cv_uses_oof_proba_fold_and_encoder():
    proba = _base_kwargs()["proba"]
    labels = _base_kwargs()["labels"]
    result = CrossValidationResult(
        folds=pd.DataFrame([{"fold": 0, "accuracy": 0.8}, {"fold": 1, "accuracy": 0.6}]),
        oof_proba=proba,
        oof_pred=proba.argmax(axis=1),
        fold_of=np.array([0, 1, 0, 1, 0]),
        labels=np.array(labels),
    )
    encoder = WordEncoder().fit(["good film bad dull", "unknown words here long text now"])
    table = prediction_table_from_cv(
        result, _base_kwargs()["texts"], encoder=encoder, max_len=3,
        class_names=["neg", "pos"], embeddings=[[0.0], [1.0], [2.0], [3.0], [4.0]],
    )
    assert table["fold"].tolist() == [0, 1, 0, 1, 0]
    assert table["label"].tolist() == labels
    np.testing.assert_allclose(np.array(table["proba"].tolist()), proba)
    lengths, n_unknown = sequence_stats(encoder, _base_kwargs()["texts"])
    assert table["n_tokens"].tolist() == lengths.tolist()
    assert table["n_unknown"].tolist() == n_unknown.tolist()
    assert table["truncated"].tolist() == (lengths > 3).tolist()


def _confusion_table():
    pairs = (
        [(0, 0)] * 6 + [(0, 1)] * 3 + [(0, 2)]
        + [(1, 1)] * 5 + [(1, 0)] + [(1, 2)] * 2
        + [(2, 2)] * 3 + [(2, 1)] * 2 + [(2, 0)]
    )
    names = ["zero", "one", "two"]
    return pd.DataFrame({
        "label": [label for label, _ in pairs],
        "pred": [pred for _, pred in pairs],
        "label_name": [names[label] for label, _ in pairs],
        "pred_name": [names[pred] for _, pred in pairs],
    })


def test_confused_pairs_hand_made_three_class_case():
    result = confused_pairs(_confusion_table())
    assert result[["class_a", "class_b", "a_to_b", "b_to_a", "total"]].values.tolist() == [
        [0, 1, 3, 1, 4],
        [1, 2, 2, 2, 4],
        [0, 2, 1, 1, 2],
    ]
    assert result["a_to_b_rate"].tolist() == pytest.approx([3 / 10, 2 / 8, 1 / 10])
    assert result["b_to_a_rate"].tolist() == pytest.approx([1 / 8, 2 / 6, 1 / 6])
    assert result["class_a_name"].tolist() == ["zero", "one", "zero"]
    assert result["class_b_name"].tolist() == ["one", "two", "two"]

    assert confused_pairs(_confusion_table(), top_k=2)["total"].tolist() == [4, 4]
    counts_only = confused_pairs(_confusion_table(), normalize=False)
    assert "a_to_b_rate" not in counts_only and counts_only["total"].tolist() == [4, 4, 2]
    with pytest.raises(ValueError, match="top_k"):
        confused_pairs(_confusion_table(), top_k=-1)
    with pytest.raises(ValueError, match="missing column"):
        confused_pairs(pd.DataFrame({"label": [0, 1]}))


def _length_table():
    lengths = np.arange(1, 11)
    return pd.DataFrame({
        "n_tokens": lengths,
        "correct": [True, True, True, False, True, False, False, False, False, True],
        "loss": lengths / 10,
        "truncated": lengths > 5,
        "tokens_lost": np.maximum(lengths - 5, 0),
    })


def test_accuracy_by_length_quantile_bins():
    result = accuracy_by_length(_length_table(), bins=5)
    assert result["bin"].tolist() == [0, 1, 2, 3, 4]
    assert result["count"].tolist() == [2, 2, 2, 2, 2]
    assert result["accuracy"].tolist() == pytest.approx([1.0, 0.5, 0.5, 0.0, 0.5])
    assert result["mean_loss"].tolist() == pytest.approx([0.15, 0.35, 0.55, 0.75, 0.95])
    assert result["n_tokens_min"].tolist() == [1, 3, 5, 7, 9]
    assert result["n_tokens_max"].tolist() == [2, 4, 6, 8, 10]

    same = _length_table()
    same["n_tokens"] = 4
    one_bin = accuracy_by_length(same, bins=10)
    assert one_bin["count"].tolist() == [10] and one_bin["accuracy"].iloc[0] == pytest.approx(0.5)

    for bad_bins in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="bins must be"):
            accuracy_by_length(_length_table(), bins=bad_bins)
    with pytest.raises(ValueError, match="missing column"):
        accuracy_by_length(pd.DataFrame({"correct": [True]}))


def test_truncation_impact():
    result = truncation_impact(_length_table())
    assert result["truncated"].tolist() == [False, True]
    assert result["count"].tolist() == [5, 5]
    assert result["accuracy"].tolist() == pytest.approx([0.8, 0.2])
    assert result["mean_loss"].tolist() == pytest.approx([0.3, 0.8])
    assert result["mean_n_tokens"].tolist() == pytest.approx([3.0, 8.0])
    assert result["mean_tokens_lost"].tolist() == pytest.approx([0.0, 3.0])
    with pytest.raises(ValueError, match="missing column"):
        truncation_impact(pd.DataFrame({"correct": [True]}))


def _planted_table(fold=True):
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    proba = np.array([
        [0.9, 0.05, 0.05], [0.85, 0.1, 0.05], [0.8, 0.15, 0.05],
        [0.05, 0.9, 0.05], [0.1, 0.8, 0.1],
        [0.05, 0.9, 0.05], [0.1, 0.8, 0.1], [0.15, 0.75, 0.1], [0.05, 0.1, 0.85],
        [0.05, 0.05, 0.9], [0.1, 0.1, 0.8], [0.05, 0.15, 0.8],
    ])
    return prediction_table(
        [f"text {i}" for i in range(len(labels))], labels, proba,
        class_names=["a", "b", "c"], fold_of=[i % 3 for i in range(len(labels))] if fold else None,
    ), labels, proba


def test_label_issues_scores_planted_label_errors():
    pytest.importorskip("cleanlab")
    table, _, _ = _planted_table()
    result = label_issues(table)
    assert "label_quality" not in table and "label_issue" not in table  # the input table is not mutated
    planted = [3, 4, 8]
    clean = [i for i in range(len(table)) if i not in planted]
    assert result["label_quality"].iloc[planted].tolist() == pytest.approx([0.05, 0.1, 0.1])
    assert (result["label_quality"].iloc[clean] >= 0.75).all()
    assert result["label_issue"].iloc[planted].tolist() == [True, True, True]
    assert result["label_issue"].iloc[clean].tolist() == [False] * len(clean)

    by_margin = label_issues(table, method="normalized_margin")
    assert by_margin["label_quality"].iloc[planted].tolist() == pytest.approx([0.075, 0.15, 0.125])
    with pytest.raises(ValueError, match="frac_noise"):
        label_issues(table, frac_noise=2.0)


def test_label_issues_warns_without_a_fold_column():
    pytest.importorskip("cleanlab")
    table, _, proba = _planted_table(fold=False)
    with pytest.warns(UserWarning, match="OUT-OF-FOLD"):
        label_issues(table)
    # An explicit proba argument scores a bare table with only a label column
    bare = pd.DataFrame({"label": table["label"], "fold": table.index % 2})
    scored = label_issues(bare, proba)
    assert scored["label_quality"].iloc[3] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="carries no probabilities"):
        label_issues(pd.DataFrame({"label": [0, 1], "fold": [0, 1]}))


def test_overlapping_classes_ranks_planted_overlaps():
    pytest.importorskip("cleanlab")
    table, _, _ = _planted_table()
    result = overlapping_classes(table, top_k=2)
    assert result[["Class Index A", "Class Index B", "Num Overlapping Examples"]].values.tolist() == [
        [0, 1, 2], [1, 2, 1],
    ]
    assert result["Joint Probability"].tolist() == pytest.approx([2 / 12, 1 / 12])
    # Names come from the table's label_name column
    assert result["Class Name A"].tolist() == ["a", "b"] and result["Class Name B"].tolist() == ["b", "c"]
    assert len(overlapping_classes(table, top_k=None)) == 3

    two_classes = prediction_table(
        ["x", "y", "z", "w"], [0, 1, 0, 1],
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1]], fold_of=[0, 1, 0, 1],
    )
    with pytest.raises(ValueError, match="missing"):
        overlapping_classes(two_classes)


def test_optional_dependency_loaders_name_the_explore_extra(monkeypatch):
    table = _table()
    monkeypatch.setitem(sys.modules, "cleanlab", None)
    with pytest.raises(ImportError, match=r'pip install "nlplay\[explore\]"'):
        error_analysis._cleanlab()
    with pytest.raises(ImportError, match=r'pip install "nlplay\[explore\]"'):
        label_issues(table)

    monkeypatch.setitem(sys.modules, "embedding_atlas", None)
    with pytest.raises(ImportError, match=r'pip install "nlplay\[explore\]"'):
        error_analysis._embedding_atlas()
    with pytest.raises(ImportError, match=r'pip install "nlplay\[explore\]"'):
        explore(table)


def _explore_table():
    table = _table()
    table["label_quality"] = [0.9, 0.8, 0.4, 0.45, 0.7]
    table["label_issue"] = [False, False, True, True, False]
    return table


def test_explore_server_mode_writes_parquet_and_launches_atlas(tmp_path, monkeypatch):
    pytest.importorskip("embedding_atlas")
    captured = {}

    def fake_launch(path, *, text, vector, options):
        captured.update(path=path, text=text, vector=vector, options=options)

    monkeypatch.setattr(error_analysis, "_launch_server", fake_launch)
    path = tmp_path / "nested" / "errors.parquet"
    result = explore(_explore_table(), path=path, port=5055)

    assert result == path
    assert captured == {"path": path, "text": "text", "vector": "embedding", "options": {"port": 5055}}
    written = pd.read_parquet(path)
    for column in ("correct", "pred", "label", "confidence", "margin", "truncated", "n_tokens",
                   "unknown_rate", "fold", "label_quality", "label_issue", "embedding"):
        assert column in written.columns
    assert written["label_quality"].tolist() == pytest.approx([0.9, 0.8, 0.4, 0.45, 0.7])
    np.testing.assert_allclose(np.vstack(written["embedding"].to_numpy()), _base_kwargs()["embeddings"])


def test_explore_widget_mode_returns_the_widget(tmp_path, monkeypatch):
    pytest.importorskip("embedding_atlas")
    captured = {}
    sentinel = object()

    def fake_make(frame, *, text, vector, options):
        captured.update(frame=frame, text=text, vector=vector, options=options)
        return sentinel

    monkeypatch.setattr(error_analysis, "_make_widget", fake_make)
    path = tmp_path / "errors.parquet"
    result = explore(_explore_table(), path=path, widget=True, point_size=3)

    assert result is sentinel
    assert captured["text"] == "text" and captured["vector"] == "embedding"
    assert captured["options"] == {"point_size": 3}
    assert "embedding" in captured["frame"].columns and "label_quality" in captured["frame"].columns
    assert path.is_file()


def test_explore_widget_mode_without_path_uses_no_parquet(monkeypatch):
    sentinel = object()

    def unexpected_write(*args, **kwargs):
        pytest.fail("widget should use its in-memory table")

    monkeypatch.setattr(error_analysis, "_embedding_atlas", lambda: None)
    monkeypatch.setattr(error_analysis, "_make_widget", lambda *args, **kwargs: sentinel)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", unexpected_write)
    assert explore(_explore_table(), widget=True) is sentinel


def test_launch_server_passes_the_embedding_atlas_cli_arguments(monkeypatch):
    cli = pytest.importorskip("embedding_atlas.cli")
    calls = []
    monkeypatch.setattr(cli, "main", lambda *args, **kwargs: calls.append((args, kwargs)))
    error_analysis._launch_server(
        error_analysis.Path("errors.parquet"), text="text", vector="embedding",
        options={"port": 5055},
    )
    assert calls == [((), {
        "args": ["errors.parquet", "--text", "text", "--vector", "embedding", "--port", "5055"],
        "standalone_mode": False,
    })]


def test_pca_projection_fallback_when_atlas_cannot_project(monkeypatch):
    frame = pd.DataFrame({"embedding": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]})

    def no_projection():
        raise RuntimeError("asyncio.run() cannot be called from a running event loop")

    monkeypatch.setattr(error_analysis, "_embedding_atlas_projection", no_projection)
    projected = error_analysis._project_embeddings(frame, "embedding")
    assert len(projected) == 4 and "projection_x" not in frame.columns
    assert np.isfinite(projected[["projection_x", "projection_y"]].to_numpy()).all()
    assert projected["projection_x"].nunique() > 1


def test_explore_requires_an_embedding_column():
    table = prediction_table(["a", "b"], [0, 1], [[0.9, 0.1], [0.2, 0.8]])
    with pytest.raises(ValueError, match="pooled representation"):
        explore(table)
    with pytest.raises(ValueError, match="LeafMTEncoder"):
        explore(table)

    ragged = pd.DataFrame({
        "text": ["a", "b"], "label": [0, 1],
        "embedding": [[1.0, 2.0], [3.0]],
    })
    with pytest.raises(ValueError, match="fixed dimension"):
        explore(ragged)
    with pytest.raises(ValueError, match="no text column"):
        explore(_explore_table(), text="missing_text")
