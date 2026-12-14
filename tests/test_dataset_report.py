import logging

import numpy as np
import pandas as pd
import pytest

from nlplay.data import DatasetReport, Partitions, dataset_report


def _train():
    texts = [
        "good movie",
        "bad movie",
        "good movie",
        "good movie",
        "",
        None,
        "a really quite long sentence here now",
    ]
    labels = [1, 0, 1, 0, 0, 1, 1]
    return pd.DataFrame({"text": texts, "label": labels}), texts


def _val():
    return pd.DataFrame({
        "text": ["good movie", "good movie", "unknown words here", "unknown unknown unknown", "bad"],
        "label": [1, 1, 1, 0, 2],
    })


def _test():
    return pd.DataFrame({"text": ["brand new text"], "label": [3]})


def test_per_partition_and_cross_partition_statistics():
    train, train_texts = _train()
    report = dataset_report(train, _val(), _test())

    assert isinstance(report, DatasetReport)
    assert list(report.partitions) == ["train", "val", "test"]
    frame = report.to_frame().set_index("partition")
    assert frame.index.tolist() == ["train", "val", "test"]

    train_stats = report.partitions["train"]
    assert train_stats["rows"] == 7 and train_stats["n_classes"] == 2
    assert train_stats["class_counts"] == {0: 3, 1: 4}
    assert train_stats["class_proportions"][0] == pytest.approx(3 / 7)
    assert train_stats["class_proportions"][1] == pytest.approx(4 / 7)
    assert report.class_counts["train"] == train_stats["class_counts"]
    assert train_stats["imbalance_ratio"] == pytest.approx(4 / 3)
    assert train_stats["n_empty_texts"] == 1 and train_stats["n_missing_texts"] == 1
    assert train_stats["n_empty_or_missing_texts"] == 2

    token_lengths = [2, 2, 2, 2, 0, 0, 7]
    stats = train_stats["token_length"]
    assert stats["mean"] == pytest.approx(np.mean(token_lengths))
    assert stats["min"] == 0 and stats["max"] == 7 and stats["p50"] == pytest.approx(2.0)
    for q in (90, 95, 99):
        assert stats[f"p{q}"] == pytest.approx(float(np.percentile(token_lengths, q)))
    char_lengths = [len(text or "") for text in train_texts]
    assert train_stats["char_length"]["mean"] == pytest.approx(np.mean(char_lengths))
    assert train_stats["char_length"]["max"] == len("a really quite long sentence here now")
    assert frame.loc["train", "token_length_p95"] == pytest.approx(float(np.percentile(token_lengths, 95)))

    # "good movie" occurs three times in train, twice with label 1 and once with label 0
    assert train_stats["n_duplicate_texts"] == 1 and train_stats["n_duplicate_rows"] == 2
    assert train_stats["n_conflicting_label_texts"] == 1
    assert report.partitions["val"]["n_duplicate_texts"] == 1
    assert report.partitions["val"]["class_counts"] == {0: 1, 1: 3, 2: 1}

    # Train vocabulary, and the out-of-vocabulary rates of the other partitions against it
    assert report.vocabulary_size == 10
    assert train_stats["top_tokens"][:2] == [("movie", 4), ("good", 3)]
    assert report.oov_rates["val"] == pytest.approx(5 / 11)  # token occurrences unseen in train
    assert report.partitions["val"]["oov_type_rate"] == pytest.approx(2 / 6)  # distinct unseen tokens
    assert report.oov_rates["test"] == pytest.approx(1.0)
    assert frame.loc["val", "oov_rate"] == pytest.approx(5 / 11)

    # Exact-duplicate texts shared with train are leakage; share_of_texts counts distinct texts, of rows rows
    assert report.leakage["val"]["n_texts"] == 1 and report.leakage["val"]["n_rows"] == 2
    assert report.leakage["val"]["share_of_texts"] == pytest.approx(1 / 4)
    assert report.leakage["val"]["share_of_rows"] == pytest.approx(2 / 5)
    assert report.leakage["test"]["n_texts"] == 0
    assert frame.loc["val", "n_texts_shared_with_train"] == 1

    # Labels absent from train, and the suggested max_len from the train p95 token length
    assert report.missing_labels_from_train == {"val": [2], "test": [3]}
    assert report.suggested_max_len == 5 == int(np.percentile(token_lengths, 95))
    assert report.truncated_share == pytest.approx(1 / 7)
    assert report.truncated_share == pytest.approx(1 / 7)

    warnings = "\n".join(report.warnings)
    assert "train partition has 2 empty or missing text(s) (1 empty, 1 missing)" in warnings
    assert "train partition has 1 text(s) with conflicting labels" in warnings
    assert "Data leakage: 1 text(s) shared between train and val" in warnings
    assert "val partition has label(s) missing from train: 2" in warnings
    assert "test partition has label(s) missing from train: 3" in warnings
    assert not [warning for warning in report.warnings if "imbalanced" in warning]


def test_str_and_log(caplog):
    report = dataset_report(_train()[0], _val())
    text = str(report)
    assert "train: 7 rows, 2 classes" in text
    assert "suggested max_len=5" in text
    assert "Warnings:" in text
    with caplog.at_level(logging.INFO, logger="nlplay.data.report"):
        report.log()
    assert "Dataset report:" in caplog.text
    assert "empty or missing" in caplog.text


def test_severe_imbalance_warns_only_above_a_ratio_of_ten():
    train = pd.DataFrame({"text": [f"text {i}" for i in range(12)], "label": [0] * 11 + [1]})
    val = pd.DataFrame({"text": [f"val {i}" for i in range(11)], "label": [0] * 10 + [1]})
    report = dataset_report(train, val)
    assert report.partitions["train"]["imbalance_ratio"] == pytest.approx(11.0)
    assert report.partitions["val"]["imbalance_ratio"] == pytest.approx(10.0)
    assert [w for w in report.warnings if "imbalanced" in w] == [
        "train partition is severely imbalanced: imbalance ratio 11.0 (> 10)"
    ]


def test_a_clean_dataset_has_no_warnings_and_none_partitions_are_skipped():
    train = pd.DataFrame({"text": ["good film", "bad film", "good story", "bad story"], "label": [1, 0, 1, 0]})
    report = dataset_report(train, None, None)
    assert list(report.partitions) == ["train"]
    assert report.warnings == []
    assert report.oov_rates == {} and report.leakage == {} and report.missing_labels_from_train == {}
    assert report.to_frame()["partition"].tolist() == ["train"]

    empty = dataset_report(pd.DataFrame({"text": [], "label": []}))
    assert empty.partitions["train"]["rows"] == 0
    assert empty.suggested_max_len == 0 and empty.truncated_share == 0.0
    with pytest.raises(ValueError, match="train partition is required"):
        dataset_report(None)


def test_named_and_positional_columns(tmp_path):
    frame = pd.DataFrame({"sent": ["good film", "bad film"], "lab": [1, 0]})

    by_name = dataset_report(frame, text_col="sent", label_col="lab")
    by_position = dataset_report(frame, text_col=0, label_col=1)
    for report in (by_name, by_position):
        assert report.partitions["train"]["rows"] == 2
        assert report.partitions["train"]["vocab_size"] == 3
        assert report.partitions["train"]["class_counts"] == {0: 1, 1: 1}

    swapped = pd.DataFrame({"lab": [1, 0], "other": [9, 9], "sent": ["good film", "bad film"]})
    report = dataset_report(swapped, text_col=2, label_col=0)
    assert report.partitions["train"]["class_counts"] == {0: 1, 1: 1}

    with pytest.raises(ValueError, match="not in the train partition"):
        dataset_report(frame, text_col="nope", label_col="lab")
    with pytest.raises(ValueError, match="out of range"):
        dataset_report(frame, text_col=99, label_col=1)


def test_partitions_unpacking_of_csv_paths(tmp_path):
    train_file = tmp_path / "train.csv"
    test_file = tmp_path / "test.csv"
    pd.DataFrame({"text": ["good film", "bad film"], "label": [1, 0]}).to_csv(train_file, index=False)
    pd.DataFrame({"text": ["good film", "new words"], "label": [1, 1]}).to_csv(test_file, index=False)

    partitions = Partitions(str(train_file), None, test_file)
    report = dataset_report(*partitions)
    assert list(report.partitions) == ["train", "test"]
    assert report.leakage["test"]["n_texts"] == 1
    assert report.oov_rates["test"] == pytest.approx(2 / 4)

    # A csv path and a DataFrame can be mixed, in train, val, test order
    mixed = dataset_report(train_file, _val())
    assert list(mixed.partitions) == ["train", "val"]
    assert mixed.partitions["val"]["rows"] == 5


def test_custom_tokenizer_top_k_and_invalid_top_k():
    train = pd.DataFrame({"text": ["red,blue,red", "blue,green"], "label": [0, 1]})
    report = dataset_report(train, tokenizer=lambda text: text.split(","), top_k=2)
    # Ties are broken by token, deterministically
    assert report.partitions["train"]["top_tokens"] == [("blue", 2), ("red", 2)]
    assert report.partitions["train"]["token_length"]["max"] == 3

    no_top = dataset_report(train, tokenizer=lambda text: text.split(","), top_k=0)
    assert no_top.partitions["train"]["top_tokens"] == []
    with pytest.raises(ValueError, match="top_k"):
        dataset_report(train, top_k=-1)


def test_plot_path_writes_a_png_histogram(tmp_path):
    plot_path = tmp_path / "nested" / "lengths.png"
    report = dataset_report(_train()[0], _val(), plot_path=plot_path)
    assert plot_path.is_file() and plot_path.stat().st_size > 0
    assert plot_path.read_bytes()[:4] == b"\x89PNG"
    assert report.partitions["train"]["rows"] == 7
