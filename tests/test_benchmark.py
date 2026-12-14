import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from nlplay.experiments.benchmark import (
    count_parameters,
    run_sklearn,
    run_torch,
    summarize,
    time_to_target,
    tokenizer_report,
)
from nlplay.features.sequence_encoders import WordEncoder
from nlplay.models.pytorch.classifiers.dan import DAN2L
from nlplay.models.pytorch.sequence_dataset import SequenceDataset

TEXTS = ["not good at all", "really good film", "dull and bad", "great great story"] * 16
LABELS = [0, 1, 0, 1] * 16


def test_count_parameters():
    model = DAN2L(2, vocabulary_size=10, embedding_size=4, hidden_size=3)
    counts = count_parameters(model)
    assert counts["params_embedding"] == 10 * 4
    assert counts["params_total"] == sum(p.numel() for p in model.parameters())
    assert counts["params_encoder_head"] == counts["params_total"] - 40


def test_tokenizer_report():
    encoder = WordEncoder().fit(["a b c", "a"])
    report = tokenizer_report(encoder, ["a b c", "a", "é"], fit_seconds=0.5, embedding_dim=8, truncation_lengths=(1, 2))
    assert report["tokenizer"] == "word-5" and report["vocab_size"] == 5 and report["embedding_params"] == 40
    # 5 + 1 + 2 bytes over 5 tokens
    assert report["bytes_per_token"] == pytest.approx(8 / 5)
    assert report["tokens_p50"] == 1.0 and report["fit_seconds"] == 0.5
    assert report["truncated_at_1"] == pytest.approx(1 / 3) and report["truncated_at_2"] == pytest.approx(1 / 3)


def test_time_to_target():
    history = [
        {"score": 0.5, "cumulated_train_seconds": 1.0},
        {"score": 0.8, "cumulated_train_seconds": 2.5},
        {"score": 0.9, "cumulated_train_seconds": 4.0},
    ]
    assert time_to_target(history, 0.8) == 2.5
    assert time_to_target(history, 0.95) is None
    assert time_to_target(history, None) is None


def datasets():
    encoder = WordEncoder().fit(TEXTS)
    ds = SequenceDataset(encoder.encode(TEXTS), LABELS)
    return encoder, ds


def test_run_torch_and_summarize(tmp_path):
    encoder, ds = datasets()
    results_file = str(tmp_path / "results.csv")

    def build():
        model = DAN2L(2, encoder.vocab_size, 8, hidden_size=8)
        return model, torch.optim.Adam(model.parameters(), lr=0.05)

    rows = run_torch("dan", build, ds, ds, test_ds=ds, seeds=(0, 1), tokenizer=encoder.name, target=0.9,
                     results_file=results_file, batch_size=16, epochs=3, model_output_folder=str(tmp_path / "models"))
    assert [r["seed"] for r in rows] == [0, 1]
    for row in rows:
        assert row["accuracy"] > 0.9 and row["reported_on"] == "test"
        history = json.loads(row["history"])
        assert len(history) == row["epochs_run"] == 3
        assert row["train_seconds"] == pytest.approx(sum(e["train_seconds"] for e in history))
        assert row["time_to_target"] is not None
        assert row["tokens_per_second"] > 0
        assert row["params_embedding"] == encoder.vocab_size * 8

    # the runs of both seeds were appended
    assert len(pd.read_csv(results_file)) == 2

    summary = summarize(rows)
    assert len(summary) == 1
    assert summary.loc[0, "seeds"] == 2
    assert summary.loc[0, "accuracy_mean"] == pytest.approx(np.mean([r["accuracy"] for r in rows]))
    assert "history" not in summary.columns


def test_run_torch_on_cpu_reports_no_cuda_peak(tmp_path):
    # Even on a CUDA host, a run_torch(..., device="cpu") trains on the CPU and must not report its CUDA peak
    encoder, ds = datasets()

    def build():
        model = DAN2L(2, encoder.vocab_size, 8, hidden_size=8)
        return model, torch.optim.Adam(model.parameters(), lr=0.05)

    rows = run_torch("dan", build, ds, ds, seeds=(0,), epochs=1, device="cpu",
                     model_output_folder=str(tmp_path / "models"))
    assert rows[0]["peak_vram_mb"] is None


def test_run_sklearn(tmp_path):
    results_file = str(tmp_path / "results.csv")
    rows = run_sklearn("logreg", lambda seed: make_pipeline(CountVectorizer(), LogisticRegression(random_state=seed)),
                       TEXTS, LABELS, TEXTS, LABELS, seeds=(0, 1), results_file=results_file)
    assert all(r["accuracy"] == 1.0 for r in rows)
    summary = summarize(pd.read_csv(results_file))
    assert summary.loc[0, "tokenizer"] == "-" and summary.loc[0, "seeds"] == 2
    assert "tokens_per_second_mean" not in summary.columns


def test_torch_and_sklearn_rows_share_the_results_file(tmp_path):
    encoder, ds = datasets()
    results_file = str(tmp_path / "results.csv")
    run_sklearn("logreg", lambda seed: make_pipeline(CountVectorizer(), LogisticRegression()),
                TEXTS, LABELS, TEXTS, LABELS, seeds=(0,), results_file=results_file)

    def build():
        model = DAN2L(2, encoder.vocab_size, 8, hidden_size=8)
        return model, torch.optim.Adam(model.parameters(), lr=0.05)

    run_torch("dan", build, ds, ds, seeds=(0,), tokenizer=encoder.name, results_file=results_file,
              batch_size=16, epochs=1, model_output_folder=str(tmp_path / "models"))
    df = pd.read_csv(results_file)
    assert df["model"].tolist() == ["logreg", "dan"]
    assert pd.isna(df.loc[0, "params_total"]) and df.loc[1, "params_total"] > 0
    assert summarize(df)["model"].tolist() == ["logreg", "dan"]
