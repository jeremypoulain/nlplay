import math
import os
import sys

import numpy as np
import pytest
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.utils.data import TensorDataset

from nlplay.experiments import tuning
from nlplay.models.sklearn.utils import logreg_strength

optuna = pytest.importorskip("optuna")


class _PruneFromStep(optuna.pruners.BasePruner):
    """Prune every trial once it has reported the given step."""

    def __init__(self, step):
        self.step = step

    def prune(self, study, trial):
        return trial.last_step is not None and trial.last_step >= self.step


def _datasets():
    torch.manual_seed(0)
    x = torch.randn(96, 4)
    y = (x[:, 0] + x[:, 1] > 0).long()
    return TensorDataset(x[:64], y[:64]), TensorDataset(x[64:], y[64:])


def _build(trial):
    model = nn.Linear(4, 2)
    lr = trial.suggest_float("lr", 1e-3, 1.0, log=True)
    return model, torch.optim.SGD(model.parameters(), lr=lr)


def _objective(tmp_path, **kwargs):
    train_ds, val_ds = _datasets()
    options = dict(batch_size=16, epochs=3, report_train_accuracy=False,
                   model_output_folder=str(tmp_path / "trials"))
    options.update(kwargs)
    return tuning.make_objective(_build, train_ds, val_ds, **options)


def test_study_direction_follows_the_monitor():
    assert tuning.study_direction("accuracy") == "maximize"
    assert tuning.study_direction("log_loss") == "minimize"
    with pytest.raises(ValueError):
        tuning.study_direction("nope")


@pytest.mark.parametrize("sampler, sampler_class", [("tpe", "TPESampler"), ("gp", "GPSampler")])
def test_search_without_pruning_returns_validation_scores(tmp_path, sampler, sampler_class):
    # 2 random startup trials, the third is suggested by the sampler's model
    study = tuning.create_study(pruner="none", n_startup_trials=2, sampler=sampler)
    assert type(study.sampler).__name__ == sampler_class
    study.optimize(_objective(tmp_path), n_trials=3)
    assert [t.state for t in study.trials] == [optuna.trial.TrialState.COMPLETE] * 3
    assert all(0.0 <= t.value <= 1.0 for t in study.trials)
    assert all(t.user_attrs["epochs_run"] >= 1 and t.user_attrs["best_epoch"] >= 1 for t in study.trials)
    # Checkpoints are deleted after each trial by default, and no path to them is recorded
    assert not os.listdir(tmp_path / "trials")
    assert all("checkpoint_path" not in t.user_attrs for t in study.trials)


def test_trials_keep_separate_checkpoints(tmp_path):
    study = tuning.create_study(pruner="none")
    study.optimize(_objective(tmp_path, keep_checkpoints=True), n_trials=2)
    names = sorted(os.listdir(tmp_path / "trials"))
    assert len(names) == 2
    assert names[0].endswith("_trial0.pt") or names[1].endswith("_trial0.pt")
    assert {name.rsplit("_", 1)[1] for name in names} == {"trial0.pt", "trial1.pt"}
    # Each trial records the path of its own kept checkpoint
    paths = [t.user_attrs["checkpoint_path"] for t in study.trials]
    assert len(set(paths)) == 2 and all(os.path.isfile(path) for path in paths)
    assert {os.path.basename(path) for path in paths} == set(names)
    assert paths[0].endswith("_trial0.pt") and paths[1].endswith("_trial1.pt")


def test_checkpoint_path_recorded_only_when_a_checkpoint_file_exists(tmp_path, monkeypatch):
    written = []

    def failing_train(self, **kwargs):
        written.append(self.checkpoint_path)
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        with open(self.checkpoint_path, "w", encoding="utf8") as checkpoint:
            checkpoint.write("checkpoint")
        raise RuntimeError("training failed")

    monkeypatch.setattr(tuning.PytorchModelTrainer, "train_evaluate", failing_train)
    study = tuning.create_study(pruner="none")
    study.optimize(_objective(tmp_path, keep_checkpoints=True), n_trials=1, catch=(RuntimeError,))
    # The kept checkpoint of a failed trial is recorded, not left orphaned in the folder.
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    assert study.trials[0].user_attrs["checkpoint_path"] == written[0]
    assert os.path.isfile(written[0])

    def empty_train(self, **kwargs):
        self.stopped_by_callback = False
        return None

    monkeypatch.setattr(tuning.PytorchModelTrainer, "train_evaluate", empty_train)
    study = tuning.create_study(pruner="none")
    study.optimize(_objective(tmp_path, keep_checkpoints=True), n_trials=1)
    # No checkpoint was saved, so no path to a missing file is recorded.
    assert "checkpoint_path" not in study.trials[0].user_attrs


def test_studies_sharing_one_objective_do_not_share_trial_checkpoints(tmp_path):
    objective = _objective(tmp_path, keep_checkpoints=True)
    for _ in range(2):
        tuning.create_study(pruner="none").optimize(objective, n_trials=1)
    names = sorted(os.listdir(tmp_path / "trials"))
    # Both studies run a trial 0 through the same objective: two separate files
    assert len(names) == 2 and all(name.endswith("_trial0.pt") for name in names)


def test_separate_objectives_do_not_share_trial_checkpoints(tmp_path):
    for _ in range(2):
        study = tuning.create_study(pruner="none")
        study.optimize(_objective(tmp_path, keep_checkpoints=True), n_trials=1)
    names = sorted(os.listdir(tmp_path / "trials"))
    # Trial 0 of the second objective must not overwrite trial 0 of the first.
    assert len(names) == 2 and len(set(names)) == 2
    assert all(name.endswith("_trial0.pt") for name in names)


def test_pruned_trials_stop_after_the_reported_epoch(tmp_path):
    study = optuna.create_study(direction="maximize", pruner=_PruneFromStep(1))
    study.optimize(_objective(tmp_path), n_trials=2)
    assert all(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    assert all(t.user_attrs["epochs_run"] == 1 and t.last_step == 1 for t in study.trials)
    # Without pruning the same pruner has nothing to stop
    study = optuna.create_study(direction="maximize", pruner=_PruneFromStep(1))
    study.optimize(_objective(tmp_path, prune=False), n_trials=1)
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert study.trials[0].user_attrs["epochs_run"] == 3


def test_log_loss_is_minimized(tmp_path):
    study = tuning.create_study("log_loss", pruner="median")
    assert study.direction == optuna.study.StudyDirection.MINIMIZE
    study.optimize(_objective(tmp_path, monitor="log_loss"), n_trials=2)
    assert all(t.value > 0 for t in study.trials)


def test_the_test_split_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="validation split"):
        _objective(tmp_path, test_ds=_datasets()[1])


def test_pruning_callback_skips_missing_scores():
    reported = []

    class Trial:
        def report(self, value, step):
            reported.append((step, value))

        def should_prune(self):
            return True

    callback = tuning.pruning_callback(Trial())
    assert callback(1, None) is False and callback(2, math.nan) is False
    assert callback(3, 0.5) is True and reported == [(3, 0.5)]


def test_sqlite_study_resumes(tmp_path):
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    first = tuning.create_study(study_name="s", storage=storage, pruner="none")
    first.optimize(_objective(tmp_path), n_trials=1)
    resumed = tuning.create_study(study_name="s", storage=storage, pruner="none")
    resumed.optimize(_objective(tmp_path), n_trials=1)
    assert len(resumed.trials) == 2


def test_study_resume_with_a_different_monitor_is_rejected(tmp_path):
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    study = tuning.create_study("accuracy", study_name="s", storage=storage, pruner="none")
    study.optimize(_objective(tmp_path), n_trials=1)
    assert study.user_attrs["monitor"] == "accuracy"
    # Same direction, different metric: Optuna would silently mix accuracy and F1 values in one study.
    with pytest.raises(ValueError, match="monitor"):
        tuning.create_study("f1_macro", study_name="s", storage=storage, pruner="none")
    # A minimizing metric does not fit the stored maximize study either.
    with pytest.raises(ValueError, match="monitor|create"):
        tuning.create_study("log_loss", study_name="s", storage=storage, pruner="none")
    # Neighbouring behaviour: resuming with the same monitor still continues the study.
    resumed = tuning.create_study("accuracy", study_name="s", storage=storage, pruner="none")
    resumed.optimize(_objective(tmp_path), n_trials=1)
    assert len(resumed.trials) == 2


def test_journal_study_resume_checks_the_monitor(tmp_path):
    # The parallel workers of optuna_search_script share a journal study, so the check must work there too.
    def journal_storage():
        return optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(tmp_path / "study.log"))
        )

    study = tuning.create_study("accuracy", study_name="shared", storage=journal_storage(), pruner="none")
    study.optimize(_objective(tmp_path), n_trials=1)
    resumed = tuning.create_study("accuracy", study_name="shared", storage=journal_storage(), pruner="none")
    assert len(resumed.trials) == 1 and resumed.user_attrs["monitor"] == "accuracy"
    with pytest.raises(ValueError, match="monitor"):
        tuning.create_study("f1_macro", study_name="shared", storage=journal_storage(), pruner="none")


def test_study_without_a_recorded_monitor_adopts_the_resuming_one(tmp_path):
    # A study stored before create_study recorded the monitor: no recorded value to disagree with,
    # so the first resume records its monitor and later resumes are checked against it.
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    legacy = optuna.create_study(study_name="legacy", storage=storage, direction="maximize",
                                 pruner=optuna.pruners.NopPruner(), load_if_exists=True)
    legacy.optimize(lambda trial: trial.suggest_float("x", 0.0, 1.0), n_trials=1)
    assert legacy.user_attrs == {}
    # A direction the stored study does not have is refused before any monitor is recorded.
    with pytest.raises(ValueError, match="created to maximize"):
        tuning.create_study("log_loss", study_name="legacy", storage=storage, pruner="none")
    assert optuna.load_study(study_name="legacy", storage=storage).user_attrs == {}

    resumed = tuning.create_study("accuracy", study_name="legacy", storage=storage, pruner="none")
    assert resumed.user_attrs["monitor"] == "accuracy" and len(resumed.trials) == 1
    with pytest.raises(ValueError, match="monitor"):
        tuning.create_study("f1_macro", study_name="legacy", storage=storage, pruner="none")


def test_unknown_sampler_or_pruner_is_rejected():
    with pytest.raises(ValueError, match="sampler"):
        tuning.create_study(sampler="cmaes")
    with pytest.raises(ValueError, match="pruner"):
        tuning.create_study(pruner="asha")


def test_missing_optuna_has_an_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(ImportError, match=r'pip install "nlplay-ml\[tuning\]"'):
        tuning.create_study()


def _texts():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    words = (["bad", "awful", "dull"], ["good", "great", "fine"])
    return [" ".join(rng.choice(words[label], 3)) for label in y], y


def _suggest(trial):
    return logreg_strength(trial.suggest_float("C", 1e-3, 10.0, log=True), "logisticregression__")


def test_sklearn_objective_cross_validates_text_pipelines():
    X, y = _texts()
    objective = tuning.make_sklearn_objective(make_pipeline(CountVectorizer(), LogisticRegression()), _suggest,
                                              X, y, cv=4)
    study = tuning.create_study(direction="maximize", pruner="none", n_startup_trials=2)
    study.optimize(objective, n_trials=3)
    assert all(t.state == optuna.trial.TrialState.COMPLETE and 0.5 < t.value <= 1.0 for t in study.trials)
    assert all("cv_std" in t.user_attrs for t in study.trials)
    # Same folds for every trial: the same values give the same score
    fixed = optuna.trial.FixedTrial(study.best_params)
    assert objective(fixed) == pytest.approx(study.best_value)


def test_sklearn_objective_prunes_after_a_fold():
    X, y = _texts()
    objective = tuning.make_sklearn_objective(make_pipeline(CountVectorizer(), LogisticRegression()), _suggest,
                                              X, y, cv=4)
    study = optuna.create_study(direction="maximize", pruner=_PruneFromStep(1))
    study.optimize(objective, n_trials=2)
    assert all(t.state == optuna.trial.TrialState.PRUNED and t.last_step == 1 for t in study.trials)
