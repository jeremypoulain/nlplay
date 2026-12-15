"""
Hyperparameter search of PytorchModelTrainer and scikit-learn models with Optuna (optional dependency,
the nlplay-ml[tuning] extra).

The datasets are built once, outside of the objective. Each trial builds its model and optimizer from the
values the trial suggests, trains it on the train split with a fixed seed, and returns the best validation
score: the test split is never seen during the search, evaluate the best parameters on it afterwards.
With a pruner, each epoch score is reported to the trial and unpromising trials stop early.
For scikit-learn estimators, make_sklearn_objective cross-validates on the training data fold by fold, the
running mean is reported after each fold so that the pruner can stop a trial before its last folds.
"""
import logging
import math
import os
from collections.abc import Callable
from uuid import uuid4

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.metrics import get_scorer
from sklearn.model_selection import check_cv
from sklearn.utils import _safe_indexing
from torch import nn

from nlplay.models.pytorch.metrics import LOWER_IS_BETTER, MONITOR_METRICS
from nlplay.models.pytorch.trainer import PytorchModelTrainer
from nlplay.models.pytorch.utils import set_seed

logger = logging.getLogger(__name__)

PRUNERS = ("hyperband", "median", "none")
SAMPLERS = ("tpe", "gp")


def _optuna():
    # Optuna is optional for users of the other modules
    try:
        import optuna
    except ImportError as error:
        raise ImportError('nlplay.experiments.tuning requires optuna: pip install "nlplay-ml[tuning]"') from error
    return optuna


def study_direction(monitor: str) -> str:
    """Optuna direction of a trainer monitor metric, e.g. "minimize" for log_loss."""
    if monitor not in MONITOR_METRICS:
        raise ValueError(f"monitor must be one of {MONITOR_METRICS}, got {monitor!r}")
    return "minimize" if monitor in LOWER_IS_BETTER else "maximize"


def pruning_callback(trial) -> Callable[[int, float | None], bool]:
    """
    PytorchModelTrainer epoch_callback reporting the validation score of each epoch to the trial.
    :returns: a callback whose true value asks the trainer to stop, when the pruner prunes the trial.
    """
    def callback(epoch: int, score: float | None) -> bool:
        if score is None or not math.isfinite(score):
            # Optuna's pruners cannot rank a missing or NaN score, the trainer does not keep it either
            return False
        trial.report(score, step=epoch)
        return trial.should_prune()

    return callback


def make_objective(
    build: Callable[[object], tuple],
    train_ds,
    val_ds,
    *,
    seed: int = 0,
    monitor: str = "accuracy",
    criterion_factory: Callable[[], nn.Module] = nn.CrossEntropyLoss,
    model_output_folder: str = "",
    keep_checkpoints: bool = False,
    prune: bool = True,
    **trainer_kwargs,
) -> Callable[[object], float]:
    """
    :param build: called with the trial after seeding, suggests its values (trial.suggest_*) and returns
        (model, optimizer) or (model, optimizer, lr_scheduler), as nlplay.experiments.benchmark.run_torch.
    :param val_ds: selects the best epoch and gives the trial value.
    :param seed: same seed for every trial, so that the trials differ by their values and not their seeds.
    :param monitor: validation metric, also the trial value, see study_direction.
    :param model_output_folder: folder of the per trial checkpoints, named with a run id unique to
        this objective followed by the trial number, so concurrent studies in the same folder
        cannot overwrite or delete each other's checkpoints.
    :param keep_checkpoints: keep the checkpoint of each trial, deleted after the trial by default.
    :param prune: report each epoch to the trial, so that the study pruner can stop it.
    :param trainer_kwargs: other PytorchModelTrainer parameters, e.g. batch_size, epochs, early_stopping_patience.
        test_ds is not accepted: the search only uses the validation split.
    :returns: the objective of study.optimize.
    """
    study_direction(monitor)
    if "test_ds" in trainer_kwargs:
        raise ValueError("The search uses the validation split only, evaluate the test split after it")
    def objective(trial) -> float:
        # Unique to each call: trial numbers alone collide between concurrent studies, including studies
        # that share this objective
        run_id = uuid4().hex
        set_seed(seed)
        model, optimizer, *scheduler = build(trial)
        trainer = PytorchModelTrainer(
            model, criterion_factory(), optimizer, lr_scheduler=scheduler[0] if scheduler else None,
            train_ds=train_ds, val_ds=val_ds, monitor=monitor, model_output_folder=model_output_folder,
            checkpoint_file_suffix=f"{run_id}_trial{trial.number}", **trainer_kwargs,
        )
        try:
            trainer.train_evaluate(seed=seed, check_dl=False,
                                   epoch_callback=pruning_callback(trial) if prune else None)
        except Exception:
            if keep_checkpoints and os.path.isfile(trainer.checkpoint_path):
                try:
                    trial.set_user_attr("checkpoint_path", trainer.checkpoint_path)
                except Exception:
                    pass
            raise
        finally:
            if not keep_checkpoints and os.path.isfile(trainer.checkpoint_path):
                os.remove(trainer.checkpoint_path)
        if keep_checkpoints and os.path.isfile(trainer.checkpoint_path):
            trial.set_user_attr("checkpoint_path", trainer.checkpoint_path)
        trial.set_user_attr("best_epoch", trainer.best_epoch)
        trial.set_user_attr("epochs_run", len(trainer.history))
        trial.set_user_attr("train_seconds", sum(e["train_seconds"] for e in trainer.history))
        if trainer.stopped_by_callback:
            raise _optuna().TrialPruned(f"pruned after epoch {len(trainer.history)}")
        if trainer.best_score is None:
            # No finite validation score: Optuna records a NaN value as a failed trial
            logger.warning("Trial %d has no finite validation score", trial.number)
            return float("nan")
        return float(trainer.best_score)

    return objective


def make_sklearn_objective(
    estimator,
    suggest: Callable[[object], dict],
    X,
    y,
    *,
    cv=5,
    scoring: str = "accuracy",
    seed: int = 0,
    prune: bool = True,
) -> Callable[[object], float]:
    """
    :param estimator: estimator or pipeline, cloned for each trial and fold.
    :param suggest: called with the trial, suggests its values and returns them as set_params arguments,
        e.g. {"clf__alpha": trial.suggest_float("clf__alpha", 1e-6, 1e-2, log=True)}.
    :param X: training data only, the test split is evaluated after the search.
    :param cv: number of folds (stratified and shuffled with seed for classifiers) or a scikit-learn splitter.
    :param scoring: scikit-learn scorer name, greater is better (e.g. "neg_log_loss"): maximize the study.
    :param prune: report the running mean score after each fold, so that the study pruner can stop the trial.
    :returns: the objective of study.optimize, the mean cross-validation score.
    """
    scorer = get_scorer(scoring)
    if isinstance(cv, int):
        # The same folds for every trial, so that the trials differ by their values only
        splitter = check_cv(cv, y, classifier=is_classifier(estimator))
        if hasattr(splitter, "shuffle"):
            splitter.shuffle, splitter.random_state = True, seed
    else:
        splitter = cv
    folds = list(splitter.split(X, y))

    def objective(trial) -> float:
        params = suggest(trial)
        scores = []
        for fold, (train_index, val_index) in enumerate(folds, start=1):
            model = clone(estimator).set_params(**params)
            model.fit(_safe_indexing(X, train_index), _safe_indexing(y, train_index))
            scores.append(scorer(model, _safe_indexing(X, val_index), _safe_indexing(y, val_index)))
            if prune and fold < len(folds):
                trial.report(float(np.mean(scores)), step=fold)
                if trial.should_prune():
                    raise _optuna().TrialPruned(f"pruned after fold {fold}")
        trial.set_user_attr("cv_std", float(np.std(scores)))
        return float(np.mean(scores))

    return objective


def create_study(
    monitor: str = "accuracy",
    *,
    direction: str | None = None,
    study_name: str | None = None,
    storage: str | None = None,
    seed: int = 0,
    pruner: str = "hyperband",
    max_epochs: int | None = None,
    n_startup_trials: int = 10,
    sampler: str = "tpe",
):
    """
    :param monitor: trainer monitor metric giving the direction, see study_direction.
    :param direction: "maximize" or "minimize" instead of the monitor direction, e.g. "maximize" for
        make_sklearn_objective.
    :param storage: e.g. "sqlite:///study.db", an interrupted study with the same name resumes from it.
    :param seed: seed of the sampler.
    :param pruner: "hyperband" (epochs as the resource), "median" or "none".
    :param max_epochs: maximum epochs (or folds) of a trial, the Hyperband resource ("auto" if None).
    :param n_startup_trials: random trials before the sampler models the search space, and trials before the
        median pruner prunes.
    :param sampler: "tpe" (multivariate TPE: any search space, cheap per trial) or "gp" (Gaussian process with
        a log expected improvement acquisition: often fewer trials for a few continuous or integer parameters,
        but each suggestion costs more and grows with the number of trials; it falls back to independent random
        sampling for categorical parameters).
    :returns: an Optuna study with the chosen sampler and pruner. The monitor is stored on the study: resuming
        a stored study with a different monitor (or a direction incompatible with it) raises ValueError instead
        of mixing scores of two metrics, while resuming with the same monitor continues the study. A study
        stored before this check existed has no monitor recorded and adopts the monitor of its first resume.
        The check is not atomic across processes: workers sharing one storage should open a new study
        with the same monitor, as the search scripts do with their default study names.
    """
    optuna = _optuna()
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
    if pruner not in PRUNERS:
        raise ValueError(f"pruner must be one of {PRUNERS}, got {pruner!r}")
    if pruner == "hyperband":
        study_pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=max_epochs or "auto")
    elif pruner == "median":
        study_pruner = optuna.pruners.MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=1)
    else:
        study_pruner = optuna.pruners.NopPruner()
    if sampler == "gp":
        study_sampler = optuna.samplers.GPSampler(seed=seed, n_startup_trials=n_startup_trials)
    else:
        study_sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=n_startup_trials)
    expected_direction = direction or study_direction(monitor)
    study = optuna.create_study(
        study_name=study_name, storage=storage, sampler=study_sampler, pruner=study_pruner,
        direction=expected_direction, load_if_exists=storage is not None,
    )
    # Optuna resumes a stored study as is, including a maximize study resumed for another maximize metric
    # (accuracy vs f1_macro), silently mixing the two scores, and it does not check the direction either.
    # The recorded monitor (and the stored direction) identify the study, so a resume that disagrees is
    # refused; a study from before this check has neither recorded and adopts this monitor.
    recorded_monitor = study.user_attrs.get("monitor")
    if recorded_monitor is not None and recorded_monitor != monitor:
        raise ValueError(
            f"study {study.study_name!r} was created for monitor {recorded_monitor!r}, not {monitor!r}: "
            "use a different study name or storage instead of resuming it for another metric"
        )
    expected_name = expected_direction if isinstance(expected_direction, str) else expected_direction.name.lower()
    expected = (optuna.study.StudyDirection.MAXIMIZE if expected_name == "maximize"
                else optuna.study.StudyDirection.MINIMIZE)
    if study.direction != expected:
        raise ValueError(
            f"study {study.study_name!r} was created to {study.direction.name.lower()} its values, "
            f"not to {expected_direction} them for monitor {monitor!r}: "
            "use a different study name or storage instead of resuming it"
        )
    study.set_user_attr("monitor", monitor)
    return study
