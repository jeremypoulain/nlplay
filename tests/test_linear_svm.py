import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader

from nlplay.models.pytorch.classifiers.linear_svm import LinearSGD, LinearSVM
from nlplay.models.pytorch.dataset import SparseCSRDataset
from nlplay.models.pytorch.losses import OneVsRestLoss
from nlplay.models.pytorch.metrics import predict

pytestmark = pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")


def make_data(n_classes, n_samples=60, n_features=30, seed=0):
    rng = np.random.RandomState(seed)
    X = sp.random(n_samples, n_features, density=0.3, format="csr", random_state=rng)
    y = rng.randint(0, n_classes, n_samples)
    # a signal on the first features, rows L2 normalized as TF-IDF
    X = sp.csr_matrix(X + sp.csr_matrix(np.eye(n_classes)[y] @ np.eye(n_classes, n_features)))
    return normalize(X), y


def train_torch(X, y, n_classes, epochs, loss, class_weight=None, batch_size=1, shuffle=False, probability="softmax",
                **optimizer_kwargs):
    model = LinearSVM(X.shape[1], n_classes, probability=probability).double()
    weight = None
    if class_weight is not None:
        weight = torch.tensor([class_weight[c] for c in range(n_classes)], dtype=torch.double)
    criterion = OneVsRestLoss(loss, weight=weight, reduction="sum")
    optimizer = LinearSGD(model, **optimizer_kwargs)
    ds = SparseCSRDataset(X, y, dtype=torch.double)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=ds.collate_fn)
    for _ in range(epochs):
        optimizer.train()
        model.train()
        for x, labels in dl:
            optimizer.zero_grad()
            criterion(model(x), labels).backward()
            optimizer.step()
    optimizer.eval()
    model.eval()
    return model, optimizer


def train_sklearn(X, y, epochs, loss, **kwargs):
    clf = SGDClassifier(loss=loss, shuffle=False, tol=None, max_iter=epochs, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return clf.fit(X, y)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("penalty, l1_ratio", [("l2", 0.15), ("l1", 0.15), ("elasticnet", 0.5), (None, 0.15)])
@pytest.mark.parametrize("loss", ["hinge", "modified_huber", "log_loss", "squared_hinge", "perceptron"])
def test_matches_sklearn_penalties_and_losses(n_classes, penalty, l1_ratio, loss):
    X, y = make_data(n_classes)
    alpha = 1e-2
    model, _ = train_torch(X, y, n_classes, 3, loss, alpha=alpha, penalty=penalty, l1_ratio=l1_ratio)
    clf = train_sklearn(X, y, 3, loss, alpha=alpha, penalty=penalty, l1_ratio=l1_ratio)
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.bias.detach().numpy(), clf.intercept_, rtol=1e-9, atol=1e-12)
    if penalty == "l1":
        # the truncation gives exact zeros
        assert (model.coef.numpy() == 0).any()
        np.testing.assert_array_equal(model.coef.numpy() == 0, clf.coef_ == 0)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("learning_rate", ["optimal", "invscaling", "constant"])
@pytest.mark.parametrize("average", [False, True, 25])
def test_matches_sklearn_learning_rates_and_averaging(n_classes, learning_rate, average):
    X, y = make_data(n_classes)
    # L2 only: with L1 and averaging, sklearn differs on purpose, see test_average_is_the_mean_of_the_weights
    kwargs = dict(alpha=1e-3, penalty="l2", learning_rate=learning_rate, eta0=0.1, power_t=0.4, average=average)
    model, _ = train_torch(X, y, n_classes, 4, "hinge", **kwargs)
    clf = train_sklearn(X, y, 4, "hinge", **kwargs)
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.bias.detach().numpy(), clf.intercept_, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_matches_sklearn_class_weight(n_classes):
    X, y = make_data(n_classes)
    class_weight = {0: 2.0, 1: 0.5, 2: 1.5}
    class_weight = {c: class_weight[c] for c in range(n_classes)}
    model, _ = train_torch(X, y, n_classes, 3, "modified_huber", class_weight=class_weight, alpha=1e-3)
    clf = train_sklearn(X, y, 3, "modified_huber", class_weight=class_weight, alpha=1e-3)
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.bias.detach().numpy(), clf.intercept_, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("average", [True, 25])
def test_average_is_the_mean_of_the_weights(average):
    # sklearn averages lazily and leaves the L1 truncation out of the correction, so it counts every truncation
    # over the whole averaging window; here the average is the mean of the weights after each sample
    X, y = make_data(3)
    kwargs = dict(alpha=1e-2, penalty="elasticnet", l1_ratio=0.5)
    model = LinearSVM(X.shape[1], 3).double()
    criterion = OneVsRestLoss("hinge", reduction="sum")
    optimizer = LinearSGD(model, **kwargs)
    ds = SparseCSRDataset(X, y, dtype=torch.double)
    coefs, biases = [], []
    for _ in range(2):
        for i in range(len(ds)):
            x, labels = ds.collate_fn([ds[i]])
            optimizer.zero_grad()
            criterion(model(x), labels).backward()
            optimizer.step()
            coefs.append(model.coef.clone())
            biases.append(model.bias.detach().clone())
    start = int(average) - 1
    averaged, _ = train_torch(X, y, 3, 2, "hinge", average=average, **kwargs)
    torch.testing.assert_close(averaged.coef, torch.stack(coefs[start:]).mean(0))
    torch.testing.assert_close(averaged.bias.detach(), torch.stack(biases[start:]).mean(0))


def test_scale_folds_back_into_the_weights():
    # a strong L2 decay drives scale below 1e-9, the real weights must not change when it is folded
    X, y = make_data(2)
    kwargs = dict(alpha=1.0, learning_rate="constant", eta0=0.5)
    model, _ = train_torch(X, y, 2, 2, "hinge", **kwargs)
    clf = train_sklearn(X, y, 2, "hinge", **kwargs)
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-7, atol=1e-12)


def test_zero_l2_decay_updates_from_zero_instead_of_dividing_by_zero():
    model = LinearSVM(2, 2, fit_intercept=False)
    model.weight.data.fill_(0.1)
    optimizer = LinearSGD(model, alpha=1, eta0=1, learning_rate="constant")
    x = torch.tensor([[2.0, 0.0]]).to_sparse_csr()
    OneVsRestLoss("hinge", reduction="sum")(model(x), torch.tensor([1])).backward()
    optimizer.step()
    torch.testing.assert_close(model.coef, torch.tensor([[2.0, 0.0]]))


def test_multiclass_log_loss_probabilities_are_finite_for_extreme_logits():
    model = LinearSVM(2, 3, probability="log_loss")
    scores = torch.tensor([[-1000.0, -1001.0, -1002.0]])
    torch.testing.assert_close(model.predict_proba(scores), torch.softmax(scores, dim=1))


def test_averaged_checkpoint_resumes_with_standard_weights(tmp_path):
    X, y = make_data(2, n_samples=20)
    model, optimizer = train_torch(X, y, 2, 2, "hinge", average=True)
    optimizer.train()
    standard = model.coef.clone()
    optimizer.eval()
    path = tmp_path / "averaged.pt"
    torch.save((model.state_dict(), optimizer.state_dict()), path)
    resumed = LinearSVM(X.shape[1], 2).double()
    resume_optimizer = LinearSGD(resumed, average=True)
    weights, state = torch.load(path, weights_only=True)
    resumed.load_state_dict(weights)
    resume_optimizer.load_state_dict(state)
    torch.testing.assert_close(resumed.coef, model.coef)
    resume_optimizer.train()
    torch.testing.assert_close(resumed.coef, standard)


def test_minibatches_and_averaged_weights_swap():
    X, y = make_data(3, n_samples=300)
    model, optimizer = train_torch(X, y, 3, 5, "hinge", batch_size=16, shuffle=True, alpha=1e-3, average=True)
    averaged = model.coef.clone()
    optimizer.train()
    assert not torch.equal(model.coef, averaged)
    optimizer.eval()
    torch.testing.assert_close(model.coef, averaged)
    ds = SparseCSRDataset(X, y, dtype=torch.double)
    x, labels = ds.collate_fn([ds[i] for i in range(len(ds))])
    with torch.no_grad():
        accuracy = (model(x).argmax(1) == labels).double().mean()
    assert accuracy > 0.9


def test_dense_inputs_match_sklearn():
    # with dense inputs sklearn applies L1 to every feature and does not slow the intercept down
    X, y = make_data(3)
    X = X.toarray()
    model = LinearSVM(X.shape[1], 3).double()
    criterion = OneVsRestLoss("hinge", reduction="sum")
    optimizer = LinearSGD(model, alpha=1e-2, penalty="l1", intercept_decay=1.0)
    dense = torch.from_numpy(X)
    for _ in range(2):
        for i in range(len(y)):
            optimizer.zero_grad()
            criterion(model(dense[i:i + 1]), torch.tensor([y[i]])).backward()
            optimizer.step()
    clf = train_sklearn(X, y, 2, "hinge", alpha=1e-2, penalty="l1")
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.bias.detach().numpy(), clf.intercept_, rtol=1e-9, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_model_moved_after_the_optimizer_matches_cpu():
    # the trainer moves the model to its device after the optimizer is built
    X, y = make_data(3, n_samples=200)
    ds = SparseCSRDataset(X, y, dtype=torch.double)
    coefs = []
    for device in ["cpu", "cuda"]:
        model = LinearSVM(X.shape[1], 3).double()
        criterion = OneVsRestLoss("hinge", reduction="sum")
        optimizer = LinearSGD(model, alpha=1e-3, penalty="elasticnet", average=True)
        model.to(device)
        for _ in range(2):
            optimizer.train()
            for start in range(0, len(ds), 8):
                x, labels = ds.collate_fn([ds[i] for i in range(start, start + 8)])
                optimizer.zero_grad()
                criterion(model(x.to(device)), labels.to(device)).backward()
                optimizer.step()
        optimizer.eval()
        coefs.append(model.coef.cpu())
    torch.testing.assert_close(coefs[1], coefs[0])


def test_zero_alpha_with_a_constant_rate():
    X, y = make_data(3)
    kwargs = dict(alpha=0.0, learning_rate="constant", eta0=0.05)
    model, _ = train_torch(X, y, 3, 2, "hinge", **kwargs)
    clf = train_sklearn(X, y, 2, "hinge", **kwargs)
    np.testing.assert_allclose(model.coef.numpy(), clf.coef_, rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError):
        LinearSGD(LinearSVM(10, 2), alpha=0.0)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("loss", ["modified_huber", "log_loss"])
def test_metrics_probabilities_match_sklearn(n_classes, loss):
    X, y = make_data(n_classes)
    model, _ = train_torch(X, y, n_classes, 3, loss, probability=loss, alpha=1e-3)
    clf = train_sklearn(X, y, 3, loss, alpha=1e-3)
    ds = SparseCSRDataset(X, y, dtype=torch.double)
    _, y_pred, y_prob = predict(model, DataLoader(ds, batch_size=16, collate_fn=ds.collate_fn), "cpu")
    np.testing.assert_allclose(y_prob, clf.predict_proba(X), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(y_pred, clf.predict(X))


def test_train_keeps_weights_restored_after_eval():
    # the trainer restores its best checkpoint after the last eval, train must not bring the stale weights back
    X, y = make_data(3, n_samples=100)
    model, optimizer = train_torch(X, y, 3, 2, "hinge", batch_size=8, alpha=1e-3, average=True)
    restored = {k: v.clone() * 2 for k, v in model.state_dict().items()}
    model.load_state_dict(restored)
    optimizer.train()
    torch.testing.assert_close(model.state_dict()["weight"], restored["weight"])


def test_invalid_arguments():
    model = LinearSVM(10, 2)
    with pytest.raises(ValueError):
        LinearSGD(model, penalty="l3")
    with pytest.raises(ValueError):
        LinearSGD(model, learning_rate="adaptive")
    with pytest.raises(ValueError):
        OneVsRestLoss("squared_loss")
    with pytest.raises(ValueError):
        LinearSVM(10, 2, probability="hinge")


def test_average_is_invalidated_after_a_model_only_restore():
    # Restoring different weights while the average is swapped in, without the optimizer state:
    # the next eval must keep the restored weights instead of swapping the old average back in
    X, y = make_data(3, n_samples=100)
    model, optimizer = train_torch(X, y, 3, 2, "hinge", batch_size=8, alpha=1e-3, average=True)
    restored = {k: v.clone() * 2 for k, v in model.state_dict().items()}
    model.load_state_dict(restored)
    optimizer.train()
    torch.testing.assert_close(model.state_dict()["weight"], restored["weight"])
    optimizer.eval()
    torch.testing.assert_close(model.state_dict()["weight"], restored["weight"])
    torch.testing.assert_close(model.state_dict()["bias"], restored["bias"])


def test_accumulated_batches_count_all_their_samples():
    # Two forwards of 32 and 8 samples before one step advance the sample counter by 40
    model = LinearSVM(3, 3)
    optimizer = LinearSGD(model, alpha=1e-2)
    criterion = OneVsRestLoss("hinge", reduction="sum")
    model.train()
    optimizer.zero_grad()
    criterion(model(torch.randn(32, 3)), torch.zeros(32, dtype=torch.long)).backward()
    criterion(model(torch.randn(8, 3)), torch.zeros(8, dtype=torch.long)).backward()
    optimizer.step()
    assert optimizer.state[model.weight]["t"] == 41.0


def test_step_requires_a_new_training_forward():
    model = LinearSVM(2, 2, fit_intercept=False)
    optimizer = LinearSGD(model, alpha=1e-3, average=True)
    x, y = torch.tensor([[2.0, 0.0]]).to_sparse_csr(), torch.tensor([1])
    OneVsRestLoss("hinge", reduction="sum")(model(x), y).backward()
    optimizer.step()
    # Same gradient, no new forward: the batch size of the previous step must not be counted again
    with pytest.raises(RuntimeError, match="forward"):
        optimizer.step()
    model.eval()
    OneVsRestLoss("hinge", reduction="sum")(model(x), y).backward()
    with pytest.raises(RuntimeError, match="forward"):
        optimizer.step()
