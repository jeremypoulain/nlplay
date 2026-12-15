import numpy as np
import pandas as pd
import pytest
import requests

from nlplay.utils.parlib import _combine_group_results, parallelApply
from nlplay.utils.utils import df_optimize, download_from_url, human_readable_size, postprocess_pretrained_vecs


def test_parallel_apply_extra_args_and_keyword_verbosity():
    assert parallelApply([1, 2], lambda x, y: x + y, 1, 10) == [11, 12]
    assert parallelApply(["a"], str.upper, 1, verbose=0) == ["A"]
    assert parallelApply(["a"], str.upper, 1) == ["A"]


def test_parallel_apply_groupby_sets_group_name():
    df = pd.DataFrame({"k": [1, 1, 2, 2], "v": [10, 20, 30, 40]})
    result = parallelApply(df.groupby("k"), lambda group: group.name, 1)
    assert list(result.index) == [1, 2] and list(result.to_numpy()) == [1, 2]

    # A "name" column is data, not the group attribute: setting group.name must not overwrite it.
    named = pd.DataFrame({"k": [1, 1, 2], "name": ["a", "b", "c"], "v": [10, 20, 30]})
    result = parallelApply(named.groupby("k"), lambda group: (group.name, tuple(group["name"])), 1)
    assert list(result.to_numpy()) == [(1, ("a", "b")), (2, ("c",))]
    assert list(named["name"]) == ["a", "b", "c"]

    series = pd.Series([10, 20, 30], name="values")
    result = parallelApply(series.groupby([1, 1, 2]), lambda group: group.name, 1)
    assert list(result.to_numpy()) == [1, 2]


def test_parallel_apply_series_group_results_follow_pandas_combining():
    df = pd.DataFrame({"k": [1, 1, 2, 2], "v": [1, 2, 3, 4]})

    def differing(group):
        return pd.Series({"total": 1}) if group["k"].iloc[0] == 1 else pd.Series({"subtotal": 2})

    result = parallelApply(df.groupby("k"), differing, 1)
    assert isinstance(result, pd.Series)
    assert list(result.to_numpy()) == [1, 2]

    # Series sharing an index stack into one row per group, as pandas does for a DataFrameGroupBy.
    stacked = parallelApply(
        df.groupby("k"), lambda group: pd.Series({"total": group["v"].sum(), "n": len(group)}), 1
    )
    assert isinstance(stacked, pd.DataFrame)
    assert stacked.to_dict("list") == {"total": [3, 7], "n": [2, 2]}

    # A SeriesGroupBy concatenates Series results even when their indexes match.
    series_result = parallelApply(
        df["v"].groupby(df["k"]), lambda group: pd.Series({"total": group.sum()}), 1
    )
    assert isinstance(series_result, pd.Series)
    assert list(series_result.to_numpy()) == [3, 7]


def test_parallel_apply_transform_restores_original_order():
    # Duplicate index labels and unsorted groups: results come back in the original row order.
    df = pd.DataFrame({"k": [2, 1, 2, 1], "v": [10, 20, 30, 40]}, index=[0, 0, 1, 1])
    for sort in (True, False):
        result = parallelApply(
            df.groupby("k", sort=sort, group_keys=False),
            lambda group: group.assign(w=group["v"] * 10),
            1,
        )
        assert list(result["v"]) == [10, 20, 30, 40]
        assert list(result["w"]) == [100, 200, 300, 400]
    # Rows with a NaN group key are dropped from a transform, the rest keep their order.
    with_nan = pd.DataFrame({"k": [1.0, np.nan, 1.0, 2.0], "v": [10, 20, 30, 40]})
    result = parallelApply(
        with_nan.groupby("k", group_keys=False), lambda group: group.assign(w=group["v"] + 1), 1
    )
    assert list(result["v"]) == [10, 30, 40]
    # Many singleton groups return to the input order too.
    many = pd.DataFrame({"k": list(range(50, 0, -1)), "v": list(range(50))})
    result = parallelApply(many.groupby("k", group_keys=False), lambda group: group.assign(w=group["v"] + 1), 1)
    assert list(result["v"]) == list(range(50)) and list(result["w"]) == list(range(1, 51))


def test_df_optimize_skips_an_integer_column_without_values():
    df = pd.DataFrame({
        "missing": pd.Series([pd.NA, pd.NA], dtype="Int64"),
        "small": pd.Series([1, 300], dtype="Int64"),
        "negative": pd.Series([-1, 2], dtype="Int64"),
    })
    optimized = df_optimize(df.copy())
    assert str(optimized["missing"].dtype) == "Int64" and optimized["missing"].isna().all()
    assert str(optimized["small"].dtype) == "UInt16"
    assert str(optimized["negative"].dtype) == "Int8"


def test_postprocess_pretrained_vecs_uses_the_declared_dimension(tmp_path):
    source = tmp_path / "in.vec"
    # The first row's word contains a space; the header's "2 2" governs the parsing.
    source.write_text("2 2\nnew york 1 2\nhello 3 4\n", encoding="utf8")
    out = tmp_path / "out.vec"
    postprocess_pretrained_vecs(str(source), str(out), N=0)
    lines = out.read_text(encoding="utf8").strip().splitlines()
    assert lines[0] == "2 2"
    assert lines[1].split()[0:2] == ["new", "york"] and lines[2].split()[0] == "hello"

    # Headerless input still infers the dimension from its rows, and a POS suffix is kept by
    # default and stripped only on request.
    source.write_text("run_VERB 1 0\nwalk_NOUN 0 1\n", encoding="utf8")
    postprocess_pretrained_vecs(str(source), str(out), N=0)
    assert out.read_text(encoding="utf8").splitlines()[0].split()[0] == "run_VERB"
    postprocess_pretrained_vecs(str(source), str(out), N=0, strip_pos_suffix=True)
    assert out.read_text(encoding="utf8").splitlines()[0].split()[0] == "run"


class _FakeResponse:
    def __init__(self, status_code, body=b"", headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def iter_content(self, chunk_size=1):
        yield self._body


def _fake_get(responses, calls):
    def get(url, headers=None, **kwargs):
        calls.append(dict(headers or {}))
        return responses.pop(0)

    return get


@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def install(responses):
        calls.clear()
        monkeypatch.setattr("nlplay.utils.utils.requests.get", _fake_get(list(responses), calls))
        return calls

    return install


FULL = b"0123456789"


def test_download_416_needs_a_confirmed_total_and_an_existing_file(tmp_path, fake_download):
    destination = tmp_path / "f.bin"
    destination.write_bytes(b"0123")
    calls = fake_download([
        _FakeResponse(416),
        _FakeResponse(200, FULL, {"Content-Length": "10"}),
    ])
    assert download_from_url("http://example.test/f", destination) == 10
    assert destination.read_bytes() == FULL
    assert calls == [{"Range": "bytes=4-"}, {}]  # unconfirmed 416: one fresh retry without Range

    absent = tmp_path / "absent.bin"
    fake_download([_FakeResponse(416)])
    with pytest.raises(requests.HTTPError):
        download_from_url("http://example.test/f", absent)
    assert not absent.exists()

    destination.write_bytes(FULL)
    calls = fake_download([_FakeResponse(416, headers={"Content-Range": "bytes */10"})])
    assert download_from_url("http://example.test/f", destination) == 10
    assert destination.read_bytes() == FULL and len(calls) == 1


def test_download_short_partial_response_requests_the_remainder(tmp_path, fake_download):
    destination = tmp_path / "f.bin"
    destination.write_bytes(b"0123")
    calls = fake_download([
        _FakeResponse(206, b"456", {"Content-Range": "bytes 4-6/10"}),
        _FakeResponse(206, b"789", {"Content-Range": "bytes 7-9/10"}),
    ])
    assert download_from_url("http://example.test/f", destination) == 10
    assert destination.read_bytes() == FULL
    assert calls == [{"Range": "bytes=4-"}, {"Range": "bytes=7-"}]


def test_download_partial_response_starting_at_the_wrong_byte_restarts(tmp_path, fake_download):
    destination = tmp_path / "f.bin"
    destination.write_bytes(b"0123")
    calls = fake_download([
        _FakeResponse(206, FULL, {"Content-Range": "bytes 0-9/10"}),
        _FakeResponse(200, FULL, {"Content-Length": "10"}),
    ])
    assert download_from_url("http://example.test/f", destination) == 10
    assert destination.read_bytes() == FULL
    assert calls == [{"Range": "bytes=4-"}, {}]


def test_download_complete_partial_and_full_responses(tmp_path, fake_download):
    destination = tmp_path / "f.bin"
    destination.write_bytes(b"0123")
    fake_download([_FakeResponse(206, b"456789", {"Content-Range": "bytes 4-9/10"})])
    assert download_from_url("http://example.test/f", destination) == 10
    assert destination.read_bytes() == FULL

    fresh = tmp_path / "fresh.bin"
    fake_download([_FakeResponse(200, FULL, {"Content-Length": "10"})])
    assert download_from_url("http://example.test/f", fresh) == 10
    assert fresh.read_bytes() == FULL


@pytest.mark.parametrize("by", [["a", "b"], "a"])
def test_group_results_follow_the_iterated_keys_when_size_lists_more(by):
    # Some pandas versions list unobserved categorical combinations in size() that iteration skips:
    # the results must keep the keys they were computed for.
    df = pd.DataFrame({"a": pd.Categorical(["A", "B"], categories=["A", "B", "C"]),
                       "b": pd.Categorical(["x", "y"]), "v": [1, 2]})
    grouped = df.groupby(by, observed=False)["v"]
    observed = [(key, group) for key, group in grouped if len(group)]
    keys = [key for key, _ in observed]
    results = [pd.Series({"total": group.sum()}) for _, group in observed]
    combined = _combine_group_results(grouped, results, keys)
    assert combined.tolist() == [1, 2]
    expected_keys = [("A", "x"), ("B", "y")] if isinstance(by, list) else ["A", "B"]
    assert [key[:-1] if isinstance(by, list) else key[0] for key in combined.index] == expected_keys
    # Scalar results take the same keys
    scalar = _combine_group_results(grouped, [group.sum() for _, group in observed], keys)
    assert scalar.tolist() == [1, 2] and len(scalar.index) == 2


def test_human_readable_size_picks_the_largest_unit_and_stops_at_tib():
    assert human_readable_size(0) == "0.00B"
    assert human_readable_size(1023) == "1023.00B"
    assert human_readable_size(1024) == "1.00KiB"
    assert human_readable_size(3 * 1024**3, decimal_places=1) == "3.0GiB"
    # Beyond the last unit the value stays in TiB instead of being divided once more.
    assert human_readable_size(2 * 1024**5) == "2048.00TiB"
