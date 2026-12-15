import dataclasses
import datetime
import decimal
import enum
import functools
import hashlib
import importlib.util
import io
import json
import logging
import operator
import os
import re
import shutil
import tarfile
import types
from collections import OrderedDict, defaultdict, namedtuple
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch

from nlplay.data.cache import (
    CACHE_DIR_ENV,
    CONFIG_FILE,
    DS,
    WV,
    CacheManager,
    DSManager,
    WordVectorsManager,
    _callable_config_parts,
    _convert_word_vectors,
    _file_signature,
    _func_signature,
    _join_text_columns,
    _load_word_vectors_in_memory,
    _stable_config_repr,
    get_cache_folder,
    load_word_vectors,
    preprocess_csv,
)
from nlplay.features.fasttext_features import read_word_vectors
from nlplay.features.text_cleaner import base_cleaner
from nlplay.models.pytorch.pretrained import get_pretrained_vecs
from nlplay.utils.utils import read_config

CALLS = []


def upper_cleaner(text):
    CALLS.append(text)
    return text.upper()


def lower_cleaner(text):
    return text.lower()


def prefix_cleaner(text, prefix=""):
    return prefix + text


class PrefixCleaner:
    def __init__(self, prefix):
        self.prefix = prefix

    def __call__(self, text):
        return self.prefix + text


class SlottedPrefixer:
    """Keeps its configuration in __slots__ and cleans through a bound method."""

    __slots__ = ("prefix",)

    def __init__(self, prefix):
        self.prefix = prefix

    def clean(self, text):
        return self.prefix + text


class PrivateSlotCleaner:
    """A callable instance whose configuration is a private (name-mangled) slot."""

    __slots__ = ("__prefix",)

    def __init__(self, prefix):
        self.__prefix = prefix

    def __call__(self, text):
        return self.__prefix + text


@dataclasses.dataclass
class ReprHiddenConfig:
    """A configuration whose only field its generated repr hides."""

    prefix: str = dataclasses.field(repr=False)


@dataclasses.dataclass
class ReprVisibleConfig:
    prefix: str


@dataclasses.dataclass(slots=True)
class SlottedReprHiddenConfig:
    prefix: str = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class FrozenConfig:
    prefix: str


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenSlottedConfig:
    prefix: str


@dataclasses.dataclass(order=True)
class OrderedConfig:
    prefix: str


@dataclasses.dataclass
class ContainerConfig:
    marks: tuple
    tags: set
    frozen: frozenset
    nested: tuple


@dataclasses.dataclass
class ReprHiddenContainerConfig:
    marks: tuple = dataclasses.field(repr=False)


@dataclasses.dataclass
class AnyFieldConfig:
    value: object = None


class TupleSubclass(tuple):
    pass


class ListSubclass(list):
    pass


Point = namedtuple("Point", ["x"])


class ConfiguredCleaner:
    """A callable instance holding its configuration in an attribute."""

    def __init__(self, config):
        self.config = config

    def __call__(self, text):
        return self.config.prefix + text


class PrefixEnum(enum.Enum):
    A = "a:"
    B = "b:"


class StrPrefixEnum(str, enum.Enum):
    A = "a:"
    B = "b:"


class BytesPrefixEnum(bytes, enum.Enum):
    A = b"a:"
    B = b"b:"


class ShoutStr(str):
    """A str subclass whose upper() differs from plain str's."""

    def upper(self):
        return "!" + super().upper()


class ModeCleaner:
    mode = "base:"

    @classmethod
    def render(cls, text):
        return cls.mode + text

    @classmethod
    def via_helper(cls, text):
        return cls.helper(text)

    @classmethod
    def helper(cls, text):
        return "base-helper:" + text


class SubModeCleaner(ModeCleaner):
    mode = "sub:"


class SubHelperCleaner(ModeCleaner):
    @classmethod
    def helper(cls, text):
        return "sub-helper:" + text


class ExtraAttrEnum(enum.Enum):
    """An enum whose members carry an attribute their repr does not show."""

    def __new__(cls, value, suffix):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.suffix = suffix
        return obj

    A = ("a:", "1")
    B = ("b:", "2")


@dataclasses.dataclass
class MethodConfig:
    prefix: str

    def get(self):
        return self.prefix


def attribute_cleaner(text):
    return attribute_cleaner.prefix + text


def _wrapping_decorator(fn):
    @functools.wraps(fn)
    def wrapper(text):
        return fn(text)

    return wrapper


@_wrapping_decorator
def decorated_upper_cleaner(text):
    return text.upper()


FAIL_CLEANER = {"fail": False}


def sometimes_failing_cleaner(text):
    if FAIL_CLEANER["fail"]:
        raise RuntimeError("cleaner failed")
    return text.upper()


@pytest.fixture(autouse=True)
def reset_calls():
    CALLS.clear()
    FAIL_CLEANER["fail"] = False


def _write_csv(path, rows, header=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=header).to_csv(path, header=header is not None, index=False)
    return str(path)


def test_join_text_columns_keeps_rows_with_missing_fields():
    df = pd.DataFrame([[1, "title", None, "line\\nbreak"], [2, "only title", None, None]])
    assert _join_text_columns(df, [1, 2, 3]).tolist() == ["title line break", "only title"]


def test_yahoo_reformat_keeps_each_row_text_and_shifts_labels(tmp_path):
    # train is longer than test: the former reformatting mixed the test answers in
    # and turned every train row past the test length into NaN
    train = [[i % 10 + 1, f"title{i}", None if i % 2 else f"content{i}", f"answer{i}"] for i in range(30)]
    test = [[i % 10 + 1, f"t{i}", f"c{i}", None if i == 0 else f"a{i}"] for i in range(5)]
    _write_csv(tmp_path / "YAHOO" / "train.csv", train)
    _write_csv(tmp_path / "YAHOO" / "test.csv", test)

    ds = DSManager(DS.YAHOO.value, cache_dir=tmp_path)
    ds._apply_post_dl_reformating(DS.YAHOO.value)
    train_csv, _, test_csv = ds.get_partition_paths()

    df_train = pd.read_csv(train_csv, header=None)
    assert df_train.shape == (30, 2) and df_train[1].notna().all()
    assert df_train.loc[29, 1] == "title29 answer29"
    assert df_train.loc[4, 1] == "title4 content4 answer4"
    assert df_train[0].tolist() == [i % 10 for i in range(30)]
    df_test = pd.read_csv(test_csv, header=None)
    assert df_test.loc[0, 1] == "t0 c0" and df_test[0].min() == 0


def test_yelp_reformat_unescapes_line_breaks(tmp_path):
    _write_csv(tmp_path / "YELP_POLARITY" / "train.csv", [[1, "good\\nplace"], [2, "bad"]])
    _write_csv(tmp_path / "YELP_POLARITY" / "test.csv", [[2, "ok\\n"]])
    ds = DSManager(DS.YELP_POLARITY.value, cache_dir=tmp_path)
    ds._apply_post_dl_reformating(DS.YELP_POLARITY.value)
    df = pd.read_csv(ds.get_partition_paths()[0], header=None)
    assert df.values.tolist() == [[0, "good place"], [1, "bad"]]


def test_preprocess_csv_caches_and_invalidates(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["abc", 0], [None, 1]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    out = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    df = pd.read_csv(out)
    assert list(df.columns) == ["text", "label"] and df["text"][0] == "ABC"
    # empty documents reach the cleaner as empty strings, not NaN
    assert CALLS == ["abc", ""]

    CALLS.clear()
    assert preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir) == out
    assert CALLS == []

    # another function gets its own cached file, the first one is kept
    other = preprocess_csv(src, lower_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert other != out and os.path.exists(out)

    # a changed source rebuilds and drops the stale copy of the same function
    _write_csv(tmp_path / "data" / "train.csv", [["xyz", 0]], header=["text", "label"])
    new_out = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert new_out != out and not os.path.exists(out) and not os.path.exists(out + ".json")
    assert pd.read_csv(new_out)["text"].tolist() == ["XYZ"]
    assert os.path.exists(other)

    CALLS.clear()
    preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir, force_rebuild=True)
    assert CALLS == ["xyz"]


def test_preprocess_csv_distinguishes_factory_cleaner_configurations(tmp_path):
    # Closures from one factory share name and module source but capture different prefixes:
    # each configuration must get its own cached output, and neither may delete the other's.
    def make_cleaner(prefix):
        def clean(text):
            return prefix + text

        return clean

    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"
    out_a = preprocess_csv(src, make_cleaner("a:"), text_col=0, ncore=1, cache_dir=cache_dir)
    out_b = preprocess_csv(src, make_cleaner("b:"), text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(out_a)["text"].tolist() == ["a:hello"]
    assert pd.read_csv(out_b)["text"].tolist() == ["b:hello"]
    assert out_a != out_b and os.path.exists(out_a) and os.path.exists(out_b)

    # The same configuration again is an ordinary cache hit.
    assert preprocess_csv(src, make_cleaner("a:"), text_col=0, ncore=1, cache_dir=cache_dir) == out_a

    # Captured lambdas share a qualified name: their code tells them apart
    def make_mapped(fn):
        def clean(text):
            return fn(text)

        return clean

    out_lower = preprocess_csv(src, make_mapped(lambda s: s.lower()), text_col=0, ncore=1, cache_dir=cache_dir)
    out_upper = preprocess_csv(src, make_mapped(lambda s: s.upper()), text_col=0, ncore=1, cache_dir=cache_dir)
    assert out_lower != out_upper
    assert pd.read_csv(out_upper)["text"].tolist() == ["HELLO"]

    # partial() and callable instances carry their configuration the same way.
    for cleaner_a, cleaner_b in (
        (functools.partial(prefix_cleaner, prefix="a:"), functools.partial(prefix_cleaner, prefix="b:")),
        (PrefixCleaner("a:"), PrefixCleaner("b:")),
        (SlottedPrefixer("a:").clean, SlottedPrefixer("b:").clean),
        (PrivateSlotCleaner("a:"), PrivateSlotCleaner("b:")),
    ):
        out = preprocess_csv(src, cleaner_a, text_col=0, ncore=1, cache_dir=cache_dir)
        assert pd.read_csv(out)["text"].tolist() == ["a:hello"]
        out = preprocess_csv(src, cleaner_b, text_col=0, ncore=1, cache_dir=cache_dir)
        assert pd.read_csv(out)["text"].tolist() == ["b:hello"]
        # The same configuration again is a cache hit.
        assert preprocess_csv(src, cleaner_b, text_col=0, ncore=1, cache_dir=cache_dir) == out

    # Bound methods of native owners carry the owner's value.
    table_a, table_b = {"hello": "a:hello"}, {"hello": "b:hello"}
    out_a = preprocess_csv(src, table_a.get, text_col=0, ncore=1, cache_dir=cache_dir)
    out_b = preprocess_csv(src, table_b.get, text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(out_a)["text"].tolist() == ["a:hello"]
    assert pd.read_csv(out_b)["text"].tolist() == ["b:hello"]
    assert preprocess_csv(src, {"hello": "a:hello"}.get, text_col=0, ncore=1, cache_dir=cache_dir) == out_a
    assert pd.read_csv(preprocess_csv(src, "<{}>".format, text_col=0, ncore=1, cache_dir=cache_dir))["text"].tolist() == ["<hello>"]

    # Insertion order and container type are part of the configuration.
    def make_replacer(pairs):
        def clean(text):
            for old, new in pairs.items():
                text = text.replace(old, new)
            return text

        return clean

    forward = preprocess_csv(src, make_replacer({"h": "j", "j": "k"}), text_col=0, ncore=1, cache_dir=cache_dir)
    backward = preprocess_csv(src, make_replacer({"j": "k", "h": "j"}), text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(forward)["text"].tolist() == ["kello"]
    assert pd.read_csv(backward)["text"].tolist() == ["jello"]
    assert preprocess_csv(src, make_replacer({"h": "j", "j": "k"}), text_col=0, ncore=1, cache_dir=cache_dir) == forward

    def make_tagger(container):
        def clean(text):
            return type(container).__name__ + ":" + text

        return clean

    for container in (set(), frozenset(), {}, OrderedDict()):
        out = preprocess_csv(src, make_tagger(container), text_col=0, ncore=1, cache_dir=cache_dir)
        assert pd.read_csv(out)["text"].tolist() == [type(container).__name__ + ":hello"]

    # A configuration that cannot be identified stably (an object with a default repr) is never
    # reused: every call cleans afresh into its own file, with the correct output.
    def make_unidentifiable(marker):
        def clean(text):
            return ("x:" + text) if marker is not None else text

        return clean

    marker = object()
    first = preprocess_csv(src, make_unidentifiable(marker), text_col=0, ncore=1, cache_dir=cache_dir)
    second = preprocess_csv(src, make_unidentifiable(marker), text_col=0, ncore=1, cache_dir=cache_dir)
    assert first != second and os.path.exists(first) and os.path.exists(second)
    assert pd.read_csv(first)["text"].tolist() == pd.read_csv(second)["text"].tolist() == ["x:hello"]


def test_failed_preprocess_rebuild_keeps_the_last_successful_csv(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["abc", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"
    out = preprocess_csv(src, sometimes_failing_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    meta_file = out + ".json"
    assert pd.read_csv(out)["text"].tolist() == ["ABC"]

    # A forced rebuild whose cleaner raises leaves the previous csv and metadata untouched.
    FAIL_CLEANER["fail"] = True
    with pytest.raises(RuntimeError, match="cleaner failed"):
        preprocess_csv(src, sometimes_failing_cleaner, text_col=0, ncore=1, cache_dir=cache_dir,
                       force_rebuild=True)
    assert os.path.exists(out) and os.path.exists(meta_file)
    assert pd.read_csv(out)["text"].tolist() == ["ABC"]

    # So does a rebuild after the source changed, until a replacement succeeds.
    _write_csv(tmp_path / "data" / "train.csv", [["xyz", 0]], header=["text", "label"])
    with pytest.raises(RuntimeError, match="cleaner failed"):
        preprocess_csv(src, sometimes_failing_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert os.path.exists(out) and pd.read_csv(out)["text"].tolist() == ["ABC"]

    FAIL_CLEANER["fail"] = False
    new_out = preprocess_csv(src, sometimes_failing_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert new_out != out and pd.read_csv(new_out)["text"].tolist() == ["XYZ"]
    assert not os.path.exists(out) and not os.path.exists(meta_file)


def test_ordinary_cleaner_cache_keys_are_unchanged():
    # These values were computed with the cache-key code before the identity fixes: cleaners
    # whose configuration was already identified completely must keep exactly these keys, so
    # their existing cached files are reused. Only the module name of the test-module cleaners
    # is taken from the objects themselves, as it depends on how this module was imported.
    name, func_hash, config_hash = _func_signature(base_cleaner)
    assert (name, config_hash) == (
        "nlplay.features.text_cleaner.base_cleaner",
        "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    )
    assert func_hash is not None and _callable_config_parts(base_cleaner) == ([], True)
    assert _func_signature(str.upper) == (
        "builtins.str.upper",
        "4171058404b56153c41eefc5e669b3638584ae3a",
        "b062630eede2f03a520ade4a4490ad33b4213205",
    )
    # Built-ins passed directly whose name identifies their receiver keep their 0.1.0 key
    # exactly, with no receiver configuration added (float.fromhex, dict.fromkeys, len).
    assert _func_signature(float.fromhex) == (
        "builtins.float.fromhex",
        "899fb8a336d55a289767f6fc6c6a3eaa2e00603c",
        "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    )
    assert _func_signature(dict.fromkeys) == (
        "builtins.dict.fromkeys",
        "a0dcedc8a50581126402a1d21807512e8b50cd8b",
        "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    )
    assert _func_signature(len) == (
        "builtins.len",
        "a573b540d2dde90ba6da3b9d6286c8ec60c10044",
        "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    )
    assert _callable_config_parts(float.fromhex) == ([], True)
    assert _stable_config_repr(float.fromhex) == "<function builtins.float.fromhex>"
    assert _stable_config_repr(dict.fromkeys) == "<function builtins.dict.fromkeys>"
    assert _callable_config_parts(upper_cleaner) == ([], True)
    assert _callable_config_parts(prefix_cleaner) == (["defaults=('')"], True)
    assert _callable_config_parts(functools.partial(prefix_cleaner, prefix="a:")) == (
        [
            f"partial_func=<function {prefix_cleaner.__module__}.prefix_cleaner>",
            "partial_args=()",
            "partial_keywords={'prefix': 'a:'}",
        ],
        True,
    )
    assert _callable_config_parts(PrefixCleaner("a:")) == (
        [f"type=<class {PrefixCleaner.__module__}.PrefixCleaner>", "state={'prefix': 'a:'}"],
        True,
    )
    assert _callable_config_parts(SlottedPrefixer("a:").clean) == (
        [
            f"self_type=<class {SlottedPrefixer.__module__}.SlottedPrefixer>",
            "self_slots={'SlottedPrefixer.prefix': 'a:'}",
        ],
        True,
    )
    # A callable instance is identified by its class __call__: equal configurations keep the
    # same signature, a different one differs (no hash is pinned here, as the module source of
    # this test module is part of it and changes with any edit of this file).
    instance_name, instance_hash, instance_config = _func_signature(PrefixCleaner("a:"))
    assert instance_name == f"{PrefixCleaner.__module__}.PrefixCleaner.__call__"
    assert instance_hash is not None
    assert (instance_hash, instance_config) == _func_signature(PrefixCleaner("a:"))[1:]
    assert instance_config != _func_signature(PrefixCleaner("b:"))[2]
    partial_name, partial_hash, _ = _func_signature(functools.partial(prefix_cleaner, prefix="a:"))
    assert partial_name == f"functools.partial({prefix_cleaner.__module__}.prefix_cleaner)"
    assert partial_hash is not None
    assert _func_signature(len) == (
        "builtins.len",
        "a573b540d2dde90ba6da3b9d6286c8ec60c10044",
        "da39a3ee5e6b4b0d3255bfef95601890afd80709",
    )

    def make_cleaner(prefix):
        def clean(text):
            return prefix + text

        return clean

    assert _callable_config_parts(make_cleaner("a:")) == (["closure=('a:')"], True)
    assert _stable_config_repr("a:") == "'a:'"
    assert _stable_config_repr(3) == "3"
    assert _stable_config_repr(None) == "None"
    assert _stable_config_repr(PrefixEnum.A) == "<PrefixEnum.A: 'a:'>"
    assert _stable_config_repr(["a", "b"]) == "['a', 'b']"
    assert _stable_config_repr({"h": "j"}) == "{'h': 'j'}"
    assert _stable_config_repr({"b", "a"}) == "set({'a', 'b'})"
    assert _stable_config_repr(OrderedDict([("a", 1)])) == "collections.OrderedDict{'a': 1}"
    assert _stable_config_repr(prefix_cleaner) == f"<function {prefix_cleaner.__module__}.prefix_cleaner>"
    assert _stable_config_repr(len) == "<built-in function len>"
    assert _stable_config_repr(str.upper) == "<method 'upper' of 'str' objects>"
    # Dataclasses whose fields are all shown keep their generated repr as rendering, including the
    # frozen, slotted and ordered ones, whose decorator adds methods of its own (and __replace__ on 3.13)
    for config in (ReprVisibleConfig("a:"), FrozenConfig("a:"), FrozenSlottedConfig("a:"), OrderedConfig("a:")):
        assert _stable_config_repr(config) == repr(config)
    # Container fields keep the generated repr spelling too (singleton-tuple comma, plain set
    # spelling, empty set/frozenset, nested singleton tuples), while the shared spelling used
    # outside a dataclass is unchanged.
    container_config = ContainerConfig((1,), {1, 2}, frozenset({1, 2}), ((1,), 2))
    assert _stable_config_repr(container_config) == repr(container_config)
    assert _stable_config_repr(ContainerConfig((), set(), frozenset(), ())) == repr(
        ContainerConfig((), set(), frozenset(), ())
    )
    assert _stable_config_repr((1,)) == "(1)"
    assert _stable_config_repr({1, 2}) == "set({1, 2})"
    # A repr=False field is still rendered, with the same spelling, even though repr hides it.
    assert _stable_config_repr(ReprHiddenContainerConfig((1,))) == "ReprHiddenContainerConfig(marks=(1,))"
    # Set and frozenset fields keep the generated repr, iteration order included (on CPython
    # {9, 1} iterates as [9, 1], not sorted), singleton tuples keep their comma, and a
    # namedtuple field keeps its generated repr, as the 0.1.0 dataclass repr keyed them.
    assert _stable_config_repr(AnyFieldConfig({9, 1})) == repr(AnyFieldConfig({9, 1}))
    assert _stable_config_repr(AnyFieldConfig(frozenset({9, 1}))) == repr(AnyFieldConfig(frozenset({9, 1})))
    assert _stable_config_repr(AnyFieldConfig((1,))) == repr(AnyFieldConfig((1,)))
    assert _stable_config_repr(AnyFieldConfig(Point(1))) == repr(AnyFieldConfig(Point(1)))
    # Outside a dataclass field the same values keep their 0.1.0 container rendering.
    assert _stable_config_repr(Point(1)) == f"{Point.__module__}.Point(1)"
    assert _stable_config_repr({9, 1}) == "set({1, 9})"
    # Exact date/datetime/Decimal values keep their 0.1.0 repr rendering, in a field too.
    assert _stable_config_repr(datetime.date(2024, 1, 1)) == "datetime.date(2024, 1, 1)"
    assert _stable_config_repr(datetime.datetime(2024, 1, 1, 2, 3)) == "datetime.datetime(2024, 1, 1, 2, 3)"
    assert _stable_config_repr(AnyFieldConfig(datetime.date(2024, 1, 1))) == repr(
        AnyFieldConfig(datetime.date(2024, 1, 1))
    )
    assert _stable_config_repr(decimal.Decimal("1.5")) == "Decimal('1.5')"
    assert _stable_config_repr(AnyFieldConfig(frozenset({1, 2}))) == repr(AnyFieldConfig(frozenset({1, 2})))
    # Enums mixing in str or bytes keep their 0.1.0 repr rendering too: the builtin
    # mixin's own staticmethod (str.maketrans) is not custom enum behaviour.
    assert _stable_config_repr(StrPrefixEnum.A) == repr(StrPrefixEnum.A)
    assert _stable_config_repr(BytesPrefixEnum.A) == repr(BytesPrefixEnum.A)
    assert _stable_config_repr(AnyFieldConfig(StrPrefixEnum.A)) == repr(AnyFieldConfig(StrPrefixEnum.A))
    # Exact re.Pattern and pathlib.Path values keep their 0.1.0 repr rendering, in a
    # field too (compared with repr itself, so the OS flavour of Path is not pinned).
    assert _stable_config_repr(re.compile("hello")) == "re.compile('hello')"
    assert _stable_config_repr(re.compile("hello", re.I)) == repr(re.compile("hello", re.I))
    assert _stable_config_repr(Path("a/b")) == repr(Path("a/b"))
    assert _stable_config_repr(AnyFieldConfig(Path("a/b"))) == repr(AnyFieldConfig(Path("a/b")))
    assert _stable_config_repr(AnyFieldConfig(re.compile("hello"))) == repr(AnyFieldConfig(re.compile("hello")))
    # A primitive subclass instance is identified by its class as well as its value:
    # its 0.1.0 plain-value rendering shared a key with plain values and with other
    # subclasses whose methods (here upper()) clean differently.
    assert _stable_config_repr(ShoutStr("x")) == f"{ShoutStr.__module__}.ShoutStr('x')"
    assert _stable_config_repr("x") == "'x'"


def test_preprocess_csv_distinguishes_configuration_hidden_by_repr(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    # A field declared repr=False is still configuration, also in a slotted dataclass and when
    # the dataclass itself is captured; a visible dataclass (the neighbouring case) keeps working.
    for config_a, config_b in (
        (ReprHiddenConfig("a:"), ReprHiddenConfig("b:")),
        (SlottedReprHiddenConfig("a:"), SlottedReprHiddenConfig("b:")),
        (ReprVisibleConfig("a:"), ReprVisibleConfig("b:")),
    ):
        out_a, texts_a = run(ConfiguredCleaner(config_a))
        out_b, texts_b = run(ConfiguredCleaner(config_b))
        assert texts_a == ["a:hello"] and texts_b == ["b:hello"]
        assert out_a != out_b and os.path.exists(out_a)
        # The same configuration in a fresh instance is an ordinary cache hit.
        assert run(ConfiguredCleaner(config_b))[0] == out_b

    def make_captured(config):
        def clean(text):
            return config.prefix + text

        return clean

    out_a, texts_a = run(make_captured(ReprHiddenConfig("a:")))
    out_b, texts_b = run(make_captured(ReprHiddenConfig("b:")))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_captured(ReprHiddenConfig("b:")))[0] == out_b

    # An object of a factory-defined class (HiddenRepr is defined in this test) is
    # uncacheable, __dict__ state and custom __repr__ alike: it is rebuilt afresh with
    # correct output every time and never reuses another configuration's file.
    class HiddenRepr:
        def __init__(self, prefix):
            self.prefix = prefix

        def __repr__(self):
            return "HiddenRepr()"

    out_a, texts_a = run(make_captured(HiddenRepr("a:")))
    out_b, texts_b = run(make_captured(HiddenRepr("b:")))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_captured(HiddenRepr("b:")))[0] != out_b
    assert run(make_captured(HiddenRepr("b:")))[1] == ["b:hello"]
    assert _stable_config_repr(HiddenRepr("a:")) is None
    assert _func_signature(make_captured(HiddenRepr("a:")))[1:] == (None, None)

    def make_mapped(fn):
        def clean(text):
            return fn(text)

        return clean

    out_a, texts_a = run(make_mapped(PrefixCleaner("a:")))
    out_b, texts_b = run(make_mapped(PrefixCleaner("b:")))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_mapped(PrefixCleaner("b:")))[0] == out_b

    # A callable instance of a factory-defined class is uncacheable: its __call__ may
    # close over the factory, and that behaviour is not identified piecemeal.
    def make_factory_instance(prefix):
        class FactoryCleaner:
            def __call__(self, text):
                return prefix + text

        return FactoryCleaner()

    out_a, texts_a = run(make_mapped(make_factory_instance("a:")))
    out_b, texts_b = run(make_mapped(make_factory_instance("b:")))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_mapped(make_factory_instance("b:")))[0] != out_b
    assert _stable_config_repr(make_factory_instance("a:")) is None
    assert _func_signature(make_mapped(make_factory_instance("a:")))[1:] == (None, None)

    # A value with no readable state is not identified by a harmless-looking repr either.
    assert _stable_config_repr(object()) is None
    assert _stable_config_repr(PrefixEnum.A) == "<PrefixEnum.A: 'a:'>"


def test_preprocess_csv_distinguishes_partial_targets_recursively(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_cleaner(prefix):
        def clean(text):
            return prefix + text

        return clean

    for cleaner_a, cleaner_b in (
        (functools.partial(make_cleaner("a:")), functools.partial(make_cleaner("b:"))),
        (functools.partial(SlottedPrefixer("a:").clean), functools.partial(SlottedPrefixer("b:").clean)),
        (functools.partial(PrefixCleaner("a:")), functools.partial(PrefixCleaner("b:"))),
        (functools.partial(functools.partial(make_cleaner("a:"))), functools.partial(functools.partial(make_cleaner("b:")))),
    ):
        out_a, texts_a = run(cleaner_a)
        out_b, texts_b = run(cleaner_b)
        assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b

    # A partial of a bound built-in method carries its owner's value, cache hits included.
    out_a, texts_a = run(functools.partial({"hello": "a:hello"}.get))
    out_b, texts_b = run(functools.partial({"hello": "b:hello"}.get))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(functools.partial({"hello": "b:hello"}.get))[0] == out_b


def test_preprocess_csv_distinguishes_captured_function_configuration(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_mapped(fn):
        def clean(text):
            return fn(text)

        return clean

    def make_prefix(prefix):
        return lambda text: prefix + text

    def make_defaulted(prefix):
        def clean(text, prefix=prefix):
            return prefix + text

        return clean

    def make_kwdefaulted(prefix):
        def clean(text, *, prefix=prefix):
            return prefix + text

        return clean

    for captured_a, captured_b in (
        (make_prefix("a:"), make_prefix("b:")),
        (make_defaulted("a:"), make_defaulted("b:")),
        (make_kwdefaulted("a:"), make_kwdefaulted("b:")),
        (functools.partial(make_prefix("a:")), functools.partial(make_prefix("b:"))),
        (SlottedPrefixer("a:").clean, SlottedPrefixer("b:").clean),
    ):
        out_a, texts_a = run(make_mapped(captured_a))
        out_b, texts_b = run(make_mapped(captured_b))
        assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
        # The same captured configuration again is a cache hit.
        assert run(make_mapped(captured_b))[0] == out_b

    # Neighbouring case that already worked: captured lambdas differing only in code.
    out_lower, texts_lower = run(make_mapped(lambda text: text.lower()))
    out_upper, texts_upper = run(make_mapped(lambda text: text.upper()))
    assert texts_lower == ["hello"] and texts_upper == ["HELLO"] and out_lower != out_upper

    # A cleaner capturing itself cannot be identified (its configuration rendering is cyclic):
    # it is cleaned afresh into its own file each time, never an exception from the cache code.
    def make_self_capturing():
        box = {}

        def clean(text):
            return ("s:" + text) if box.get("fn") is clean else text

        box["fn"] = clean
        return clean

    first, texts_first = run(make_self_capturing())
    second, texts_second = run(make_self_capturing())
    assert first != second and texts_first == texts_second == ["s:hello"]

    # Mutually referencing captured objects are likewise unidentifiable, with correct output.
    class Node:
        def __init__(self, prefix):
            self.prefix = prefix
            self.other = None

    def make_mutual(prefix):
        node, other = Node(prefix), Node("other:")
        node.other, other.other = other, node

        def clean(text):
            return node.prefix + text

        return clean

    first, texts_first = run(make_mutual("a:"))
    second, texts_second = run(make_mutual("a:"))
    assert first != second and texts_first == texts_second == ["a:hello"]

    # An empty closure cell and nesting past the depth limit are unidentifiable values, not errors.
    def make_empty_cell():
        value = "a:"

        def clean(text):
            return value + text

        def clear():
            nonlocal value
            del value

        clear()
        return clean

    assert _stable_config_repr(make_empty_cell()) is None
    assert _func_signature(make_empty_cell())[1:] == (None, None)
    deep = "a:"
    for _ in range(20):
        deep = [deep]
    assert _stable_config_repr(deep) is None
    cyclic = []
    cyclic.append(cyclic)
    assert _stable_config_repr(cyclic) is None


def test_preprocess_csv_distinguishes_defaultdict_factories(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_by_factory(factory):
        table = defaultdict(factory)

        def clean(text):
            return table.default_factory.__name__ + ":" + text

        return clean

    out_list, texts_list = run(make_by_factory(list))
    out_set, texts_set = run(make_by_factory(set))
    assert texts_list == ["list:hello"] and texts_set == ["set:hello"] and out_list != out_set
    assert run(make_by_factory(list))[0] == out_list

    # A factory that is itself a closure distinguishes by what it captures.
    def make_lambda_factory(prefix):
        table = defaultdict(lambda: [prefix])

        def clean(text):
            return table["missing"][0] + text

        return clean

    out_a, texts_a = run(make_lambda_factory("a:"))
    out_b, texts_b = run(make_lambda_factory("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_lambda_factory("b:"))[0] == out_b

    assert _stable_config_repr(defaultdict(list)) == (
        "collections.defaultdict(default_factory=<class builtins.list>){}"
    )
    assert _stable_config_repr(defaultdict(set)) == (
        "collections.defaultdict(default_factory=<class builtins.set>){}"
    )


def test_preprocess_csv_distinguishes_factory_defined_classes(tmp_path):
    # Factory-defined classes are uncacheable: every case below cleans afresh into its own
    # file with correct output, and no two configurations (nor a configuration repeated)
    # ever share a cached file. Only the module-level neighbour at the end still caches.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    # A callable instance of a factory-defined class, used directly: its __call__ closes over
    # the prefix and the instance itself stores nothing.
    def make_instance(prefix):
        class FactoryCleaner:
            def __call__(self, text):
                return prefix + text

        return FactoryCleaner()

    out_a, texts_a = run(make_instance("a:"))
    out_b, texts_b = run(make_instance("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_instance("b:"))[0] != out_b
    assert _stable_config_repr(make_instance("a:")) is None
    assert _stable_config_repr(type(make_instance("a:"))) is None
    assert _func_signature(make_instance("a:"))[1:] == (None, None)

    # A bound method whose owner reads a class attribute set from the factory variable.
    def make_bound(prefix):
        class ClassAttrCleaner:
            prefix_attr = prefix

            def clean(self, text):
                return self.prefix_attr + text

        return ClassAttrCleaner().clean

    out_a, texts_a = run(make_bound("a:"))
    out_b, texts_b = run(make_bound("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_bound("b:"))[0] != out_b
    assert _stable_config_repr(make_bound("a:")) is None
    assert _func_signature(make_bound("a:"))[1:] == (None, None)

    # The factory-defined class itself, captured by a wrapper cleaner.
    def make_class(prefix):
        class FactoryConfig:
            @classmethod
            def clean(cls, text):
                return prefix + text

        return FactoryConfig

    def make_class_wrapper(prefix):
        config = make_class(prefix)

        def clean(text):
            return config.clean(text)

        return clean

    out_a, texts_a = run(make_class_wrapper("a:"))
    out_b, texts_b = run(make_class_wrapper("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_class_wrapper("b:"))[0] != out_b
    assert _stable_config_repr(make_class("a:")) is None
    assert _stable_config_repr(make_class("a:").clean) is None
    assert _func_signature(make_class_wrapper("a:"))[1:] == (None, None)

    # A factory-defined dataclass whose methods close over the prefix, used directly.
    def make_dataclass(prefix):
        @dataclasses.dataclass
        class FactoryDataclass:
            name: str = "x"

            def __call__(self, text):
                return prefix + self.name + text

        return FactoryDataclass()

    out_a, texts_a = run(make_dataclass("a:"))
    out_b, texts_b = run(make_dataclass("b:"))
    assert texts_a == ["a:xhello"] and texts_b == ["b:xhello"] and out_a != out_b
    assert run(make_dataclass("b:"))[0] != out_b
    assert _stable_config_repr(make_dataclass("a:")) is None
    assert _func_signature(make_dataclass("a:"))[1:] == (None, None)

    # Neighbouring case: a module-level dataclass with a custom method keeps working and caching.
    def make_method_wrapper(prefix):
        config = MethodConfig(prefix)

        def clean(text):
            return config.get() + text

        return clean

    out_a, texts_a = run(make_method_wrapper("a:"))
    out_b, texts_b = run(make_method_wrapper("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_method_wrapper("b:"))[0] == out_b


def test_function_attributes_are_part_of_the_configuration(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    attribute_cleaner.prefix = "a:"
    try:
        out_a, texts_a = run(attribute_cleaner)
        attribute_cleaner.prefix = "b:"
        out_b, texts_b = run(attribute_cleaner)
        assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
        assert run(attribute_cleaner)[0] == out_b
        attribute_cleaner.prefix = "a:"
        assert run(attribute_cleaner)[0] == out_a

        def make_mapped(fn):
            def clean(text):
                return fn(text)

            return clean

        out_cap_a, _ = run(make_mapped(attribute_cleaner))
        attribute_cleaner.prefix = "b:"
        out_cap_b, texts_cap_b = run(make_mapped(attribute_cleaner))
        assert texts_cap_b == ["b:hello"] and out_cap_b != out_cap_a
    finally:
        attribute_cleaner.prefix = "a:"


def test_hidden_subclass_and_native_state_is_unidentifiable():
    class SlotList(list):
        __slots__ = ("extra",)

    class SlotDict(dict):
        __slots__ = ("extra",)

    class SlotSet(set):
        __slots__ = ("extra",)

    class SlotDefaultDict(defaultdict):
        __slots__ = ("extra",)

    def with_extra(obj, extra):
        obj.extra = extra
        return obj

    for value_a, value_b in (
        (with_extra(SlotList(["x"]), "a"), with_extra(SlotList(["x"]), "b")),
        (with_extra(SlotDict({"x": 1}), "a"), with_extra(SlotDict({"x": 1}), "b")),
        (with_extra(SlotSet([1]), "a"), with_extra(SlotSet([1]), "b")),
        (with_extra(SlotDefaultDict(list, {"x": 1}), "a"), with_extra(SlotDefaultDict(list, {"x": 1}), "b")),
    ):
        assert _stable_config_repr(value_a) is None and _stable_config_repr(value_b) is None

    class ExtraStr(str):
        pass

    class ExtraInt(int):
        pass

    assert _stable_config_repr(with_extra(ExtraStr("x"), "a")) is None
    assert _stable_config_repr(with_extra(ExtraInt(1), "a")) is None
    # A factory-defined primitive subclass instance is uncacheable even with no extra
    # state: its class may clean through attributes or methods its plain value hides.
    assert _stable_config_repr(ExtraStr("x")) is None
    assert _stable_config_repr(ExtraInt(1)) is None

    class MyPartial(functools.partial):
        pass

    assert _stable_config_repr(MyPartial(prefix_cleaner, prefix="a:")) is None
    assert _func_signature(MyPartial(prefix_cleaner, prefix="a:"))[1:] == (None, None)

    # Native state behind an empty __dict__ (a StringIO buffer, a tensor's data) and a native
    # callable instance's hidden argument (itemgetter) cannot be identified by type and dict.
    assert _stable_config_repr(io.StringIO("a")) is None
    assert _stable_config_repr(io.StringIO("b")) is None
    assert _func_signature(io.StringIO("a").getvalue)[1:] == (None, None)
    assert _stable_config_repr(torch.tensor([1])) is None
    assert _stable_config_repr(torch.tensor([2])) is None
    assert _func_signature(operator.itemgetter("a"))[1:] == (None, None)

    def make_enum(suffix):
        class FactoryEnum(enum.Enum):
            A = "a:"

            def get(self):
                return suffix + self.value

        return FactoryEnum.A

    assert _stable_config_repr(make_enum("1")) is None
    assert _stable_config_repr(ExtraAttrEnum.A) is None

    # Neighbouring cases that stay identifiable: a plain attribute bag and a slotted dataclass.
    assert _stable_config_repr(types.SimpleNamespace(x="a")) != _stable_config_repr(types.SimpleNamespace(x="b"))
    assert _stable_config_repr(SlottedReprHiddenConfig("a:")) != _stable_config_repr(SlottedReprHiddenConfig("b:"))


def test_deeply_nested_code_constants_are_unidentifiable():
    def clean(text):
        return text

    deep = "a:"
    for _ in range(5000):
        deep = (deep,)
    nested = types.FunctionType(clean.__code__.replace(co_consts=(deep,)), {}, "clean")
    nested.__qualname__ = "make.<locals>.clean"
    nested.__module__ = __name__
    assert _stable_config_repr(nested) is None
    assert _func_signature(nested)[1:] == (None, None)


def test_deeply_nested_function_code_is_unidentifiable():
    # Each nesting level re-escapes the child fingerprint, so without the shared nesting
    # budget the key of a bound method wrapping nested lambdas grows exponentially and is
    # computed even for force_rebuild. Past the budget it is unidentifiable (None) instead.
    def clean(text):
        return text

    def wrap(depth):
        code = clean.__code__
        for _ in range(depth):
            code = code.replace(co_consts=(code,))
        wrapped = types.FunctionType(code, {}, "clean")
        wrapped.__qualname__ = "make.<locals>.clean"
        wrapped.__module__ = __name__
        return wrapped

    assert _stable_config_repr(wrap(12)) is None
    assert _func_signature(wrap(12))[1:] == (None, None)
    # A shallow nesting stays identifiable, with its former fingerprint.
    assert _stable_config_repr(wrap(2)) is not None
    assert _func_signature(wrap(2))[1] is not None


def test_unidentifiable_code_constants_do_not_share_a_cache_key(tmp_path):
    # Two generated cleaners with identical bytecode except for a datetime.date constant:
    # the date keeps its 0.1.0 repr rendering, so the same date reuses its cached csv and
    # a different date gets a different one. An opaque object constant (below) is None.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def make_cleaner(first):
        # Generate the cleaner the comment describes: identical bytecode for
        # str(constant) + text, with the date itself as the code constant.
        def template(text):
            return str(2024) + text

        day = 1 if first else 2
        consts = tuple(
            datetime.date(2024, 1, day) if const == 2024 else const for const in template.__code__.co_consts
        )
        clean = types.FunctionType(template.__code__.replace(co_consts=consts), {}, "clean")
        clean.__qualname__ = "make_cleaner.<locals>.clean"
        clean.__module__ = __name__
        return clean

    first = preprocess_csv(src, make_cleaner(True), text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(first)["text"].tolist() == ["2024-01-01hello"]
    second = preprocess_csv(src, make_cleaner(False), text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(second)["text"].tolist() == ["2024-01-02hello"] and second != first
    # The same date again is an ordinary cache hit, for both dates.
    assert preprocess_csv(src, make_cleaner(True), text_col=0, ncore=1, cache_dir=cache_dir) == first
    assert preprocess_csv(src, make_cleaner(False), text_col=0, ncore=1, cache_dir=cache_dir) == second
    assert _func_signature(make_cleaner(True))[1] is not None
    assert _func_signature(make_cleaner(True)) != _func_signature(make_cleaner(False))

    # Neighbouring cases: identifiable literal constants keep their fingerprint and stay
    # distinct, while an opaque object constant is unidentifiable (None) rather than a
    # shared placeholder two different constants could collapse into.
    def clean_base(text):
        return text

    def with_const(const):
        fn = types.FunctionType(clean_base.__code__.replace(co_consts=(const,)), {}, "clean")
        fn.__qualname__ = "make.<locals>.clean"
        fn.__module__ = __name__
        return fn

    assert _stable_config_repr(with_const(datetime.date(2024, 1, 1))) is not None
    assert _stable_config_repr(with_const(datetime.date(2024, 1, 1))) == _stable_config_repr(
        with_const(datetime.date(2024, 1, 1))
    )
    assert _stable_config_repr(with_const(datetime.date(2024, 1, 1))) != _stable_config_repr(
        with_const(datetime.date(2024, 1, 2))
    )
    assert _stable_config_repr(with_const("2024-01-01")) != _stable_config_repr(with_const("2024-01-02"))
    assert _stable_config_repr(with_const(object())) is None
    assert _func_signature(with_const(object()))[1:] == (None, None)


def test_class_bound_builtin_method_identifies_its_class(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_fromkeys(prefix):
        class Lookup(dict):
            pass

        Lookup.prefix = prefix
        return Lookup.fromkeys

    def make_cleaner(prefix):
        fromkeys = make_fromkeys(prefix)

        def clean(text):
            return fromkeys.__self__.prefix + text

        return clean

    # The cleaner captures only the bound built-in, not the class: a factory-defined
    # class receiver is unidentifiable, so both configurations are rebuilt afresh with
    # correct output and never reuse a cached file.
    out_a, texts_a = run(make_cleaner("a:"))
    out_b, texts_b = run(make_cleaner("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_cleaner("b:"))[0] != out_b
    assert run(make_cleaner("b:"))[1] == ["b:hello"]
    assert _stable_config_repr(make_fromkeys("a:")) is None
    assert _stable_config_repr(make_fromkeys("b:")) is None
    assert _func_signature(make_fromkeys("a:"))[1:] == (None, None)
    assert _func_signature(make_cleaner("a:"))[1:] == (None, None)
    # An ordinary class receiver remains stable and cacheable, under its plain name.
    assert _stable_config_repr(dict.fromkeys) == "<function builtins.dict.fromkeys>"
    assert _callable_config_parts(dict.fromkeys) == ([], True)

    # The same class-receiver case for a factory-defined Python classmethod captured
    # without its class: likewise uncacheable.
    def make_bound_method(prefix):
        class FactoryCleaner:
            prefix_attr = prefix

            @classmethod
            def clean(cls, text):
                return cls.prefix_attr + text

        return FactoryCleaner.clean

    out_a, texts_a = run(make_bound_method("a:"))
    out_b, texts_b = run(make_bound_method("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_bound_method("b:"))[0] != out_b
    assert _stable_config_repr(make_bound_method("a:")) is None
    assert _func_signature(make_bound_method("a:"))[1:] == (None, None)


def test_factory_class_assigned_module_functions_do_not_share_a_cache_key(tmp_path):
    # Round-3 regression: a factory assigns a module-level function as a staticmethod on
    # its class, and the cleaner reaches it through a captured class-bound built-in
    # (fromkeys.__self__.render). The factory receiver is unidentifiable, so assigning
    # upper_cleaner and then lower_cleaner can never share the first cached csv.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_lookup(render_fn):
        class Lookup(dict):
            pass

        Lookup.render = staticmethod(render_fn)
        return Lookup

    def make_cleaner(render_fn):
        fromkeys = make_lookup(render_fn).fromkeys

        def clean(text):
            return fromkeys.__self__.render(text)

        return clean

    out_upper, texts_upper = run(make_cleaner(upper_cleaner))
    out_lower, texts_lower = run(make_cleaner(lower_cleaner))
    assert texts_upper == ["HELLO"] and texts_lower == ["hello"] and out_lower != out_upper
    # Uncacheable through every path a cleaner can carry it: directly, captured in a
    # closure, in a partial, in a dataclass field and as an instance attribute.
    out_again, texts_again = run(make_cleaner(lower_cleaner))
    assert texts_again == ["hello"] and out_again != out_lower
    assert _stable_config_repr(make_lookup(upper_cleaner)) is None
    assert _stable_config_repr(make_lookup(upper_cleaner).fromkeys) is None
    assert _stable_config_repr(make_lookup(lower_cleaner).fromkeys) is None
    assert _stable_config_repr(functools.partial(make_lookup(upper_cleaner).fromkeys)) is None
    assert _stable_config_repr(AnyFieldConfig(make_lookup(upper_cleaner).fromkeys)) is None
    assert _stable_config_repr(types.SimpleNamespace(fn=make_lookup(upper_cleaner).fromkeys)) is None
    assert _func_signature(make_cleaner(upper_cleaner))[1:] == (None, None)
    assert _func_signature(make_lookup(upper_cleaner).fromkeys)[1:] == (None, None)


def test_factory_class_static_and_class_method_kinds_do_not_share_a_cache_key(tmp_path):
    # Round-3 regression: one factory installs the same local render as a staticmethod
    # or as a classmethod. Called through the factory class they differ by the class
    # argument, so they must never share a key: both receivers are uncacheable.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_lookup(kind):
        class Lookup(dict):
            pass

        def render(*args):
            return ("class:" if len(args) > 1 else "static:") + args[-1]

        Lookup.render = staticmethod(render) if kind == "static" else classmethod(render)
        return Lookup

    def make_cleaner(kind):
        fromkeys = make_lookup(kind).fromkeys

        def clean(text):
            return fromkeys.__self__.render(text)

        return clean

    out_static, texts_static = run(make_cleaner("static"))
    out_class, texts_class = run(make_cleaner("classmethod"))
    assert texts_static == ["static:hello"] and texts_class == ["class:hello"]
    assert out_class != out_static
    out_again, texts_again = run(make_cleaner("classmethod"))
    assert texts_again == ["class:hello"] and out_again != out_class
    # The descriptors themselves and both bound receivers are unidentifiable.
    assert _stable_config_repr(make_lookup("static").__dict__["render"]) is None
    assert _stable_config_repr(make_lookup("classmethod").__dict__["render"]) is None
    assert _stable_config_repr(make_lookup("static").fromkeys) is None
    assert _stable_config_repr(make_lookup("classmethod").fromkeys) is None
    assert _stable_config_repr(make_lookup("classmethod").render) is None
    assert _func_signature(make_cleaner("static"))[1:] == (None, None)
    assert _func_signature(make_cleaner("classmethod"))[1:] == (None, None)


def test_inherited_classmethod_receiver_is_part_of_the_cache_key(tmp_path):
    # A Python classmethod inherited from a module-level base is bound to the subclass:
    # cls.mode and cls.helper() are the subclass's, so SubModeCleaner.render and
    # SubHelperCleaner.via_helper must not share ModeCleaner.render / via_helper's key,
    # whether passed directly or captured. The defining class keeps its plain key.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    assert _callable_config_parts(ModeCleaner.render) == ([], True)
    assert _callable_config_parts(ModeCleaner.via_helper) == ([], True)
    assert _func_signature(SubModeCleaner.render) != _func_signature(ModeCleaner.render)
    assert _func_signature(SubHelperCleaner.via_helper) != _func_signature(ModeCleaner.via_helper)
    assert _stable_config_repr(SubModeCleaner.render) != _stable_config_repr(ModeCleaner.render)

    out_base, texts_base = run(ModeCleaner.render)
    out_sub, texts_sub = run(SubModeCleaner.render)
    assert texts_base == ["base:hello"] and texts_sub == ["sub:hello"] and out_sub != out_base
    assert run(SubModeCleaner.render)[0] == out_sub
    out_sub_helper, texts_sub_helper = run(SubHelperCleaner.via_helper)
    assert texts_sub_helper == ["sub-helper:hello"] and out_sub_helper not in (out_base, out_sub)

    def make_captured(method):
        def clean(text):
            return method(text)

        return clean

    out_cap_base, _ = run(make_captured(ModeCleaner.render))
    out_cap_sub, texts_cap_sub = run(make_captured(SubModeCleaner.render))
    assert texts_base == ["base:hello"] and texts_cap_sub == ["sub:hello"]
    assert out_cap_sub != out_base and out_cap_sub != out_cap_base
    assert run(make_captured(SubModeCleaner.render))[0] == out_cap_sub


def test_primitive_subclass_cleaners_do_not_share_a_plain_value_cache_key(tmp_path):
    # A cleaner calling upper() on a captured ShoutStr cleans differently from the same
    # plain str value, so the subclass identity is part of the key and both still cache.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def make_cleaner(prefix):
        def clean(text):
            return prefix.upper() + text

        return clean

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    out_plain, texts_plain = run(make_cleaner("a:"))
    out_shout, texts_shout = run(make_cleaner(ShoutStr("a:")))
    assert texts_plain == ["A:hello"] and texts_shout == ["!A:hello"] and out_shout != out_plain
    assert run(make_cleaner("a:"))[0] == out_plain
    assert run(make_cleaner(ShoutStr("a:")))[0] == out_shout


def test_exact_pattern_and_path_cleaners_keep_their_repr_cache_key(tmp_path):
    # A captured compiled pattern (or Path) keeps its repr key: different patterns get
    # different files and the same pattern again is an ordinary cache hit.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def make_cleaner(pattern):
        def clean(text):
            return pattern.sub("x", text)

        return clean

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    out_a, texts_a = run(make_cleaner(re.compile("l+")))
    out_b, texts_b = run(make_cleaner(re.compile("h")))
    assert texts_a == ["hexo"] and texts_b == ["xello"] and out_b != out_a
    assert run(make_cleaner(re.compile("l+")))[0] == out_a


def test_unreachable_functions_and_modules_do_not_share_a_cache_key(tmp_path):
    # Functions and modules that are not reachable from their module under their name
    # (exec/eval products, a qualname reassigned after creation, a module object built
    # by hand) are not identified by that name: they are rebuilt afresh, correctly.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_exec(kind):
        namespace = {}
        body = "text.upper()" if kind == "upper" else "text.lower()"
        exec(f"def exec_only_cleaner(text):\n    return {body}\n", {"__name__": __name__}, namespace)
        return namespace["exec_only_cleaner"]

    assert _stable_config_repr(make_exec("upper")) is None
    assert _func_signature(make_exec("upper"))[1:] == (None, None)
    out_upper, texts_upper = run(make_exec("upper"))
    out_lower, texts_lower = run(make_exec("lower"))
    assert texts_upper == ["HELLO"] and texts_lower == ["hello"] and out_lower != out_upper
    assert run(make_exec("lower"))[0] != out_lower

    def make_eval(prefix):
        return eval(
            "lambda text: prefix + text",
            {"__name__": __name__, "prefix": prefix},
            {},
        )

    assert _stable_config_repr(make_eval("a:")) is None
    assert _func_signature(make_eval("a:"))[1:] == (None, None)
    out_eval_a, texts_eval_a = run(make_eval("a:"))
    out_eval_b, texts_eval_b = run(make_eval("b:"))
    assert texts_eval_a == ["a:hello"] and texts_eval_b == ["b:hello"] and out_eval_b != out_eval_a

    def make_spoofed(kind):
        def clean(text):
            return text.upper() if kind == "upper" else text.lower()

        clean.__qualname__ = "spoofed_only_cleaner"
        clean.__name__ = "spoofed_only_cleaner"
        return clean

    assert _stable_config_repr(make_spoofed("upper")) is None
    assert _func_signature(make_spoofed("upper"))[1:] == (None, None)
    assert _func_signature(make_spoofed("lower"))[1:] == (None, None)

    def make_fake_module(prefix):
        module = types.ModuleType("fake_helpers_only")
        module.prefix = prefix
        return module

    def make_module_cleaner(module):
        def clean(text):
            return module.prefix + text

        return clean

    assert _stable_config_repr(make_fake_module("a:")) is None
    assert _stable_config_repr(json) == "<module json>"
    out_fake_a, texts_fake_a = run(make_module_cleaner(make_fake_module("a:")))
    out_fake_b, texts_fake_b = run(make_module_cleaner(make_fake_module("b:")))
    assert texts_fake_a == ["a:hello"] and texts_fake_b == ["b:hello"] and out_fake_b != out_fake_a
    assert run(make_module_cleaner(make_fake_module("b:")))[0] != out_fake_b


def test_decorated_module_level_cleaner_still_caches(tmp_path):
    # A module-level cleaner wrapped by a decorator is still reachable from its module
    # (through the wrapper stored under its name), so it keeps caching as before: the
    # wrapper and the original it closes over are identified, not rejected.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"
    assert _callable_config_parts(decorated_upper_cleaner)[1] is True
    assert _stable_config_repr(decorated_upper_cleaner) is not None
    out = preprocess_csv(src, decorated_upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(out)["text"].tolist() == ["HELLO"]
    assert preprocess_csv(src, decorated_upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir) == out


def test_spoofed_builtins_class_is_unidentifiable():
    # A class built by type() claiming __module__ == "builtins" is not an interpreter
    # singleton: only the known type objects from the types module are trusted there.
    def make_spoofed(tag):
        return type("SpoofedStr", (str,), {"__module__": "builtins", "tag": tag})

    assert _stable_config_repr(make_spoofed(1)) is None
    assert _stable_config_repr(make_spoofed(1)("x")) is None
    assert _stable_config_repr(type(str.upper)) == "<class builtins.method_descriptor>"
    assert _stable_config_repr(type(len)) == "<class builtins.builtin_function_or_method>"
    assert _stable_config_repr(type(None)) == "<class builtins.NoneType>"


def test_repr_spelling_stays_inside_dataclass_fields():
    # The repr spelling (singleton-tuple comma, plain set spelling) applies to a dataclass
    # field value and to exact containers nested in it. It must not leak through the synthetic
    # wrappers of callables and objects stored in a field (a closure/defaults tuple, partial
    # args, an instance __dict__), nor into subclass containers, whose rendering never was
    # the generated repr: those keep the spelling they had before, so their keys do not move.
    # A namedtuple field is the exception: its generated repr was its whole 0.1.0 rendering,
    # so the field keeps that spelling instead of the typed container rendering.
    def make_cleaner(prefix):
        def clean(text):
            return prefix + text

        return clean

    closure_text = _stable_config_repr(AnyFieldConfig(make_cleaner("a:")))
    assert "closure=('a:')" in closure_text and "closure=('a:',)" not in closure_text
    partial_text = _stable_config_repr(AnyFieldConfig(functools.partial(prefix_cleaner, (1,))))
    assert "args=((1))" in partial_text
    instance_text = _stable_config_repr(AnyFieldConfig(PrefixCleaner((1,))))
    assert "dict={'prefix': (1)}" in instance_text
    namespace_text = _stable_config_repr(AnyFieldConfig(types.SimpleNamespace(x=(1,))))
    assert "dict={'x': (1)}" in namespace_text
    assert _stable_config_repr(AnyFieldConfig(Point(1))) == repr(AnyFieldConfig(Point(1)))
    assert _stable_config_repr(AnyFieldConfig(Point(1))) == "AnyFieldConfig(value=Point(x=1))"
    assert _stable_config_repr(AnyFieldConfig(TupleSubclass((1,)))) == (
        f"AnyFieldConfig(value={TupleSubclass.__module__}.TupleSubclass(1))"
    )
    assert _stable_config_repr(AnyFieldConfig(ListSubclass([(1,)]))) == (
        f"AnyFieldConfig(value={ListSubclass.__module__}.ListSubclass[(1)])"
    )
    extra_config = AnyFieldConfig("x")
    extra_config.extra = (1,)
    assert _stable_config_repr(extra_config) == "AnyFieldConfig(value='x', extra 'extra'=(1))"
    # The field value itself still keeps the generated repr spelling.
    assert _stable_config_repr(AnyFieldConfig({(1,), 2})) == repr(AnyFieldConfig({(1,), 2}))


def test_type_created_factory_classes_are_distinguished(tmp_path):
    # A class built with type() inside a factory has a plain qualname (no "<locals>"), so the
    # "<" test alone does not see it as factory-defined: it is not reachable from its module
    # under that qualname, and every case below is uncacheable -- correct output, its own
    # file every time, never a shared key -- whether reached through a captured bound
    # built-in, a bound classmethod, a callable instance, or captured directly.
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"

    def run(cleaner):
        out = preprocess_csv(src, cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
        return out, pd.read_csv(out)["text"].tolist()

    def make_lookup_cleaner(prefix):
        lookup = type("Lookup", (dict,), {"prefix": prefix})
        fromkeys = lookup.fromkeys

        def clean(text):
            return fromkeys.__self__.prefix + text

        return clean

    out_a, texts_a = run(make_lookup_cleaner("a:"))
    out_b, texts_b = run(make_lookup_cleaner("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_lookup_cleaner("b:"))[0] != out_b
    assert _func_signature(make_lookup_cleaner("a:"))[1:] == (None, None)
    assert _stable_config_repr(type("Lookup", (dict,), {"prefix": "a:"}).fromkeys) is None

    def make_bound_method(prefix):
        def clean(cls, text):
            return cls.prefix_attr + text

        factory_cleaner = type(
            "FactoryCleaner", (), {"prefix_attr": prefix, "clean": classmethod(clean)}
        )
        return factory_cleaner.clean

    out_a, texts_a = run(make_bound_method("a:"))
    out_b, texts_b = run(make_bound_method("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_bound_method("b:"))[0] != out_b
    assert _func_signature(make_bound_method("a:"))[1:] == (None, None)
    assert _stable_config_repr(make_bound_method("a:")) is None

    def make_instance(prefix):
        def call(self, text):
            return self.prefix_attr + text

        cleaner_type = type("Cleaner", (), {"prefix_attr": prefix, "__call__": call})
        return cleaner_type()

    out_a, texts_a = run(make_instance("a:"))
    out_b, texts_b = run(make_instance("b:"))
    assert texts_a == ["a:hello"] and texts_b == ["b:hello"] and out_a != out_b
    assert run(make_instance("b:"))[0] != out_b
    assert _func_signature(make_instance("a:"))[1:] == (None, None)
    assert _stable_config_repr(make_instance("a:")) is None

    def make_namedtuple_cleaner(fields):
        point = namedtuple("Point", fields)

        def clean(text):
            return ",".join(point._fields) + ":" + text

        return clean

    out_a, texts_a = run(make_namedtuple_cleaner(["x"]))
    out_b, texts_b = run(make_namedtuple_cleaner(["y"]))
    assert texts_a == ["x:hello"] and texts_b == ["y:hello"] and out_a != out_b
    assert run(make_namedtuple_cleaner(["y"]))[0] != out_b
    assert _func_signature(make_namedtuple_cleaner(["x"]))[1:] == (None, None)
    assert _stable_config_repr(namedtuple("Point", ["x"])) is None


def test_preprocess_csv_stale_cleanup_respects_reading_arguments(tmp_path):
    cache_dir = tmp_path / "cache"

    # text_col is part of the cache key: cleaning the other column must not delete this copy.
    src = _write_csv(tmp_path / "pairs.csv", [["x", "y", 0]], header=["a", "b", "label"])
    out0 = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    out1 = preprocess_csv(src, upper_cleaner, text_col=1, ncore=1, cache_dir=cache_dir)
    assert out0 != out1 and os.path.exists(out0) and os.path.exists(out1)
    assert pd.read_csv(out0).values.tolist() == [["X", "y", 0]]
    assert pd.read_csv(out1).values.tolist() == [["x", "Y", 0]]

    # sep
    semi = tmp_path / "semi.csv"
    semi.write_text("text;label\nhello;0\n", encoding="utf8")
    out_semi = preprocess_csv(semi, upper_cleaner, text_col=0, sep=";", ncore=1, cache_dir=cache_dir)
    out_comma = preprocess_csv(semi, upper_cleaner, text_col=0, sep=",", ncore=1, cache_dir=cache_dir)
    assert out_semi != out_comma and os.path.exists(out_semi) and os.path.exists(out_comma)

    # header
    nohead = tmp_path / "nohead.csv"
    nohead.write_text("hello,0\n", encoding="utf8")
    out_nohead = preprocess_csv(nohead, upper_cleaner, text_col=0, header=None, ncore=1, cache_dir=cache_dir)
    nohead.write_text("hello,0\nbye,1\n", encoding="utf8")
    out_head = preprocess_csv(nohead, upper_cleaner, text_col=0, header=0, ncore=1, cache_dir=cache_dir)
    assert out_nohead != out_head and os.path.exists(out_nohead)

    # encoding
    enc = tmp_path / "enc.csv"
    enc.write_text("text,label\nhello,0\n", encoding="utf8")
    out_utf8 = preprocess_csv(enc, upper_cleaner, text_col=0, encoding="utf8", ncore=1, cache_dir=cache_dir)
    enc.write_text("text,label\nbye,0\n", encoding="utf8")
    out_latin = preprocess_csv(enc, upper_cleaner, text_col=0, encoding="latin-1", ncore=1, cache_dir=cache_dir)
    assert out_utf8 != out_latin and os.path.exists(out_utf8) and os.path.exists(out_latin)


def test_preprocess_csv_keeps_copies_whose_metadata_lacks_reading_arguments(tmp_path):
    src = _write_csv(tmp_path / "data" / "train.csv", [["hello", 0]], header=["text", "label"])
    cache_dir = tmp_path / "cache"
    first = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)

    # Simulate a metadata file written before the reading arguments were recorded in it.
    meta_path = Path(first + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    for key in ("text_col", "header", "sep", "encoding"):
        meta.pop(key, None)
    meta_path.write_text(json.dumps(meta), encoding="utf8")

    _write_csv(tmp_path / "data" / "train.csv", [["bye", 0]], header=["text", "label"])
    second = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert second != first and pd.read_csv(second)["text"].tolist() == ["BYE"]
    # Its arguments cannot be shown to be the same, so it is kept rather than deleted.
    assert os.path.exists(first) and meta_path.exists()

    # Neighbouring case: a copy whose metadata does record the same arguments is still dropped
    # when the source changes.
    _write_csv(tmp_path / "data" / "train.csv", [["again", 0]], header=["text", "label"])
    third = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert third != second and not os.path.exists(second) and os.path.exists(first)

    # A metadata file of the wrong shape entirely is kept too, and cannot fail the rebuild.
    fake_csv = cache_dir / "train.deadbeef.csv"
    fake_csv.write_text("x", encoding="utf8")
    Path(str(fake_csv) + ".json").write_text(json.dumps({"source": ["not", "a", "dict"]}), encoding="utf8")
    _write_csv(tmp_path / "data" / "train.csv", [["last", 0]], header=["text", "label"])
    fourth = preprocess_csv(src, upper_cleaner, text_col=0, ncore=1, cache_dir=cache_dir)
    assert pd.read_csv(fourth)["text"].tolist() == ["LAST"] and fake_csv.exists()


def test_partition_paths_with_preprocess_func(tmp_path):
    _write_csv(tmp_path / "IMDB" / "IMDB_train.csv", [["Good", 1]], header=["sentence", "label"])
    _write_csv(tmp_path / "IMDB" / "IMDB_test.csv", [["Bad", 0]], header=["sentence", "label"])
    ds = DSManager(DS.IMDB.value, cache_dir=tmp_path)

    train_csv, val_csv, test_csv = ds.get_partition_paths(upper_cleaner, preprocess_ncore=1)
    assert val_csv is None
    assert os.path.dirname(train_csv) == str(tmp_path / "preprocessed" / "IMDB")
    assert pd.read_csv(train_csv).values.tolist() == [["GOOD", 1]]
    assert pd.read_csv(test_csv).values.tolist() == [["BAD", 0]]

    assert ds.clear_cache() == [str(tmp_path / "preprocessed" / "IMDB")]
    assert not os.path.exists(train_csv) and os.path.exists(tmp_path / "IMDB" / "IMDB_train.csv")


def test_clear_cache_with_a_relative_cache_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    preprocessed = tmp_path / "cache" / "preprocessed" / "IMDB"
    _write_csv(preprocessed / "train.csv", [["Good", 1]], header=["sentence", "label"])
    _write_csv(tmp_path / "cache" / "IMDB" / "IMDB_train.csv", [["Good", 1]], header=["sentence", "label"])

    ds = DSManager(DS.IMDB.value, cache_dir="cache")
    assert ds.clear_cache(dry_run=True) == [str(preprocessed.resolve())]
    assert preprocessed.is_dir()
    assert ds.clear_cache() == [str(preprocessed.resolve())]
    assert not preprocessed.exists()
    assert (tmp_path / "cache" / "IMDB" / "IMDB_train.csv").is_file()

    assert ds.clear_cache(preprocessed_only=False) == [str((tmp_path / "cache" / "IMDB").resolve())]
    assert not (tmp_path / "cache" / "IMDB").exists()


def test_word_vector_clear_cache_with_a_relative_cache_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager = WordVectorsManager(WV.GLOVE_EN6B_50.value, cache_dir="cache")
    info = manager.get_wv_info()
    folder = Path(info["wv_folder"])
    folder.mkdir(parents=True)
    vec_file = Path(info["wv_file_path"])
    vec_file.write_text("word 1 2\n", encoding="utf8")
    stem = os.path.splitext(str(vec_file))[0]
    for ext in (".npy", ".vocab.txt", ".meta.json"):
        Path(stem + ext).write_bytes(b"x")

    expected = [str(Path(str(stem) + ext).resolve()) for ext in (".npy", ".vocab.txt", ".meta.json")]
    assert manager.clear_cache(dry_run=True) == expected
    assert all(Path(path).exists() for path in expected)
    assert manager.clear_cache() == expected
    assert not any(Path(path).exists() for path in expected) and vec_file.is_file()

    assert manager.clear_cache(binary_only=False) == [str(vec_file.resolve())]
    assert not vec_file.exists()


needs_parquet = pytest.mark.skipif(
    importlib.util.find_spec("pyarrow") is None, reason="pyarrow (nlplay-ml[hf]) is not installed"
)


def _fake_hub(monkeypatch, splits):
    """Serve the given {split: DataFrame} as the parquet files of every Hub repo."""
    class FakeHfApi:
        def list_repo_files(self, repo, repo_type, revision):
            # the commit of refs/convert/parquet pinned in the config
            assert repo_type == "dataset" and re.fullmatch(r"[0-9a-f]{40}", revision)
            return [f"{config}/{split}/0000.parquet" for config in ("default", "plain_text") for split in splits]

    def download(repo, file, repo_type, revision, local_dir):
        path = Path(local_dir) / file
        path.parent.mkdir(parents=True, exist_ok=True)
        splits[file.split("/")[1]].to_parquet(path)
        return str(path)

    # huggingface_hub is imported lazily (nlplay-ml[hf] extra): patch the loader boundary.
    monkeypatch.setattr("nlplay.data.cache._huggingface_hub", lambda: (FakeHfApi, download))


@needs_parquet
def test_hf_download_writes_the_zhang_layout(tmp_path, monkeypatch):
    rows = {
        "train": pd.DataFrame({"text": ["Wall St.\\nnews", "Goal!"], "label": [2, 1]}),
        "test": pd.DataFrame({"text": ["Rover"], "label": [3]}),
    }
    _fake_hub(monkeypatch, rows)
    train_csv, val_csv, test_csv = DSManager(DS.AG_NEWS.value, cache_dir=tmp_path).get_partition_paths()

    assert val_csv is None
    assert pd.read_csv(train_csv, header=None).values.tolist() == [[2, "Wall St. news"], [1, "Goal!"]]
    assert pd.read_csv(test_csv, header=None).values.tolist() == [[3, "Rover"]]
    assert (Path(train_csv).parent / "classes.txt").read_text().split() == ["World", "Sports", "Business", "Sci/Tech"]
    assert not list((tmp_path / "AG_NEWS").glob("tmp*"))


def test_dataset_refresh_keeps_the_previous_generation_until_publish(tmp_path, monkeypatch):
    manager = DSManager(DS.TWENTY_NEWS.value, cache_dir=tmp_path)
    info = manager._get_ds_info()
    for key in ("train", "test"):
        _write_csv(Path(info[f"{key}_file_path"]), [["stale", 0]], header=["text", "target"])

    def build(info, staging):
        for key in ("train", "test"):
            _write_csv(staging / info[f"{key}_file_name"], [[0, key]], header=["target", "text"])

    monkeypatch.setattr("nlplay.data.cache._build_hf_dataset", build)
    old = manager.get_partition_paths()
    assert pd.read_csv(old.train).values.tolist() == [[0, "train"]]
    real_replace = os.replace

    def interrupt_publish(source, destination):
        if Path(destination).name.startswith(".current-"):
            raise OSError("interrupted publish")
        real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr("nlplay.data.cache.os.replace", interrupt_publish)
        with pytest.raises(OSError, match="interrupted publish"):
            manager._download(force_dl=True)

    assert manager.get_partition_paths() == old
    manager._download(force_dl=True)
    new = manager.get_partition_paths()
    assert new != old
    assert Path(new.train).parent == Path(new.test).parent
    assert Path(old.train).is_file() and Path(old.test).is_file()


def _build_generation(info, staging):
    for key in ("train", "test"):
        _write_csv(staging / info[f"{key}_file_name"], [[0, key]], header=["target", "text"])


def _generation_names(folder):
    return {path.name for path in Path(folder).glob(".generation-*") if path.is_dir()}


def _current_generation(manager):
    return Path(manager.get_partition_paths().train).parent.name


def test_dataset_refresh_removes_generations_older_than_the_previous(tmp_path, monkeypatch):
    monkeypatch.setattr("nlplay.data.cache._build_hf_dataset", _build_generation)
    monkeypatch.setattr("nlplay.data.cache._GENERATION_GRACE_SECONDS", 0)
    manager = DSManager(DS.TWENTY_NEWS.value, cache_dir=tmp_path)
    folder = Path(manager._get_ds_info()["dl_dest_folder"])
    folder.mkdir(parents=True, exist_ok=True)
    legacy = folder / "20_newsgroup_train.csv"
    legacy.write_text("legacy\n", encoding="utf8")
    archive = folder / "20_NEWS.tar.gz"
    archive.write_text("archive\n", encoding="utf8")

    generations = []
    for _ in range(3):
        manager._download(force_dl=True)
        generations.append(_current_generation(manager))

    assert _generation_names(folder) == set(generations[-2:])
    assert Path(manager.get_partition_paths().train).is_file()
    assert legacy.read_text(encoding="utf8") == "legacy\n"
    assert archive.read_text(encoding="utf8") == "archive\n"


def test_dataset_refresh_keeps_a_generation_referenced_by_another_identity(tmp_path, monkeypatch):
    monkeypatch.setattr("nlplay.data.cache._build_hf_dataset", _build_generation)
    monkeypatch.setattr("nlplay.data.cache._GENERATION_GRACE_SECONDS", 0)
    manager = DSManager(DS.TWENTY_NEWS.value, cache_dir=tmp_path)
    folder = Path(manager._get_ds_info()["dl_dest_folder"])

    generations = []
    for _ in range(2):
        manager._download(force_dl=True)
        generations.append(_current_generation(manager))
    # Another cache identity sharing this dataset folder still points at the oldest generation.
    (folder / ".current-other").write_text(f"{generations[0]}\n", encoding="utf8")

    manager._download(force_dl=True)
    generations.append(_current_generation(manager))

    assert _generation_names(folder) == set(generations)


def test_dataset_refresh_survives_a_generation_removal_error(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("nlplay.data.cache._build_hf_dataset", _build_generation)
    monkeypatch.setattr("nlplay.data.cache._GENERATION_GRACE_SECONDS", 0)
    manager = DSManager(DS.TWENTY_NEWS.value, cache_dir=tmp_path)
    folder = Path(manager._get_ds_info()["dl_dest_folder"])

    generations = []
    for _ in range(2):
        manager._download(force_dl=True)
        generations.append(_current_generation(manager))

    real_rmtree = shutil.rmtree

    def failing_rmtree(path, *args, **kwargs):
        if Path(path).name.startswith(".generation-"):
            raise OSError("generation still in use")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("nlplay.data.cache.shutil.rmtree", failing_rmtree)
    with caplog.at_level(logging.DEBUG, logger="nlplay.data.cache"):
        manager._download(force_dl=True)
    generations.append(_current_generation(manager))

    assert generations[-1] not in generations[:-1]
    assert Path(manager.get_partition_paths().train).is_file()
    assert _generation_names(folder) == set(generations)
    assert any(
        record.levelno == logging.DEBUG and generations[0] in record.getMessage() for record in caplog.records
    )


def test_dataset_refresh_keeps_a_recent_generation_another_process_is_publishing(tmp_path, monkeypatch):
    monkeypatch.setattr("nlplay.data.cache._build_hf_dataset", _build_generation)
    manager = DSManager(DS.TWENTY_NEWS.value, cache_dir=tmp_path)
    folder = Path(manager._get_ds_info()["dl_dest_folder"])
    manager._download(force_dl=True)
    # Moved into the folder by a concurrent refresh that has not switched its pointer yet.
    in_flight = folder / ".generation-in-flight"
    in_flight.mkdir()
    manager._download(force_dl=True)
    assert in_flight.is_dir()


@needs_parquet
def test_hf_download_maps_string_labels_to_the_config_order(tmp_path, monkeypatch):
    rows = {split: pd.DataFrame({"text": ["Why ?", "Who ?"], "label_coarse_original": ["DESC", "HUM"]})
            for split in ("train", "test")}
    _fake_hub(monkeypatch, rows)
    train_csv, _, _ = DSManager(DS.TREC_6.value, cache_dir=tmp_path).get_partition_paths()

    assert pd.read_csv(train_csv).values.tolist() == [[0, "Why ?"], [3, "Who ?"]]
    assert list(pd.read_csv(Path(train_csv).parent / "TREC6_labels.csv")["label"]) == ["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"]


@needs_parquet
def test_hf_pair_dataset_drops_unlabelled_pairs_and_cleans_both_sentences(tmp_path, monkeypatch):
    rows = {
        split: pd.DataFrame({"premise": ["A dog runs", "A cat"], "hypothesis": ["An animal moves", "?"], "label": [0, -1]})
        for split in ("train", "test", "validation")
    }
    _fake_hub(monkeypatch, rows)
    ds = DSManager(DS.SNLI.value, cache_dir=tmp_path)
    val_csv = ds.get_partition_paths().val

    df = pd.read_csv(val_csv)
    assert list(df.columns) == ["label", "premise", "hypothesis"]
    assert df.values.tolist() == [[0, "A dog runs", "An animal moves"]]
    cleaned = pd.read_csv(ds.get_partition_paths(upper_cleaner, preprocess_ncore=1)[0])
    assert cleaned.values.tolist() == [[0, "A DOG RUNS", "AN ANIMAL MOVES"]]


@needs_parquet
def test_hf_download_reports_a_missing_split(tmp_path, monkeypatch):
    _fake_hub(monkeypatch, {"train": pd.DataFrame({"text": ["x"], "label": [0]})})
    with pytest.raises(FileNotFoundError, match="test"):
        DSManager(DS.AG_NEWS.value, cache_dir=tmp_path).get_partition_paths()
    assert not (tmp_path / "AG_NEWS" / "train.csv").exists()


def test_hf_download_names_the_extra_when_pyarrow_is_missing(tmp_path, monkeypatch):
    _fake_hub(monkeypatch, {})
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *args: None if name in ("pyarrow", "fastparquet") else real_find_spec(name, *args),
    )
    with pytest.raises(ImportError, match=r"nlplay-ml\[hf\]"):
        DSManager(DS.AG_NEWS.value, cache_dir=tmp_path).get_partition_paths()

@pytest.mark.parametrize("archive_state", ["missing", "corrupt", "complete"])
def test_ds_manager_repairs_missing_validation_partition(tmp_path, monkeypatch, archive_state):
    manager = DSManager(DS.SST2.value, cache_dir=tmp_path / "cache")
    # The former Google Drive archive stays available with type_url gdrive
    manager.cfg["datasets"][DS.SST2.value]["type_url"] = "gdrive"
    info = manager._get_ds_info()
    outputs = [Path(info[f"{split}_file_path"]) for split in ("train", "val", "test")]
    for path in (outputs[0], outputs[2]):
        _write_csv(path, [["old", 0]], header=["text", "label"])

    source = tmp_path / "source.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        for path in outputs:
            fixture = tmp_path / path.name
            _write_csv(fixture, [[path.stem, 1]], header=["text", "label"])
            archive.add(fixture, arcname=f"dataset/{path.name}")
    cached = Path(info["dl_dest_file"])
    if archive_state == "corrupt":
        cached.write_bytes(b"interrupted archive")
    elif archive_state == "complete":
        shutil.copyfile(source, cached)
    downloads = []

    def download(file_id, destination, size):
        downloads.append(file_id)
        shutil.copyfile(source, destination)

    monkeypatch.setattr("nlplay.data.cache.download_file_from_google_drive", download)
    paths = manager.get_partition_paths()
    assert manager.get_partition_paths() == paths
    assert len({Path(path).parent for path in paths}) == 1
    assert Path(paths.train).parent != outputs[0].parent
    assert downloads == ([] if archive_state == "complete" else [info["dl_url"]])
    assert pd.read_csv(paths.val).values.tolist() == [[outputs[1].stem, 1]]
    assert not cached.exists()


def test_word_vector_manager_extracts_cached_archives_without_mixing_fasttext_variants(tmp_path, monkeypatch):
    names = (WV.FASTTEXT_ENWIKI_300, WV.FASTTEXT_ENWIKI_SUB_300)
    paths = []

    def unexpected_download(*args):
        pytest.fail("valid cached archives must be reused")

    monkeypatch.setattr("nlplay.data.cache.download_from_url", unexpected_download)
    for variant, name in enumerate(names):
        manager = WordVectorsManager(name.value, cache_dir=tmp_path)
        info = manager.get_wv_info()
        folder = Path(info["wv_folder"])
        folder.mkdir(exist_ok=True)
        # Ignore the legacy shared Wiki output, which has no provenance.
        (folder / info["wv_file_name"]).write_text("legacy", encoding="utf8")
        archive = folder / info["dl_url"].rsplit("/", 1)[-1]
        with ZipFile(archive, "w") as fixture:
            fixture.writestr(f"nested/{info['wv_file_name']}", f"variant {variant}\n")
        path = Path(manager.get_wv_path())
        assert path.read_text(encoding="utf8") == f"variant {variant}\n"
        assert not archive.exists()
        paths.append(path)
    assert paths[0] != paths[1]
    assert paths[0].read_text(encoding="utf8") == "variant 0\n"


def test_word_vector_manager_does_not_publish_an_interrupted_download(tmp_path, monkeypatch):
    manager = WordVectorsManager(WV.FASTTEXT_SIMPLEWIKI_300.value, cache_dir=tmp_path)

    def interrupted(url, destination):
        destination.write_text("partial", encoding="utf8")
        raise OSError("download interrupted")

    monkeypatch.setattr("nlplay.data.cache.download_from_url", interrupted)
    with pytest.raises(OSError, match="download interrupted"):
        manager.get_wv_path()
    assert not manager.get_wv_info()["is_downloaded"]


GLOVE = "the 0.1 0.2 0.3\nnan 1 2 3\nnew york 4 5 6\nthe 7 8 9\n"


def test_load_word_vectors_converts_once(tmp_path, monkeypatch):
    vec_file = tmp_path / "glove.txt"
    vec_file.write_text(GLOVE, encoding="utf8")

    words, vectors, meta = load_word_vectors(str(vec_file))
    assert words == ["the", "nan", "new york", "the"]
    assert vectors.dtype == np.float32 and vectors.shape == (4, 3)
    np.testing.assert_allclose(vectors[2], [4, 5, 6])
    values = np.array([[0.1, 0.2, 0.3], [1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert meta["dim"] == 3
    assert meta["mean"] == pytest.approx(values.mean()) and meta["std"] == pytest.approx(values.std())
    assert all(os.path.exists(tmp_path / f) for f in ("glove.npy", "glove.vocab.txt", "glove.meta.json"))

    # an unchanged source is served from the sidecars, without reconverting
    def _forbidden(*args, **kwargs):
        raise AssertionError("unchanged word vectors were reconverted")

    with monkeypatch.context() as patch:
        patch.setattr("nlplay.data.cache._convert_word_vectors", _forbidden)
        cached_words, cached_vectors, cached_meta = load_word_vectors(str(vec_file))
    assert cached_words == words and cached_meta == meta
    np.testing.assert_array_equal(cached_vectors, values.astype(np.float32))

    # a changed source is converted again
    vec_file.write_text("a 1 1 1\n", encoding="utf8")
    words, vectors, _ = load_word_vectors(str(vec_file))
    assert words == ["a"] and vectors.shape == (1, 3)


def test_load_word_vectors_fasttext_header_and_errors(tmp_path):
    vec_file = tmp_path / "wiki.vec"
    vec_file.write_text("2 2\nhello 1 2 \n 3 4\nworld 5 6 \n", encoding="utf8")
    words, vectors, _ = load_word_vectors(str(vec_file))
    # the header is skipped, as is the line without a word
    assert words == ["hello", "world"] and vectors.tolist() == [[1, 2], [5, 6]]

    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("a 1 2\nb 3\n", encoding="utf8")
    with pytest.raises(ValueError, match="Line 2"):
        load_word_vectors(str(bad_file))

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf8")
    with pytest.raises(ValueError, match="No vectors"):
        load_word_vectors(str(empty_file))


def test_load_word_vectors_space_containing_token_in_first_row(tmp_path):
    # The finding's case: the first token holds a space, so counting its fields
    # would infer 3 dimensions and reject the second row.
    vec_file = tmp_path / "glove.txt"
    vec_file.write_text("new york 1 2\nhello 3 4\n", encoding="utf8")
    words, vectors, meta = load_word_vectors(str(vec_file))
    assert words == ["new york", "hello"] and meta["dim"] == 2
    assert vectors.tolist() == [[1, 2], [3, 4]]

    # Neighboring order (space token later) and a purely numeric token keep working.
    vec_file = tmp_path / "glove2.txt"
    vec_file.write_text("hello 3 4\nnew york 1 2\n123 0.1 0.2\n", encoding="utf8")
    words, vectors, meta = load_word_vectors(str(vec_file))
    assert words == ["hello", "new york", "123"] and meta["dim"] == 2
    np.testing.assert_allclose(vectors, [[3, 4], [1, 2], [0.1, 0.2]])

    # A token ending in a numeric word is only distinguishable with the dimension supplied.
    vec_file = tmp_path / "glove3.txt"
    vec_file.write_text("route 66 1 2\nroad 77 3 4\n", encoding="utf8")
    words, vectors, meta = load_word_vectors(str(vec_file), dim=2)
    assert words == ["route 66", "road 77"] and meta["dim"] == 2
    assert vectors.tolist() == [[1, 2], [3, 4]]
    # The expected_dim alias reconverts a binary cache built with another dimension.
    words, vectors, meta = load_word_vectors(str(vec_file), expected_dim=3)
    assert words == ["route", "road"] and vectors.tolist() == [[66, 1, 2], [77, 3, 4]]

    # A supplied dimension conflicting with a fastText header is refused.
    vec_file = tmp_path / "wiki.vec"
    vec_file.write_text("1 2\nhello 1 2\n", encoding="utf8")
    with pytest.raises(ValueError, match="dimension"):
        load_word_vectors(str(vec_file), dim=3)
    with pytest.raises(ValueError, match="positive integer"):
        load_word_vectors(str(vec_file), dim=0)


def test_read_word_vectors_uses_binary_cache(tmp_path):
    vec_file = tmp_path / "glove.txt"
    vec_file.write_text(GLOVE, encoding="utf8")
    words, vectors = read_word_vectors(str(vec_file))
    assert words[2] == "new york" and isinstance(vectors, np.ndarray) and vectors.shape == (4, 3)
    assert os.path.exists(tmp_path / "glove.npy")


def test_get_pretrained_vecs(tmp_path):
    vec_file = tmp_path / "glove.txt"
    vec_file.write_text(GLOVE, encoding="utf8")
    vocab = {"<pad>": 0, "the": 1, "missing": 2, "nan": 3}

    matrix = get_pretrained_vecs(str(vec_file), vocab, dim=3)
    assert matrix.shape == (4, 3)
    assert (matrix[0] == 0).all()
    # duplicated words: the last vector wins as with the former pandas reader
    np.testing.assert_allclose(matrix[1], [7, 8, 9])
    np.testing.assert_allclose(matrix[3], [1, 2, 3])

    with pytest.raises(ValueError, match="dimension 3"):
        get_pretrained_vecs(str(vec_file), vocab, dim=300)


def test_word_vectors_on_a_read_only_source_load_without_sidecars(tmp_path):
    vec_file = tmp_path / "glove.txt"
    vec_file.write_text(GLOVE, encoding="utf8")
    header_file = tmp_path / "wiki.vec"
    header_file.write_text("2 2\nhello 1 2\nworld 5 6\n", encoding="utf8")
    vocab = {"<pad>": 0, "the": 1, "nan": 2}

    os.chmod(tmp_path, 0o555)
    try:
        words, vectors, meta = load_word_vectors(str(vec_file))
        header_words, header_vectors, header_meta = load_word_vectors(str(header_file))
        matrix = get_pretrained_vecs(str(vec_file), vocab, dim=3)
    finally:
        os.chmod(tmp_path, 0o755)

    assert words == ["the", "nan", "new york", "the"] and vectors.shape == (4, 3)
    assert meta["dim"] == 3 and meta["count"] == 4
    assert header_words == ["hello", "world"] and header_vectors.tolist() == [[1, 2], [5, 6]]
    assert header_meta["dim"] == 2
    np.testing.assert_allclose(matrix[1], [7, 8, 9])
    np.testing.assert_allclose(matrix[2], [1, 2, 3])
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        # Nothing could be written next to the sources, and the writable case above still caches
        assert not (tmp_path / "glove.npy").exists() and not (tmp_path / "wiki.meta.json").exists()


@pytest.mark.parametrize("chunk_size", [1, 2, 50000])
def test_in_memory_word_vectors_match_the_converted_sidecars(tmp_path, chunk_size):
    # The read-only fallback parses chunk by chunk, with the same values and statistics as the conversion
    text = "the 0.1 0.2 0.3\n\nnew york 1 2 3\nnan -4 5.5 6\nlast 7 8 9\n"
    readable, writable = tmp_path / "ro", tmp_path / "rw"
    readable.mkdir(), writable.mkdir()
    (readable / "v.txt").write_text(text, encoding="utf8")
    (writable / "v.txt").write_text(text, encoding="utf8")
    expected_words, expected_vectors, expected_meta = load_word_vectors(str(writable / "v.txt"), chunk_size=chunk_size)
    os.chmod(readable, 0o555)
    try:
        words, vectors, meta = load_word_vectors(str(readable / "v.txt"), chunk_size=chunk_size)
    finally:
        os.chmod(readable, 0o755)
    assert words == expected_words == ["the", "new york", "nan", "last"]
    assert vectors.dtype == np.float32 and vectors.shape == (4, 3)
    np.testing.assert_array_equal(vectors, np.asarray(expected_vectors))
    for key in ("dim", "count"):
        assert meta[key] == expected_meta[key]
    for key in ("mean", "std"):
        assert meta[key] == pytest.approx(expected_meta[key])



@pytest.mark.parametrize(
    "text, kwargs, expected_words",
    [
        # A spaced token on the first line: the dimension comes from the trailing numeric fields
        ("new york 1 2 3\nthe 4 5 6\n", {}, ["new york", "the"]),
        # A token ending in a number: only the supplied dimension can split it
        ("top 10 1 2 3\nthe 4 5 6\n", {"dim": 3}, ["top 10", "the"]),
    ],
)
def test_read_only_word_vectors_infer_the_dimension_like_the_conversion(tmp_path, text, kwargs, expected_words):
    readable, writable = tmp_path / "ro", tmp_path / "rw"
    readable.mkdir(), writable.mkdir()
    (readable / "v.txt").write_text(text, encoding="utf8")
    (writable / "v.txt").write_text(text, encoding="utf8")
    expected = load_word_vectors(str(writable / "v.txt"), **kwargs)
    os.chmod(readable, 0o555)
    try:
        words, vectors, meta = load_word_vectors(str(readable / "v.txt"), **kwargs)
    finally:
        os.chmod(readable, 0o755)
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        # root writes through mode 0555: then the conversion runs instead of the fallback
        assert not os.path.exists(readable / "v.npy")
    assert words == expected[0] == expected_words
    np.testing.assert_array_equal(vectors, np.asarray(expected[1]))
    assert meta["dim"] == expected[2]["dim"] == 3

@pytest.mark.parametrize("chunk_size", [1, 2, 50000])
@pytest.mark.parametrize(
    "text, expected_words",
    [
        # Header file with blank lines at the start of the data, in the middle and at the end
        ("3 2\n\nhello 1 2\n\nworld 3 4\n\nlast 5 6\n\n", ["hello", "world", "last"]),
        # Headerless file with blank lines in the middle and at the end, and a wordless line
        ("hello 1 2\n\n 9 9\nworld 3 4\n\n", ["hello", "world"]),
        # Headerless file whose token contains a space, with a blank line after it
        ("new york 1 2\n\nhello 3 4\n", ["new york", "hello"]),
    ],
)
def test_load_word_vectors_in_memory_allocates_only_kept_rows(tmp_path, chunk_size, text, expected_words):
    # The returned array must be exactly the kept rows: no allocation sized by blank lines
    # (which the parser skips) may stay alive behind a slice of it.
    vec_file = tmp_path / "vec.txt"
    vec_file.write_text(text, encoding="utf8")
    words, vectors, meta = _load_word_vectors_in_memory(
        str(vec_file), _file_signature(vec_file), chunk_size=chunk_size
    )
    assert words == expected_words
    assert vectors.shape == (len(expected_words), meta["dim"])
    assert vectors.base is None
    assert meta["count"] == len(expected_words)


def test_load_word_vectors_in_memory_still_validates_rows(tmp_path):
    # Neighbouring cases: a row with the wrong number of values still raises (with its physical
    # line number, blank lines included), and a headerless file starting with a blank line still
    # has no first row to infer its dimension from.
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("hello 1 2\n\n\nbad 3\n", encoding="utf8")
    with pytest.raises(ValueError, match="Line 4"):
        _load_word_vectors_in_memory(str(bad_file), _file_signature(bad_file))

    blank_start = tmp_path / "blank_start.txt"
    blank_start.write_text("\nhello 1 2\n", encoding="utf8")
    with pytest.raises(ValueError, match="No vectors"):
        _load_word_vectors_in_memory(str(blank_start), _file_signature(blank_start))


def test_load_word_vectors_in_memory_survives_a_changed_reread(tmp_path, monkeypatch):
    # The file is read three times (layout, counting, parsing): a reread that finds it
    # truncated must fail with the loader's own error, and one with fewer rows must not
    # return the uninitialized rows counted from the earlier read.
    vec_file = tmp_path / "vec.txt"
    vec_file.write_text("2 2\nhello 1 2\nworld 3 4\n", encoding="utf8")
    passes = []

    def fake_read_lines(path):
        return iter(passes.pop(0))

    monkeypatch.setattr("nlplay.data.cache._read_vec_lines", fake_read_lines)

    passes[:] = [["2 2"], [], []]
    with pytest.raises(ValueError, match="No vectors"):
        _load_word_vectors_in_memory(str(vec_file), _file_signature(vec_file))

    passes[:] = [["2 2"], ["2 2", "hello 1 2", "world 3 4"], ["2 2", "hello 1 2"]]
    words, vectors, meta = _load_word_vectors_in_memory(str(vec_file), _file_signature(vec_file))
    assert words == ["hello"] and vectors.shape == (1, 2) and vectors.base is None
    np.testing.assert_array_equal(vectors, np.asarray([[1, 2]], dtype=np.float32))


@pytest.mark.parametrize("chunk_size", [1, 2, 50000])
def test_load_word_vectors_in_memory_rejects_a_reread_with_more_rows(tmp_path, monkeypatch, chunk_size):
    # A blank line becoming a valid vector between the counting and parsing passes makes
    # the parsing pass keep more rows than were allocated: fail with a clear error at the
    # first write that does not fit, for every chunk size, instead of a broadcast error
    # or (with one-row chunks) silently returning words without their vectors.
    vec_file = tmp_path / "vec.txt"
    vec_file.write_text("2 2\nhello 1 2\n\nworld 3 4\n", encoding="utf8")
    passes = []

    def fake_read_lines(path):
        return iter(passes.pop(0))

    monkeypatch.setattr("nlplay.data.cache._read_vec_lines", fake_read_lines)
    passes[:] = [
        ["2 2"],
        ["2 2", "hello 1 2", "", "world 3 4"],
        ["2 2", "hello 1 2", "extra 5 6", "world 3 4"],
    ]
    with pytest.raises(ValueError, match="changed while reading"):
        _load_word_vectors_in_memory(str(vec_file), _file_signature(vec_file), chunk_size=chunk_size)


def test_convert_word_vectors_rejects_a_file_that_gains_rows(tmp_path, monkeypatch):
    # The converting pass counts physical lines before parsing: a file that gains rows
    # between the two reads must not write past its memmap and publish mismatched
    # sidecars (more words in the vocab file than rows in the matrix).
    vec_file = tmp_path / "vec.txt"
    vec_file.write_text("hello 1 2\nworld 3 4\n", encoding="utf8")
    passes = [["hello 1 2"], ["hello 1 2", "extra 5 6", "world 3 4"]]

    def fake_read_lines(path):
        return iter(passes.pop(0))

    monkeypatch.setattr("nlplay.data.cache._read_vec_lines", fake_read_lines)
    with pytest.raises(ValueError, match="changed while reading"):
        _convert_word_vectors(
            str(vec_file),
            str(tmp_path / "vec.npy"),
            str(tmp_path / "vec.vocab.txt"),
            str(tmp_path / "vec.meta.json"),
            _file_signature(vec_file),
            chunk_size=1,
        )
    assert not (tmp_path / "vec.meta.json").exists()


def test_cache_manager_size_and_clear(tmp_path):
    (tmp_path / "IMDB").mkdir()
    (tmp_path / "IMDB" / "train.csv").write_bytes(b"x" * 4096)
    (tmp_path / "GLOVE").mkdir()
    (tmp_path / "GLOVE" / "glove.txt").write_bytes(b"x" * 1024)
    (tmp_path / "GLOVE" / "glove.npy").write_bytes(b"x" * 1024)
    (tmp_path / "preprocessed" / "IMDB").mkdir(parents=True)
    (tmp_path / "preprocessed" / "IMDB" / "train.abc.csv").write_bytes(b"x")

    cm = CacheManager(tmp_path)
    size = cm.size()
    assert size.set_index("entry")["files"].to_dict() == {"IMDB": 1, "GLOVE": 2, "preprocessed/IMDB": 1}
    assert size["entry"][0] == "IMDB"
    assert len(cm.size(detailed=True)) == 4
    assert "preprocessed/IMDB/train.abc.csv" in cm.size(detailed=True)["entry"].tolist()

    assert cm.clear("GLOVE/*.npy", dry_run=True) == [str(tmp_path / "GLOVE" / "glove.npy")]
    assert os.path.exists(tmp_path / "GLOVE" / "glove.npy")
    cm.clear("GLOVE/*.npy", "preprocessed")
    assert not os.path.exists(tmp_path / "GLOVE" / "glove.npy")
    assert not os.path.exists(tmp_path / "preprocessed")
    assert os.path.exists(tmp_path / "GLOVE" / "glove.txt")

    with pytest.raises(ValueError):
        cm.clear()
    with pytest.raises(ValueError, match="outside"):
        cm.clear("../*")
    assert CacheManager(tmp_path / "missing").size().empty


def test_language_specific_fasttext_vectors_need_a_language_code(tmp_path):
    with pytest.raises(ValueError, match="ft_language_code"):
        WordVectorsManager(WV.FASTTEXT_XXWIKI_300.value, cache_dir=str(tmp_path))
    assert WordVectorsManager(WV.FASTTEXT_XXWIKI_300.value, ft_language_code="FR",
                              cache_dir=str(tmp_path)).ft_language_code == "fr"


def test_enums_and_config_list_the_same_datasets_and_vectors():
    config = read_config(CONFIG_FILE)
    assert {ds.value for ds in DS} == set(config["datasets"])
    assert {wv.value for wv in WV} == set(config["pretrained_vectors"])


def test_cache_folder_follows_the_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "env_cache"))
    assert get_cache_folder() == tmp_path / "env_cache"
    assert get_cache_folder(cache_dir=tmp_path / "explicit") == tmp_path / "explicit"
    assert DSManager(DS.IMDB.value)._get_data_folder() == tmp_path / "env_cache"
    monkeypatch.delenv(CACHE_DIR_ENV)
    assert get_cache_folder() == Path.home() / "nlplay_data_cache"


def test_hub_datasets_are_pinned_to_a_commit():
    for name, info in read_config(CONFIG_FILE)["datasets"].items():
        if "hf" in info:
            assert re.fullmatch(r"[0-9a-f]{40}", str(info["hf"].get("revision"))), name


def test_vector_downloads_are_pinned_by_their_sha256():
    for name, info in read_config(CONFIG_FILE)["pretrained_vectors"].items():
        if info["type_url"] != "std" or "{}" in info["url"]:
            continue  # the language-specific fastText url has no single file to pin
        assert re.fullmatch(r"[0-9a-f]{64}", str(info.get("sha256"))), name
        assert "/resolve/main/" not in info["url"], name


@pytest.mark.parametrize("matches", [True, False])
def test_downloads_are_checked_against_their_sha256(tmp_path, monkeypatch, matches):
    content = "word 0.1 0.2\n"
    manager = WordVectorsManager(WV.FASTTEXT_SIMPLEWIKI_300.value, cache_dir=tmp_path)
    expected = hashlib.sha256(content.encode() if matches else b"other").hexdigest()
    manager.cfg["pretrained_vectors"][WV.FASTTEXT_SIMPLEWIKI_300.value]["sha256"] = expected

    def download(url, destination):
        # Bytes: a text-mode write turns the newline into \r\n on Windows and changes the hash
        destination.write_bytes(content.encode())
        return len(content)

    monkeypatch.setattr("nlplay.data.cache.download_from_url", download)
    if matches:
        manager._download()
        assert manager.get_wv_info()["is_downloaded"]
    else:
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            manager._download()
        assert not manager.get_wv_info()["is_downloaded"]


def test_long_regex_whose_repr_is_truncated_is_not_identified():
    short = re.compile("ab+c", re.IGNORECASE)
    assert _stable_config_repr(short) == repr(short)
    ending_x = re.compile("a" * 300 + "x")
    ending_y = re.compile("a" * 300 + "y")
    # Python cuts both reprs at the same place, so they cannot tell the two patterns apart
    assert repr(ending_x) == repr(ending_y)
    assert _stable_config_repr(ending_x) is None
    assert _stable_config_repr(ending_y) is None


class _ConstantReprStr(str):
    def __repr__(self):
        return "'same'"


def test_regex_compiled_from_a_str_subclass_is_not_identified():
    first = re.compile(_ConstantReprStr("ab"))
    second = re.compile(_ConstantReprStr("cd"))
    assert _stable_config_repr(first) is None
    assert _stable_config_repr(second) is None
