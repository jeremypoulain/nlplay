import collections
import dataclasses
import datetime
import decimal
import errno
import functools
import glob
import gzip
import hashlib
import inspect
import importlib.metadata
import importlib.util
import json
import logging
import numbers
import os
import re
import shutil
import sys
import tarfile
import time
import types
import zipfile
import zlib
from enum import Enum
from pathlib import Path, PosixPath, PurePath, PurePosixPath, PureWindowsPath, WindowsPath
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import uuid4

import numpy as np
import pandas as pd

from nlplay.data.partitions import Partitions
from nlplay.features import text_expressions
from nlplay.utils import utils
from nlplay.utils.parlib import parallelApply
from nlplay.utils.utils import download_file_from_google_drive, download_from_url

logger = logging.getLogger(__name__)

CONFIG_FILE = os.path.join(Path(os.path.abspath(__file__)).parent.parent, "config", "cache_config.yml")
PREPROCESSED_FOLDER = "preprocessed"


_ARCHIVE_SUFFIXES = {".gz", ".zip", ".tar"}


def _huggingface_hub():
    # huggingface_hub is optional (the nlplay-ml[hf] extra): importing this module must not require it,
    # only the Hub-backed dataset downloads do (see nlplay.experiments.tuning._optuna, same pattern).
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as error:
        raise ImportError(
            'Downloading datasets from the Hugging Face Hub requires huggingface_hub: pip install "nlplay-ml[hf]"'
        ) from error
    return HfApi, hf_hub_download


def _nonempty_file(path):
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def _path_relative_to_root(path, root):
    # CacheManager.clear joins its patterns onto the resolved cache root, so a path built from a
    # relative root ("cache/IMDB") must be passed relative to that root, not with the root repeated.
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def _require_cache_files(paths, archive):
    missing = [Path(path).name for path in paths if not _nonempty_file(path)]
    if missing:
        raise FileNotFoundError(f"{archive} did not provide the required files: {', '.join(missing)}")


def _download_cache_file(info, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        partial = Path(staging) / destination.name
        if info["dl_src"] == "gdrive":
            download_file_from_google_drive(info["dl_url"], partial, info["dl_size"])
        else:
            download_from_url(info["dl_url"], partial)
        _require_cache_files([partial], info["dl_url"])
        expected = info.get("sha256")
        if expected:
            digest = _sha256(partial)
            if digest != expected.lower():
                raise RuntimeError(
                    f"Checksum mismatch for {info['dl_url']}: sha256 {digest}, expected {expected}. The download is "
                    "corrupted or the file changed upstream, it was not cached."
                )
        os.replace(partial, destination)


def _sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_archive(archive, folder):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                if not member.is_dir():
                    with source.open(member) as reader, (folder / Path(member.filename).name).open("wb") as writer:
                        shutil.copyfileobj(reader, writer)
    else:
        with tarfile.open(archive, "r:*") as source:
            for member in source:
                if member.isreg():
                    reader_source = cast(Any, source.extractfile(member))
                    with reader_source as reader, (folder / Path(member.name).name).open("wb") as writer:
                        shutil.copyfileobj(reader, writer)


def _prepare_archive(info, archive, staging, force_dl, required_names=()):
    required = [staging / name for name in required_names]
    if not force_dl and _nonempty_file(archive):
        try:
            _extract_archive(archive, staging)
            _require_cache_files(required, archive)
            return
        except (tarfile.TarError, zipfile.BadZipFile, gzip.BadGzipFile, zlib.error, EOFError, FileNotFoundError):
            for path in staging.iterdir():
                path.unlink()
            logger.info("Cached archive is incomplete or invalid, downloading it again: %s", archive)
    _download_cache_file(info, archive)
    _extract_archive(archive, staging)
    _require_cache_files(required, archive)


# A concurrent refresh moves its generation into the folder before its pointer names it: generations modified
# this recently are never removed, so one process's cleanup cannot delete another's publish in progress.
_GENERATION_GRACE_SECONDS = 3600


def _cleanup_stale_generations(folder, superseded):
    """
    Remove the generation folders of folder that no .current-* pointer references and that were not modified
    within _GENERATION_GRACE_SECONDS, keeping superseded (the generation the latest publish replaced, which readers may still hold paths
    into). Best effort: a failure to list or read the pointers, or to remove a folder (for
    example a file still open on Windows), is logged and left for a later refresh.
    """
    folder = Path(folder)
    try:
        referenced = {
            Path(pointer.read_text().strip()).name
            for pointer in folder.glob(".current-*")
            if pointer.is_file()
        }
        candidates = list(folder.glob(".generation-*"))
    except (OSError, UnicodeDecodeError) as error:
        logger.debug("Could not list dataset generations in %s: %s", folder, error)
        return
    keep = referenced | ({Path(superseded).name} if superseded else set())
    for candidate in candidates:
        if candidate.name in keep or not candidate.is_dir():
            continue
        try:
            if time.time() - candidate.stat().st_mtime < _GENERATION_GRACE_SECONDS:
                continue
            shutil.rmtree(candidate)
        except OSError as error:
            logger.debug("Could not remove stale dataset generation %s: %s", candidate, error)


class WV(Enum):
    FASTTEXT_XXWIKI_300 = (
        "FASTTEXT_XXWIKI_300"
    )  # Where XX is the language code ie FR-French
    FASTTEXT_ENWIKI_300 = "FASTTEXT_ENWIKI_300"
    FASTTEXT_ENWIKI_SUB_300 = "FASTTEXT_ENWIKI_SUB_300"
    FASTTEXT_SIMPLEWIKI_300 = "FASTTEXT_SIMPLEWIKI_300"
    FASTTEXT_SCOTSWIKI_300 = "FASTTEXT_SCOTSWIKI_300"
    FASTTEXT_OLDENGLISHWIKI_300 = "FASTTEXT_OLDENGLISHWIKI_300"
    FASTTEXT_ENCC_300 = "FASTTEXT_ENCC_300"
    FASTTEXT_ENCC_SUB_300 = "FASTTEXT_ENCC_SUB_300"
    GLOVE_EN6B_50 = "GLOVE_EN6B_50"
    GLOVE_EN6B_100 = "GLOVE_EN6B_100"
    GLOVE_EN6B_200 = "GLOVE_EN6B_200"
    GLOVE_EN6B_300 = "GLOVE_EN6B_300"
    GLOVE_EN840B_300 = "GLOVE_EN840B_300"


class DS(Enum):
    def __str__(self):
        return str(self.value)

    TWENTY_NEWS = "20_NEWS"
    AG_NEWS = "AG_NEWS"
    AMAZON_FULL = "AMAZON_FULL"
    AMAZON_POLARITY = "AMAZON_POLARITY"
    DBPEDIA = "DBPEDIA"
    IMDB = "IMDB"
    MR = "MR"
    QUORA = "QUORA"
    SCITAIL = "SCITAIL"
    SNLI = "SNLI"
    SOGOU = "SOGOU"
    SST2 = "SST2"
    TREC_6 = "TREC_6"
    TREC_50 = "TREC_50"
    WIKIQA = "WIKIQA"
    YAHOO = "YAHOO"
    YELP_FULL = "YELP_FULL"
    YELP_POLARITY = "YELP_POLARITY"


class WordVectorsManager(object):
    """
    Class to automatically download & send back a Glove/Fasttext/... pretrained vectors text file
    """
    def __init__(self, model_name=WV.FASTTEXT_ENWIKI_300.value, ft_language_code=None, cache_dir=None):
        """
        :param ft_language_code: Wikipedia language code of FASTTEXT_XXWIKI_300 (e.g. "fr"), required by it and
            ignored by the other vectors.
        """
        if model_name == WV.FASTTEXT_XXWIKI_300.value and not ft_language_code:
            raise ValueError('FASTTEXT_XXWIKI_300 needs ft_language_code, the Wikipedia language code, e.g. "fr"')
        self.model_name = model_name
        self.ft_language_code = ft_language_code.lower() if ft_language_code else None
        self.module_folder = Path(os.path.abspath(__file__)).parent.parent
        self.config_file = CONFIG_FILE
        self.cfg = utils.read_config(self.config_file)
        self.cache_dir = cache_dir

    def get_wv_path(self):
        info = self.get_wv_info()
        if not info["is_downloaded"]:
            self._download()
        return info["wv_file_path"]

    def _get_data_folder(self):
        return get_cache_folder(self.cfg, self.cache_dir)

    def get_wv_list(self):
        return list(self.cfg["pretrained_vectors"])

    def clear_cache(self, binary_only=True, dry_run=False):
        """
        Remove the binary copy of the vectors built by load_word_vectors, or the
        whole vector files too when binary_only is False.
        """
        root = self._get_data_folder()
        wv_nfo = self.get_wv_info()
        stem = os.path.splitext(wv_nfo["wv_file_path"])[0]
        paths = [_path_relative_to_root(stem + ext, root) for ext in _WV_BINARY_EXTS]
        if not binary_only:
            paths.append(_path_relative_to_root(wv_nfo["wv_file_path"], root))
        return CacheManager(root).clear(*paths, dry_run=dry_run)

    def get_wv_info(self):
        root_key = "pretrained_vectors"

        cache_dir = self._get_data_folder()
        model_config = self.cfg[root_key][self.model_name]
        mdl_familly = model_config.get("mdl_familly", self.model_name)

        dl_src = self.cfg[root_key][self.model_name]["type_url"]
        dl_size = self.cfg[root_key][self.model_name]["size"]

        wv_folder = os.path.join(cache_dir, mdl_familly)
        wv_dim = self.cfg[root_key][self.model_name]["dim"]
        if self.model_name == WV.FASTTEXT_XXWIKI_300.value:
            wv_file_name = self.cfg[root_key][self.model_name]["wv_file"].format(
                self.ft_language_code
            )
            dl_url = self.cfg[root_key][self.model_name]["url"].format(
                self.ft_language_code
            )
        else:
            wv_file_name = self.cfg[root_key][self.model_name]["wv_file"]
            dl_url = self.cfg[root_key][self.model_name]["url"]
        # The old Wiki cache used a single filename for both variants.
        # Keep their archives reusable but give the extracted files distinct paths.
        vector_folder = os.path.join(wv_folder, model_config.get("cache_subdir", ""))
        wv_file_path = os.path.join(vector_folder, wv_file_name)
        is_downloaded = _nonempty_file(wv_file_path)

        dic = {
            "mdl_name": self.model_name,
            "mdl_familly": mdl_familly,
            "is_downloaded": is_downloaded,
            "dl_url": dl_url,
            "dl_src": dl_src,
            "dl_size": dl_size,
            # optional sha256 of the downloaded file, checked before it is cached (not for the templated
            # FASTTEXT_XXWIKI_300, whose file depends on the language)
            "sha256": None if self.model_name == WV.FASTTEXT_XXWIKI_300.value else model_config.get("sha256"),
            "wv_file_name": wv_file_name,
            "wv_folder": wv_folder,
            "wv_file_path": wv_file_path,
            "wv_dim": wv_dim,
        }
        return dic

    def _download(self, force_dl=False, delete_archive=True):
        info = self.get_wv_info()
        if info["is_downloaded"] and not force_dl:
            return

        output = Path(info["wv_file_path"])
        folder = Path(info["wv_folder"])
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / os.path.basename(info["dl_url"])
        if info["dl_src"] == "gdrive" or archive.suffix not in _ARCHIVE_SUFFIXES:
            _download_cache_file(info, output)
            return

        with TemporaryDirectory(dir=folder) as staging:
            staging = Path(staging)
            required = () if info["mdl_familly"] == "FASTTEXT" else (output.name,)
            _prepare_archive(info, archive, staging, force_dl, required)
            vector = staging / output.name
            if not _nonempty_file(vector) and info["mdl_familly"] == "FASTTEXT":
                # Some fastText archives use the same internal .vec name for both variants.
                candidates = [path for path in staging.glob("*.vec") if _nonempty_file(path)]
                if len(candidates) == 1:
                    vector = candidates[0]
            _require_cache_files([vector], archive)

            output.parent.mkdir(parents=True, exist_ok=True)
            if info["mdl_familly"] == "GLOVE":
                # The 6B archive supplies all four dimensions.
                for path in staging.glob("*.txt"):
                    if path != vector and _nonempty_file(path) and not _nonempty_file(folder / path.name):
                        os.replace(path, folder / path.name)
            os.replace(vector, output)
        if delete_archive:
            archive.unlink(missing_ok=True)


class DSManager(object):
    """
    Class to automatically download & send back a dataset csv files
    """
    def __init__(self, dataset_name=DS.IMDB.value, cache_dir=None):
        self.dataset_name = dataset_name
        self.module_folder = Path(os.path.abspath(__file__)).parent.parent
        self.config_file = CONFIG_FILE
        self.cfg = utils.read_config(self.config_file)
        self.cache_dir = cache_dir

    def get_partition_paths(self, preprocess_func=None, preprocess_ncore=3, force_rebuild=False):
        """
        Return the Partitions(train, val, test) csv paths, downloading the dataset if needed; val is None
        for the datasets without a validation partition.
        With a preprocess_func, the text column of each partition is cleaned once and
        the cleaned csv files, cached under the preprocessed folder, are returned instead.
        """
        ds_nfo = self._get_ds_info()
        if ds_nfo["is_downloaded"] is False:
            self._download()
            ds_nfo = self._get_ds_info()

        paths = [ds_nfo["train_file_path"], ds_nfo["val_file_path"], ds_nfo["test_file_path"]]
        if preprocess_func is not None:
            paths = [
                None
                if path is None
                else preprocess_csv(
                    path,
                    preprocess_func,
                    text_col=ds_nfo["text_cols"],
                    header=ds_nfo["header"],
                    ncore=preprocess_ncore,
                    cache_dir=self._get_preprocessed_folder(),
                    force_rebuild=force_rebuild,
                )
                for path in paths
            ]

        return Partitions(*paths)

    def _get_preprocessed_folder(self):
        return os.path.join(self._get_data_folder(), PREPROCESSED_FOLDER, self.dataset_name)

    def clear_cache(self, preprocessed_only=True, dry_run=False):
        """
        Remove the cleaned csv files of this dataset, or the downloaded files too
        when preprocessed_only is False.
        """
        root = self._get_data_folder()
        paths = [_path_relative_to_root(self._get_preprocessed_folder(), root)]
        if not preprocessed_only:
            paths.append(_path_relative_to_root(self._get_ds_info()["dl_dest_folder"], root))
        return CacheManager(root).clear(*paths, dry_run=dry_run)

    def _get_data_folder(self):
        return get_cache_folder(self.cfg, self.cache_dir)

    def get_ds_list(self):
        return list(self.cfg["datasets"])

    def _get_ds_info(self):
        root_key = "datasets"
        cache_dir = self._get_data_folder()

        ds_cfg = self.cfg[root_key][self.dataset_name]
        url = ds_cfg.get("url")
        src = ds_cfg["type_url"]
        dl_fname = ds_cfg["name"]

        fsize = ds_cfg.get("size", -1)
        filename = dl_fname.split(".")[0]
        dest_folder = os.path.join(cache_dir, filename)
        dest_file = os.path.join(dest_folder, dl_fname)
        cache_identity = hashlib.sha256(json.dumps(ds_cfg, sort_keys=True).encode()).hexdigest()
        pointer = Path(dest_folder) / f".current-{cache_identity}"
        try:
            generation = pointer.read_text().strip()
        except FileNotFoundError:
            # Unversioned 20 Newsgroups caches may use either column order.
            partition_folder = None if self.dataset_name == DS.TWENTY_NEWS.value else dest_folder
        else:
            partition_folder = os.path.join(dest_folder, generation)
        header = self.cfg[root_key][self.dataset_name]["header"]
        if header == "None":
            header = None
        text_col = self.cfg[root_key][self.dataset_name]["text_col"]
        lbl_col = self.cfg[root_key][self.dataset_name]["lbl_col"]
        # Second sentence column of the pair datasets (SNLI, QUORA...), None otherwise
        text_pair_col = ds_cfg.get("text_pair_col")
        text_cols = text_col if text_pair_col is None else [text_col, text_pair_col]
        train_file_name = self.cfg[root_key][self.dataset_name]["train_file"]
        test_file_name = self.cfg[root_key][self.dataset_name]["test_file"]
        val_file_name = self.cfg[root_key][self.dataset_name]["val_file"]
        label_file_name = self.cfg[root_key][self.dataset_name]["label_file"]
        # Keep candidate paths available for callers inspecting an uncached dataset.
        path_folder = partition_folder or dest_folder
        train_file_path = os.path.join(path_folder, train_file_name)
        test_file_path = os.path.join(path_folder, test_file_name)
        if val_file_name == "None":
            val_file_name = None
            val_file_path = None
        else:
            val_file_path = os.path.join(path_folder, val_file_name)
        if label_file_name == "None":
            label_file_name = None
            label_file_path = None
        else:
            label_file_path = os.path.join(path_folder, label_file_name)

        dic = {
            "dataset_name": self.dataset_name,
            "cache_identity": cache_identity,
            "is_downloaded": partition_folder is not None and all(
                _nonempty_file(path) for path in (train_file_path, test_file_path, val_file_path) if path is not None
            ),
            "dl_url": url,
            "dl_src": src,
            "sha256": ds_cfg.get("sha256"),  # optional, checked before the downloaded file is cached
            "dl_filename": dl_fname,
            "dl_size": fsize,
            "dl_name": filename,
            "dl_dest_folder": dest_folder,
            "dl_dest_file": dest_file,
            "header": header,
            "text_col": text_col,
            "text_pair_col": text_pair_col,
            "text_cols": text_cols,
            "lbl_col": lbl_col,
            "hf": ds_cfg.get("hf"),
            "train_file_name": train_file_name,
            "test_file_name": test_file_name,
            "val_file_name": val_file_name,
            "label_file_name": label_file_name,
            "train_file_path": train_file_path,
            "test_file_path": test_file_path,
            "val_file_path": val_file_path,
            "label_file_path": label_file_path,
        }
        return dic

    def _download(self, dataset_name=None, force_dl=False, delete_archive=True):
        if dataset_name == "ALL":
            for name in self.get_ds_list():
                self._download(name, force_dl, delete_archive)
            return
        if dataset_name is not None:
            self.dataset_name = dataset_name
        info = self._get_ds_info()
        if info["is_downloaded"] and not force_dl:
            return

        folder = Path(info["dl_dest_folder"])
        folder.mkdir(parents=True, exist_ok=True)
        archive = Path(info["dl_dest_file"])
        partitions = [info[key] for key in ("train_file_name", "test_file_name", "val_file_name") if info[key]]
        with TemporaryDirectory(dir=folder) as workspace:
            workspace = Path(workspace)
            staging = workspace / "partitions"
            staging.mkdir()
            if info["dl_src"] == "hf":
                _build_hf_dataset(info, staging)
            else:
                if archive.suffix in _ARCHIVE_SUFFIXES:
                    _prepare_archive(info, archive, staging, force_dl, partitions)
                else:
                    _download_cache_file(info, staging / archive.name)
                self._apply_post_dl_reformating(self.dataset_name, folder=staging)
            _require_cache_files([staging / name for name in partitions], info["dl_url"] or info["dataset_name"])
            generation = f".generation-{uuid4().hex}"
            pointer = workspace / "current"
            pointer.write_text(f"{generation}\n")
            # Readers hold paths into one generation even if another refresh publishes later.
            os.replace(staging, folder / generation)
            current_pointer = folder / f".current-{info['cache_identity']}"
            try:
                superseded = current_pointer.read_text().strip()
            except FileNotFoundError:
                superseded = None
            try:
                os.replace(pointer, current_pointer)
            except OSError:
                shutil.rmtree(folder / generation)
                raise
            _cleanup_stale_generations(folder, superseded)
        if delete_archive and info["dl_src"] != "hf" and archive.suffix in _ARCHIVE_SUFFIXES:
            archive.unlink(missing_ok=True)

    def _apply_post_dl_reformating(self, dataset_name=DS.IMDB.value, *, folder=None):
        if dataset_name is not None:
            self.dataset_name = dataset_name
        nfo = self._get_ds_info()
        if folder is not None:
            for split in ("train", "test"):
                nfo[f"{split}_file_path"] = folder / nfo[f"{split}_file_name"]
        text_col = nfo["text_col"]
        lbl_col = nfo["lbl_col"]

        if dataset_name in [
            DS.AG_NEWS.value,
            DS.AMAZON_FULL.value,
            DS.AMAZON_POLARITY.value,
            DS.DBPEDIA.value,
            DS.SOGOU.value,
            DS.YAHOO.value,
            DS.YELP_FULL.value,
            DS.YELP_POLARITY.value,
        ]:
            logger.info("Reformating dataset : {}...".format(dataset_name))
            logger.info("Aggregating text columns all-together...")
            df_train = pd.read_csv(nfo["train_file_path"], header=nfo["header"])
            df_test = pd.read_csv(nfo["test_file_path"], header=nfo["header"])

            # Title, content (and answer for YAHOO) are merged in the text column,
            # YELP has a single text column that only needs its line breaks unescaped
            if dataset_name == DS.YAHOO.value:
                text_cols = [1, 2, 3]
            elif dataset_name in [DS.YELP_FULL.value, DS.YELP_POLARITY.value]:
                text_cols = [1]
            else:
                text_cols = [1, 2]
            # Class indexes start at 1 in these datasets, shifted to start at 0 as elsewhere
            label_offset = df_train[df_train.columns[lbl_col]].min()
            for df in (df_train, df_test):
                df[df.columns[text_col]] = _join_text_columns(df, text_cols)
                df[df.columns[lbl_col]] = df[df.columns[lbl_col]] - label_offset

            df_train = df_train[[df_train.columns[lbl_col], df_train.columns[text_col]]]
            df_test = df_test[[df_test.columns[lbl_col], df_test.columns[text_col]]]

            df_train.to_csv(
                nfo["train_file_path"],
                header=nfo["header"],
                sep=",",
                encoding="utf8",
                index=False,
            )
            df_test.to_csv(
                nfo["test_file_path"],
                header=nfo["header"],
                sep=",",
                encoding="utf8",
                index=False,
            )

            logger.info("Aggregation of text columns completed!")


def _join_text_columns(df, cols, unescape_newlines=True):
    """
    Concatenate text columns row-wise. Missing fields count as empty strings rather than
    turning the whole row into NaN, and the escaped "\\n" line breaks of the
    Zhang et al. csv files are replaced by spaces.
    :param cols: column positions, or column names.
    """
    cols = [df.columns[col] if isinstance(col, int) else col for col in cols]
    text = df[cols[0]].fillna("").astype(str)
    for col in cols[1:]:
        part = df[col].fillna("").astype(str)
        text = text.where(part == "", text + " " + part)
    if unescape_newlines:
        text = text.str.replace("\\n", " ", regex=False)
    return text.str.strip()


_HF_PARQUET_REVISION = "refs/convert/parquet"
_PARTITIONS = (("train", "train_file_name"), ("val", "val_file_name"), ("test", "test_file_name"))


def _read_hf_split(hf, split, download_dir):
    """
    Read one split of a Hugging Face Hub dataset: the parquet files the Hub converts every
    dataset to, or the raw files listed under hf["files"] for the repos without that conversion.
    """
    HfApi, hf_hub_download = _huggingface_hub()
    repo = hf["repo"]
    if "files" in hf:
        revision = hf.get("revision", "main")
        files = [hf["files"][split]]
    else:
        revision = hf.get("revision", _HF_PARQUET_REVISION)
        if importlib.util.find_spec("pyarrow") is None and importlib.util.find_spec("fastparquet") is None:
            # Checked before any download: pandas' own error does not name the extra to install
            raise ImportError(f'Reading the parquet files of {repo} requires pyarrow: pip install "nlplay-ml[hf]"')
        prefix = f"{hf.get('config', 'default')}/{split}/"
        repo_files = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        files = sorted(f for f in repo_files if f.startswith(prefix) and f.endswith(".parquet"))
        if not files:
            # A "partial-<split>" folder means the Hub converted only the first rows
            raise FileNotFoundError(f"No parquet files for split {split} of {repo} ({prefix})")
    frames = []
    for file in files:
        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision, local_dir=download_dir)
        if "files" in hf:
            frames.append(pd.read_csv(path, **hf.get("read", {})))
        else:
            frames.append(pd.read_parquet(path))
        # Shards are dropped once read, the largest datasets hold several GB of them
        os.remove(path)
    return pd.concat(frames, ignore_index=True)


def _hf_labels(labels, label_names):
    """
    Map the labels to their index in label_names: string labels by name, integer labels are kept
    when in range. Other labels, such as the -1 of the unlabelled SNLI pairs, become -1.
    """
    if not pd.api.types.is_numeric_dtype(labels):
        index = {str(name): i for i, name in enumerate(label_names)}
        return labels.astype(str).str.strip().map(index).fillna(-1).astype(np.int64)
    labels = labels.astype(np.int64)
    return labels.where((labels >= 0) & (labels < len(label_names)), -1)


def _write_label_file(path, label_names, header):
    if header is None:
        # Zhang et al. classes.txt: one class name per line, line i is class i
        Path(path).write_text("".join(f"{name}\n" for name in label_names), encoding="utf8")
    else:
        pd.DataFrame({"label": label_names, "idx": range(len(label_names))}).to_csv(path, index=False)


def _build_hf_dataset(info, folder):
    """
    Download a dataset from the Hugging Face Hub and write its partitions with the csv layout
    of the config: label in column lbl_col, text in text_col (and text_pair_col for the pair
    datasets), labels shifted to start at 0, header row only when header is not None.
    """
    hf = info["hf"]
    label_names = [str(name) for name in hf["label_names"]]
    positions = {"label": info["lbl_col"], "text": info["text_col"]}
    if info["text_pair_col"] is not None:
        positions["text_pair"] = info["text_pair_col"]
    order = sorted(positions, key=lambda name: positions[name])
    if sorted(positions.values()) != list(range(len(positions))):
        raise ValueError(f"Columns of {info['dataset_name']} must be 0..{len(positions) - 1}: {positions}")
    names = hf.get("columns", order)

    with TemporaryDirectory() as download_dir:
        for partition, file_key in _PARTITIONS:
            if not info[file_key]:
                continue
            logger.info("Downloading %s %s from the Hugging Face Hub (%s)...", info["dataset_name"], partition, hf["repo"])
            df = _read_hf_split(hf, hf["splits"][partition], download_dir)
            data = {"label": _hf_labels(df[hf["label"]], label_names)}
            unescape = hf.get("unescape_newlines", False)
            data["text"] = _join_text_columns(df, hf["text"], unescape)
            if "text_pair" in positions:
                data["text_pair"] = _join_text_columns(df, hf["text_pair"], unescape)
            frame: pd.DataFrame = pd.DataFrame(data)
            dropped = int((frame["label"] < 0).sum())
            if dropped:
                logger.info("Dropping %d %s rows without a valid label", dropped, partition)
                frame = cast(pd.DataFrame, frame[frame["label"] >= 0])
            frame = cast(pd.DataFrame, frame[order])
            frame.columns = names
            frame.to_csv(folder / info[file_key], header=info["header"] is not None, index=False, encoding="utf8")
    if info["label_file_name"]:
        _write_label_file(folder / info["label_file_name"], label_names, info["header"])


CACHE_DIR_ENV = "NLPLAY_CACHE_DIR"


def get_cache_folder(cfg=None, cache_dir=None):
    """
    Data cache folder: cache_dir when given, else the NLPLAY_CACHE_DIR environment variable when set, else
    data_cache_path of cache_config.yml (~/nlplay_data_cache).
    """
    if cache_dir is not None:
        return Path(cache_dir)
    if os.environ.get(CACHE_DIR_ENV):
        return Path(os.environ[CACHE_DIR_ENV]).expanduser()
    if cfg is None:
        cfg = utils.read_config(CONFIG_FILE)
    data_cache_path = str(cfg["data_cache_path"])
    if "{home}" in data_cache_path:
        data_cache_path = data_cache_path.format(home=Path.home())
    return Path(data_cache_path)


def _file_signature(path):
    stat = os.stat(path)
    return {"path": os.path.abspath(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")
_EMPTY_CONFIG_HASH = hashlib.sha1(b"").hexdigest()

# Exact instances of these scalar types render as their (address-free, exact) repr, as in
# 0.1.0, wherever they appear (a code constant, a closure value, a dataclass field): their
# repr shows the whole value, so distinct values stay distinct and equal ones keep their key.
# The pathlib types are listed by identity (their concrete class depends on the OS, and
# their __module__ moved to pathlib._local in 3.13).
_REPR_EXACT_TYPES = frozenset(
    {
        datetime.date,
        datetime.datetime,
        datetime.time,
        datetime.timedelta,
        decimal.Decimal,
        re.Pattern,
        Path,
        PosixPath,
        PurePath,
        PurePosixPath,
        PureWindowsPath,
        WindowsPath,
    }
)

# The interpreter's own singleton types (method_descriptor and friends): exposed through
# the types module, under different names than their __qualname__, and absent from the
# builtins namespace under that qualname. Identity against this set is what trusts them.
_INTERPRETER_TYPES = frozenset(obj for obj in vars(types).values() if isinstance(obj, type))


def _callable_bound_extras(func, qualname):
    """
    Closure/default configuration of a function or bound method to render after its name (and code,
    for a nested one), or None when a closure cell is empty. A plain module-level function keeps
    its former rendering: its defaults are part of its (already hashed) module source and it has
    no closure, so appending them would only change the cache key of existing partials and
    captured references to it. A function with a closure is a factory product however it is
    named, so its defaults are included then too.
    """
    extras = []
    closure = getattr(func, "__closure__", None)
    if closure:
        try:
            extras.append(("closure", tuple(cell.cell_contents for cell in closure)))
        except Exception:
            return None
    if "<" in qualname or closure:
        defaults = getattr(func, "__defaults__", None)
        if defaults:
            extras.append(("defaults", defaults))
        kwdefaults = getattr(func, "__kwdefaults__", None)
        if kwdefaults:
            extras.append(("kwdefaults", kwdefaults))
    # Attributes set on the function itself (clean.prefix = "a:") are configuration too; a plain
    # function has an empty __dict__, so this changes no existing rendering.
    state = getattr(func, "__dict__", None)
    if isinstance(state, dict) and state:
        extras.append(("dict", state))
    return extras


def _callable_extras_text(base, extras, value, _seen, _depth):
    """
    Render ``base`` plus recursively rendered ``extras`` (label, value) pairs, or None when an
    extra cannot be identified, the value is already being rendered higher up (a cycle) or the
    nesting is too deep. With no extras the former rendering is returned unchanged.
    """
    if not extras:
        return base
    if _depth > 8:
        return None
    seen: set[int] = set(_seen or ())
    if id(value) in seen:
        return None
    seen.add(id(value))
    parts = []
    try:
        for label, extra in extras:
            # Extras are synthetic wrappers (closure=, args=, self=, ...), not a dataclass
            # field, so they keep the shared spelling: _repr_spelling of an enclosing field
            # must not leak in here and move keys that were already computed this way. A
            # dataclass among the extras re-establishes its own field spelling regardless.
            text = _stable_config_repr(extra, seen, _depth + 1)
            if text is None:
                return None
            parts.append(f"{label}={text}")
    except Exception:
        return None
    return base + " " + " ".join(parts)


def _type_is_python_defined(cls):
    """
    Whether every class in ``cls``'s MRO (except ``object``) is defined in Python code, judged by
    what its class dict shows: a Python class defines ``__slots__`` or at least one Python
    function. A native type (``torch.Tensor``'s C base, ``_io.StringIO``) may expose an empty
    ``__dict__`` while keeping its real state inside, so ``__dict__``/``__slots__`` state can
    only be trusted as the complete configuration of a Python-defined type.
    """
    try:
        for owner in cls.__mro__:
            if owner is object:
                continue
            owner_dict = owner.__dict__
            if "__slots__" in owner_dict:
                continue
            for member in owner_dict.values():
                if inspect.isfunction(member):
                    break
                if isinstance(member, (classmethod, staticmethod)) and inspect.isfunction(member.__func__):
                    break
                if isinstance(member, property) and any(
                    inspect.isfunction(func)
                    for func in (member.fget, member.fset, member.fdel)
                    if func is not None
                ):
                    break
            else:
                return False
        return True
    except Exception:
        return False


def _class_is_factory_defined(cls):
    """
    Whether a class's qualified name alone may not identify it: it was defined inside a
    function (``<locals>`` in the qualname), or it is not reachable from its module under
    that qualname, as for a class built by ``type(...)`` or ``namedtuple(...)`` inside a
    factory, whose methods and class attributes its name does not show. A class reachable
    from its module under its qualname is identified by that name, as before.
    """
    qualname = getattr(cls, "__qualname__", "")
    if "<" in qualname:
        return True
    try:
        module_name = getattr(cls, "__module__", None)
        target = sys.modules.get(module_name) if isinstance(module_name, str) else None
        if target is None:
            return True
        for part in qualname.split("."):
            target = vars(target)[part]
    except Exception:
        # Interpreter-internal types (method_descriptor and friends) are singletons whose
        # names are absent from the builtins namespace, so the lookup above misses them;
        # their qualified name still identifies the one type object. Only those known
        # type objects are trusted: a class built by type() merely claiming
        # __module__ == "builtins" is not reachable and stays factory-defined.
        return not any(cls is interpreter_type for interpreter_type in _INTERPRETER_TYPES)
    return target is not cls


def _name_identifies_receiver(func, cls):
    """
    Whether ``func``'s qualified name, as ``_func_signature`` spells it (its ``__module__``,
    falling back to the callable's type module), already names the class it is bound to:
    ``float.fromhex`` does (``builtins.float.fromhex``), so a directly passed
    ``float.fromhex`` keeps its 0.1.0 key with no receiver part, while a subclass's
    inherited built-in (``MyDict.fromkeys`` in a user module, spelled
    ``builtins.MyDict.fromkeys``) and a subclass's inherited Python classmethod (bound to
    the subclass, but spelled with the base class's qualname, whose ``cls`` attributes and
    ``cls.helper()`` lookups are the subclass's) do not and keep an explicit receiver part.
    """
    qualname = getattr(func, "__qualname__", "") or ""
    owner = qualname.rsplit(".", 1)[0] if "." in qualname else ""
    if owner != getattr(cls, "__qualname__", ""):
        return False
    module = getattr(func, "__module__", None) or type(func).__module__
    return module == getattr(cls, "__module__", None)


def _function_is_reachable(func):
    """
    Whether a plain (non-``<locals>``) function or bound method is the very object its
    module holds under its qualified name (or a decorator wrapper around it), or a nested
    one uses its loaded module's namespace (or an empty one) as its globals. A function
    built by ``exec``/``eval`` in an ad-hoc namespace,
    or one whose ``__qualname__`` was reassigned after creation, is not identified by the
    name it claims: two such functions of different behaviour would otherwise share the
    module-level rendering (and, for a module function, the whole-module source hash).
    """
    raw = getattr(func, "__func__", func)
    module_name = getattr(raw, "__module__", None)
    module = sys.modules.get(module_name) if module_name else None
    qualname = getattr(raw, "__qualname__", "") or ""
    if "<" in qualname:
        # The caller's code fingerprint identifies nested code; what remains is its
        # globals, which must be its own module's namespace, or an empty namespace
        # (a types.FunctionType built on {} can only fall back to the builtins, so
        # its code is its whole behaviour), not a made-up dict carrying values.
        globals_dict = getattr(raw, "__globals__", None)
        if globals_dict is None:
            return False
        if module is not None and globals_dict is vars(module):
            return True
        return isinstance(globals_dict, dict) and set(globals_dict) <= {"__builtins__"}
    if module is None:
        return False
    try:
        target = module
        for part in qualname.split("."):
            target = vars(target)[part]
    except Exception:
        return False
    if target is raw or getattr(target, "__func__", None) is raw or getattr(target, "func", None) is raw:
        return True
    if isinstance(target, property):
        return raw in (target.fget, target.fset, target.fdel)
    # The object stored under this name is a decorator's wrapper around raw (the
    # original function of a decorated module-level cleaner): reachable through it,
    # by its __wrapped__ chain or by a closure cell holding raw.
    wrapped = getattr(target, "__wrapped__", None)
    seen = set()
    while wrapped is not None and id(wrapped) not in seen:
        if wrapped is raw:
            return True
        seen.add(id(wrapped))
        wrapped = getattr(wrapped, "__wrapped__", None)
    for cell in getattr(target, "__closure__", None) or ():
        try:
            if cell.cell_contents is raw:
                return True
        except ValueError:
            continue
    return False


def _dataclass_config_repr(value, _seen, _depth):
    """
    Render a dataclass instance from all its fields, including fields declared ``repr=False``
    (whose generated repr hides them), in field order. Extra instance state beyond the fields
    is rendered too, so the rendering matches the generated repr when every field is shown
    and no extra state is set. A factory-defined dataclass is unidentifiable (None): its
    methods and class attributes may close over the factory instead of reading its fields,
    and identifying that behaviour piecemeal is not attempted.
    """
    try:
        if _class_is_factory_defined(type(value)):
            return None
        if not _type_is_python_defined(type(value)):
            return None
        parts = []
        covered = set()
        for field in dataclasses.fields(value):
            covered.add(field.name)
            # Field values keep the spelling of the generated repr (singleton-tuple comma, plain
            # set spelling, empty set/frozenset) that the 0.1.0 key used, or existing caches miss.
            text = _stable_config_repr(
                getattr(value, field.name), set(_seen), _depth + 1, _repr_spelling=True
            )
            if text is None:
                return None
            parts.append(f"{field.name}={text}")
        state = getattr(value, "__dict__", None)
        if isinstance(state, dict):
            for key, item in state.items():
                if key in covered:
                    continue
                # Extra state is not in the generated repr, so it keeps the shared spelling.
                text = _stable_config_repr(item, set(_seen), _depth + 1)
                if text is None:
                    return None
                parts.append(f"extra {key!r}={text}")
        for slot_name, slot_value in _slot_values(value).items():
            attr = slot_name.rsplit(".", 1)[-1]
            if attr in covered or any(attr.endswith(name) for name in covered if name.startswith("__")):
                continue
            text = _stable_config_repr(slot_value, set(_seen), _depth + 1)
            if text is None:
                return None
            parts.append(f"extra {slot_name}={text}")
        # A module-level dataclass is identified by its class, as before: its methods are
        # fixed by that class definition, so its fields are its configuration here.
        return f"{type(value).__qualname__}({', '.join(parts)})"
    except Exception:
        return None


def _object_config_repr(value, _seen, _depth):
    """
    Render an object from the state it explicitly stores (``__dict__`` and/or ``__slots__``), or
    None when it stores none that way: an unknown object's repr may hide its configuration
    (a custom ``__repr__``, a field declared ``repr=False`` at a higher level, state kept
    elsewhere), so it is never trusted as identification. An object of a factory-defined
    class is likewise unidentifiable (None): its methods may close over the factory and
    read class attributes instead of instance state, which its stored state does not show.
    """
    try:
        state = getattr(value, "__dict__", None)
        if not isinstance(state, dict):
            state = None
        slot_values = _slot_values(value)
        has_slots = False
        for owner in type(value).__mro__:
            slots = owner.__dict__.get("__slots__") or ()
            if isinstance(slots, str):
                slots = (slots,)
            if any(slot not in ("__dict__", "__weakref__") for slot in slots):
                has_slots = True
                break
    except Exception:
        return None
    if state is None and not slot_values and not has_slots:
        return None
    if _class_is_factory_defined(type(value)):
        return None
    if type(value) is not types.SimpleNamespace and not _type_is_python_defined(type(value)):
        # A native type may carry its real state inside an empty __dict__ (a tensor's data, a
        # StringIO's buffer): its __dict__/__slots__ are not its complete configuration.
        return None
    parts = []
    try:
        # The dict=/slots= wrappers are synthetic, not a dataclass field, so the state they
        # hold keeps the shared spelling (see _callable_extras_text).
        if state is not None:
            text = _stable_config_repr(state, set(_seen), _depth + 1)
            if text is None:
                return None
            parts.append(f"dict={text}")
        if slot_values:
            text = _stable_config_repr(slot_values, set(_seen), _depth + 1)
            if text is None:
                return None
            parts.append(f"slots={text}")
    except Exception:
        return None
    if not parts:
        parts.append("slots={}")
    return f"{type(value).__module__}.{type(value).__qualname__}({', '.join(parts)})"


def _stable_config_repr(value, _seen=None, _depth=0, _repr_spelling=False):
    """
    Repr of a cleaner configuration value that is stable across calls and processes, or None when
    the value cannot be identified that way (a cycle, nesting too deep, an empty closure cell, or
    a value whose configuration cannot be read from it explicitly). Functions, classes and modules
    are identified by qualified name, a nested function or lambda by its code as well, and a
    function, bound method or partial by the closure, defaults and bound object it carries too;
    containers are rebuilt in a canonical order so that e.g. a set's iteration order cannot
    masquerade as a different configuration. Plain built-ins render exactly as their repr, as
    before; dataclasses render all their fields and other objects the state in their
    ``__dict__``/``__slots__``, and any other object type is not identified by its repr at all,
    however harmless that repr looks -- except exact ``datetime``/``decimal``/``re.Pattern``/
    ``pathlib`` scalars, whose repr is the whole value. A factory-defined class (see
    ``_class_is_factory_defined``) is
    never identified here: a class value, an instance of one, a bound method or built-in
    bound to one, and a ``staticmethod``/``classmethod``/``property`` descriptor are all
    None, so a cleaner using one is rebuilt afresh instead of risking a shared key.
    ``_repr_spelling`` is set only for dataclass field values, whose containers keep the
    spelling (and, for sets, the iteration order) of the generated dataclass repr (the
    0.1.0 key); every other context keeps the shared container spelling, and the spelling
    does not cross into subclass containers (a namedtuple field excepted: it keeps its
    generated-repr spelling) or into the synthetic wrappers of callables and objects.
    """
    if isinstance(value, Enum):
        # Before the primitive branch below, whose repr an IntEnum/StrEnum member would
        # otherwise take. A plain enum member's repr (class, member, value) is its former
        # rendering; a factory-defined enum, one carrying extra member attributes, or one
        # defining custom methods may clean through behaviour that repr hides, so it has none.
        if _class_is_factory_defined(type(value)):
            return None
        member_dict = getattr(value, "__dict__", None)
        if isinstance(member_dict, dict) and set(member_dict) - {"_name_", "_sort_order_", "_value_", "__objclass__"}:
            return None
        for owner in type(value).__mro__:
            if owner is Enum:
                break
            if getattr(owner, "__module__", None) == "builtins":
                # A builtin mixin (str, bytes) is not custom enum behaviour: str.maketrans
                # is a staticmethod there, and counting it would reject every StrEnum.
                continue
            if any(
                (inspect.isfunction(member) or isinstance(member, (classmethod, staticmethod, property)))
                and not attr_name.startswith("_")
                for attr_name, member in owner.__dict__.items()
            ):
                return None
        try:
            text = repr(value)
        except Exception:
            return None
        return None if _ADDRESS_RE.search(text) else text
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        if value is not None and type(value) not in (bool, int, float, complex, str, bytes):
            # A subclass instance renders with its class, as a container subclass does:
            # its plain value alone would share a key with plain values and with other
            # subclasses whose methods (an overridden upper()) clean differently. It
            # carries no extra state of its own and its class is reachable: a
            # factory-made subclass may clean through class attributes its name does
            # not identify, so it is unidentifiable instead.
            try:
                if _class_is_factory_defined(type(value)):
                    return None
                if getattr(value, "__dict__", None) or _slot_values(value):
                    return None
                # The base type's repr, not value's: a subclass may override __repr__
                # (numpy.str_ does), which would double-wrap or destabilize the value.
                base_type = next(
                    t for t in (bool, int, float, complex, str, bytes) if isinstance(value, t)
                )
                return f"{type(value).__module__}.{type(value).__qualname__}({cast(Any, base_type).__repr__(value)})"
            except Exception:
                return None
        return repr(value)
    if value is Ellipsis or value is NotImplemented:
        return repr(value)
    if type(value) in _REPR_EXACT_TYPES:
        # Exact pathlib instances render by repr too, instead of through their
        # version-specific internal slots.
        try:
            text = repr(value)
        except Exception:
            return None
        if isinstance(value, re.Pattern) and (
            type(value.pattern) not in (str, bytes) or repr(value.pattern) not in text
        ):
            # The repr of a long pattern is cut at 200 characters: two patterns differing
            # past the cut would share a key, so such a pattern is not identified; nor is one
            # compiled from a str or bytes subclass, whose repr may hide its value.
            return None
        return None if _ADDRESS_RE.search(text) else text
    if inspect.ismodule(value):
        # A module built by hand (types.ModuleType(...)) is not the loaded module of its
        # name: another object of the same name may carry different attributes.
        module_name = getattr(value, "__name__", None)
        loaded = sys.modules.get(module_name) if isinstance(module_name, str) else None
        return f"<module {module_name}>" if loaded is value else None
    if inspect.isfunction(value) or inspect.ismethod(value):
        if not _function_is_reachable(value):
            return None
        qualname = value.__qualname__
        if "<" in qualname:
            # A lambda or nested function: its name is not unique (two factory calls can capture
            # different lambdas of the same name), so its code identifies it too
            code = getattr(value, "__code__", None)
            fingerprint = _code_fingerprint(code, _depth) if code is not None else ""
            if fingerprint is None:
                return None
            base = f"<function {value.__module__}.{qualname} {fingerprint}>" if fingerprint else \
                f"<function {value.__module__}.{qualname}>"
        else:
            base = f"<function {value.__module__}.{qualname}>"
        extras = _callable_bound_extras(value, qualname)
        if extras is None:
            return None
        if inspect.ismethod(value):
            self_obj = getattr(value, "__self__", None)
            if self_obj is not None and not inspect.ismodule(self_obj):
                if inspect.isclass(self_obj):
                    # The defining class receiver is named by the method qualname, as
                    # before. A factory-defined one is not identified at all: two calls
                    # of one factory make classes of the same name whose class attributes
                    # and assigned methods may differ (a staticmethod assigned here cleans
                    # differently from a classmethod), so the bound method is uncacheable.
                    # A subclass receiver of an inherited classmethod is not named by the
                    # base qualname either (cls is the subclass), so it is rendered.
                    if _class_is_factory_defined(self_obj):
                        return None
                    if not _name_identifies_receiver(value, self_obj):
                        extras = [("self", self_obj), *extras]
                else:
                    if _class_is_factory_defined(type(self_obj)):
                        return None
                    extras = [("self", self_obj), *extras]
        return _callable_extras_text(base, extras, value, _seen, _depth)
    if inspect.isbuiltin(value):
        self_obj = getattr(value, "__self__", None)
        if inspect.ismodule(self_obj):
            # A plain built-in function (len): its repr holds no address and names it, as before
            try:
                text = repr(value)
            except Exception:
                return None
            return None if _ADDRESS_RE.search(text) else text
        qualname = getattr(value, "__qualname__", None) or getattr(value, "__name__", "")
        if self_obj is not None and inspect.isclass(self_obj):
            if _class_is_factory_defined(self_obj):
                # Bound to a factory-made class (Lookup.fromkeys): its name is
                # shared by every call of the factory, whose class attributes and
                # assigned methods may differ, so it is uncacheable rather than rendered.
                return None
            # An ordinary class receiver is named by the rendering below: the module
            # falls back to the receiver class's own module (a directly passed
            # float.fromhex keeps its 0.1.0 name, builtins.float.fromhex), and the
            # qualname is the receiver-qualified name. Only a receiver the name does
            # not identify (an inherited built-in bound to a subclass, whose spelled
            # module is builtins rather than the subclass's) is rendered explicitly.
            module = getattr(value, "__module__", None) or self_obj.__module__
            extras = []
            if not _name_identifies_receiver(value, self_obj):
                extras.append(("self", self_obj))
            return _callable_extras_text(f"<function {module}.{qualname}>", extras, value, _seen, _depth)
        module = getattr(value, "__module__", None) or (type(self_obj).__module__ if self_obj is not None else None)
        extras = []
        if self_obj is not None and not inspect.ismodule(self_obj):
            if _class_is_factory_defined(type(self_obj)):
                return None
            extras.append(("self", self_obj))
        return _callable_extras_text(f"<function {module}.{qualname}>", extras, value, _seen, _depth)
    if inspect.isroutine(value):
        # A remaining routine is a descriptor (str.upper, object.__init__): a singleton named by
        # its class, whose repr holds no address
        try:
            text = repr(value)
        except Exception:
            return None
        return None if _ADDRESS_RE.search(text) else text
    if isinstance(value, functools.partial):
        if type(value) is not functools.partial:
            # A subclass may override __call__ or carry state: the target and arguments alone
            # do not identify how it cleans.
            return None
        extras = [("func", value.func), ("args", value.args), ("keywords", value.keywords or {})]
        state = getattr(value, "__dict__", None)
        if isinstance(state, dict) and state:
            extras.append(("dict", state))
        return _callable_extras_text("functools.partial", extras, value, _seen, _depth)
    if isinstance(value, (staticmethod, classmethod, property)):
        # A descriptor object captured by itself (Lookup.__dict__["render"], say): on a
        # factory class its binding kind and wrapped function are part of its behaviour
        # and are not identified here, so it is uncacheable like the class itself.
        return None
    if inspect.isclass(value):
        if _class_is_factory_defined(value):
            # Two factory calls create distinct classes of one shared name whose methods
            # close over different factory variables and whose class attributes differ;
            # that behaviour is not rendered piecemeal, the class is uncacheable.
            return None
        return f"<class {value.__module__}.{value.__qualname__}>"
    if inspect.iscode(value):
        fingerprint = _code_fingerprint(value, _depth)
        return None if fingerprint is None else "<code {} {}>".format(value.co_name, fingerprint)
    if _depth > 8:
        return None
    if _seen is None:
        _seen = set()
    if id(value) in _seen:
        return None
    _seen.add(id(value))
    prefix = ""
    try:
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            # A subclass renders with its type; one carrying instance state beyond its items is
            # not identified by them.
            exact = type(value) in (dict, list, tuple, set, frozenset)
            if not exact and (
                getattr(value, "__dict__", None)
                or _slot_values(value)
                or _class_is_factory_defined(type(value))
            ):
                # State beyond the items, or a factory-made subclass whose methods may
                # close over the factory: the items alone do not identify it.
                return None
            prefix = "" if exact else f"{type(value).__module__}.{type(value).__qualname__}"
            # Only an exact container propagates the repr spelling to its items: a subclass
            # container renders with its type prefix, never as its plain repr, so its items
            # keep the shared spelling they had before. A namedtuple in a dataclass field
            # is the exception below, where its generated repr spelling is the 0.1.0 key.
            child_repr_spelling = _repr_spelling and exact
        if isinstance(value, dict):
            items = []
            # Insertion order is part of the configuration: a cleaner may apply its items in order.
            for key in value:
                key_text = _stable_config_repr(key, set(_seen), _depth + 1, _repr_spelling=child_repr_spelling)
                value_text = _stable_config_repr(
                    value[key], set(_seen), _depth + 1, _repr_spelling=child_repr_spelling
                )
                if key_text is None or value_text is None:
                    return None
                items.append(f"{key_text}: {value_text}")
            if isinstance(value, collections.defaultdict):
                # The factory is part of the configuration: defaultdict(list) and
                # defaultdict(set) with the same items must not share a key
                factory_text = _stable_config_repr(
                    value.default_factory, set(_seen), _depth + 1, _repr_spelling=child_repr_spelling
                )
                if factory_text is None:
                    return None
                return prefix + f"(default_factory={factory_text})" + "{" + ", ".join(items) + "}"
            return prefix + "{" + ", ".join(items) + "}"
        if isinstance(value, (list, tuple)):
            # A namedtuple held in a dataclass field keeps the spelling of its generated
            # repr (Point(x=1)), which is what the 0.1.0 dataclass repr key used, and its
            # items keep that spelling too. Outside a field it renders by its type prefix,
            # as the 0.1.0 container rendering did. Extra state was rejected just above.
            named_fields = None
            item_spelling = child_repr_spelling
            if _repr_spelling and isinstance(value, tuple):
                fields = getattr(type(value), "_fields", None)
                if (
                    isinstance(fields, tuple)
                    and len(fields) == len(value)
                    and all(isinstance(field, str) for field in fields)
                ):
                    named_fields = fields
                    item_spelling = True
            items = [
                _stable_config_repr(item, set(_seen), _depth + 1, _repr_spelling=item_spelling)
                for item in value
            ]
            if any(item is None for item in items):
                return None
            if named_fields is not None:
                rendered = ", ".join(f"{field}={text}" for field, text in zip(named_fields, items, strict=False))
                return f"{type(value).__name__}({rendered})"
            opening, closing = ("[", "]") if isinstance(value, list) else ("(", ")")
            singleton = "," if _repr_spelling and type(value) is tuple and len(items) == 1 else ""
            return prefix + opening + ", ".join(items) + singleton + closing
        if isinstance(value, (set, frozenset)):
            if _repr_spelling and type(value) in (set, frozenset):
                # The generated repr spells a plain set {...} and an empty set()/frozenset(),
                # in the set's own iteration order: that order is part of the 0.1.0 keyed
                # configuration (a cleaner may use next(iter(ids))), so it is kept here
                # rather than sorted. Outside a dataclass field sets keep the sorted,
                # tagged spelling they had in 0.1.0.
                items = []
                for item in value:
                    text = _stable_config_repr(item, set(_seen), _depth + 1, _repr_spelling=True)
                    if text is None:
                        return None
                    items.append(text)
                if not items:
                    return type(value).__name__ + "()"
                if isinstance(value, set):
                    return "{" + ", ".join(items) + "}"
                return "frozenset({" + ", ".join(items) + "})"
            items = sorted(
                text
                for text in (
                    _stable_config_repr(item, set(_seen), _depth + 1, _repr_spelling=child_repr_spelling)
                    for item in value
                )
                if text is not None
            )
            if len(items) != len(value):
                return None
            # Tagged, so that set(), frozenset() and {} differ
            return (prefix or type(value).__name__) + "({" + ", ".join(items) + "})"
        if dataclasses.is_dataclass(value):
            return _dataclass_config_repr(value, _seen, _depth)
        return _object_config_repr(value, _seen, _depth)
    except Exception:
        return None
    finally:
        _seen.discard(id(value))


def _const_text(value, _depth=0):
    # _depth is the nesting budget shared with _stable_config_repr: each nested code object,
    # tuple or frozenset constant spends one level, and past the budget the constant (hence
    # the code fingerprint) is unidentifiable and reported as None instead of growing wider
    # at every level through re-escaping. Leaf values keep their own depth rule in
    # _stable_config_repr, so primitives inside a code object at the budget limit still render.
    if inspect.iscode(value):
        fingerprint = _code_fingerprint(value, _depth)
        return None if fingerprint is None else "<code {} {}>".format(value.co_name, fingerprint)
    if isinstance(value, tuple):
        if _depth > 8:
            return None
        items = [_const_text(item, _depth + 1) for item in value]
        return None if any(item is None for item in items) else "(" + ", ".join(items) + ")"
    if isinstance(value, frozenset):
        if _depth > 8:
            return None
        items = [_const_text(item, _depth + 1) for item in value]
        return None if any(item is None for item in items) else "frozenset({" + ", ".join(sorted(items)) + "})"
    # A leaf that cannot be identified (an opaque object constant) is None, never a shared
    # placeholder: two code objects differing only in such a constant must not share a
    # fingerprint. Exact date/Decimal constants render by their repr, as they did in 0.1.0.
    return _stable_config_repr(value, _depth=_depth)


def _code_fingerprint(code, _depth=0):
    # co_consts may hold nested code objects whose repr contains a memory address, so constants
    # are rendered recursively instead of repr'd directly. None when they cannot be rendered
    # (e.g. nested tuple constants deeper than the recursion limit, or nesting past the
    # budget above), so the caller treats the code as unidentifiable instead of crashing or
    # collapsing distinct constants together.
    if _depth > 8:
        return None
    try:
        consts = tuple(_const_text(const, _depth + 1) for const in code.co_consts)
        if any(const is None for const in consts):
            return None
        return repr((code.co_code, consts, code.co_names, code.co_varnames))
    except Exception:
        return None


def _callable_config_parts(func):
    """
    Configuration bound to a callable object: closure cells, defaults, partial arguments and the
    state of a callable instance or bound method's object. Two factory-made clean closures share
    name and module source but capture different values ("a:" vs "b:"), so this is what tells
    their cached outputs apart. Returns (parts, identifiable); when a bound value cannot be
    identified stably, identifiable is False and the caller must not reuse a cached result.
    """
    parts = []
    identifiable = True

    def add(label, value):
        nonlocal identifiable
        try:
            text = _stable_config_repr(value)
        except Exception:
            text = None
        if text is None:
            identifiable = False
        else:
            parts.append(f"{label}={text}")

    if inspect.isfunction(func) or inspect.ismethod(func):
        # A function its module cannot be reached under its claimed name (exec/eval
        # product, reassigned __qualname__) is not identified by that name or by the
        # whole-module source _func_signature hashes for it.
        try:
            if not _function_is_reachable(func):
                identifiable = False
        except Exception:
            identifiable = False
    defaults = getattr(func, "__defaults__", None)
    if defaults:
        add("defaults", defaults)
    kwdefaults = getattr(func, "__kwdefaults__", None)
    if kwdefaults:
        add("kwdefaults", kwdefaults)
    closure = getattr(func, "__closure__", None)
    if closure:
        cells = []
        for cell in closure:
            try:
                cells.append(cell.cell_contents)
            except ValueError:
                identifiable = False
        else:
            add("closure", tuple(cells))
    if isinstance(func, functools.partial):
        if type(func) is not functools.partial:
            # A subclass may override __call__: its target and arguments alone do not
            # identify how it cleans. An exact partial's rendering is unchanged.
            identifiable = False
        add("partial_func", func.func)
        add("partial_args", func.args)
        add("partial_keywords", func.keywords or {})
    if inspect.isfunction(func) or inspect.ismethod(func) or isinstance(func, functools.partial):
        # Attributes set on the function/partial itself; a plain one has an empty __dict__.
        try:
            func_state = vars(func)
        except Exception:
            func_state = {}
        if isinstance(func_state, dict) and func_state:
            add("func_state", func_state)
    self_obj = getattr(func, "__self__", None)
    if self_obj is not None and inspect.isclass(self_obj) and (
        _class_is_factory_defined(self_obj) or not _name_identifies_receiver(func, self_obj)
    ):
        # A class receiver the callable's name alone does not identify: a factory-defined
        # class (rendered as None, so add() marks this callable unidentifiable), a
        # built-in bound to a subclass class whose name _func_signature spells with the
        # wrong module, or a Python classmethod inherited by a subclass (bound to the
        # subclass, spelled with the base qualname). An ordinary receiver its name does
        # identify -- float.fromhex, dict.fromkeys, the defining class's own classmethod
        # -- adds nothing, keeping the 0.1.0 key of a directly passed callable.
        add("self", self_obj)
    elif self_obj is not None and not inspect.ismodule(self_obj) and not inspect.isclass(self_obj):
        add("self_type", type(self_obj))
        state = getattr(self_obj, "__dict__", None)
        if isinstance(state, dict):
            add("self_state", state)
        try:
            self_slots = _slot_values(self_obj)
        except Exception:
            identifiable = False
            self_slots = {}
        if self_slots:
            add("self_slots", self_slots)
        if not isinstance(state, dict) and not self_slots:
            # A native owner (dict.get, str.format): its value is its configuration, and one whose
            # repr cannot identify it makes the cleaner unidentifiable.
            add("self_value", self_obj)
        elif type(self_obj) is not types.SimpleNamespace and not _type_is_python_defined(type(self_obj)):
            # Its __dict__/__slots__ do not account for a native owner's internal state
            # (a StringIO's buffer behind its empty __dict__): identify it by its value,
            # which such an owner cannot be, making the cleaner unidentifiable.
            add("self_value", self_obj)
    if not (
        inspect.isfunction(func) or inspect.ismethod(func) or inspect.isbuiltin(func)
        or isinstance(func, functools.partial)
    ):
        # A callable instance: its type and __dict__/__slots__ state are its configuration.
        add("type", type(func))
        try:
            add("state", vars(func))
        except TypeError:
            pass
        try:
            slot_values = _slot_values(func)
        except Exception:
            identifiable = False
            slot_values = {}
        if slot_values:
            add("slots", slot_values)
        if type(func) not in (types.MethodDescriptorType, types.WrapperDescriptorType) \
                and not _type_is_python_defined(type(func)):
            # A native callable instance (operator.itemgetter, an lru_cache wrapper) keeps
            # its configuration inside, where neither __dict__/__slots__ nor the type name
            # can see it. The exact descriptor types (str.upper) are singletons already
            # named by the signature.
            identifiable = False
    return parts, identifiable


def _slot_values(obj):
    """
    Read the values an object stores in ``__slots__``, along its whole class hierarchy.
    Private slots (``__name``) are stored under their mangled name (``_Class__name``) and are
    read under it. Slots left unset are skipped.
    """
    values = {}
    for owner in type(obj).__mro__:
        slots = owner.__dict__.get("__slots__") or ()
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            name = slot
            if slot.startswith("__") and not slot.endswith("__"):
                name = f"_{owner.__name__.lstrip('_')}{slot}"
            try:
                values[f"{owner.__qualname__}.{name}"] = getattr(obj, name)
            except AttributeError:
                continue
    return values


def _func_signature(func):
    """
    Identify a preprocessing function by name, code and bound configuration.
    :returns: (name, hash, config_hash); hash is None when the callable's configuration cannot be
              identified stably, in which case no cached result may be reused for it.
    For a function defined in an importable module, the whole module source is hashed so that
    editing a helper it calls also invalidates the cache. Nested functions (factory-made
    cleaners, lambdas) additionally hash their own code object, because several distinct
    closures can share a name and the module source. The built-in text cleaner also includes its
    expression module and tokenizer dependency versions. Other imported helpers
    are not tracked; use force_rebuild=True after changing them.
    """
    source_target = func.func if isinstance(func, functools.partial) else func
    if not (inspect.isfunction(source_target) or inspect.ismethod(source_target) or inspect.isbuiltin(source_target)):
        # A callable instance: identify it by its class and its __call__ code. Fetching __call__
        # itself rather than testing callability, so B004's callable() would lose that code identity.
        try:
            source_target = type(func).__call__
        except AttributeError:
            source_target = func
    module_name = getattr(func, "__module__", None) or getattr(type(func), "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if isinstance(func, functools.partial):
        target = func.func
        qualname = "partial({}.{})".format(
            getattr(target, "__module__", type(target).__module__),
            getattr(target, "__qualname__", type(target).__qualname__),
        )
        module_name = module_name or type(func).__module__
    elif qualname is None:
        owner = type(func)
        qualname = "{}.{}".format(getattr(owner, "__qualname__", owner.__name__), "__call__")
    name = f"{module_name}.{qualname}" if module_name else qualname
    module = inspect.getmodule(source_target)
    try:
        if module is not None and module.__name__ != "__main__":
            source = inspect.getsource(module)
        else:
            source = inspect.getsource(source_target)
    except (OSError, TypeError):
        code = getattr(source_target, "__code__", None)
        source = _code_fingerprint(code) if code is not None else qualname
        if source is None:
            return name, None, None
    if "<locals>" in qualname:
        code = getattr(source_target, "__code__", None)
        if code is not None:
            fingerprint = _code_fingerprint(code)
            if fingerprint is None:
                return name, None, None
            source += "\ncode:" + fingerprint
    try:
        config_parts, identifiable = _callable_config_parts(func)
    except Exception:
        return name, None, None
    if not identifiable:
        return name, None, None
    config_hash = hashlib.sha1("\n".join(config_parts).encode("utf8")).hexdigest()
    if config_parts:
        source += "\nconfiguration:\n" + "\n".join(config_parts)
    if getattr(source_target, "__module__", None) == "nlplay.features.text_cleaner":
        source += inspect.getsource(text_expressions)
        for dependency in ("blingfire", "beautifulsoup4"):
            try:
                source += importlib.metadata.version(dependency)
            except importlib.metadata.PackageNotFoundError:
                source += "missing:" + dependency
    return name, hashlib.sha1(source.encode("utf8")).hexdigest(), config_hash


def _atomic_write(path, write_func):
    tmp_path = "{}.tmp{}".format(path, os.getpid())
    try:
        write_func(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def preprocess_csv(
    csv_file,
    preprocess_func,
    text_col=0,
    header=0,
    sep=",",
    encoding="utf8",
    ncore=3,
    cache_dir=None,
    force_rebuild=False,
):
    """
    Apply preprocess_func to the text column of csv_file and cache the result as a csv
    with the same layout, so it can be passed to any loader in place of the original
    file (without its preprocess_func). The cache is rebuilt whenever the source file or
    the function code changes, and the stale copy made by the same function is removed.
    :param text_col: position of the text column, or a list of positions (both sentences of a pair dataset)
    :param cache_dir: folder of the cleaned files, defaults to
                      {data_cache_path}/preprocessed/<source folder name>
    :return: path of the cleaned csv file
    """
    if cache_dir is None:
        cache_dir = os.path.join(
            get_cache_folder(), PREPROCESSED_FOLDER, Path(csv_file).resolve().parent.name
        )
    func_name, func_hash, config_hash = _func_signature(preprocess_func)
    stem = Path(csv_file).stem
    # A callable whose bound configuration cannot be identified stably (its hash is None) must
    # never reuse another configuration's cached file: it is cleaned afresh into a unique file
    # that no later call can hit by accident.
    cacheable = func_hash is not None
    meta = None
    meta_file = None
    if cacheable:
        meta = {
            "source": _file_signature(csv_file),
            "func": func_name,
            "func_hash": func_hash,
            "text_col": text_col,
            "header": header,
            "sep": sep,
            "encoding": encoding,
        }
        # func_config is stored in the metadata for stale-copy grouping but excluded from the
        # key, so the filename of a plain named cleaner (empty configuration) is unchanged.
        key = hashlib.sha1(json.dumps(meta, sort_keys=True).encode("utf8")).hexdigest()[:12]
        meta["func_config"] = config_hash
        out_file = os.path.join(cache_dir, "{}.{}.csv".format(stem, key))
        meta_file = out_file + ".json"
    else:
        logger.debug("Preprocessing %s with %s without caching: its configuration cannot be identified", csv_file, func_name)
        out_file = os.path.join(cache_dir, "{}.{}.csv".format(stem, uuid4().hex))

    if cacheable and meta_file is not None and os.path.exists(out_file) and os.path.exists(meta_file) \
            and not force_rebuild:
        logger.info("Loading preprocessed data : {}".format(out_file))
        return out_file

    logger.info("Preprocessing {} with {}...".format(csv_file, func_name))
    os.makedirs(cache_dir, exist_ok=True)

    df = pd.read_csv(csv_file, sep=sep, encoding=encoding, header=header)
    # Pair datasets clean both sentences
    for col in [text_col] if isinstance(text_col, int) else text_col:
        # Empty documents are read as NaN, which text cleaners can't handle
        text = df[df.columns[col]].fillna("")
        df[df.columns[col]] = parallelApply(text, preprocess_func, ncore)
    _atomic_write(
        out_file,
        lambda path: df.to_csv(
            path, sep=sep, encoding=encoding, header=header is not None, index=False
        ),
    )
    if cacheable and meta is not None:
        # The metadata is written last, it marks the csv file as complete
        _atomic_write(meta_file, lambda path: Path(path).write_text(json.dumps(meta, indent=2), encoding="utf8"))
        # Only now that the replacement csv and its metadata are committed is the stale copy of
        # this very source, function, configuration and reading arguments dropped: a failed
        # rebuild above keeps the last successful file (and every other configuration's file) in
        # place. Best effort, so that an unreadable stale metadata file cannot fail a
        # preprocessing that succeeded. The arguments are part of the cache key, so a copy made
        # with other arguments is another call's output, not a stale copy of this one; a metadata
        # file that does not record them (written before they were stored) can never show its
        # copy was made with the same arguments and is kept.
        # JSON round-trip so a tuple of columns compares equal to the list loaded from metadata
        current_args = {key: json.loads(json.dumps(meta[key])) for key in ("text_col", "header", "sep", "encoding")}
        for old_meta_file in glob.glob(os.path.join(cache_dir, glob.escape(stem) + ".*.csv.json")):
            # meta_file is set whenever cacheable, as is meta above
            if os.path.abspath(old_meta_file) == os.path.abspath(cast(str, meta_file)):
                continue
            try:
                with open(old_meta_file, encoding="utf8") as f:
                    old_meta = json.load(f)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                logger.debug("Keeping unreadable preprocessed metadata %s: %s", old_meta_file, error)
                continue
            if not isinstance(old_meta, dict):
                continue
            old_source = old_meta.get("source")
            old_source_path = old_source.get("path") if isinstance(old_source, dict) else None
            if (
                old_source_path == meta["source"]["path"]
                and old_meta.get("func") == func_name
                and old_meta.get("func_config", _EMPTY_CONFIG_HASH) == config_hash
                and all(key in old_meta and old_meta[key] == value for key, value in current_args.items())
            ):
                for path in (old_meta_file[: -len(".json")], old_meta_file):
                    try:
                        os.remove(path)
                    except OSError as error:
                        logger.debug("Could not remove stale preprocessed file %s: %s", path, error)
    logger.info("Preprocessed data cached : {}".format(out_file))
    return out_file


_WV_BINARY_EXTS = (".npy", ".vocab.txt", ".meta.json")


def _validated_vector_dim(dim, expected_dim):
    if dim is not None and expected_dim is not None and dim != expected_dim:
        raise ValueError(f"dim={dim!r} and expected_dim={expected_dim!r} disagree")
    dim = dim if dim is not None else expected_dim
    if dim is None:
        return None
    if isinstance(dim, bool) or not isinstance(dim, numbers.Integral) or dim < 1:
        raise ValueError(f"vector dimension must be a positive integer, got {dim!r}")
    return int(dim)


def _numeric_field(field):
    if not field:
        return False
    try:
        float(field)
    except ValueError:
        return False
    return True


def _infer_vector_dim(fields):
    """
    Dimension of a headerless vectors file from its first line: tokens may contain spaces, so
    only the trailing numeric fields are certainly vector values. A first token that is itself
    numeric (or a line with no numeric field) falls back to every field after the first, which
    is the former behaviour. When the token's last word is itself numeric the split stays
    ambiguous and the caller must supply the dimension instead.
    """
    trailing = 0
    for field in reversed(fields):
        if not _numeric_field(field):
            break
        trailing += 1
    if trailing == 0 or trailing >= len(fields):
        return len(fields) - 1
    return trailing


def _vector_file_layout(vec_file, expected_dim=None):
    """
    Read the first line of a vectors file: (has_header, dim). Fasttext .vec files start with a
    "<count> <dim>" header line; a headerless file gets its dimension from expected_dim when
    given, otherwise from its first line's trailing numeric fields.
    """
    first = next(_read_vec_lines(vec_file), None)
    if not first:
        raise ValueError("No vectors found in {}".format(vec_file))
    first = first.split(" ")
    has_header = len(first) == 2 and all(p.isdigit() for p in first)
    if has_header:
        dim = int(first[1])
        if expected_dim is not None and dim != expected_dim:
            raise ValueError(
                "{} declares vectors of dimension {}, not {}".format(vec_file, dim, expected_dim)
            )
    elif expected_dim is not None:
        dim = expected_dim
    else:
        dim = _infer_vector_dim(first)
    if dim < 1:
        raise ValueError("No numeric vector values found in {}".format(vec_file))
    return has_header, dim


def load_word_vectors(vec_file, force_rebuild=False, chunk_size=50000, dim=None, expected_dim=None):
    """
    Load a Glove/Fasttext text vectors file. The first call converts it into a float32
    .npy matrix plus a .vocab.txt word list next to it, later calls memory-map the matrix.
    When the source directory is not writable and holds no valid sidecars (a read-only
    mount), the file is parsed in memory instead of failing on the sidecar writes: no
    caching happens then, but the same words, vectors and meta are returned.
    :param dim: expected dimension of the vectors; supply it when tokens may contain spaces
                (then the trailing numeric fields of a headerless file cannot be told apart
                from a numeric last word of the token on its own).
    :param expected_dim: alias of dim.
    :return: (words, vectors, meta) with vectors of shape (len(words), dim) and meta
             holding the source signature, dim and the mean/std of all the values
    """
    expected_dim = _validated_vector_dim(dim, expected_dim)
    stem = os.path.splitext(vec_file)[0]
    npy_file, vocab_file, meta_file = [stem + ext for ext in _WV_BINARY_EXTS]
    source = _file_signature(vec_file)

    meta = None
    if not force_rebuild and all(os.path.exists(p) for p in (npy_file, vocab_file, meta_file)):
        with open(meta_file, encoding="utf8") as f:
            meta = json.load(f)
        if meta["source"] != source or (expected_dim is not None and meta.get("dim") != expected_dim):
            meta = None
    if meta is None:
        try:
            meta = _convert_word_vectors(vec_file, npy_file, vocab_file, meta_file, source, chunk_size, expected_dim)
        except OSError as error:
            # EROFS is a plain OSError, not a PermissionError: a read-only mount raises it
            if not isinstance(error, PermissionError) and error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
            logger.info("Cannot write word-vector sidecars next to {} ({}), loading it in memory".format(
                vec_file, error.strerror or error))
            return _load_word_vectors_in_memory(vec_file, source, chunk_size, expected_dim)

    with open(vocab_file, encoding="utf8", newline="") as f:
        words = f.read().split("\n")[:-1]
    vectors = np.load(npy_file, mmap_mode="r")
    return words, vectors, meta


def _load_word_vectors_in_memory(vec_file, source, chunk_size=50000, expected_dim=None):
    """
    Parse a vectors file without sidecars, with the same validity rules as _convert_word_vectors: rows are
    parsed in chunks of chunk_size into one preallocated float32 array, so memory stays close to the result.
    """
    has_header, dim = _vector_file_layout(vec_file, expected_dim)
    # Count only the rows the parser below keeps: after the optional header, the lines whose
    # token (everything before the trailing dim fields) is non-empty. Blank and wordless lines
    # are skipped there, so counting every line would allocate far more than the result needs
    # for a file with many blank lines, and the returned slice would keep it all alive.
    counted = enumerate(_read_vec_lines(vec_file), start=1)
    if has_header:
        next(counted, None)
    n_rows = sum(1 for _, line in counted if line.rsplit(" ", dim)[0])

    vectors = np.empty((n_rows, dim), dtype=np.float32)
    words, total, total_sq = [], 0.0, 0.0

    def flush(chunk_words, tails):
        nonlocal total, total_sq
        values = np.array(" ".join(tails).split(" "), dtype=np.float32).reshape(-1, dim)
        if len(words) + len(values) > n_rows:
            # The file gained valid rows between the counting and parsing passes (for
            # example a blank line became a vector): fail clearly instead of writing
            # past the allocation (which NumPy silently drops for one-row chunks) or
            # returning words without their vectors.
            raise ValueError(
                "{} changed while reading: counted {} valid rows but parsed more".format(vec_file, n_rows)
            )
        vectors[len(words) : len(words) + len(values)] = values
        words.extend(chunk_words)
        values = values.astype(np.float64)
        total += values.sum()
        total_sq += np.square(values).sum()

    lines = enumerate(_read_vec_lines(vec_file), start=1)
    if has_header:
        next(lines, None)
    chunk_words, tails = [], []
    for line_no, line in lines:
        # Split from the right: some Glove tokens contain spaces
        parts = line.rsplit(" ", dim)
        if not parts[0]:
            continue
        if len(parts) != dim + 1:
            raise ValueError(
                "Line {} of {} has {} values, expected {}".format(line_no, vec_file, len(parts) - 1, dim)
            )
        chunk_words.append(parts[0])
        tails.append(parts[1] if dim == 1 else " ".join(parts[1:]))
        if len(chunk_words) == chunk_size:
            flush(chunk_words, tails)
            chunk_words, tails = [], []
    if chunk_words:
        flush(chunk_words, tails)
    if not words:
        raise ValueError("No vectors found in {}".format(vec_file))

    n_values = len(words) * dim
    mean = total / n_values
    meta = {
        "source": source,
        "dim": dim,
        "count": len(words),
        "mean": mean,
        "std": float(np.sqrt(max(total_sq / n_values - mean ** 2, 0.0))),
    }
    if len(words) != n_rows:
        # Only if the file changed between the counting pass and the parsing one: copy the
        # kept rows out so no uninitialized or over-allocated rows are returned with them
        vectors = vectors[: len(words)].copy()
    return words, vectors, meta


def _read_vec_lines(vec_file):
    # Binary read so that only "\n" ends a line: some Glove tokens hold "\r" characters
    with open(vec_file, "rb") as f:
        for raw_line in f:
            yield raw_line.decode("utf8", errors="replace").rstrip()


def _convert_word_vectors(vec_file, npy_file, vocab_file, meta_file, source, chunk_size, expected_dim=None):
    logger.info("Converting pretrained vectors to binary format : {}...".format(vec_file))
    # A leftover metadata file would validate a half-written conversion
    if os.path.exists(meta_file):
        os.remove(meta_file)

    has_header, dim = _vector_file_layout(vec_file, expected_dim)
    n_rows = -1 if has_header else 0
    with open(vec_file, "rb") as f:
        for _ in f:
            n_rows += 1

    tmp_npy = "{}.tmp{}.npy".format(os.path.splitext(npy_file)[0], os.getpid())
    # flush() reads the mapping through this closure variable and binds no reference of its own:
    # a traceback raised inside flush() keeps its frame alive, and a local or argument there
    # would keep the file mapped after the `vectors = None` below, which Windows refuses to delete.
    # Any, because the closure variable becomes None in the finally block.
    vectors: Any = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float32, shape=(n_rows, dim))
    words, total, total_sq = [], 0.0, 0.0
    lines = enumerate(_read_vec_lines(vec_file), start=1)
    if has_header:
        next(lines)

    def flush(chunk_words, tails):
        nonlocal total, total_sq
        values = np.fromstring(" ".join(tails), dtype=np.float32, sep=" ").reshape(-1, dim)
        if len(words) + len(values) > vectors.shape[0]:
            # Same guard as the in-memory loader: the file gained rows between the
            # physical-line counting pass and this parsing pass.
            raise ValueError(
                "{} changed while reading: counted {} rows but parsed more".format(vec_file, vectors.shape[0])
            )
        vectors[len(words) : len(words) + len(values)] = values
        words.extend(chunk_words)
        values = values.astype(np.float64)
        total += values.sum()
        total_sq += np.square(values).sum()

    chunk_words, tails = [], []
    try:
        for line_no, line in lines:
            # Split from the right: some Glove tokens contain spaces
            parts = line.rsplit(" ", dim)
            if not parts[0]:
                continue
            if len(parts) != dim + 1:
                raise ValueError(
                    "Line {} of {} has {} values, expected {}".format(line_no, vec_file, len(parts) - 1, dim)
                )
            chunk_words.append(parts[0])
            tails.append(parts[1] if dim == 1 else " ".join(parts[1:]))
            if len(chunk_words) == chunk_size:
                flush(chunk_words, tails)
                chunk_words, tails = [], []
        if chunk_words:
            flush(chunk_words, tails)
        vectors.flush()
        if len(words) < n_rows:
            np.save(npy_file, vectors[: len(words)])
            del vectors
            os.remove(tmp_npy)
        else:
            del vectors
            os.replace(tmp_npy, npy_file)
    finally:
        # Release the mapping before removing its file: Windows refuses to delete a mapped file
        vectors = None
        if os.path.exists(tmp_npy):
            os.remove(tmp_npy)

    if not words:
        raise ValueError("No vectors found in {}".format(vec_file))
    n_values = len(words) * dim
    mean = total / n_values
    meta = {
        "source": source,
        "dim": dim,
        "count": len(words),
        "mean": mean,
        "std": float(np.sqrt(max(total_sq / n_values - mean ** 2, 0.0))),
    }
    _atomic_write(vocab_file, lambda path: Path(path).write_text(
        "".join(w + "\n" for w in words), encoding="utf8", newline=""))
    # The metadata is written last, it marks the conversion as complete
    _atomic_write(meta_file, lambda path: Path(path).write_text(json.dumps(meta, indent=2), encoding="utf8"))
    logger.info("Conversion completed : {} vectors of dimension {}".format(len(words), dim))
    return meta


class CacheManager(object):
    """
    Class to inspect the size of the data cache folder and to remove parts of it
    """
    def __init__(self, cache_dir=None):
        self.cache_dir = get_cache_folder(cache_dir=cache_dir)

    def size(self, detailed=False):
        """
        Size of the cache, one row per top-level entry (dataset, vectors family,
        preprocessed dataset) or per file when detailed is True.
        :return: DataFrame with the entry, number of files and size in MB, largest first
        """
        rows = []
        if self.cache_dir.exists():
            for path in sorted(self.cache_dir.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(self.cache_dir)
                # Entry names use "/" on every OS, like the patterns clear() takes; rglob("*") only
                # yields paths below the cache folder, so rel.parts is never empty
                if detailed:
                    entry = rel.as_posix()
                elif rel.parts[0] == PREPROCESSED_FOLDER and len(rel.parts) > 2:
                    entry = "/".join(rel.parts[:2])
                else:
                    entry = cast(tuple[str, ...], rel.parts)[0]
                rows.append((entry, path.stat().st_size))

        # Typed column: an empty cache gives an object column on pandas 2, which round() rejects
        df = pd.DataFrame(rows, columns=["entry", "size"]).astype({"size": "int64"})
        df = df.groupby("entry", as_index=False).agg(files=("size", "count"), size=("size", "sum"))
        df["size_mb"] = (df["size"] / 1024 ** 2).round(1)
        df = df.sort_values("size", ascending=False, ignore_index=True).drop(columns="size")
        logger.info(
            "Data cache {} : {:.1f} MB in {} files".format(self.cache_dir, df["size_mb"].sum(), df["files"].sum())
        )
        return df

    def clear(self, *patterns, dry_run=False):
        """
        Remove files or folders of the cache matching the glob patterns, relative to the
        cache folder or absolute inside it.
        e.g. clear("preprocessed") / clear("YAHOO", "preprocessed/YAHOO") / clear("GLOVE/*.npy")
        :param dry_run: only return the paths that would be removed
        :return: list of the removed paths
        """
        if not patterns:
            raise ValueError("At least one pattern is required, use '*' to clear the whole cache")
        root = self.cache_dir.resolve()
        matches = []
        for pattern in patterns:
            for match in glob.glob(str(root / pattern)):
                match = Path(match).resolve()
                if match == root or root not in match.parents:
                    raise ValueError("{} is outside of the cache folder {}".format(match, root))
                if match not in matches:
                    matches.append(match)

        for match in matches:
            logger.info("{}Removing {}".format("[dry run] " if dry_run else "", match))
            if dry_run:
                continue
            if match.is_dir():
                shutil.rmtree(match)
            elif match.exists():
                match.unlink()
        return [str(m) for m in matches]
