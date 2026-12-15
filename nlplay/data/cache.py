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
import tarfile
import time
import zipfile
import zlib
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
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
                    with source.extractfile(member) as reader, (folder / Path(member.name).name).open("wb") as writer:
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
    order = sorted(positions, key=positions.get)
    if sorted(positions.values()) != list(range(len(positions))):
        raise ValueError(f"Columns of {info['dataset_name']} must be 0..{len(positions) - 1}: {positions}")
    names = hf.get("columns", order)

    with TemporaryDirectory() as download_dir:
        for partition, file_key in _PARTITIONS:
            if not info[file_key]:
                continue
            logger.info("Downloading %s %s from the Hugging Face Hub (%s)...", info["dataset_name"], partition, hf["repo"])
            df = _read_hf_split(hf, hf["splits"][partition], download_dir)
            out = {"label": _hf_labels(df[hf["label"]], label_names)}
            unescape = hf.get("unescape_newlines", False)
            out["text"] = _join_text_columns(df, hf["text"], unescape)
            if "text_pair" in positions:
                out["text_pair"] = _join_text_columns(df, hf["text_pair"], unescape)
            out = pd.DataFrame(out)
            dropped = int((out["label"] < 0).sum())
            if dropped:
                logger.info("Dropping %d %s rows without a valid label", dropped, partition)
                out = out[out["label"] >= 0]
            out = out[order]
            out.columns = names
            out.to_csv(folder / info[file_key], header=info["header"] is not None, index=False, encoding="utf8")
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


def _stable_config_repr(value, _seen=None, _depth=0):
    """
    Repr of a cleaner configuration value that is stable across calls and processes, or None when
    the value cannot be identified that way (a default object repr holding a memory address, a
    cycle, or nesting too deep). Functions, classes and modules are identified by qualified name;
    containers are rebuilt in a canonical order so that e.g. a set's iteration order cannot
    masquerade as a different configuration.
    """
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr(value)
    if inspect.ismodule(value):
        return f"<module {value.__name__}>"
    if inspect.isfunction(value) and "<" in value.__qualname__:
        # A lambda or nested function: its name is not unique (two factory calls can capture different
        # lambdas of the same name), so its code identifies it too
        return f"<function {value.__module__}.{value.__qualname__} {_code_fingerprint(value.__code__)}>"
    if inspect.isfunction(value) or inspect.ismethod(value):
        return f"<function {value.__module__}.{value.__qualname__}>"
    if inspect.isclass(value):
        return f"<class {value.__module__}.{value.__qualname__}>"
    if inspect.iscode(value):
        return "<code {} {}>".format(value.co_name, _code_fingerprint(value))
    if _depth > 8:
        return None
    if _seen is None:
        _seen = set()
    if id(value) in _seen:
        return None
    _seen.add(id(value))
    try:
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            # A subclass renders with its type; one carrying instance state beyond its items is
            # not identified by them.
            exact = type(value) in (dict, list, tuple, set, frozenset)
            if not exact and getattr(value, "__dict__", None):
                return None
            prefix = "" if exact else f"{type(value).__module__}.{type(value).__qualname__}"
        if isinstance(value, dict):
            items = []
            # Insertion order is part of the configuration: a cleaner may apply its items in order.
            for key in value:
                key_text = _stable_config_repr(key, set(_seen), _depth + 1)
                value_text = _stable_config_repr(value[key], set(_seen), _depth + 1)
                if key_text is None or value_text is None:
                    return None
                items.append(f"{key_text}: {value_text}")
            return prefix + "{" + ", ".join(items) + "}"
        if isinstance(value, (list, tuple)):
            items = [_stable_config_repr(item, set(_seen), _depth + 1) for item in value]
            if any(item is None for item in items):
                return None
            opening, closing = ("[", "]") if isinstance(value, list) else ("(", ")")
            return prefix + opening + ", ".join(items) + closing
        if isinstance(value, (set, frozenset)):
            items = sorted(
                text for text in (_stable_config_repr(item, set(_seen), _depth + 1) for item in value)
                if text is not None
            )
            if len(items) != len(value):
                return None
            # Tagged, so that set(), frozenset() and {} differ
            return (prefix or type(value).__name__) + "({" + ", ".join(items) + "})"
        text = repr(value)
    finally:
        _seen.discard(id(value))
    return None if _ADDRESS_RE.search(text) else text


def _const_text(value):
    if inspect.iscode(value):
        return "<code {} {}>".format(value.co_name, _code_fingerprint(value))
    if isinstance(value, tuple):
        return "(" + ", ".join(_const_text(item) for item in value) + ")"
    if isinstance(value, frozenset):
        return "frozenset({" + ", ".join(sorted(_const_text(item) for item in value)) + "})"
    return _stable_config_repr(value) or "<unidentifiable const>"


def _code_fingerprint(code):
    # co_consts may hold nested code objects whose repr contains a memory address, so constants
    # are rendered recursively instead of repr'd directly.
    return repr((code.co_code, tuple(_const_text(const) for const in code.co_consts), code.co_names, code.co_varnames))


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
        text = _stable_config_repr(value)
        if text is None:
            identifiable = False
        else:
            parts.append(f"{label}={text}")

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
        add("partial_func", func.func)
        add("partial_args", func.args)
        add("partial_keywords", func.keywords or {})
    self_obj = getattr(func, "__self__", None)
    if self_obj is not None and not inspect.ismodule(self_obj) and not inspect.isclass(self_obj):
        add("self_type", type(self_obj))
        state = getattr(self_obj, "__dict__", None)
        if isinstance(state, dict):
            add("self_state", state)
        self_slots = _slot_values(self_obj)
        if self_slots:
            add("self_slots", self_slots)
        if not isinstance(state, dict) and not self_slots:
            # A native owner (dict.get, str.format): its value is its configuration, and one whose
            # repr cannot identify it makes the cleaner unidentifiable.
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
        slot_values = _slot_values(func)
        if slot_values:
            add("slots", slot_values)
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
        # A callable instance: identify it by its class and its __call__ code.
        source_target = getattr(type(func), "__call__", func)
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
    if "<locals>" in qualname:
        code = getattr(source_target, "__code__", None)
        if code is not None:
            source += "\ncode:" + _code_fingerprint(code)
    config_parts, identifiable = _callable_config_parts(func)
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

    if cacheable and os.path.exists(out_file) and os.path.exists(meta_file) and not force_rebuild:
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
    if cacheable:
        # The metadata is written last, it marks the csv file as complete
        _atomic_write(meta_file, lambda path: Path(path).write_text(json.dumps(meta, indent=2), encoding="utf8"))
        # Only now that the replacement csv and its metadata are committed is the stale copy of
        # this very source, function and configuration dropped: a failed rebuild above keeps the
        # last successful file (and every other configuration's file) in place. Best effort, so
        # that an unreadable stale metadata file cannot fail a preprocessing that succeeded.
        for old_meta_file in glob.glob(os.path.join(cache_dir, glob.escape(stem) + ".*.csv.json")):
            if os.path.abspath(old_meta_file) == os.path.abspath(meta_file):
                continue
            try:
                with open(old_meta_file, encoding="utf8") as f:
                    old_meta = json.load(f)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                logger.debug("Keeping unreadable preprocessed metadata %s: %s", old_meta_file, error)
                continue
            if (
                isinstance(old_meta, dict)
                and old_meta.get("source", {}).get("path") == meta["source"]["path"]
                and old_meta.get("func") == func_name
                and old_meta.get("func_config", _EMPTY_CONFIG_HASH) == config_hash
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
    n_rows = -1 if has_header else 0
    with open(vec_file, "rb") as f:
        for _ in f:
            n_rows += 1

    vectors = np.empty((max(n_rows, 0), dim), dtype=np.float32)
    words, total, total_sq = [], 0.0, 0.0

    def flush(chunk_words, tails):
        nonlocal total, total_sq
        values = np.array(" ".join(tails).split(" "), dtype=np.float32).reshape(-1, dim)
        vectors[len(words) : len(words) + len(values)] = values
        words.extend(chunk_words)
        values = values.astype(np.float64)
        total += values.sum()
        total_sq += np.square(values).sum()

    lines = enumerate(_read_vec_lines(vec_file), start=1)
    if has_header:
        next(lines)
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
    # Blank lines are counted in n_rows but hold no vector
    return words, vectors[: len(words)], meta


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
    vectors = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float32, shape=(n_rows, dim))
    words, total, total_sq = [], 0.0, 0.0
    lines = enumerate(_read_vec_lines(vec_file), start=1)
    if has_header:
        next(lines)

    def flush(chunk_words, tails):
        nonlocal total, total_sq
        values = np.fromstring(" ".join(tails), dtype=np.float32, sep=" ").reshape(-1, dim)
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
                # Entry names use "/" on every OS, like the patterns clear() takes
                if detailed:
                    entry = rel.as_posix()
                elif rel.parts[0] == PREPROCESSED_FOLDER and len(rel.parts) > 2:
                    entry = "/".join(rel.parts[:2])
                else:
                    entry = rel.parts[0]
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
