"""Anthony Ho, ahho@stanford.edu, 8/4/2016
Last update 8/9/2016
Library functions for embarrassingly parallelization applying functions to large lists,
Pandas series, df (by row), and grouped df"""
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
try:
    from pandas.api.typing import DataFrameGroupBy, SeriesGroupBy
except ImportError:
    # pandas < 2.1
    from pandas.core.groupby import DataFrameGroupBy, SeriesGroupBy


def _n_jobs(numCores: int) -> int:
    """
    :param numCores: number of workers, negative values follow joblib: -1 → all cores, -2 → all but one.
    :returns: the actual number of workers.
    """
    if not isinstance(numCores, (int, np.integer)) or numCores == 0:
        raise ValueError(f"numCores must be a non zero integer, got {numCores!r}")
    return int(numCores) if numCores > 0 else max(1, cpu_count() + 1 + int(numCores))


def _chunk_bounds(length: int, numChunks: int) -> list[tuple[int, int]]:
    """Split range(length) into at most numChunks contiguous (start, stop) bounds of even size."""
    chunkSize = -(-length // numChunks)
    return [(start, min(start + chunkSize, length)) for start in range(0, length, chunkSize)]


# Apply func to a chunk of a list
def _funcChunkList(dataChunk, func, *args, **kwargs):
    return [func(item, *args, **kwargs) for item in dataChunk]


# Apply func to a chunk of a Pandas series
def _funcChunkSeries(dataChunk, func, *args, **kwargs):
    return dataChunk.apply(func, args=args, **kwargs)


# Apply func to a chunk of a Pandas dataframe
def _funcChunkDf(dataChunk, func, *args, **kwargs):
    return dataChunk.apply(func, axis=1, args=args, **kwargs)


# Apply func to a chunk of a list of (name, group)
def _funcChunkGroups(dataChunk, func, *args, **kwargs):
    results = []
    for name, group in dataChunk:
        # pandas GroupBy.apply pins the group key as group.name before calling func; object.__setattr__
        # bypasses DataFrame.__setattr__, so a "name" column of a DataFrame group is not overwritten.
        object.__setattr__(group, "name", name)
        results.append(func(group, *args, **kwargs))
    return results


def _combine_group_results(data, results: list, keys: list):
    """
    Rebuild the output of a grouped apply, with the group keys as index.
    func(group) → DataFrame or Series with the group rows: concatenated, prefixed by the group keys
    if group_keys is True, else put back in the original row order.
    func(group) → Series of aggregates: one row per group. Anything else: one value per group.
    """
    # size() gives the group keys index (names, MultiIndex) in the same order as the iteration. With
    # observed=False some pandas versions list unobserved combinations there that the iteration skips:
    # the index is then rebuilt from the iterated keys, which are the ones the results belong to.
    index = data.size().index
    if len(index) != len(keys):
        if isinstance(index, pd.MultiIndex):
            index = pd.MultiIndex.from_tuples(keys, names=index.names)
        else:
            index = pd.Index([key[0] if isinstance(key, tuple) and len(key) == 1 else key for key in keys],
                             name=index.name)
    first = results[0]

    if isinstance(first, (pd.DataFrame, pd.Series)) and all(type(r) is type(first) for r in results):
        is_transform = all(r.index.equals(g.index) for r, (_, g) in zip(results, data, strict=False))
        # Series aggregates of a DataFrameGroupBy stack into one row per group only when every
        # returned Series shares the same index; with differing indexes pandas concatenates them
        # into a Series, and a SeriesGroupBy concatenates Series results in all cases.
        if (
            isinstance(first, pd.Series)
            and not is_transform
            and isinstance(data, DataFrameGroupBy)
            and all(r.index.equals(first.index) for r in results)
        ):
            return pd.DataFrame(results, index=index)
        if data.group_keys:
            return pd.concat(results, keys=list(index), names=[*index.names, *first.index.names])
        combined = pd.concat(results)
        if is_transform:
            # Transform like results → back to the original row order, by position so that
            # duplicate index labels are supported (ngroup numbers groups in iteration order).
            # Sorting the row positions by group id once (stable, so the order within a group is
            # kept) gives the grouped order; invert that permutation instead of scanning all rows
            # once per group. Rows dropped with a NaN group key (ngroup -1) are not in the results,
            # so the permutation is taken over the grouped rows only.
            group_ids = data.ngroup().to_numpy()
            grouped_ids = group_ids[group_ids >= 0]
            grouped_positions = np.argsort(grouped_ids, kind="stable")
            positions = np.empty_like(grouped_positions)
            positions[grouped_positions] = np.arange(len(grouped_positions))
            combined = combined.iloc[positions]
        return combined

    return pd.Series(results, index=index)


def parallelApply(data, func, numCores: int, *args, verbose: int = 0, **kwargs):
    """
    Apply a function in parallel to a list, tuple, numpy array, Pandas index, series, dataframe (by row)
    or grouped series / dataframe, the extra args and kwargs are passed to func.
    :param data: input data, chunks are contiguous and keep the input order.
    :param func: function applied to each item, row or group.
    :param numCores: number of workers, negative values follow joblib: -1 → all cores.
    :param verbose: joblib verbosity, keyword only so that extra positional args reach func.
    :returns: a list for list, tuple, array and index inputs, the Pandas equivalent of
        Series.apply, DataFrame.apply(axis=1) or GroupBy.apply otherwise.
    """
    n_jobs = _n_jobs(numCores)
    # Give each worker several tasks so idle workers can pick up expensive chunks.
    n_chunks = 4 * n_jobs if n_jobs > 1 else 1
    parallel = Parallel(n_jobs=n_jobs, verbose=verbose)

    # Pandas series and dataframe, positional chunks so that duplicate index labels are kept once
    if isinstance(data, (pd.Series, pd.DataFrame)):
        chunkFunc = _funcChunkSeries if isinstance(data, pd.Series) else _funcChunkDf
        if len(data) == 0:
            return chunkFunc(data, func, *args, **kwargs)
        bounds = _chunk_bounds(len(data), n_chunks)
        listResultsChunks = parallel(
            delayed(chunkFunc)(data.iloc[start:stop], func, *args, **kwargs) for start, stop in bounds
        )
        return pd.concat(listResultsChunks)

    # Pandas grouped series or dataframe
    if isinstance(data, (DataFrameGroupBy, SeriesGroupBy)):
        listNamesGroups = list(data)
        if not listNamesGroups:
            raise ValueError("Cannot apply a function to an empty groupby")
        bounds = _chunk_bounds(len(listNamesGroups), n_chunks)
        listResultsChunks = parallel(
            delayed(_funcChunkGroups)(listNamesGroups[start:stop], func, *args, **kwargs)
            for start, stop in bounds
        )
        return _combine_group_results(
            data, [r for chunk in listResultsChunks for r in chunk], [key for key, _ in listNamesGroups]
        )

    # Sequences
    if isinstance(data, (list, tuple, np.ndarray, pd.Index)):
        if len(data) == 0:
            return []
        bounds = _chunk_bounds(len(data), n_chunks)
        listResultsChunks = parallel(
            delayed(_funcChunkList)(data[start:stop], func, *args, **kwargs) for start, stop in bounds
        )
        return [item for sublist in listResultsChunks for item in sublist]

    raise TypeError(f"Unsupported data type for parallelApply: {type(data).__name__}")
