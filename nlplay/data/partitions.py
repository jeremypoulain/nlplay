from typing import Any, NamedTuple


class Partitions(NamedTuple):
    """
    The train, validation and test partitions of a dataset, in that conventional order: file paths from
    DSManager.get_partition_paths, datasets from the dataset generators. A partition that was not given is None.

        train_ds, val_ds, test_ds = generator.from_csv(train_file, val_size=0.1, test_file=test_file)
        partitions.val  # or by name
    """

    train: Any
    val: Any = None
    test: Any = None
