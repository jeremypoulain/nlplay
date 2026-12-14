"""PyTorch training, datasets, losses and calibration, e.g. ``from nlplay.models.pytorch import
PytorchModelTrainer`` (imported on first use); the classifiers are in nlplay.models.pytorch.classifiers."""

from nlplay.utils.lazy_exports import lazy_exports

__all__, __getattr__, __dir__ = lazy_exports(__name__, {
    "PytorchModelTrainer": ".trainer",
    "LRFinder": ".lr_finder",
    "CSRDatasetGenerator": ".dataset",
    "NBSVMDatasetGenerator": ".dataset",
    "NNDatasetGenerator": ".dataset",
    "DSGenerator": ".dataset",
    "FastTextDatasetGenerator": ".dataset",
    "SequenceDataset": ".sequence_dataset",
    "PairSequenceDataset": ".sequence_dataset",
    "SequenceDatasetGenerator": ".sequence_dataset",
    "LengthBucketBatchSampler": ".sequence_dataset",
    "FocalLoss": ".losses",
    "LabelSmoothingLoss": ".losses",
    "MultiClassHingeLoss": ".losses",
    "SupConLoss": ".losses",
    "OneVsRestLoss": ".losses",
    "ModifiedHuberLoss": ".losses",
    "TemperatureScaler": ".calibration",
    "SMARTScaler": ".calibration",
    "TemperatureScaledModel": ".calibration",
    "SIFEmbedding": ".sentence_embeddings",
    "USIFEmbedding": ".sentence_embeddings",
})
