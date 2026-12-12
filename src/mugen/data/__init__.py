from .schema import VideoClipSchema, DatasetMetadata
from .dataset import VideoDataset, MultiModalDataset

__all__ = [
    "VideoClipSchema", "DatasetMetadata",
    "VideoDataset", "MultiModalDataset",
    "VideoPreprocessor", "AudioExtractor", "KeyFrameExtractor",
]


def __getattr__(name):
    if name in {"VideoPreprocessor", "AudioExtractor", "KeyFrameExtractor"}:
        from . import preprocessing

        return getattr(preprocessing, name)
    raise AttributeError(name)
