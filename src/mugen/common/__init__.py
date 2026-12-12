from .interfaces import (
    BaseEncoder, BaseRetriever, BaseGenerator, BaseEvaluator,
    EncoderOutput, RetrievalResult, GenerationResult, EvalResult,
)
from .logger import setup_logger, get_logger
from .utils import (
    set_seed, to_device, tensor_to_numpy, save_video, load_video,
    save_json, load_json, ensure_dir,
)

__all__ = [
    "BaseEncoder", "BaseRetriever", "BaseGenerator", "BaseEvaluator",
    "EncoderOutput", "RetrievalResult", "GenerationResult", "EvalResult",
    "Config", "setup_logger", "get_logger",
    "set_seed", "to_device", "tensor_to_numpy", "save_video", "load_video",
    "save_json", "load_json", "ensure_dir",
]


def __getattr__(name):
    if name == "Config":
        from .config import Config

        return Config
    raise AttributeError(name)
