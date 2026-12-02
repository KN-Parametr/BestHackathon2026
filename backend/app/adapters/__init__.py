from .base import AdapterError, FrameOutput, PipelineAdapter
from .dlstreamer import DlStreamerAdapter
from .passthrough import PassthroughAdapter


def create_adapter(settings) -> PipelineAdapter:
    if settings.pipeline_adapter == "dlstreamer":
        return DlStreamerAdapter(settings.pipeline_config, settings.pipeline_src_path)
    return PassthroughAdapter()


__all__ = ["AdapterError", "FrameOutput", "PipelineAdapter", "DlStreamerAdapter", "PassthroughAdapter", "create_adapter"]
