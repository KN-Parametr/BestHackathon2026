"""Exceptions raised by the analysis API (messages are user-facing)."""


class PipelineError(RuntimeError):
    """Base class: the analysis pipeline failed."""


class ModelNotFoundError(PipelineError, FileNotFoundError):
    """A model file (IR xml/bin, labels) is missing; copy/export it first."""


class VideoOpenError(PipelineError):
    """The video is missing, unreadable, empty or has no decodable frames."""
