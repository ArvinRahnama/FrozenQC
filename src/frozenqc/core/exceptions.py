"""Exception hierarchy. Everything raised on purpose derives from one base."""

from __future__ import annotations


class ResearchPlatformError(Exception):
    """Base class for every error this project raises deliberately."""


class ConfigurationError(ResearchPlatformError):
    """The configuration is missing, unknown or invalid."""


class DatasetError(ResearchPlatformError):
    """Base class for dataset failures."""


class DataIntegrityError(DatasetError):
    """A dataset invariant, such as patient-disjoint splits, is violated."""


class WSIError(ResearchPlatformError):
    """Base class for slide-reading failures."""


class SlideOpenError(WSIError):
    """A slide cannot be opened."""


class InvalidSlideError(WSIError):
    """A slide lacks required metadata or is malformed."""


class SlideReadError(WSIError):
    """A region cannot be read from a slide."""


class PreprocessingError(ResearchPlatformError):
    """Base class for preprocessing failures."""


class TissueDetectionError(PreprocessingError):
    """A tissue mask cannot be computed."""


class ArtifactError(ResearchPlatformError):
    """An artifact detector cannot run."""


class EmbeddingError(ResearchPlatformError):
    """A network produced features of the wrong shape or non-finite values."""


class CheckpointError(ResearchPlatformError):
    """A checkpoint is incomplete or cannot be read."""
