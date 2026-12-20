"""Checkpoint entry point refused by the driven runtime."""

from saealib.exceptions import ConfigurationError


def _checkpoint_unsupported(entry_point: str) -> ConfigurationError:
    """Build the refusal raised by unsupported checkpoint entry points."""
    return ConfigurationError(
        f"{entry_point}: saving and resuming a run is not supported by "
        "the runtime in this version."
    )


class CheckpointCallback:
    """Public checkpoint callback, currently unsupported by the runtime."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise _checkpoint_unsupported("CheckpointCallback")
