"""Narrow warning expectations for deliberately failing evaluators."""

import pytest

allows_skipped_evaluation = pytest.mark.filterwarnings(
    "default:^an evaluation failed and was skipped.*"
    ":RuntimeWarning:^saealib[.]execution[.]_step_execution$"
)
