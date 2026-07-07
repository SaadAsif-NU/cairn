"""Shared fixtures for the test suite."""

from __future__ import annotations

import pytest

from cairn.document import Document

_ADA_TEXT = (
    "Ada Lovelace was an English mathematician. "
    "She worked with Charles Babbage on the Analytical Engine. "
    "Ada Lovelace is regarded as the first computer programmer. "
    "Charles Babbage designed the Analytical Engine in London."
)


@pytest.fixture
def ada_document() -> Document:
    return Document(id="ada", text=_ADA_TEXT, title="Ada Lovelace")
