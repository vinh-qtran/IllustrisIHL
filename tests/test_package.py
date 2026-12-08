from __future__ import annotations

import importlib.metadata

import illustrisihl as m


def test_version() -> None:
    assert importlib.metadata.version("illustrisihl") == m.__version__
