"""Shared synthetic stored-mode dataset for UI and pipeline tests."""

import shutil

import pytest

from helpers import demo_dataset

AS_OF = "2025-06-30"


@pytest.fixture(scope="session")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets") / "demo"
    try:
        demo_dataset.build(str(root), AS_OF)
        yield str(root)
    finally:
        if root.exists():
            shutil.rmtree(root)
