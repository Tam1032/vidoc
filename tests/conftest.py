import inspect
import os

import pytest

from vidoc.rag import Retriever
from vidoc.pipeline import ClaimStore


@pytest.fixture
def anyio_backend():
    return "asyncio"


def pytest_collection_modifyitems(items):
    for item in items:
        if inspect.iscoroutinefunction(getattr(item, "function", None)):
            item.add_marker(pytest.mark.anyio)


@pytest.fixture(autouse=True)
def no_model_env(monkeypatch):
    """Tests use fakes; a developer's .env (VLM_*, LLM_*, EMBED_*) must not reach real models."""
    for k in list(os.environ):
        if k.split("_")[0] in ("VLM", "LLM", "EMBED"):
            monkeypatch.delenv(k)


@pytest.fixture
def store():
    return ClaimStore.load()


@pytest.fixture(scope="session")
def retriever():
    return Retriever.from_dir()
