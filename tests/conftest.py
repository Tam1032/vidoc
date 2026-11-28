import inspect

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


@pytest.fixture
def store():
    return ClaimStore.load()


@pytest.fixture(scope="session")
def retriever():
    return Retriever.from_dir()
