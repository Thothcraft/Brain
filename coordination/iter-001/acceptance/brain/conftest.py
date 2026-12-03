import pytest

from lib import brain


@pytest.fixture(scope="module")
def edge():
    with brain.client("edge") as c:
        yield c


@pytest.fixture(scope="module")
def cloud():
    with brain.client("cloud") as c:
        yield c


@pytest.fixture(scope="module")
def full():
    with brain.client("full") as c:
        yield c
