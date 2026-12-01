"""One evidence run and one waterfall run on the synthetic scene per session."""

import time

import pytest
from _wf_input import fit_like_structures

import signer.evidence as ev
import signer.waterfall as wf
from signer.model.synthetic import make_scene
from signer.rules.book import default_book


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def book():
    return default_book()


@pytest.fixture(scope="session")
def evidence(scene, book):
    return ev.run(scene.points, scene.truth.roads, book)


@pytest.fixture(scope="session")
def structures(scene, evidence):
    return fit_like_structures(scene, evidence)


@pytest.fixture(scope="session")
def result(scene, evidence, structures, book):
    t = time.perf_counter()
    r = wf.run(scene.points, evidence, structures, book, roads=scene.truth.roads)
    r.runtime = time.perf_counter() - t
    return r
