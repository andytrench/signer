"""One evidence run and one fit run on the synthetic scene per session."""

import time

import pytest

import signer.evidence as ev
from signer import fit
from signer.io import read_osm
from signer.model.synthetic import make_scene
from signer.rules.book import default_book


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def book():
    return default_book()


@pytest.fixture(scope="session")
def vectors(scene, book):
    return read_osm(scene.osm, scene.frame, book)


@pytest.fixture(scope="session")
def evidence(scene, vectors, book):
    roads, _ = vectors
    return ev.run(scene.points, roads, book)


@pytest.fixture(scope="session")
def fitted(scene, vectors, evidence, book):
    roads, hints = vectors
    t = time.perf_counter()
    structures, out_hints = fit.run(scene.points, evidence, roads, hints, book, scene.truth.unit)
    return structures, out_hints, time.perf_counter() - t
