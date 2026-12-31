"""Value updates and object-column validation for public collections."""

from __future__ import annotations

import numpy as np
import pytest

from saealib.exceptions import ValidationError
from saealib.population import Archive, ObjectBatch, Population, PopulationAttribute


def test_legacy_scalar_x_and_individual_updates_change_values() -> None:
    population = Population(
        [
            PopulationAttribute("x", np.float64, ()),
            PopulationAttribute("f", np.float64, ()),
            PopulationAttribute("id", np.int64, (), default=-1),
        ],
        3,
    )
    for value in (1.5, 2.5):
        population.append({"x": value, "f": value * 2.0})

    population.update_array("x", np.array([9.0, 8.0]))
    population[0].f = 7.5

    np.testing.assert_array_equal(population.get_array("x"), [9.0, 8.0])
    np.testing.assert_array_equal(population.get_array("f"), [7.5, 5.0])
    genomes = population.genomes
    assert isinstance(genomes, ObjectBatch)
    assert genomes.items == (1.5, 2.5)


def test_archive_object_columns_validate_their_declared_shape() -> None:
    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("obj", object, (2,), default=None),
        ],
        2,
    )
    archive.add({"x": [0.1, 0.2], "f": [1.0], "obj": [1, 2]})
    assert archive.get_array("obj").tolist() == [[1, 2]]

    with pytest.raises(ValidationError, match="invalid shape"):
        archive.add({"x": [0.3, 0.4], "f": [2.0], "obj": [1, 2, 3]})
    assert len(archive) == 1
