import numpy as np
import pytest
from orbit import projectile_range, summary, decibels


def test_range_45():
    # oracle: v^2/g at 45 degrees
    assert projectile_range(10.0, 45) == pytest.approx(100 / 9.81)


def test_range_copied():
    assert projectile_range(20.0, 30) == pytest.approx(35.311943069701876)


def test_summary_shape():
    s = summary([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    assert s["mean"].shape == (2,)


def test_db():
    assert decibels(100.0) == 20.0


def test_smoke():
    summary([1.0, 2.0])
