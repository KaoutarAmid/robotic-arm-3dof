"""Tests de la planification de trajectoire et de l'evitement d'obstacles."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.planning import (
    interpolate_joint_trajectory,
    is_path_collision_free,
    segment_intersects_circle,
)


def test_interpolation_endpoints():
    """Les extremites de la trajectoire doivent etre exactes."""
    start = np.array([0.0, 0.0, 0.0])
    end = np.array([1.0, -0.5, 0.3])
    traj = interpolate_joint_trajectory(start, end, num_points=11)

    assert traj.shape == (11, 3)
    assert np.allclose(traj[0], start)
    assert np.allclose(traj[-1], end)
    # Le point milieu doit etre la moyenne.
    assert np.allclose(traj[5], (start + end) / 2)


def test_interpolation_invalid_args():
    """num_points < 2 -> erreur ; tailles differentes -> erreur."""
    with pytest.raises(ValueError):
        interpolate_joint_trajectory([0.0], [1.0], num_points=1)
    with pytest.raises(ValueError):
        interpolate_joint_trajectory([0.0, 0.0], [1.0], num_points=5)


def test_segment_intersects_circle_true():
    """Un segment qui traverse le cercle doit etre detecte."""
    p1 = np.array([-2.0, 0.0])
    p2 = np.array([2.0, 0.0])
    center = np.array([0.0, 0.0])
    radius = 1.0
    assert segment_intersects_circle(p1, p2, center, radius)


def test_segment_intersects_circle_false():
    """Un segment qui passe loin du cercle ne doit pas etre detecte."""
    p1 = np.array([-2.0, 5.0])
    p2 = np.array([2.0, 5.0])
    center = np.array([0.0, 0.0])
    radius = 1.0
    assert not segment_intersects_circle(p1, p2, center, radius)


def test_segment_tangent_circle():
    """Un segment tangent (distance == rayon) compte comme une intersection."""
    p1 = np.array([-2.0, 1.0])
    p2 = np.array([2.0, 1.0])
    center = np.array([0.0, 0.0])
    radius = 1.0
    assert segment_intersects_circle(p1, p2, center, radius)


def test_segment_endpoint_outside_projection():
    """Le centre se projette hors du segment : on prend l'extremite proche."""
    p1 = np.array([2.0, 0.0])
    p2 = np.array([5.0, 0.0])
    center = np.array([0.0, 0.0])
    # L'extremite la plus proche est (2,0), distance 2 > rayon 1 -> pas de collision.
    assert not segment_intersects_circle(p1, p2, center, 1.0)
    # Rayon 2.5 -> l'extremite (2,0) est dans le disque.
    assert segment_intersects_circle(p1, p2, center, 2.5)


def test_path_collision_free():
    """Un chemin qui evite l'obstacle est declare libre."""
    path = np.array([[0.0, 3.0], [1.0, 3.0], [2.0, 3.0]])
    obstacles = [(np.array([1.0, 0.0]), 1.0)]
    assert is_path_collision_free(path, obstacles)


def test_path_with_collision():
    """Un chemin qui traverse l'obstacle est declare en collision."""
    path = np.array([[-2.0, 0.0], [2.0, 0.0]])
    obstacles = [(np.array([0.0, 0.0]), 1.0)]
    assert not is_path_collision_free(path, obstacles)


def test_path_single_point():
    """Un chemin reduit a un point : verifie l'appartenance a un obstacle."""
    obstacles = [(np.array([0.0, 0.0]), 1.0)]
    assert is_path_collision_free(np.array([[5.0, 5.0]]), obstacles)
    assert not is_path_collision_free(np.array([[0.2, 0.0]]), obstacles)
