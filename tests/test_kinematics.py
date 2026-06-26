"""Tests de la cinematique directe et inverse."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.kinematics import (
    forward_kinematics,
    inverse_kinematics,
    is_reachable,
)


LINKS = np.array([1.0, 0.8, 0.5])


def test_fk_angles_zeros():
    """Tous les angles a zero : le bras est etendu le long de l'axe X."""
    end_effector, positions = forward_kinematics([0.0, 0.0, 0.0], LINKS)
    assert np.allclose(end_effector, [np.sum(LINKS), 0.0])
    # La base doit etre a l'origine.
    assert np.allclose(positions[0], [0.0, 0.0])
    # Il y a n+1 articulations.
    assert positions.shape == (4, 2)


def test_fk_known_angle():
    """Premier segment vertical (90 deg), les autres a zero."""
    end_effector, _ = forward_kinematics([np.pi / 2, 0.0, 0.0], LINKS)
    # Le bras pointe vers le haut : x ~ 0, y = somme des longueurs.
    assert np.allclose(end_effector, [0.0, np.sum(LINKS)], atol=1e-9)


def test_fk_right_angle_bend():
    """Premier segment horizontal, deuxieme plie a +90 deg."""
    end_effector, _ = forward_kinematics([0.0, np.pi / 2, 0.0], [1.0, 1.0, 0.0])
    # On va a (1, 0) puis on monte de 1 -> (1, 1).
    assert np.allclose(end_effector, [1.0, 1.0], atol=1e-9)


def test_fk_mismatched_sizes():
    """Tailles incompatibles -> erreur."""
    with pytest.raises(ValueError):
        forward_kinematics([0.0, 0.0], [1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "target",
    [
        np.array([1.2, 1.0]),
        np.array([0.5, 1.5]),
        np.array([-0.8, 0.9]),
        np.array([1.5, -0.5]),
    ],
)
def test_ik_round_trip(target):
    """FK(IK(target)) doit redonner target pour des cibles atteignables."""
    assert is_reachable(target, LINKS)
    angles, success = inverse_kinematics(target, LINKS)
    assert success
    end_effector, _ = forward_kinematics(angles, LINKS)
    assert np.allclose(end_effector, target, atol=1e-4)


def test_ik_unreachable_target():
    """Une cible hors de portee n'est pas atteinte (success=False)."""
    far_target = np.array([100.0, 100.0])
    assert not is_reachable(far_target, LINKS)
    angles, success = inverse_kinematics(far_target, LINKS, max_iterations=200)
    assert not success
    # Les angles retournes restent finis (pas de NaN/inf).
    assert np.all(np.isfinite(angles))


def test_is_reachable():
    """Verification des bornes de portee."""
    assert is_reachable([np.sum(LINKS) - 0.01, 0.0], LINKS)
    assert not is_reachable([np.sum(LINKS) + 1.0, 0.0], LINKS)
