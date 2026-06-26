"""
Cinematique d'un bras robotique planaire a 3 degres de liberte (3 DDL).

Ce module fournit :
- la cinematique directe (forward kinematics)
- la cinematique inverse (inverse kinematics) par methode numerique (Jacobien)

Conventions :
- Le bras est planaire (plan XY).
- Les angles des articulations sont relatifs (chaque angle est mesure
  par rapport au segment precedent), exprimes en radians.
- L'origine du bras est fixee a (0, 0).
"""

from __future__ import annotations

import numpy as np


def forward_kinematics(joint_angles, link_lengths):
    """Calcule la cinematique directe d'un bras planaire.

    Parametres
    ----------
    joint_angles : array_like
        Angles des articulations (radians), angles relatifs entre segments.
    link_lengths : array_like
        Longueurs des segments. Doit avoir la meme taille que joint_angles.

    Retourne
    --------
    end_effector : np.ndarray, shape (2,)
        Position (x, y) de l'effecteur terminal.
    joint_positions : np.ndarray, shape (n+1, 2)
        Positions de toutes les articulations, en commencant par la base
        (0, 0) jusqu'a l'effecteur terminal.
    """
    joint_angles = np.asarray(joint_angles, dtype=float)
    link_lengths = np.asarray(link_lengths, dtype=float)

    if joint_angles.shape != link_lengths.shape:
        raise ValueError(
            "joint_angles et link_lengths doivent avoir la meme taille."
        )

    # Position courante (base du bras)
    positions = [np.array([0.0, 0.0])]
    # Angle cumule : chaque articulation s'ajoute a l'orientation precedente
    cumulative_angle = 0.0

    for angle, length in zip(joint_angles, link_lengths):
        cumulative_angle += angle
        prev = positions[-1]
        new_point = prev + length * np.array(
            [np.cos(cumulative_angle), np.sin(cumulative_angle)]
        )
        positions.append(new_point)

    joint_positions = np.array(positions)
    end_effector = joint_positions[-1].copy()
    return end_effector, joint_positions


def _jacobian(joint_angles, link_lengths):
    """Calcule le Jacobien analytique (2 x n) de la position de l'effecteur.

    Le Jacobien relie les variations d'angles aux variations de position
    de l'effecteur terminal : d(pos) = J @ d(theta).
    """
    joint_angles = np.asarray(joint_angles, dtype=float)
    link_lengths = np.asarray(link_lengths, dtype=float)
    n = len(joint_angles)

    # Angles cumules a chaque segment
    cumulative = np.cumsum(joint_angles)

    J = np.zeros((2, n))
    # dx/dtheta_i et dy/dtheta_i : somme des contributions des segments
    # affectes par l'articulation i (les segments i, i+1, ..., n-1).
    for i in range(n):
        dx = 0.0
        dy = 0.0
        for k in range(i, n):
            dx += -link_lengths[k] * np.sin(cumulative[k])
            dy += link_lengths[k] * np.cos(cumulative[k])
        J[0, i] = dx
        J[1, i] = dy
    return J


def inverse_kinematics(
    target,
    link_lengths,
    initial_guess=None,
    max_iterations=1000,
    tolerance=1e-6,
    step_damping=1e-4,
):
    """Calcule la cinematique inverse par methode numerique (Jacobien amorti).

    On utilise la pseudo-inverse amortie (Levenberg-Marquardt / damped least
    squares) pour gerer la redondance d'un bras 3 DDL dans le plan ainsi que
    les configurations singulieres.

    Parametres
    ----------
    target : array_like, shape (2,)
        Position cible (x, y) de l'effecteur terminal.
    link_lengths : array_like
        Longueurs des segments.
    initial_guess : array_like, optionnel
        Angles initiaux. Par defaut, une petite valeur non nulle pour eviter
        les singularites du bras totalement etendu.
    max_iterations : int
        Nombre maximal d'iterations.
    tolerance : float
        Tolerance sur l'erreur de position (norme euclidienne).
    step_damping : float
        Facteur d'amortissement de la pseudo-inverse.

    Retourne
    --------
    joint_angles : np.ndarray
        Angles des articulations atteignant (ou approchant) la cible.
    success : bool
        True si la cible a ete atteinte dans la tolerance demandee.

    Notes
    -----
    Une cible hors de portee (distance > somme des longueurs) ne pourra pas
    etre atteinte : la fonction retourne la meilleure approximation possible
    avec success=False.
    """
    target = np.asarray(target, dtype=float)
    link_lengths = np.asarray(link_lengths, dtype=float)
    n = len(link_lengths)

    if initial_guess is None:
        # Petits angles non nuls pour eviter la singularite du bras etendu.
        theta = np.full(n, 0.1)
    else:
        theta = np.asarray(initial_guess, dtype=float).copy()

    for _ in range(max_iterations):
        end_effector, _ = forward_kinematics(theta, link_lengths)
        error = target - end_effector
        if np.linalg.norm(error) < tolerance:
            return theta, True

        J = _jacobian(theta, link_lengths)
        # Pseudo-inverse amortie : J^T (J J^T + lambda^2 I)^-1
        JJt = J @ J.T + (step_damping ** 2) * np.eye(2)
        delta_theta = J.T @ np.linalg.solve(JJt, error)
        theta = theta + delta_theta

    # Verification finale apres la derniere iteration
    end_effector, _ = forward_kinematics(theta, link_lengths)
    success = np.linalg.norm(target - end_effector) < tolerance
    return theta, success


def is_reachable(target, link_lengths):
    """Indique si une cible est theoriquement atteignable.

    Une cible est atteignable si sa distance a la base est inferieure ou
    egale a la somme des longueurs des segments (et superieure ou egale a
    la portee minimale repliee).
    """
    target = np.asarray(target, dtype=float)
    link_lengths = np.asarray(link_lengths, dtype=float)

    distance = np.linalg.norm(target)
    max_reach = np.sum(link_lengths)
    # Portee minimale (bras maximalement replie)
    min_reach = max(0.0, 2 * np.max(link_lengths) - np.sum(link_lengths))
    return min_reach <= distance <= max_reach
