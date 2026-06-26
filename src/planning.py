"""
Planification de trajectoire et evitement d'obstacles pour bras planaire.

Ce module fournit :
- l'interpolation lineaire d'une trajectoire dans l'espace articulaire
- la detection d'intersection segment / cercle (obstacle circulaire)
- la verification qu'un chemin est libre de collisions
"""

from __future__ import annotations

import numpy as np


def interpolate_joint_trajectory(start_angles, end_angles, num_points=10):
    """Interpole lineairement une trajectoire dans l'espace articulaire.

    Parametres
    ----------
    start_angles : array_like
        Angles de depart (radians).
    end_angles : array_like
        Angles d'arrivee (radians).
    num_points : int
        Nombre de points de la trajectoire (>= 2). Inclut depart et arrivee.

    Retourne
    --------
    trajectory : np.ndarray, shape (num_points, n)
        Trajectoire interpolee. La premiere ligne est start_angles,
        la derniere est end_angles.
    """
    start_angles = np.asarray(start_angles, dtype=float)
    end_angles = np.asarray(end_angles, dtype=float)

    if start_angles.shape != end_angles.shape:
        raise ValueError("start_angles et end_angles doivent avoir la meme taille.")
    if num_points < 2:
        raise ValueError("num_points doit etre >= 2.")

    # Coefficients d'interpolation lineaire de 0 a 1
    t = np.linspace(0.0, 1.0, num_points).reshape(-1, 1)
    trajectory = start_angles + t * (end_angles - start_angles)
    return trajectory


def segment_intersects_circle(p1, p2, center, radius):
    """Teste si un segment [p1, p2] intersecte un disque (cercle plein).

    On calcule la distance minimale entre le segment et le centre du cercle,
    puis on la compare au rayon. Le calcul gere le cas ou la projection du
    centre tombe en dehors du segment (on prend alors l'extremite la plus
    proche).

    Parametres
    ----------
    p1, p2 : array_like, shape (2,)
        Extremites du segment.
    center : array_like, shape (2,)
        Centre du cercle.
    radius : float
        Rayon du cercle.

    Retourne
    --------
    bool
        True si le segment touche ou penetre le disque.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    center = np.asarray(center, dtype=float)

    seg = p2 - p1
    seg_len_sq = float(seg @ seg)

    if seg_len_sq == 0.0:
        # Le segment est reduit a un point.
        closest = p1
    else:
        # Projection de center sur la droite (p1, p2), parametre t dans [0, 1]
        t = float((center - p1) @ seg) / seg_len_sq
        t = max(0.0, min(1.0, t))
        closest = p1 + t * seg

    distance = np.linalg.norm(center - closest)
    return distance <= radius


def is_path_collision_free(path_points, obstacles):
    """Verifie qu'un chemin (suite de points) evite tous les obstacles.

    Le chemin est interprete comme une polyligne : chaque paire de points
    consecutifs forme un segment teste contre chaque obstacle.

    Parametres
    ----------
    path_points : array_like, shape (m, 2)
        Liste ordonnee de points (par ex. positions successives d'un point
        du bras ou de l'effecteur dans le plan).
    obstacles : iterable de (center, radius)
        Liste d'obstacles circulaires, chacun donne par (centre, rayon).

    Retourne
    --------
    bool
        True si aucun segment du chemin n'intersecte un obstacle.
    """
    path_points = np.asarray(path_points, dtype=float)

    if len(path_points) < 2:
        # Un chemin d'un seul point : on verifie juste qu'il n'est pas dans
        # un obstacle.
        if len(path_points) == 1:
            for center, radius in obstacles:
                if np.linalg.norm(path_points[0] - np.asarray(center, dtype=float)) <= radius:
                    return False
        return True

    for i in range(len(path_points) - 1):
        p1 = path_points[i]
        p2 = path_points[i + 1]
        for center, radius in obstacles:
            if segment_intersects_circle(p1, p2, center, radius):
                return False
    return True
