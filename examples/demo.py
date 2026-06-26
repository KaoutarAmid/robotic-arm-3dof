"""
Demonstration : cinematique inverse + trace du bras 3 DDL.

Ce script :
1. definit un bras planaire 3 DDL,
2. calcule la cinematique inverse pour une cible donnee,
3. affiche les angles obtenus,
4. trace le bras avec matplotlib (si disponible).

Lancement :
    python examples/demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

# Permet d'importer le package src/ depuis le dossier examples/.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.kinematics import forward_kinematics, inverse_kinematics, is_reachable
from src.planning import interpolate_joint_trajectory


def main():
    # Longueurs des trois segments du bras
    link_lengths = np.array([1.0, 0.8, 0.5])

    # Cible a atteindre dans le plan
    target = np.array([1.2, 1.0])

    print("=== Bras robotique planaire 3 DDL ===")
    print(f"Longueurs des segments : {link_lengths}")
    print(f"Cible visee            : {target}")
    print(f"Cible atteignable      : {is_reachable(target, link_lengths)}")

    # Cinematique inverse (methode numerique du Jacobien amorti)
    joint_angles, success = inverse_kinematics(target, link_lengths)
    end_effector, joint_positions = forward_kinematics(joint_angles, link_lengths)

    print(f"\nConvergence            : {success}")
    print(f"Angles (radians)       : {np.round(joint_angles, 4)}")
    print(f"Angles (degres)        : {np.round(np.degrees(joint_angles), 2)}")
    print(f"Effecteur obtenu       : {np.round(end_effector, 4)}")
    print(f"Erreur de position     : {np.linalg.norm(target - end_effector):.2e}")

    # Trace optionnel : matplotlib n'est pas requis pour le reste du projet.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "\n[Info] matplotlib n'est pas installe : trace ignore. "
            "Installez-le avec `pip install matplotlib` pour visualiser le bras."
        )
        return

    fig, ax = plt.subplots(figsize=(6, 6))

    # Trace du bras (segments + articulations)
    ax.plot(
        joint_positions[:, 0],
        joint_positions[:, 1],
        "-o",
        color="steelblue",
        linewidth=3,
        markersize=8,
        label="Bras 3 DDL",
    )
    ax.plot(target[0], target[1], "rx", markersize=12, label="Cible")
    ax.plot(0, 0, "ks", markersize=10, label="Base")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_title("Cinematique inverse d'un bras planaire 3 DDL")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()

    plt.tight_layout()
    plt.savefig("arm_plot.png", dpi=120)
    print("\n[Info] Trace enregistre dans arm_plot.png")
    plt.show()


if __name__ == "__main__":
    main()
