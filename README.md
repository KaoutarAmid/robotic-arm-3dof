# Bras Robotique 3 DDL — Cinematique Inverse & Evitement d'Obstacles

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-scientific-013243?logo=numpy&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/statut-actif-success)

> Implementation Python claire et testable de la **cinematique directe et inverse** d'un bras robotique planaire a **3 degres de liberte (3 DDL)**, accompagnee d'une **planification de trajectoire** simple et d'une **verification d'evitement d'obstacle circulaire**.

---

## Presentation

Ce projet propose une bibliotheque legere et pedagogique pour modeliser et controler un bras manipulateur planaire a 3 articulations rotatives. Il couvre la chaine complete : du calcul de la position de l'effecteur a partir des angles articulaires (cinematique directe) jusqu'a la resolution des angles necessaires pour atteindre une cible (cinematique inverse), en passant par la planification d'une trajectoire et la detection de collisions avec des obstacles circulaires.

Ce depot est une **reimplementation Python** d'un projet original developpe sous **MATLAB** a l'aide de la **Robotics Toolbox**, qui incluait egalement une approche par **reseaux de neurones** pour l'apprentissage de la cinematique inverse. La presente version privilegie une approche analytique/numerique transparente, facilement testable et sans dependance lourde.

---

## Technologies

- **Python 3.8+** — langage principal
- **NumPy** — calcul vectoriel et algebre lineaire (Jacobien, pseudo-inverse amortie)
- **pytest** — tests unitaires automatises
- **matplotlib** *(optionnel)* — visualisation du bras et des trajectoires

### Version originale (pour reference)
- **MATLAB** + **Robotics Toolbox** (Peter Corke) — modelisation du manipulateur
- **Reseaux de neurones** — apprentissage de la cinematique inverse (mapping cible -> angles)

---

## Objectif

Fournir une base **correcte, lisible et testee** pour :
1. comprendre la cinematique d'un manipulateur planaire ;
2. resoudre la cinematique inverse de maniere numerique robuste (gestion de la redondance et des singularites) ;
3. planifier une trajectoire simple dans l'espace articulaire ;
4. verifier qu'un chemin reste libre de collisions avec des obstacles circulaires.

---

## Theorie

### Cinematique directe (Forward Kinematics)

Pour un bras planaire a `n` segments de longueurs `l_1, ..., l_n` et d'angles **relatifs** `theta_1, ..., theta_n`, la position de chaque articulation est obtenue par accumulation des angles :

```
phi_k = theta_1 + theta_2 + ... + theta_k        (orientation cumulee du segment k)

x = sum_{k=1}^{n} l_k * cos(phi_k)
y = sum_{k=1}^{n} l_k * sin(phi_k)
```

La cinematique directe est donc une simple chaine geometrique : chaque segment part de l'extremite du precedent, oriente selon l'angle cumule.

### Cinematique inverse (Inverse Kinematics)

Un bras 3 DDL dans le plan est **redondant** pour une cible en position (2 contraintes, 3 inconnues) : il existe une infinite de solutions. On resout le probleme par une methode **numerique iterative** fondee sur le **Jacobien** `J` (matrice 2 x n reliant les variations d'angles aux variations de position de l'effecteur) :

```
d(pos) = J(theta) . d(theta)
```

A chaque iteration, on corrige les angles a l'aide de la **pseudo-inverse amortie** (Damped Least Squares / Levenberg-Marquardt), qui reste stable au voisinage des singularites :

```
d(theta) = J^T . (J . J^T + lambda^2 . I)^{-1} . (cible - pos_courante)
```

On itere jusqu'a ce que l'erreur de position passe sous une tolerance donnee. Une cible hors de portee (distance superieure a la somme des longueurs) ne peut pas etre atteinte : la fonction retourne alors la meilleure approximation avec `success=False`.

---

## Architecture

```
robotic-arm-3dof/
├── src/
│   ├── __init__.py
│   ├── kinematics.py     # FK, IK (Jacobien amorti), test d'atteignabilite
│   └── planning.py       # interpolation de trajectoire, intersection segment/cercle
├── examples/
│   └── demo.py           # demonstration : IK + trace matplotlib
├── tests/
│   ├── test_kinematics.py
│   └── test_planning.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Fonctionnalites

- **Cinematique directe (FK)** : position de l'effecteur et de toutes les articulations a partir des angles.
- **Cinematique inverse (IK)** : resolution numerique par Jacobien amorti, avec gestion de la redondance et des singularites.
- **Test d'atteignabilite** : verification rapide qu'une cible est dans l'espace de travail.
- **Planification de trajectoire** : interpolation lineaire dans l'espace articulaire entre une configuration de depart et une configuration d'arrivee.
- **Evitement d'obstacle** : detection d'intersection entre un segment et un disque, puis verification qu'un chemin complet (polyligne) est libre de collisions.

---

## Installation

```bash
# Cloner le depot
git clone https://github.com/KaoutarAmid/robotic-arm-3dof.git
cd robotic-arm-3dof

# (Optionnel) creer un environnement virtuel
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows

# Installer les dependances
pip install numpy pytest
# Pour la visualisation (optionnel) :
pip install matplotlib
```

---

## Utilisation

```python
import numpy as np
from src.kinematics import forward_kinematics, inverse_kinematics

link_lengths = np.array([1.0, 0.8, 0.5])

# Cinematique inverse vers une cible
target = np.array([1.2, 1.0])
angles, success = inverse_kinematics(target, link_lengths)
print("Angles (rad):", angles, "| convergence:", success)

# Verification par cinematique directe
end_effector, joints = forward_kinematics(angles, link_lengths)
print("Effecteur:", end_effector)
```

Planification et evitement d'obstacle :

```python
from src.planning import interpolate_joint_trajectory, is_path_collision_free

traj = interpolate_joint_trajectory([0, 0, 0], [1.0, -0.5, 0.3], num_points=20)

path = [[0, 3], [1, 3], [2, 3]]
obstacles = [((1.0, 0.0), 1.0)]   # (centre, rayon)
print("Chemin libre:", is_path_collision_free(path, obstacles))
```

Demonstration complete avec trace :

```bash
python examples/demo.py
```

---

## Tests

Les tests sont ecrits avec **pytest** et ne necessitent **que numpy et pytest** (pas de matplotlib) :

```bash
pip install numpy pytest
python -m pytest tests/ -q
```

Couverture des tests :
- FK d'angles connus -> position attendue ;
- aller-retour `FK(IK(cible)) ≈ cible` pour plusieurs cibles atteignables ;
- gestion d'une cible hors de portee ;
- exactitude des extremites de l'interpolation ;
- cas vrais/faux d'intersection segment/cercle (y compris tangence et projection hors segment) ;
- detection de chemins libres et en collision.

---

## Resultats

Le script `examples/demo.py` calcule la cinematique inverse pour une cible, affiche les angles articulaires obtenus (en radians et en degres) ainsi que l'erreur de position, puis genere un **trace matplotlib** du bras (segments, articulations, base et cible) enregistre dans `arm_plot.png`.

---

## Ameliorations futures

- Resolution de redondance par optimisation (minimisation de l'energie, evitement de butees articulaires).
- Planification de trajectoire dans l'espace cartesien avec contraintes de vitesse/acceleration.
- Evitement d'obstacles de formes quelconques (polygones, segments).
- Reintroduction de l'approche par **reseaux de neurones** pour l'IK (version originale MATLAB).
- Extension a un bras spatial (3D) et a davantage de degres de liberte.
- Animation temps reel de la trajectoire.

---

## Auteur

**Kaoutar Amid**

- LinkedIn : [https://www.linkedin.com/in/kaoutar-amid/](https://www.linkedin.com/in/kaoutar-amid/)
- GitHub : [https://github.com/KaoutarAmid](https://github.com/KaoutarAmid)

---

## Licence

Ce projet est distribue sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de details.
