"""TP1 - Ce qu'une matrice sait faire (solutions)."""
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import cbook
from PIL import Image

# Image de travail : Grace Hopper, en niveaux de gris, vue comme une matrice
with cbook.get_sample_data("grace_hopper.jpg") as fichier:
    image = Image.open(fichier).convert("L")
A = np.asarray(image, dtype=float)
m, n = A.shape

U, S, Vt = np.linalg.svd(A, full_matrices=False)
norme = np.linalg.norm(A, "fro")


def reconstruire(k):
    # Vt est déjà transposée : on ne met pas .T
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]


print("=== Exercice 1.1 : rang")
print("rang :", np.linalg.matrix_rank(A), "| maximum possible :", min(A.shape))
# Le rang est maximal : on ne peut pas reconstruire l'image exactement
# avec moins de 512 colonnes indépendantes.

print("\n=== Exercice 2.1 : énergie portée par les k premières valeurs singulières")
energie = np.sum(S ** 2)
for k in [10, 50]:
    print(f"{k:3d} premières : {np.sum(S[:k] ** 2) / energie:.4f}")

print("\n=== Exercice 3.1 : erreur mesurée contre erreur théorique (Eckart-Young)")
for k in [1, 5, 10, 20, 50, 100, 200]:
    mesuree = np.linalg.norm(A - reconstruire(k), "fro") / norme
    theorique = np.sqrt(np.sum(S[k:] ** 2)) / norme
    print(f"k={k:4d}  mesurée {mesuree:.4f}   théorique {theorique:.4f}")

print("\n=== Exercice 4.1 : seuil de compression et k nécessaire")
seuil = (m * n) / (m + n + 1)
print(f"k* = {seuil:.1f} (au-delà, on stocke plus que l'image)")
erreurs = np.sqrt(np.cumsum(S[::-1] ** 2)[::-1]) / norme
for cible in [0.10, 0.05, 0.01]:
    k = int(np.argmax(erreurs < cible))
    print(f"erreur < {cible:.0%} dès k = {k:3d}  (erreur {erreurs[k]:.4f}, "
          f"ratio de stockage {k * (m + n + 1) / (m * n):.2f})")
# Conclusion : pour 1 % d'erreur il faut stocker plus que l'image entière,
# donc la troncature de rang ne compresse pas une photographie.

print("\n=== Exercice 5.1 : rang effectif avec du bruit")
g = np.random.default_rng(0)
B = g.normal(size=(200, 3)) @ g.normal(size=(3, 150))
bruit = g.normal(scale=0.5, size=(200, 150))
for nom, M in [("sans bruit", B), ("avec bruit", B + bruit)]:
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{nom:11s} : six premières {s[:6].round(2)}  rang calculé {np.linalg.matrix_rank(M)}")
s_bruit = np.linalg.svd(B + bruit, compute_uv=False)
print("rapports consécutifs :", (s_bruit[:6] / s_bruit[1:7]).round(2))
# Le rang calculé saute à 150 mais le spectre montre un décrochement
# entre la 3e et la 4e valeur : le rang effectif est 3.


def puissance_iteree(matrice, iterations=100, graine=0):
    rng = np.random.default_rng(graine)
    v = rng.normal(size=matrice.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iterations):
        v = matrice.T @ (matrice @ v)
        v /= np.linalg.norm(v)
    return np.linalg.norm(matrice @ v)


print("\n=== Exercice 6.1 : nombre d'itérations de la puissance itérée")
for iterations in [1, 5, 10, 50]:
    estimation = puissance_iteree(A, iterations=iterations)
    print(f"{iterations:3d} itérations : écart relatif {abs(estimation - S[0]) / S[0]:.1e}")

debut = time.perf_counter()
np.linalg.svd(A, full_matrices=False)
t_svd = time.perf_counter() - debut
debut = time.perf_counter()
puissance_iteree(A, iterations=10)
t_puis = time.perf_counter() - debut
print(f"temps : svd complet {t_svd * 1000:.0f} ms | puissance itérée (10 it.) {t_puis * 1000:.1f} ms")

print("\n=== Exercice 6.2 : couche dense 768 x 768")
entree, sortie, rang = 768, 768, 8
plein = entree * sortie
factorise = rang * (entree + sortie)
print(f"plein {plein} | rang {rang} : {factorise} | ratio {factorise / plein:.4f}")

# Essai personnel : l'erreur classique avec Vt.T donne une reconstruction fausse
faux = U[:, :20] @ np.diag(S[:20]) @ Vt.T[:20, :]
print("\n=== Essai perso : oublier que Vt est déjà transposée")
print(f"erreur avec Vt.T : {np.linalg.norm(A - faux, 'fro') / norme:.4f}"
      f" | avec Vt : {np.linalg.norm(A - reconstruire(20), 'fro') / norme:.4f}")
