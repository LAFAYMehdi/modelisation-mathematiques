"""Le spectre du catalogue dépasse-t-il ce que donnerait le hasard ?

On mélange chaque colonne (chaque mot) de la matrice TF-IDF indépendamment : la fréquence de chaque mot
est conservée, mais plus aucun mot n'est lié à un produit plutôt qu'à un autre. On renormalise les lignes
et on recalcule les valeurs singulières, 200 fois. Si les vraies valeurs singulières sont dans la bande des
valeurs mélangées, la structure « thèmes » n'est pas distinguable du bruit.
Écrit resultats/bruit.csv.
"""
import csv

import numpy as np
from evaluer import RESULTATS, preparer

GRAINE = 0
MELANGES = 200


def valeurs_singulieres_melangees(matrice, rng):
    melangee = np.array([rng.permutation(colonne) for colonne in matrice.T]).T
    normes = np.linalg.norm(melangee, axis=1, keepdims=True)
    return np.linalg.svd(melangee / np.where(normes == 0, 1, normes), compute_uv=False)


def rang_a_part(valeurs, part=0.90):
    energie = np.cumsum(valeurs**2) / np.sum(valeurs**2)
    return int(np.searchsorted(energie, part) + 1)


def principal():
    _, modele, _ = preparer("simple")
    rng = np.random.default_rng(GRAINE)
    melanges = np.array([valeurs_singulieres_melangees(modele.A, rng) for _ in range(MELANGES)])
    bas, haut = np.percentile(melanges, [2.5, 97.5], axis=0)
    reelles = modele.S
    au_dessus = reelles > haut
    print(f"{MELANGES} mélanges de colonnes, bande à 95 % par indice de valeur singulière")
    print(f"valeurs singulières réelles au-dessus de la bande : {int(au_dessus.sum())} sur {len(reelles)}")
    print(f"réelles au-dessous de la bande : {int((reelles < bas).sum())}")
    print(f"plus grande : réelle {reelles[0]:.2f}, mélangées {np.median(melanges[:, 0]):.2f} "
          f"[{bas[0]:.2f} ; {haut[0]:.2f}]")
    print(f"plus petite : réelle {reelles[-1]:.2f}, mélangées {np.median(melanges[:, -1]):.2f} "
          f"[{bas[-1]:.2f} ; {haut[-1]:.2f}]")
    k_reel = rang_a_part(reelles)
    k_melanges = [rang_a_part(ligne) for ligne in melanges]
    print(f"k à 90 % de l'énergie : réel {k_reel}, mélangé {np.median(k_melanges):.0f} "
          f"[{np.percentile(k_melanges, 2.5):.0f} ; {np.percentile(k_melanges, 97.5):.0f}]")
    RESULTATS.mkdir(exist_ok=True)
    with (RESULTATS / "bruit.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["indice", "reelle", "melange_bas", "melange_median", "melange_haut"])
        for i in range(len(reelles)):
            mediane = np.median(melanges[:, i])
            w.writerow([i + 1, f"{reelles[i]:.4f}", f"{bas[i]:.4f}", f"{mediane:.4f}", f"{haut[i]:.4f}"])


if __name__ == "__main__":
    principal()
