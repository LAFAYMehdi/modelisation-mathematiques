"""Le spectre des annonces a-t-il une structure, contrairement à celui du catalogue Lin & Laine ?

1. Valeurs singulières de la matrice TF-IDF (annonces, mots) et rang qui garde 90 % de l'énergie.
2. Même calcul sur des matrices dont chaque colonne (chaque mot) est mélangée entre les annonces : le hasard.
3. Les mots qui pèsent le plus sur les premiers vecteurs singuliers (les « thèmes »).
Écrit resultats_wiimote/spectre.csv.
"""
import csv

import numpy as np

from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains
from wiimote.validation import RESULTATS

GRAINE = 0
MELANGES = 20
THEMES = 6
MOTS_PAR_THEME = 8
INDICE_DIXIEME = 9
INDICE_CINQUANTIEME = 49
SEUIL_QUEUE = 100


def rang_a_part(valeurs, part=0.90):
    energie = np.cumsum(valeurs**2) / np.sum(valeurs**2)
    return int(np.searchsorted(energie, part) + 1)


def melanger(x, rng):
    melangee = np.array([rng.permutation(colonne) for colonne in x.T]).T
    normes = np.linalg.norm(melangee, axis=1, keepdims=True)
    return melangee / np.where(normes == 0, 1, normes)


def principal():
    d = sans_incertains(charger())
    x = m.tfidf(d["comptes"], m.idf_de(d["comptes"]))
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    rng = np.random.default_rng(GRAINE)
    melanges = np.array([np.linalg.svd(melanger(x, rng), compute_uv=False) for _ in range(MELANGES)])
    bas, haut = np.percentile(melanges, [2.5, 97.5], axis=0)
    # la queue (valeurs presque nulles, annonces en double) ne compte pas : on regarde les 100 premières
    dessus = np.flatnonzero(s[:SEUIL_QUEUE] > haut[:SEUIL_QUEUE])
    print(f"{x.shape[0]} annonces, {x.shape[1]} mots, {MELANGES} mélanges de colonnes")
    print(f"valeurs singulières : 1re {s[0]:.2f}, 10e {s[INDICE_DIXIEME]:.2f}, "
          f"50e {s[INDICE_CINQUANTIEME]:.2f}, dernière {s[-1]:.2f}")
    dernier = dessus.max() + 1 if len(dessus) else 0
    print(f"au-dessus de la bande du hasard parmi les {SEUIL_QUEUE} premières : {len(dessus)} "
          f"(la dernière à l'indice {dernier})")
    k_reel = rang_a_part(s)
    k_melange = [rang_a_part(ligne) for ligne in melanges]
    print(f"k à 90 % de l'énergie : réel {k_reel}, mélangé {np.median(k_melange):.0f} "
          f"[{min(k_melange)} ; {max(k_melange)}]")
    vocabulaire = d["vocabulaire"]
    print("\nthèmes (mots les plus lourds, signe du vecteur choisi pour que la somme soit positive) :")
    for i in range(THEMES):
        vecteur = vt[i] if vt[i].sum() >= 0 else -vt[i]
        lourds = np.argsort(-vecteur)[:MOTS_PAR_THEME]
        print(f"  {i + 1} (valeur singulière {s[i]:.2f}) : " + " ".join(vocabulaire[j] for j in lourds))
    RESULTATS.mkdir(exist_ok=True)
    with (RESULTATS / "spectre.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["indice", "reelle", "melange_bas", "melange_haut"])
        for i in range(len(s)):
            w.writerow([i + 1, f"{s[i]:.4f}", f"{bas[i]:.4f}", f"{haut[i]:.4f}"])


if __name__ == "__main__":
    principal()
