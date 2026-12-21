"""Que valent les écarts mesurés sur 16 questions et 67 produits ?

1. Comparaison à mpnet, question par question : différence moyenne de score avec un intervalle de
   confiance par rééchantillonnage (bootstrap) et test des signes exact.
2. Stabilité du rang effectif : le k qui garde 90 % de l'énergie change-t-il quand on retire des produits ?
Écrit resultats/incertitude.csv.
"""
import csv

import numpy as np
from catalogue import texte_produit
from evaluer import RESULTATS, evaluer, preparer
from lsa import ModeleLSA
from scipy.stats import binomtest
from validation_croisee import lire_reference, scores_par_question

GRAINE = 0
TIRAGES = 10_000


def scores_lsa(k):
    actifs, modele, questions = preparer("simple")
    lignes = evaluer(modele, actifs, questions["questions"], k)
    rangs = np.array([ligne["rang"] or 0 for ligne in lignes])
    return scores_par_question(rangs), modele


def comparer_a_mpnet(nom, scores, reference, ecrire):
    difference = scores - reference
    rng = np.random.default_rng(GRAINE)
    moyennes = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(TIRAGES)]
    bas, haut = np.percentile(moyennes, [2.5, 97.5])
    meilleurs, pires = int((difference > 0).sum()), int((difference < 0).sum())
    p = binomtest(meilleurs, meilleurs + pires, 0.5).pvalue if meilleurs + pires else 1.0
    print(f"{nom:22s} écart moyen {difference.mean():+.2f} par question, IC 95 % [{bas:+.2f} ; {haut:+.2f}], "
          f"{meilleurs} mieux / {pires} moins bien, test des signes p = {p:.2f}")
    ecrire.writerow([nom, f"{difference.mean():.3f}", f"{bas:.3f}", f"{haut:.3f}",
                     meilleurs, pires, f"{p:.3f}"])


def stabilite_rang_effectif():
    """On retire 20 % des produits au hasard, 200 fois : k à 90 % de l'énergie, en part des produits."""
    actifs, modele, _ = preparer("simple")
    textes = [texte_produit(p, "simple") for p in actifs]
    rng = np.random.default_rng(GRAINE)
    parts = []
    for _ in range(200):
        garde = rng.choice(len(textes), size=int(0.8 * len(textes)), replace=False)
        sous = ModeleLSA([textes[i] for i in garde])
        parts.append(sous.rang_effectif(0.90) / len(garde))
    print(f"\nk à 90 % de l'énergie, en part du nombre de produits : {np.mean(parts):.2f} "
          f"± {np.std(parts, ddof=1):.2f} (200 sous-échantillons de 80 %), complet : "
          f"{modele.rang_effectif(0.90) / len(actifs):.2f}")
    return float(np.mean(parts)), float(np.std(parts, ddof=1))


def principal():
    reference = scores_par_question(lire_reference())
    print("=== Écart à mpnet, score par question (2 en tête, 1 top 5, 0 raté), 16 questions")
    with (RESULTATS / "incertitude.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["methode", "ecart_moyen", "ic95_bas", "ic95_haut", "mieux", "moins_bien", "p_signes"])
        for nom, k in (("TF-IDF complet", None), ("LSA k = 56", 56), ("LSA k = 39", 39)):
            scores, _ = scores_lsa(k)
            comparer_a_mpnet(nom, scores, reference, w)
    stabilite_rang_effectif()


if __name__ == "__main__":
    principal()
