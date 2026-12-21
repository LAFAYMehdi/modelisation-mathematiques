"""Analyse : le spectre du catalogue, ce que la SVD apporte (ou pas), question par question.

Écrit resultats/par-question.csv et figures/spectre.png, figures/qualite-selon-k.png.
"""
import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluer import ICI, RESULTATS, bilan, evaluer, preparer
from validation_croisee import lire_reference

FIGURES = ICI / "figures"


def spectre(modele):
    """Rang, rang effectif, et vérification du théorème d'Eckart-Young sur la matrice du catalogue."""
    print("=== Le spectre de la matrice produits x mots")
    n, v = modele.A.shape
    print(f"matrice {n} x {v}, rang {np.linalg.matrix_rank(modele.A)}")
    print(f"plus grande valeur singulière {modele.S[0]:.3f}, plus petite {modele.S[-1]:.3f} "
          f"(rapport {modele.S[0] / modele.S[-1]:.1f})")
    for part in (0.5, 0.8, 0.9, 0.99):
        print(f"  {part:.0%} de l'énergie : k = {modele.rang_effectif(part)}")
    pire = 0.0
    for k in range(1, n):
        reconstruit = (modele.U[:, :k] * modele.S[:k]) @ modele.Vt[:k]
        mesuree = np.linalg.norm(modele.A - reconstruit) / np.linalg.norm(modele.A)
        pire = max(pire, abs(mesuree - modele.erreur_relative(k)))
    print(f"Eckart-Young : écart maximal entre erreur mesurée et théorique sur tous les k = {pire:.1e}")
    # TP1, exercice 4.1 : à partir de quel k stocke-t-on plus que la matrice elle-même ?
    seuil = n * v / (n + v + 1)
    k90 = modele.rang_effectif(0.9)
    print(f"seuil de stockage k* = {seuil:.1f} ; à k = {k90} (90 % de l'énergie) on stocke "
          f"{k90 * (n + v + 1) / (n * v):.0%} de la matrice : la troncature ne comprime presque rien")
    # rang plein : mêmes résultats que sans SVD
    actifs, _, questions = preparer()
    sans = bilan(evaluer(modele, actifs, questions["questions"], None))
    plein = bilan(evaluer(modele, actifs, questions["questions"], len(modele.S)))
    print(f"qualité sans SVD : {sans} | avec k = rang plein : {plein}")


def figure_spectre(modele):
    FIGURES.mkdir(exist_ok=True)
    energie = np.cumsum(modele.S ** 2) / np.sum(modele.S ** 2)
    figure, (haut, bas) = plt.subplots(1, 2, figsize=(10, 4))
    haut.plot(range(1, len(modele.S) + 1), modele.S, "o-", ms=3)
    haut.set_xlabel("indice")
    haut.set_ylabel("valeur singulière")
    haut.set_title("Spectre : presque plat")
    bas.plot(range(1, len(energie) + 1), energie, "o-", ms=3)
    for part in (0.8, 0.9):
        k = modele.rang_effectif(part)
        bas.axvline(k, ls="--", c="grey")
        bas.text(k, 0.2, f" {part:.0%} : k = {k}")
    bas.set_xlabel("k")
    bas.set_ylabel("part de l'énergie")
    bas.set_title("Énergie cumulée")
    figure.tight_layout()
    figure.savefig(FIGURES / "spectre.png", dpi=130)
    plt.close(figure)


def figure_qualite(actifs, modele, questions):
    """Qualité (en tête, top 5) selon k, avec mpnet et le TF-IDF complet en repères."""
    ks = list(range(1, len(modele.S) + 1))
    bilans = [bilan(evaluer(modele, actifs, questions["questions"], k)) for k in ks]
    reference = lire_reference()
    figure, axe = plt.subplots(figsize=(8, 4.5))
    axe.plot(ks, [b["en_tete"] for b in bilans], label="LSA : en tête")
    axe.plot(ks, [b["top_5"] for b in bilans], label="LSA : dans le top 5")
    axe.axhline(int((reference == 1).sum()), c="C0", ls=":", label="mpnet : en tête (12)")
    axe.axhline(int((reference > 0).sum()), c="C1", ls=":", label="mpnet : top 5 (16)")
    axe.set_xlabel("rang k de la troncature")
    axe.set_ylabel("questions réussies sur 16")
    axe.set_ylim(0, 16.5)
    axe.set_title("Qualité de la recherche selon k (texte simple)")
    axe.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "qualite-selon-k.png", dpi=130)
    plt.close(figure)


def par_question(actifs, modele, questions):
    """Rang de la bonne réponse à chaque question : TF-IDF complet, k = rang effectif 90 %, mpnet."""
    k90 = modele.rang_effectif(0.9)
    complet = evaluer(modele, actifs, questions["questions"], None)
    tronque = evaluer(modele, actifs, questions["questions"], k90)
    reference = lire_reference()
    print(f"\n=== Rang de la bonne réponse, question par question (- : hors du top 5), k = {k90}")
    print(f" id  complet  k={k90}  mpnet  question")
    lignes = []
    for a, b, ref in zip(complet, tronque, reference, strict=True):
        triplet = [a["rang"] or "-", b["rang"] or "-", int(ref) or "-"]
        print(f"{a['id']:3d}  {triplet[0]!s:>7}  {triplet[1]!s:>4}  {triplet[2]!s:>5}  {a['q'][:58]}")
        lignes.append([a["id"], *triplet, a["q"]])
    with (RESULTATS / "par-question.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tfidf_complet", f"k={k90}", "mpnet", "question"])
        w.writerows(lignes)


def ablations():
    """Ce que chaque choix de prétraitement change, au rang plein (sans SVD)."""
    print("\n=== Prétraitement, sans SVD (en tête / top 5 sur 16)")
    for composition in ("simple", "enrichie"):
        for vides in (True, False):
            for racines in (True, False):
                actifs, modele, questions = preparer(composition, vides=vides, racines=racines)
                b = bilan(evaluer(modele, actifs, questions["questions"], None))
                print(f"  texte {composition:8s} mots vides retirés {vides!s:5}  racines {racines!s:5} : "
                      f"{b['en_tete']:2d} / {b['top_5']:2d}")


if __name__ == "__main__":
    actifs_, modele_, questions_ = preparer("simple")
    spectre(modele_)
    figure_spectre(modele_)
    figure_qualite(actifs_, modele_, questions_)
    par_question(actifs_, modele_, questions_)
    ablations()
