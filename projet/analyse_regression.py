"""Étude de la recherche par régression : qualité selon lambda, et la descente de gradient qui la résout.

Écrit resultats/regression.csv. Sortie lisible : resultats/analyse_regression.sortie.txt.
"""
import csv

import numpy as np
from evaluer import RESULTATS, bilan, preparer, rang_bonne_reponse
from moindres_carres import (
    classer_regression,
    courbures,
    descente,
    gradient,
    gradient_numerique,
    solution_directe,
)

LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def qualite_selon_lambda(actifs, modele, questions):
    print("=== Qualité de la régression selon lambda (texte simple, sans SVD)")
    print("lambda   kappa    en tête / top 5")
    lignes = []
    for lam in LAMBDAS:
        mu, grand_l = courbures(modele.A, lam)
        rangs = []
        for q in questions["questions"]:
            top5 = classer_regression(modele, actifs, q, lam)
            rangs.append({"rang": rang_bonne_reponse(top5, q)})
        b = bilan(rangs)
        print(f"{lam:7g}  {grand_l / mu:6.2f}   {b['en_tete']:2d} / {b['top_5']:2d}")
        lignes.append({"lambda": lam, "kappa": round(grand_l / mu, 3), **b})
    return lignes


def verifier_gradient(modele):
    print("\n=== Gradient analytique contre différences centrées")
    q = modele.vecteur_requete("manteau chaud pour la neige")
    x = np.random.default_rng(0).normal(size=modele.A.shape[0])
    ecart = np.abs(gradient(modele.A, q, x, 0.1) - gradient_numerique(modele.A, q, x, 0.1)).max()
    print(f"écart maximal sur les {len(x)} coordonnées : {ecart:.1e}")


def descente_selon_conditionnement(modele):
    print("\n=== Descente de gradient à pas 1/L : itérations mesurées contre prédites")
    print("lambda   kappa   mesurées   prédites")
    q = modele.vecteur_requete("manteau chaud pour la neige")
    for lam in (10.0, 1.0, 0.1, 0.001):
        mu, grand_l = courbures(modele.A, lam)
        x, iterations, ok = descente(modele.A, q, lam, 1 / grand_l)
        exacte = solution_directe(modele.A, q, lam)
        # le facteur par itération dans la direction lente est 1 - mu/L ; l'erreur est divisée par 1e10 en :
        predites = np.log(1e-10) / np.log(1 - mu / grand_l)
        print(f"{lam:6g}  {grand_l / mu:6.2f}  {iterations:8d}  {predites:9.0f}"
              f"   (convergé : {ok}, écart à la solution directe {np.abs(x - exacte).max():.1e})")


def seuil_du_pas(modele):
    print("\n=== Seuil du pas : autour de 2/L (lambda = 1)")
    q = modele.vecteur_requete("manteau chaud pour la neige")
    _, grand_l = courbures(modele.A, 1.0)
    for fraction in (0.5, 1.0, 1.9, 2.05):
        _, iterations, ok = descente(modele.A, q, 1.0, fraction / grand_l, iterations_max=2000)
        verdict = f"converge en {iterations} itérations" if ok else "ne converge pas"
        print(f"pas = {fraction:4.2f}/L : {verdict}")


if __name__ == "__main__":
    actifs_, modele_, questions_ = preparer("simple")
    lignes_csv = qualite_selon_lambda(actifs_, modele_, questions_)
    verifier_gradient(modele_)
    descente_selon_conditionnement(modele_)
    seuil_du_pas(modele_)
    with (RESULTATS / "regression.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["lambda", "kappa", "en_tete", "top_5"])
        w.writeheader()
        w.writerows(lignes_csv)
