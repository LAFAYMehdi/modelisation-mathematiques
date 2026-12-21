"""Apprentissage des poids par champ : gradient par duaux, seuil du pas, validation hors échantillon.

Sortie lisible : resultats/analyse_apprentissage.sortie.txt (environ 3 minutes).
Écrit resultats/poids-appris.csv.
"""
import csv

import numpy as np
from apprentissage import (
    CHAMPS,
    entrainer,
    gradient_perte,
    preparer_donnees,
    rang_avec_poids,
    valeur_perte,
)
from evaluer import RESULTATS

PAS = 1.0
ITERATIONS = 100
TOLERANCE_MINIMUM = 1e-3   # écart à la perte minimale en dessous duquel on dit « au minimum »


def verifier_gradient(donnees):
    print("=== Gradient par nombres duaux contre différences centrées (en theta = 0)")
    theta = np.zeros(len(CHAMPS))
    dual = gradient_perte(theta, donnees)
    h = 1e-6
    centre = np.array([(valeur_perte(theta + h * e, donnees) - valeur_perte(theta - h * e, donnees)) / (2 * h)
                       for e in np.eye(len(CHAMPS))])
    print(f"écart maximal sur les {len(CHAMPS)} coordonnées : {np.abs(dual - centre).max():.1e}")


def courbure_maximale(theta, donnees, h=1e-5):
    """Plus grande valeur propre du hessien, estimée par différences centrées du gradient (qui est exact)."""
    n = len(theta)
    hessien = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        hessien[:, j] = (gradient_perte(theta + e, donnees) - gradient_perte(theta - e, donnees)) / (2 * h)
    return float(np.linalg.eigvalsh((hessien + hessien.T) / 2).max())


def etude_du_pas(donnees):
    print("\n=== Seuil du pas (TP3, exercices 4.1 et 5.1) : perte après 100 itérations")
    theta_final, historique_min = entrainer(donnees, PAS, 300)
    minimum = historique_min[-1]
    courbure = courbure_maximale(theta_final, donnees)
    print(f"perte minimale atteinte : {minimum:.3f}")
    print(f"courbure maximale au minimum : L = {courbure:.2f}, donc seuil prévu 2/L = {2 / courbure:.2f}")
    print("pas    perte finale   verdict")
    for pas in (0.1, 0.5, 1.0, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
        _, historique = entrainer(donnees, pas, ITERATIONS)
        finale = historique[-1]
        if not np.isfinite(finale) or finale > historique[0]:
            verdict = "diverge"
        elif finale - minimum < TOLERANCE_MINIMUM:
            verdict = "converge vers le minimum"
        elif pas < 2 / courbure:
            verdict = "converge, encore en route"
        else:
            verdict = "oscille au-dessus du minimum"
        print(f"{pas:4.1f}   {finale:10.3f}   {verdict}")


def validation_hors_echantillon(donnees):
    print(f"\n=== Une question à la fois hors échantillon (apprentissage sur les 15 autres, pas {PAS})")
    lignes, rangs_appris, rangs_egaux, poids_par_pli = [], [], [], []
    for i, d in enumerate(donnees):
        reste = [x for j, x in enumerate(donnees) if j != i]
        theta, _ = entrainer(reste, PAS, ITERATIONS)
        poids = np.exp(theta)
        poids_par_pli.append(poids)
        rangs_appris.append(rang_avec_poids(poids, d))
        rangs_egaux.append(rang_avec_poids([1.0] * len(CHAMPS), d))
        lignes.append([d["id"], *[f"{p:.2f}" for p in poids], rangs_appris[-1] or "", rangs_egaux[-1] or ""])
    for nom, rangs in (("poids appris", rangs_appris), ("poids égaux", rangs_egaux)):
        tete, top5 = sum(1 for r in rangs if r == 1), sum(1 for r in rangs if r)
        print(f"{nom:13s}: {tete} en tête, {top5} dans le top 5")
    poids_par_pli = np.array(poids_par_pli)
    moyens = [round(float(x), 2) for x in poids_par_pli.mean(axis=0)]
    print("poids moyens par champ :", dict(zip(CHAMPS, moyens, strict=True)))
    ecarts = [round(float(x), 2) for x in poids_par_pli.std(axis=0, ddof=1)]
    print("écart-type d'un pli à l'autre :", dict(zip(CHAMPS, ecarts, strict=True)))
    with (RESULTATS / "poids-appris.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["question_retiree", *[f"w_{c}" for c in CHAMPS], "rang_appris", "rang_poids_egaux"])
        w.writerows(lignes)


if __name__ == "__main__":
    _, _, donnees_ = preparer_donnees()
    verifier_gradient(donnees_)
    etude_du_pas(donnees_)
    validation_hors_echantillon(donnees_)
