"""Test sur 20 questions neuves, écrites après les réglages et jamais utilisées pour en choisir un.

Les réglages sont ceux annoncés à l'avance : TF-IDF complet, LSA à k = 56, poids égaux, et poids des champs
appris sur les 16 premières questions (pas 1,0, 100 itérations). Rien n'est réglé sur les questions neuves.
Écrit resultats/questions-neuves.csv.
"""
import csv
import json

import apprentissage
import numpy as np
from catalogue import DATA
from evaluer import RESULTATS, bilan, evaluer, preparer
from scipy.stats import binomtest

PAS = 1.0
ITERATIONS = 100
K_ENERGIE = 56
K_CHOISI = 39   # meilleur k vu sur les 16 anciennes questions, testé ici sur des questions jamais vues


def questions_neuves():
    return json.loads((DATA / "questions-neuves.json").read_text(encoding="utf8"))["questions"]


def rang_a_score(rang):
    """2 en tête, 1 dans le top 5, 0 sinon (comme la validation croisée)."""
    return 0 if rang is None else (2 if rang == 1 else 1)


def poids_appris():
    donnees = apprentissage.preparer_donnees()[2]
    theta, _ = apprentissage.entrainer(donnees, PAS, ITERATIONS)
    return np.exp(theta)


def rangs_poids(poids, produits, questions):
    cos = apprentissage.cosinus_par_champ(produits, questions)
    donnees = apprentissage.donnees_de(produits, questions, cos)
    return [apprentissage.rang_avec_poids(poids, d) for d in donnees]


def principal():
    actifs, modele, _ = preparer("simple")
    neuves = questions_neuves()
    anciennes = preparer("simple")[2]["questions"]
    resultats = {}
    methodes = [("TF-IDF complet", None), (f"LSA k = {K_ENERGIE}", K_ENERGIE),
                (f"LSA k = {K_CHOISI}", K_CHOISI)]
    for nom, k in methodes:
        resultats[nom] = [ligne["rang"] for ligne in evaluer(modele, actifs, neuves, k)]
        anciens = evaluer(modele, actifs, anciennes, k)
        print(f"{nom:24s} 16 anciennes : {bilan(anciens)['en_tete']} / {bilan(anciens)['top_5']}", end="   ")
        lignes = [{"rang": r} for r in resultats[nom]]
        print(f"20 neuves : {bilan(lignes)['en_tete']} / {bilan(lignes)['top_5']}")
    poids = poids_appris()
    arrondis = {c: round(float(w), 2) for c, w in zip(apprentissage.CHAMPS, poids, strict=True)}
    print("poids appris sur les 16 anciennes :", arrondis)
    resultats["poids égaux"] = rangs_poids(np.ones(len(apprentissage.CHAMPS)), actifs, neuves)
    resultats["poids appris"] = rangs_poids(poids, actifs, neuves)
    for nom in ("poids égaux", "poids appris"):
        lignes = [{"rang": r} for r in resultats[nom]]
        print(f"{nom:24s} 20 neuves : {bilan(lignes)['en_tete']} / {bilan(lignes)['top_5']}")
    ecart = np.array([rang_a_score(a) - rang_a_score(b)
                      for a, b in zip(resultats["poids appris"], resultats["poids égaux"], strict=True)])
    mieux, moins = int((ecart > 0).sum()), int((ecart < 0).sum())
    p = binomtest(mieux, mieux + moins).pvalue if mieux + moins else 1.0
    print(f"poids appris contre égaux : {mieux} mieux / {moins} moins bien, test des signes p = {p:.2f}")
    RESULTATS.mkdir(exist_ok=True)
    with (RESULTATS / "questions-neuves.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", *resultats])
        for i, q in enumerate(neuves):
            w.writerow([q["id"], q["q"], *[resultats[n][i] or 0 for n in resultats]])
    return resultats


if __name__ == "__main__":
    principal()
