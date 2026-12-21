"""Évalue la recherche LSA sur mes 16 questions de clients, comme `mesures/qualite.mjs` du projet R5.10.

Indicateurs identiques : « en tête » (la bonne réponse sort première) et « top 5 » (elle sort dans les
cinq premières). Les filtres (prix_max, en_stock, categorie) s'appliquent AVANT le classement, comme le
`where` de Chroma. Seuls les produits actifs sont indexés : un produit retiré ne peut donc pas sortir.
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from catalogue import charger_produits, charger_questions, texte_produit
from lsa import ModeleLSA

ICI = Path(__file__).parent
RESULTATS = ICI / "resultats"


def candidats(produits, filtres):
    """Indices des produits qui passent les filtres de la question."""
    gardes = []
    for i, p in enumerate(produits):
        if "prix_max" in filtres and p["prix"] > filtres["prix_max"]:
            continue
        if filtres.get("en_stock") and not p["en_stock"]:
            continue
        if "categorie" in filtres and p["categorie"] != filtres["categorie"]:
            continue
        gardes.append(i)
    return gardes


def classer(modele, produits, question, k):
    """Les cinq premières références pour une question, filtres appliqués."""
    scores = modele.scores(question["q"], k)
    indices = candidats(produits, question["filtres"])
    # tri stable : à score égal, l'ordre du catalogue décide (et un score nul ne sort jamais en tête)
    ordre = sorted(indices, key=lambda i: -scores[i])
    return [produits[i]["ref"] for i in ordre[:5]]


def rang_bonne_reponse(top5, question):
    """1 à 5, ou None si aucune réponse acceptée n'est dans le top 5."""
    for rang, ref in enumerate(top5, start=1):
        if ref in question["acceptes"]:
            return rang
    return None


def evaluer(modele, produits, questions, k):
    """Une ligne par question : top 5, rang de la bonne réponse."""
    lignes = []
    for q in questions:
        top5 = classer(modele, produits, q, k)
        lignes.append({"id": q["id"], "q": q["q"], "filtres": q["filtres"], "acceptes": q["acceptes"],
                       "top5": top5, "rang": rang_bonne_reponse(top5, q)})
    return lignes


def bilan(lignes):
    return {"en_tete": sum(1 for ligne in lignes if ligne["rang"] == 1),
            "top_5": sum(1 for ligne in lignes if ligne["rang"] is not None)}


def preparer(composition="simple", *, vides=True, racines=True, dossier=None):
    """Produits actifs, modèle entraîné sur eux, questions."""
    tous = charger_produits(dossier) if dossier else charger_produits()
    actifs = [p for p in tous if p["actif"]]
    modele = ModeleLSA([texte_produit(p, composition) for p in actifs], vides, racines)
    questions = charger_questions(dossier) if dossier else charger_questions()
    return actifs, modele, questions


def toutes_les_configurations():
    """Toutes les configurations (texte, mots vides, racines, k) et le rang obtenu à chaque question.

    Renvoie (configurations, rangs) ; rangs[c][q] vaut 1 à 5, ou 0 si la question est ratée.
    """
    configurations, rangs = [], []
    choix = itertools.product(["simple", "enrichie"], [True, False], [True, False])
    for composition, vides, racines in choix:
        actifs, modele, questions = preparer(composition, vides=vides, racines=racines)
        for k in [None, *range(1, len(modele.S) + 1)]:
            lignes = evaluer(modele, actifs, questions["questions"], k)
            configurations.append({"composition": composition, "mots_vides_retires": vides,
                                   "racines": racines, "k": "complet" if k is None else k})
            rangs.append([ligne["rang"] or 0 for ligne in lignes])
    return configurations, np.array(rangs)


def balayage():
    """Écrit resultats/balayage.csv : une ligne par configuration, avec ses deux indicateurs."""
    RESULTATS.mkdir(exist_ok=True)
    configurations, rangs = toutes_les_configurations()
    lignes_csv = []
    for config, ligne in zip(configurations, rangs, strict=True):
        lignes_csv.append({**config, "en_tete": int((ligne == 1).sum()), "top_5": int((ligne > 0).sum())})
    with (RESULTATS / "balayage.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes_csv[0]))
        w.writeheader()
        w.writerows(lignes_csv)
    return lignes_csv


def principal():
    lignes = balayage()
    print(f"{len(lignes)} configurations évaluées -> resultats/balayage.csv")
    meilleure = max(lignes, key=lambda ligne: (ligne["en_tete"], ligne["top_5"]))
    print("meilleure sur les 16 questions :", meilleure)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        actifs_, modele_, questions_ = preparer()
        print(json.dumps(bilan(evaluer(modele_, actifs_, questions_["questions"], None))))
    else:
        principal()
