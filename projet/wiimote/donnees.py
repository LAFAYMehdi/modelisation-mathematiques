"""Charge donnees_publiques/annonces.npz : comptes de mots d'annonces Leboncoin et Vinted (aucun texte)."""
from pathlib import Path

import numpy as np
from scipy import sparse

FICHIER = Path(__file__).resolve().parent.parent / "donnees_publiques" / "annonces.npz"
POSITIFS = ("oui", "probable")


def charger(fichier=FICHIER):
    """Dictionnaire : comptes (annonces par mots), titre (mêmes colonnes), vocabulaire, y, verdict, prix,
    site, groupe.

    y vaut 1 pour une Wii Remote Plus officielle (verdict « oui » ou « probable » après lecture des photos),
    0 pour « non », et -1 pour « incertain » (écarté des mesures).
    """
    d = np.load(fichier)
    forme = tuple(d["forme"])
    brut = sparse.csr_matrix((d["comptes"], d["indices"], d["indptr"]), shape=forme)
    comptes = brut.toarray().astype(float)
    titre = sparse.csr_matrix((d["titre_data"], d["titre_indices"], d["titre_indptr"]), shape=forme).toarray()
    verdict = d["verdict"]
    y = np.where(np.isin(verdict, POSITIFS), 1, np.where(verdict == "non", 0, -1))
    return {"comptes": comptes, "titre": titre.astype(float), "vocabulaire": d["vocabulaire"], "y": y,
            "verdict": verdict, "prix": d["prix"], "site": d["site"], "groupe": d["groupe"]}


def sans_incertains(donnees):
    """Même dictionnaire, sans les annonces « incertain »."""
    garde = donnees["y"] >= 0
    return {cle: (valeur[garde] if cle != "vocabulaire" else valeur) for cle, valeur in donnees.items()}
