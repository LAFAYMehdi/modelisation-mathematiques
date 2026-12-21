"""Construit donnees_publiques/annonces.npz à partir de ma veille Wiimote (à lancer sur MA machine seulement).

Entrée : ~/veille-wiimote/travail/lecture-totale/{fiches,resultats}.jsonl, que ma veille remplit depuis
Leboncoin et Vinted. Chaque annonce a un texte (titre + description) et un verdict donné par la lecture
de ses PHOTOS (oui, probable, incertain, non).

Sortie : uniquement des comptes de mots, aucun texte, aucun lien. Les mots qui apparaissent dans moins de
3 annonces sont écartés (téléphones, la plupart des noms propres) ; quelques noms de commune ou de boutique
répétés dans plusieurs annonces restent dans le vocabulaire. Les lignes sont mélangées.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
from lsa import mots
from scipy import sparse

DOSSIER = Path.home() / "veille-wiimote" / "travail" / "lecture-totale"
SORTIE = Path(__file__).resolve().parent.parent / "donnees_publiques" / "annonces.npz"
FREQUENCE_MIN = 3
GRAINE = 0


def lire_jsonl(chemin):
    with chemin.open(encoding="utf8") as f:
        return [json.loads(ligne) for ligne in f]


def annonces():
    """Les annonces à la fois lues sur photos et récupérées avec leur texte (la dernière lecture gagne)."""
    verdicts = {}
    for r in lire_jsonl(DOSSIER / "resultats.jsonl"):
        if r.get("statut") == "lu":
            verdicts[r["cle"]] = r["analyse"]["verdict"]
    fiches = {f["cle"]: f for f in lire_jsonl(DOSSIER / "fiches.jsonl")}
    return [(c, fiches[c], v) for c, v in verdicts.items() if c in fiches]


def normaliser(texte):
    return re.sub(r"\W+", " ", texte.lower()).strip()


def principal():
    lignes = annonces()
    rng = np.random.default_rng(GRAINE)
    ordre = rng.permutation(len(lignes))
    lignes = [lignes[i] for i in ordre]
    textes = [f"{f['titre'] or ''} {f['description'] or ''}" for _, f, _ in lignes]
    titres = [f["titre"] or "" for _, f, _ in lignes]
    documents = [mots(t) for t in textes]
    frequence = collections.Counter(m for d in documents for m in set(d))
    vocabulaire = sorted(m for m, n in frequence.items() if n >= FREQUENCE_MIN)
    indice = {m: i for i, m in enumerate(vocabulaire)}
    comptes = np.zeros((len(documents), len(vocabulaire)), dtype=np.int32)
    for i, doc in enumerate(documents):
        for m in doc:
            if m in indice:
                comptes[i, indice[m]] += 1
    comptes_titre = np.zeros_like(comptes)
    for i, titre in enumerate(titres):
        for m in mots(titre):
            if m in indice:
                comptes_titre[i, indice[m]] += 1
    groupes = {}
    identifiants = np.array([groupes.setdefault(normaliser(t), len(groupes)) for t in textes])
    prix = np.array([f["prix"] if isinstance(f["prix"], int | float) else np.nan for _, f, _ in lignes])
    texte_csr, titre_csr = sparse.csr_matrix(comptes), sparse.csr_matrix(comptes_titre)
    np.savez_compressed(
        SORTIE,
        comptes=texte_csr.data, indices=texte_csr.indices, indptr=texte_csr.indptr,
        forme=np.array(comptes.shape),
        titre_data=titre_csr.data, titre_indices=titre_csr.indices, titre_indptr=titre_csr.indptr,
        vocabulaire=np.array(vocabulaire), verdict=np.array([v for _, _, v in lignes]),
        site=np.array([f["site"] for _, f, _ in lignes]), prix=prix, groupe=identifiants,
    )
    print(f"{len(lignes)} annonces, {len(vocabulaire)} mots (dans {FREQUENCE_MIN} annonces ou plus)")
    print(collections.Counter(v for _, _, v in lignes), f"{len(groupes)} textes distincts")
    print("fichier :", SORTIE, f"{SORTIE.stat().st_size / 1e3:.0f} ko")


if __name__ == "__main__":
    sys.exit(principal())
