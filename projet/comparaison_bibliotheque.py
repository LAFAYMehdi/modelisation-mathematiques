"""Mon TF-IDF et ma SVD à la main, comparés à scikit-learn (TfidfVectorizer, TruncatedSVD).

Même découpage en mots (celui de lsa.mots) : seul le calcul change. On mesure l'écart sur la matrice,
sur les valeurs singulières, sur les scores de recherche, puis sur la qualité aux 16 questions.
"""
import time

import numpy as np
from catalogue import texte_produit
from evaluer import bilan, candidats, evaluer, preparer, rang_bonne_reponse
from lsa import mots
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

K = 40


def principal():
    actifs, modele, questions = preparer("simple")
    textes = [texte_produit(p, "simple") for p in actifs]

    vectoriseur = TfidfVectorizer(analyzer=mots, smooth_idf=True, norm="l2")
    x = vectoriseur.fit_transform(textes)
    vocabulaire_sk = sorted(vectoriseur.vocabulary_, key=vectoriseur.vocabulary_.get)
    meme_vocabulaire = vocabulaire_sk == sorted(modele.vocabulaire, key=modele.vocabulaire.get)
    ecart_a = np.abs(x.toarray() - modele.A).max()
    print("=== TF-IDF : mon calcul contre TfidfVectorizer")
    print(f"même vocabulaire : {meme_vocabulaire} ({len(vocabulaire_sk)} mots)")
    print(f"écart maximal sur la matrice {x.shape[0]} x {x.shape[1]} : {ecart_a:.1e}")

    print(f"\n=== SVD : numpy.linalg.svd (complète) contre TruncatedSVD (arpack, k = {K})")
    debut = time.perf_counter()
    np.linalg.svd(modele.A, full_matrices=False)
    t_complet = time.perf_counter() - debut
    svd = TruncatedSVD(n_components=K, algorithm="arpack", random_state=0)
    debut = time.perf_counter()
    docs_sk = svd.fit_transform(x)
    t_trunc = time.perf_counter() - debut
    ecart_s = np.abs(svd.singular_values_ - modele.S[:K]).max()
    print(f"écart maximal sur les {K} premières valeurs singulières : {ecart_s:.1e}")
    print(f"temps : complète {t_complet * 1000:.1f} ms, tronquée {t_trunc * 1000:.1f} ms")

    print("\n=== Scores de recherche : cosinus dans l'espace de rang k, mon calcul contre scikit-learn")
    pire = 0.0
    lignes_sk = []
    docs_sk_norm = docs_sk / np.linalg.norm(docs_sk, axis=1, keepdims=True)
    for q in questions["questions"]:
        mon = modele.scores(q["q"], K)
        requete = svd.transform(vectoriseur.transform([q["q"]]))[0]
        sk = docs_sk_norm @ (requete / np.linalg.norm(requete))
        pire = max(pire, np.abs(mon - sk).max())
        ordre = sorted(candidats(actifs, q["filtres"]), key=lambda i: -sk[i])
        top5 = [actifs[i]["ref"] for i in ordre[:5]]
        lignes_sk.append({"rang": rang_bonne_reponse(top5, q)})
    print(f"écart maximal sur les scores, 16 questions x {len(actifs)} produits : {pire:.1e}")

    print(f"\n=== Qualité aux 16 questions, k = {K}")
    mien = bilan(evaluer(modele, actifs, questions["questions"], K))
    print(f"mon calcul    : {mien['en_tete']} en tête, {mien['top_5']} dans le top 5")
    sk_bilan = bilan(lignes_sk)
    print(f"scikit-learn  : {sk_bilan['en_tete']} en tête, {sk_bilan['top_5']} dans le top 5")


if __name__ == "__main__":
    principal()
