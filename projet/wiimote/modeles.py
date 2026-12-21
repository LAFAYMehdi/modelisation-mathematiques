"""TF-IDF, SVD et régression logistique par descente de gradient, pour classer les annonces.

Tout est écrit à la main avec numpy : le TF-IDF suit celui de lsa.py, la descente est celle du TP3 (pas 1/L,
seuil 2/L) et son gradient est vérifié contre les nombres duaux de duaux.py (voir descente.py et les tests).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

ITERATIONS_MAX = 20000
TOLERANCE_GRADIENT = 1e-7
EXPOSANT_MAX = 30.0


def idf_de(comptes):
    """Idf lissé (même formule que lsa.py), calculé sur l'ensemble d'entraînement seulement."""
    n = len(comptes)
    frequence = (comptes > 0).sum(axis=0)
    return np.log((1 + n) / (1 + frequence)) + 1


def tfidf(comptes, idf):
    matrice = comptes * idf
    normes = np.linalg.norm(matrice, axis=1, keepdims=True)
    return matrice / np.where(normes == 0, 1, normes)


def sigmoide(s):
    return 1 / (1 + np.exp(-np.clip(s, -EXPOSANT_MAX, EXPOSANT_MAX)))


def perte(w, b, x, y, lam):
    """Entropie croisée moyenne + (lam / 2) * ||w||^2, calculée sans dépassement."""
    s = x @ w + b
    return float(np.mean(np.logaddexp(0, s) - y * s) + lam / 2 * (w @ w))


def gradient(w, b, x, y, lam):
    erreur = sigmoide(x @ w + b) - y
    return x.T @ erreur / len(y) + lam * w, float(erreur.mean())


def courbure_max(x, lam):
    """L de la perte : plus grande valeur propre de AᵀA / (4n), plus lam, avec A = [X, colonne de 1].

    La sigmoïde a une pente d'au plus 1/4. La colonne de 1 est celle du biais b : l'oublier donne un L dix
    fois trop petit et un « seuil » 2/L faux (erreur de ma première version, voir le README).
    """
    augmentee = np.hstack([x, np.ones((len(x), 1))])
    sigma = np.linalg.norm(augmentee, 2)
    return sigma**2 / (4 * len(x)) + lam


def entrainer(x, y, lam, facteur_pas=1.0):
    """Descente de gradient à pas fixe facteur_pas / L depuis w = 0. Renvoie (w, b, iterations, perte)."""
    pas = facteur_pas / courbure_max(x, lam)
    w, b = np.zeros(x.shape[1]), 0.0
    iterations = 0
    for _ in range(ITERATIONS_MAX):
        gw, gb = gradient(w, b, x, y, lam)
        w, b = w - pas * gw, b - pas * gb
        iterations += 1
        if np.sqrt(gw @ gw + gb * gb) < TOLERANCE_GRADIENT:
            break
    return w, b, iterations, perte(w, b, x, y, lam)


def entrainer_rapide(x, y, lam):
    """Même perte, même gradient, minimisée par L-BFGS (scipy) : la descente simple demande trop d'itérations.

    Sert aux validations croisées ; entrainer() sert à montrer que ma descente atteint le même minimum.
    """
    d = x.shape[1]

    def fonction(v):
        g, gb = gradient(v[:d], v[d], x, y, lam)
        return perte(v[:d], v[d], x, y, lam), np.append(g, gb)

    resultat = minimize(fonction, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return resultat.x[:d], float(resultat.x[d]), int(resultat.nit), float(resultat.fun)


def scores(w, b, x):
    return x @ w + b


def auc(score, y):
    """Probabilité qu'un positif soit mieux classé qu'un négatif (Mann-Whitney, égalités comptées 1/2)."""
    rangs = rankdata(score)
    positifs = y == 1
    n1, n0 = positifs.sum(), (~positifs).sum()
    return float((rangs[positifs].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def part_ecartee(score, y, rappel=0.95):
    """Part des annonces qu'on peut écarter sans lire leurs photos en gardant au moins `rappel` des positifs.

    Le seuil est placé sur le positif qui ferme le rappel demandé : tout ce qui est en dessous est écarté.
    """
    positifs = np.sort(score[y == 1])[::-1]
    gardes = int(np.ceil(rappel * len(positifs)))
    seuil = positifs[gardes - 1]
    return float(np.mean(score < seuil))


def svd_projection(x_entrainement, k):
    """Matrice de projection (mots, k) et valeurs singulières : une annonce devient k coordonnées."""
    _, s, vt = np.linalg.svd(x_entrainement, full_matrices=False)
    return vt[:k].T, s
