"""Une autre façon de chercher : régression (moindres carrés régularisés), résolue par descente de gradient.

Au lieu du cosinus, on cherche les poids x des produits qui reconstruisent le mieux la question :
    minimiser f(x) = 1/2 ||A^T x - q||^2 + lambda/2 ||x||^2          (A : produits x mots, q : la question)
Le score d'un produit est son poids x_i. C'est une moyenne pondérée de produits qui explique la question,
et non plus un produit isolé qui lui ressemble. Cela met en jeu le TP3 :
  - le gradient  A (A^T x - q) + lambda x , vérifié par différences centrées (TP3, exercice 1.1) ;
  - la fonction est quadratique : sa plus grande courbure est L = sigma_1^2 + lambda et la plus petite
    mu = sigma_min^2 + lambda, donc le conditionnement kappa = L / mu (TP3, exercice 4.2) ;
  - la descente à pas fixe converge si et seulement si le pas est < 2/L (TP3, exercice 4.1), avec le facteur
    1 - eta*mu par itération dans la direction la plus lente.
"""
import numpy as np
from evaluer import candidats


def gradient(a, q, x, regularisation):
    return a @ (a.T @ x - q) + regularisation * x


def fonction(a, q, x, regularisation):
    residu = a.T @ x - q
    return 0.5 * residu @ residu + 0.5 * regularisation * x @ x


def gradient_numerique(a, q, x, regularisation, h=1e-6):
    """Différences centrées, coordonnée par coordonnée : sert à vérifier le gradient analytique."""
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (fonction(a, q, x + e, regularisation) - fonction(a, q, x - e, regularisation)) / (2 * h)
    return g


def courbures(a, regularisation):
    """(mu, L) : plus petite et plus grande valeur propre de A A^T + lambda I."""
    s = np.linalg.svd(a, compute_uv=False)
    return s[-1] ** 2 + regularisation, s[0] ** 2 + regularisation


def solution_directe(a, q, regularisation):
    """Équations normales : (A A^T + lambda I) x = A q."""
    return np.linalg.solve(a @ a.T + regularisation * np.eye(a.shape[0]), a @ q)


TOLERANCE = 1e-10            # on s'arrête quand la norme du gradient passe sous ce seuil
BORNE_DIVERGENCE = 1e12      # au-delà, on considère que la descente diverge


def descente(a, q, regularisation, pas, iterations_max=100_000):
    """Descente de gradient à pas fixe. Renvoie (x, nombre d'itérations, convergé ?)."""
    x = np.zeros(a.shape[0])
    for etape in range(1, iterations_max + 1):
        g = gradient(a, q, x, regularisation)
        if np.linalg.norm(g) < TOLERANCE:
            return x, etape, True
        x = x - pas * g
        if not np.isfinite(x).all() or np.linalg.norm(x) > BORNE_DIVERGENCE:
            return x, etape, False
    return x, iterations_max, False


def classer_regression(modele, produits, question, regularisation):
    """Cinq premières références selon les poids de la régression, filtres appliqués avant."""
    q = modele.vecteur_requete(question["q"])
    poids = solution_directe(modele.A, q, regularisation)
    ordre = sorted(candidats(produits, question["filtres"]), key=lambda i: -poids[i])
    return [produits[i]["ref"] for i in ordre[:5]]
