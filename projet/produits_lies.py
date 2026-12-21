"""« Produits liés » par marche aléatoire sur un graphe de voisins (TP2 appliqué au catalogue).

Chaque produit pointe vers ses K plus proches voisins (cosinus dans l'espace LSA de rang effectif).
Cela donne une matrice de transition (chaque ligne somme à 1 : K voisins, pas de puits). On en tire :
  - le PageRank : quels produits sont les plus « centraux » du catalogue ;
  - un PageRank personnalisé (la marche repart toujours du produit consulté) : les produits liés ;
  - une mesure de qualité : la part des produits liés qui sont de la même catégorie que le produit consulté.
"""
import csv

import networkx as nx
import numpy as np
from evaluer import RESULTATS, preparer

K_VOISINS = 5


def matrice_transition(modele, k, voisins=K_VOISINS):
    """transition[i, j] = 1/voisins si j est parmi les `voisins` plus proches de i (sauf i lui-même)."""
    d = modele._normaliser(modele.documents(k))
    similarite = d @ d.T
    np.fill_diagonal(similarite, -np.inf)
    n = similarite.shape[0]
    transition = np.zeros((n, n))
    for i in range(n):
        for j in np.argsort(-similarite[i], kind="stable")[:voisins]:
            transition[i, j] = 1.0 / voisins
    return transition


def pagerank(transition, amortissement=0.85, depart=None, tolerance=1e-12, iterations=2000):
    """PageRank par la puissance itérée. `depart` : loi de redémarrage (uniforme par défaut)."""
    n = transition.shape[0]
    redemarrage = np.ones(n) / n if depart is None else depart
    v = redemarrage.copy()
    for etape in range(iterations):
        suivant = amortissement * (v @ transition) + (1 - amortissement) * redemarrage
        if np.abs(suivant - v).sum() < tolerance:
            return suivant, etape + 1
        v = suivant
    return v, iterations


def produits_lies(transition, i, nombre=3, amortissement=0.5):
    """Les `nombre` produits les plus visités par une marche qui repart toujours de i."""
    depart = np.zeros(transition.shape[0])
    depart[i] = 1.0
    rangs, _ = pagerank(transition, amortissement, depart)
    rangs[i] = -1
    return list(np.argsort(-rangs)[:nombre])


def principal():
    actifs, modele, _ = preparer("simple")
    k = modele.rang_effectif(0.90)
    transition = matrice_transition(modele, k)
    n = len(actifs)
    print(f"{n} produits, rang effectif k = {k}, {K_VOISINS} voisins par produit")
    print("chaque ligne de transition somme à 1 :", np.allclose(transition.sum(axis=1), 1))

    rangs, iterations = pagerank(transition)
    graphe = nx.from_numpy_array(transition, create_using=nx.DiGraph)
    reference = nx.pagerank(graphe, alpha=0.85, tol=1e-12, weight="weight", max_iter=1000)
    ecart = max(abs(reference[i] - rangs[i]) for i in range(n))
    print(f"PageRank en {iterations} itérations, somme {rangs.sum():.6f}, écart avec networkx {ecart:.1e}")

    entrants = (transition > 0).sum(axis=0)
    print("\nLes 5 produits les plus centraux :")
    for i in np.argsort(-rangs)[:5]:
        produit = actifs[i]
        print(f"  {produit['ref']} {produit['nom']:28s} PageRank {rangs[i]:.4f}"
              f"  (cité par {entrants[i]} produits)")
    print(f"corrélation PageRank / nombre de voisinages entrants : {np.corrcoef(rangs, entrants)[0, 1]:.3f}")

    print("\nAmortissement : nombre d'itérations et écart entre le plus et le moins central")
    for amortissement in (0.5, 0.85, 0.99):
        r, it = pagerank(transition, amortissement)
        print(f"  {amortissement} : {it:4d} itérations, écart {r.max() - r.min():.4f}")

    categories = np.array([p["categorie"] for p in actifs])
    voisins_simples = [list(np.argsort(-transition[i], kind="stable")[:3]) for i in range(n)]
    liees = [produits_lies(transition, i) for i in range(n)]
    purete_voisins = np.mean([np.mean(categories[v] == categories[i]) for i, v in enumerate(voisins_simples)])
    purete_marche = np.mean([np.mean(categories[v] == categories[i]) for i, v in enumerate(liees)])
    print("\nPart des 3 produits liés qui sont de la même catégorie :")
    print(f"  3 plus proches voisins directs : {purete_voisins:.1%}")
    print(f"  marche personnalisée (amortissement 0.5) : {purete_marche:.1%}")
    tailles = [(categories == c).sum() for c in set(categories)]
    hasard = sum(t * (t - 1) for t in tailles) / (n * (n - 1))
    print(f"  tirage au hasard : {hasard:.1%}")

    with (RESULTATS / "produits-lies.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["ref", "nom", "categorie", "pagerank", "cite_par", "produits_lies"])
        for i, p in enumerate(actifs):
            w.writerow([p["ref"], p["nom"], p["categorie"], f"{rangs[i]:.5f}", entrants[i],
                        " ".join(actifs[j]["ref"] for j in liees[i])])


if __name__ == "__main__":
    principal()
