"""Projet : PageRank sur le vrai graphe de liens du site de cours cours.gclab.fr.

On part de projet/liens.csv (38 pages, liens internes entre fichiers .md) et on :
  1. construit la matrice de transition et le PageRank à la main ;
  2. traite les pages sans lien sortant (puits) et compare deux traitements ;
  3. mesure la vitesse de convergence et la compare à la théorie (|lambda_2| <= alpha) ;
  4. compare le PageRank au simple nombre de liens entrants ;
  5. regarde le spectre (SVD) de la matrice d'adjacence.
Les figures sont écrites dans projet/figures/.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(ICI, "figures"), exist_ok=True)

# ---------------------------------------------------------------- 1. le graphe
with open(os.path.join(ICI, "liens.csv"), encoding="utf8") as f:
    lignes = list(csv.DictReader(f))
pages = sorted({l["depart"] for l in lignes} | {l["arrivee"] for l in lignes})
index = {p: i for i, p in enumerate(pages)}
N = len(pages)
A = np.zeros((N, N))
for l in lignes:
    A[index[l["depart"]], index[l["arrivee"]]] = 1

sortants = A.sum(axis=1)
entrants = A.sum(axis=0)
puits = np.where(sortants == 0)[0]
print(f"{N} pages, {int(A.sum())} liens, {len(puits)} pages sans lien sortant")
print("puits :", [pages[i] for i in puits])


# ---------------------------------------------------------------- 2. PageRank
def matrice_transition(A, mode):
    """mode 'fuite' : la ligne d'un puits reste nulle (la masse fuit).
       mode 'uniforme' : un puits renvoie vers toutes les pages avec la même probabilité."""
    n = A.shape[0]
    s = A.sum(axis=1, keepdims=True)
    P = np.divide(A, s, out=np.zeros_like(A), where=s > 0)
    if mode == "uniforme":
        P[s[:, 0] == 0, :] = 1.0 / n
    return P


def pagerank(P, alpha=0.85, tolerance=1e-12, max_iter=5000):
    n = P.shape[0]
    v = np.ones(n) / n
    historique = []
    for k in range(max_iter):
        suivant = alpha * (v @ P) + (1 - alpha) / n
        ecart = np.abs(suivant - v).sum()
        historique.append(ecart)
        v = suivant
        if ecart < tolerance:
            break
    return v, historique


P_fuite = matrice_transition(A, "fuite")
P_unif = matrice_transition(A, "uniforme")

r_fuite, _ = pagerank(P_fuite)
r_unif, hist = pagerank(P_unif)
print(f"\nsomme du PageRank : mode fuite = {r_fuite.sum():.4f}, mode uniforme = {r_unif.sum():.4f}")
# Avec la fuite, la somme n'est plus 1 : ce n'est plus une loi de probabilité.
# On normalise pour comparer les classements.
r_fuite_norm = r_fuite / r_fuite.sum()

G = nx.DiGraph()
G.add_nodes_from(pages)
G.add_edges_from((l["depart"], l["arrivee"]) for l in lignes)
ref = nx.pagerank(G, alpha=0.85, tol=1e-12, max_iter=1000)
ecart_nx = max(abs(ref[p] - r_unif[index[p]]) for p in pages)
print(f"écart maximal avec networkx (mode uniforme) : {ecart_nx:.2e}")

ordre_unif = np.argsort(-r_unif)
ordre_fuite = np.argsort(-r_fuite_norm)
print("\nTop 8, mode uniforme :")
for i in ordre_unif[:8]:
    print(f"  {pages[i]:50s} {r_unif[i]:.4f}   (entrants : {int(entrants[i])})")
communs = len(set(ordre_unif[:8]) & set(ordre_fuite[:8]))
print(f"pages communes dans le top 8 des deux traitements : {communs}/8")

# ---------------------------------------------------------------- 3. convergence
print("\nVitesse de convergence selon l'amortissement alpha")
print("alpha  | itérations | pente mesurée | |lambda_2| de la matrice de Google")
alphas = [0.5, 0.7, 0.85, 0.95, 0.99]
plt.figure(figsize=(7, 4.5))
for alpha in alphas:
    r, h = pagerank(P_unif, alpha=alpha, tolerance=1e-15)
    h = np.array(h)
    # pente : rapport moyen entre deux écarts successifs, mesuré une fois le régime transitoire passé
    # (on prend une fenêtre de 30 itérations après le premier tiers)
    debut = len(h) // 3
    zone = h[debut:debut + 30]
    pente = np.exp(np.mean(np.diff(np.log(zone))))
    # matrice de Google : G = alpha*P + (1-alpha)/n * 1 1^T ; sa 2e valeur propre est <= alpha
    Gm = alpha * P_unif + (1 - alpha) / N * np.ones((N, N))
    vp = np.sort(np.abs(np.linalg.eigvals(Gm)))[::-1]
    print(f"{alpha:5.2f}  | {len(h):10d} | {pente:13.3f} | {vp[1]:.3f}")
    plt.semilogy(h, label=f"alpha = {alpha}")
plt.xlabel("itération")
plt.ylabel("écart entre deux itérés (norme 1)")
plt.title("Convergence du PageRank sur le graphe du site")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(ICI, "figures", "convergence.png"), dpi=130)
plt.close()
# Théorie : l'erreur décroît comme |lambda_2|^k avec |lambda_2| <= alpha.
# Mesure : la pente asymptotique coïncide avec |lambda_2|, et vaut alpha à 1e-3 près ici.
# (Une mesure faite trop tôt, pendant le transitoire, donne une pente plus faible : c'est un piège.)

# ---------------------------------------------------------------- 4. PageRank contre liens entrants
def rangs(x):
    return np.argsort(np.argsort(-x))


rx, ry = rangs(r_unif).astype(float), rangs(entrants + 1e-9 * np.arange(N)).astype(float)
spearman = np.corrcoef(rx, ry)[0, 1]
print(f"\ncorrélation de rang (Spearman) PageRank / liens entrants : {spearman:.3f}")
ecarts = rangs(entrants + 1e-9 * np.arange(N)) - rangs(r_unif)
print("pages les plus mieux classées par PageRank que par leurs liens entrants :")
for i in np.argsort(-ecarts)[:3]:
    print(f"  {pages[i]:50s} rang PageRank {rangs(r_unif)[i] + 1:2d}, rang liens entrants {rangs(entrants + 1e-9 * np.arange(N))[i] + 1:2d}")

# ---------------------------------------------------------------- 5. spectre de l'adjacence
s = np.linalg.svd(A, compute_uv=False)
energie = np.cumsum(s ** 2) / np.sum(s ** 2)
k90 = int(np.argmax(energie >= 0.90)) + 1
k99 = int(np.argmax(energie >= 0.99)) + 1
print(f"\nmatrice d'adjacence {N} x {N} : rang {np.linalg.matrix_rank(A)}, "
      f"{k90} valeurs singulières pour 90 % de l'énergie, {k99} pour 99 %")
print(f"densité du graphe : {A.sum() / N ** 2:.3f}")
plt.figure(figsize=(6, 4))
plt.semilogy(s, "o-")
plt.xlabel("indice")
plt.ylabel("valeur singulière")
plt.title("Spectre de la matrice d'adjacence")
plt.tight_layout()
plt.savefig(os.path.join(ICI, "figures", "spectre.png"), dpi=130)
plt.close()

# ---------------------------------------------------------------- figure PageRank
plt.figure(figsize=(7, 7))
top = ordre_unif[:15][::-1]
plt.barh([pages[i].replace(".md", "") for i in top], r_unif[top])
plt.xlabel("PageRank (alpha = 0.85)")
plt.title("Pages les plus centrales du site")
plt.tight_layout()
plt.savefig(os.path.join(ICI, "figures", "top_pagerank.png"), dpi=130)
plt.close()
print("\nfigures écrites dans projet/figures/")
