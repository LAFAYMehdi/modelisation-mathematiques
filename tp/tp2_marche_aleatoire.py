"""TP2 - La marche aléatoire, du graphe au texte (solutions)."""
import itertools
import json
import pathlib
import unicodedata

import networkx as nx
import numpy as np

PAGES = ["accueil", "cours", "tp", "exos", "biblio", "contact", "plan"]
LIENS = [
    ("accueil", "cours"), ("accueil", "tp"), ("accueil", "plan"),
    ("cours", "tp"), ("cours", "exos"),
    ("tp", "exos"), ("tp", "accueil"),
    ("exos", "tp"),
    ("biblio", "cours"), ("biblio", "accueil"),
    ("contact", "accueil"),
    ("plan", "accueil"), ("plan", "cours"), ("plan", "tp"),
    ("plan", "biblio"), ("plan", "contact"),
]
index = {nom: i for i, nom in enumerate(PAGES)}
N = len(PAGES)

A = np.zeros((N, N))
for depart, arrivee in LIENS:
    A[index[depart], index[arrivee]] = 1
transition = A / A.sum(axis=1, keepdims=True)

print("=== Exercice 1.1 : somme des lignes et des colonnes")
print("lignes   :", transition.sum(axis=1).round(3))
print("colonnes :", transition.sum(axis=0).round(3))
# Une ligne = loi de la destination suivante, donc somme 1.
# Une colonne n'a aucune raison de sommer à 1.

print("\n=== Exercice 2.1 : départ fixe contre départ uniforme (n = 30)")
d1 = np.zeros(N)
d1[index["contact"]] = 1.0
d2 = np.ones(N) / N
Pn = np.linalg.matrix_power(transition, 30)
p1, p2 = d1 @ Pn, d2 @ Pn
print("depuis contact :", p1.round(4))
print("depuis uniforme:", p2.round(4))
print(f"écart max : {np.abs(p1 - p2).max():.2e}")

print("\n=== Exercice 2.2 : page sans lien sortant (puits)")
A_puits = A.copy()
A_puits[index["contact"], :] = 0
somme = A_puits.sum(axis=1, keepdims=True)
P_puits = np.divide(A_puits, somme, out=np.zeros_like(A_puits), where=somme > 0)
v = d2.copy()  # départ uniforme
for pas in range(1, 101):
    v = v @ P_puits
    if pas in (1, 10, 100):
        print(f"masse après {pas:3d} pas : {v.sum():.6f}")
# La masse n'est plus conservée : la marche fuit par la page contact.


def pagerank(transition, amortissement=0.85, iterations=200, tolerance=1e-12):
    n = transition.shape[0]
    v = np.ones(n) / n
    for k in range(iterations):
        suivant = amortissement * (v @ transition) + (1 - amortissement) / n
        if np.abs(suivant - v).max() < tolerance:
            return suivant, k + 1
        v = suivant
    return v, iterations


rangs, it = pagerank(transition)
print("\n=== Exercice 3.1 : accueil contre tp (4 liens entrants chacune)")
print("liens entrants :", dict(zip(PAGES, A.sum(axis=0).astype(int), strict=True)))
print(f"tp {rangs[index['tp']]:.4f} | accueil {rangs[index['accueil']]:.4f}")

print("\n=== Exercice 3.2 : effet de l'amortissement")
for amort in [0.5, 0.85, 0.99]:
    r, it = pagerank(transition, amortissement=amort, iterations=2000)
    print(f"amortissement {amort} : {it:3d} itérations, écart max-min {r.max() - r.min():.4f}")

# Vérification contre networkx
G = nx.DiGraph()
G.add_nodes_from(PAGES)
G.add_edges_from(LIENS)
ref = nx.pagerank(G, alpha=0.85, tol=1e-12)
print(f"écart max avec networkx : {max(abs(ref[p] - rangs[index[p]]) for p in PAGES):.2e}")

# ---- Partie texte
CORPUS = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""


def nettoyer(texte):
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFD", texte.lower())
        if unicodedata.category(c) != "Mn"
    )
    return "".join(c if c.isalpha() and c.isascii() else " " for c in sans_accent)


propre = " ".join(nettoyer(CORPUS).split())
alphabet = sorted(set(propre))
position = {c: i for i, c in enumerate(alphabet)}
K = len(alphabet)

comptes = np.zeros((K, K))
for avant, apres in itertools.pairwise(propre):
    comptes[position[avant], position[apres]] += 1
sommes = comptes.sum(axis=1, keepdims=True)
M = np.divide(comptes, sommes, out=np.zeros_like(comptes), where=sommes > 0)

print("\n=== Exercice 4.1 : ce que la matrice a appris")
for c in ["q", "u", " "]:
    ligne = M[position[c]]
    top = np.argsort(-ligne)[:3]
    print(f"après {c!r} :", [(alphabet[i], round(float(ligne[i]), 2)) for i in top])
print("taille de l'alphabet :", K)
print("cases non nulles :", int((comptes > 0).sum()), "sur", comptes.size,
      "| transitions observées :", int(comptes.sum()))


def generer(depart=" ", longueur=120, temperature=1.0, graine=0):
    tirage = np.random.default_rng(graine)
    sortie = [depart]
    for _ in range(longueur - 1):
        ligne = M[position[sortie[-1]]]
        if ligne.sum() == 0:
            sortie.append(" ")
            continue
        if temperature != 1.0:
            poids = np.where(ligne > 0, ligne ** (1 / temperature), 0.0)
            ligne = poids / poids.sum()
        sortie.append(alphabet[tirage.choice(K, p=ligne)])
    return "".join(sortie)


print("\n=== Exercice 5.1 : température")
for t in [0.3, 1.0, 3.0]:
    print(f"T={t} :", repr(generer(temperature=t)[:60]))
# T faible : le texte se fige sur les transitions les plus fréquentes.
# T élevée : les transitions rares sont presque aussi probables, le texte part en vrille.
# C'est le même paramètre « temperature » que pour les modèles de langue d'IA générative.

print("\n=== Exercice 5.2 : bits par caractère")
uniforme = np.log2(K)
freq = comptes.sum(axis=1) / comptes.sum()
freq = freq[freq > 0]
h_freq = -np.sum(freq * np.log2(freq))
poids_ligne = comptes.sum(axis=1) / comptes.sum()
h_cond = 0.0
for i in range(K):
    ligne = M[i][M[i] > 0]
    h_cond += poids_ligne[i] * -np.sum(ligne * np.log2(ligne))
print(f"uniforme {uniforme:.4f} | fréquences {h_freq:.4f} | bigrammes {h_cond:.4f}")

# Essai perso : le même modèle de bigrammes, entraîné sur les descriptions de mon projet Lin & Laine
# (R5.10) au lieu des fables. Nécessite projet/data/ (voir le README) ; sauté sinon.
FICHIER = pathlib.Path(__file__).parent.parent / "projet" / "data" / "catalogue-lin-et-laine.json"
if FICHIER.exists():
    print("\n=== Essai perso : bigrammes sur les descriptions Lin & Laine")
    produits = json.loads(FICHIER.read_text(encoding="utf8"))["produits"]
    texte = " ".join(nettoyer(p["description"]) for p in produits)
    propre2 = " ".join(texte.split())
    alphabet2 = sorted(set(propre2))
    pos2 = {c: i for i, c in enumerate(alphabet2)}
    comptes2 = np.zeros((len(alphabet2), len(alphabet2)))
    for avant, apres in itertools.pairwise(propre2):
        comptes2[pos2[avant], pos2[apres]] += 1
    poids2 = comptes2.sum(axis=1) / comptes2.sum()
    h2 = 0.0
    for i in range(len(alphabet2)):
        ligne = comptes2[i] / comptes2[i].sum()
        ligne = ligne[ligne > 0]
        h2 += poids2[i] * -np.sum(ligne * np.log2(ligne))
    print(f"{len(propre2)} caractères, alphabet de {len(alphabet2)} symboles")
    print(f"uniforme {np.log2(len(alphabet2)):.4f} | bigrammes {h2:.4f} bits par caractère")
