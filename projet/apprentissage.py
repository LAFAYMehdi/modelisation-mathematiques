"""Apprendre les poids des champs (nom, catégorie, description, usages) par descente de gradient.

Le score d'un produit pour une question est une somme pondérée des cosinus champ par champ :
    score(i) = somme_f  w_f * cos(question, champ f du produit i),      w_f = exp(theta_f) > 0
Le coût est l'entropie croisée d'un softmax sur les produits candidats : il baisse quand les produits
acceptés pour la question prennent de la place dans le classement.
    perte = - log( somme des exp(score) des acceptés / somme des exp(score) de tous les candidats )
Le gradient est calculé par nombres duaux (duaux.py), sans aucune formule de dérivée écrite à la main ;
des tests le comparent à des différences centrées.
"""
import duaux
import numpy as np
from catalogue import charger_produits, charger_questions
from evaluer import candidats
from lsa import ModeleLSA

CHAMPS = ("nom", "categorie", "description", "usages")
# Au-delà de cette perte, on considère que la descente diverge.
BORNE_DIVERGENCE = 1e6
REGULARISATION = 0.1   # tire theta vers 0, c'est-à-dire tous les poids vers 1 (choisie avant les mesures)


def texte_du_champ(produit, champ):
    if champ == "usages":
        return " ".join([*produit["tags"], *produit["matieres"]])
    return produit[champ]


def cosinus_par_champ(produits, questions):
    """cos[q][i][f] : cosinus entre la question q et le champ f du produit i (espace des mots, sans SVD)."""
    modeles = [ModeleLSA([texte_du_champ(p, champ) for p in produits]) for champ in CHAMPS]
    return [np.stack([m.scores(q["q"], None) for m in modeles], axis=1) for q in questions]


def donnees_de(produits, questions, cos):
    """Pour chaque question : les lignes de cosinus des candidats, et la position des produits acceptés."""
    sortie = []
    for q, c in zip(questions, cos, strict=True):
        indices = candidats(produits, q["filtres"])
        refs = [produits[i]["ref"] for i in indices]
        acceptes = [k for k, ref in enumerate(refs) if ref in q["acceptes"]]
        lignes = [c[i].tolist() for i in indices]
        sortie.append({"id": q["id"], "lignes": lignes, "refs": refs, "acceptes": acceptes})
    return sortie


def perte(theta, donnees, regularisation=REGULARISATION):
    """Perte moyenne sur les questions (theta : liste de Dual ou de flottants)."""
    poids = [duaux.exp(t) if isinstance(t, duaux.Dual) else duaux.Dual(np.exp(t)) for t in theta]
    total = duaux.Dual(0.0)
    for d in donnees:
        exps = []
        for ligne in d["lignes"]:
            score = poids[0] * ligne[0]
            for f in range(1, len(CHAMPS)):
                score = score + poids[f] * ligne[f]
            exps.append(duaux.exp(score))
        tous = exps[0]
        for e in exps[1:]:
            tous = tous + e
        bons = exps[d["acceptes"][0]]
        for k in d["acceptes"][1:]:
            bons = bons + exps[k]
        total = total + (duaux.log(tous) - duaux.log(bons))
    moyenne = total / len(donnees)
    penalite = sum((t * t for t in theta[1:]), theta[0] * theta[0]) * (regularisation / 2)
    return moyenne + penalite


def valeur_perte(theta, donnees, regularisation=REGULARISATION):
    return perte([duaux.Dual(t) for t in theta], donnees, regularisation).valeur


def gradient_perte(theta, donnees, regularisation=REGULARISATION):
    return np.array(duaux.gradient(lambda th: perte(th, donnees, regularisation), list(theta)))


def entrainer(donnees, pas, iterations, regularisation=REGULARISATION):
    """Descente de gradient à pas fixe depuis theta = 0. Renvoie (theta, historique de la perte)."""
    theta = np.zeros(len(CHAMPS))
    historique = [valeur_perte(theta, donnees, regularisation)]
    for _ in range(iterations):
        try:
            theta = theta - pas * gradient_perte(theta, donnees, regularisation)
            historique.append(valeur_perte(theta, donnees, regularisation))
        except OverflowError:   # exp(score) hors des flottants : la descente a divergé
            historique.append(float("inf"))
            break
        if not np.isfinite(theta).all() or historique[-1] > BORNE_DIVERGENCE:
            break
    return theta, historique


def rang_avec_poids(poids, d):
    """Rang (1 à 5) de la meilleure réponse acceptée selon les poids, ou None hors du top 5."""
    scores = [sum(p * c for p, c in zip(poids, ligne, strict=True)) for ligne in d["lignes"]]
    ordre = sorted(range(len(scores)), key=lambda i: -scores[i])[:5]
    for rang, i in enumerate(ordre, start=1):
        if i in d["acceptes"]:
            return rang
    return None


def preparer_donnees():
    produits = [p for p in charger_produits() if p["actif"]]
    questions = charger_questions()["questions"]
    cos = cosinus_par_champ(produits, questions)
    return produits, questions, donnees_de(produits, questions, cos)
