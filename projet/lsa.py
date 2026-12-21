"""Recherche par le sens, sans réseau de neurones : TF-IDF puis SVD tronquée (LSA).

Un produit est une ligne d'une matrice A (produits x mots). A = U S Vt. En gardant les k plus
grandes valeurs singulières, chaque produit devient un point de dimension k (U_k S_k) et une
question y est projetée avec V_k. C'est le TP1 (SVD, rang faible, Eckart-Young) appliqué à mon
propre catalogue.
"""
import re
import unicodedata

import numpy as np

# Petite liste maison de mots vides français : ils n'apportent rien au sens d'une question.
MOTS_VIDES = frozenset([
    "a", "ai", "apres", "as", "au", "aussi", "aux", "avant", "avec", "avoir", "c", "ce", "ces", "comme",
    "d", "dans", "de", "des", "du", "elle", "en", "est", "et", "etre", "faire", "fait", "faut", "il",
    "ils", "j", "je", "l", "la", "le", "les", "leur", "lui", "m", "ma", "mais", "me", "mes", "moi",
    "mon", "n", "ne", "nos", "notre", "nous", "on", "ont", "ou", "par", "pas", "pendant", "plus",
    "pour", "qu", "quand", "que", "qui", "s", "sa", "sans", "se", "ses", "si", "son", "sont", "sous",
    "sur", "t", "ta", "te", "tes", "toi", "ton", "tous", "tout", "toute", "tres", "tu", "un", "une",
    "va", "vais", "vont", "vos", "votre", "vous", "y",
])


# En dessous de cette longueur, un mot qui finit par s ou x n'est pas un pluriel (bas, pas, prix...).
LONGUEUR_MIN_RACINE = 3


def sans_accents(texte):
    decompose = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in decompose if unicodedata.category(c) != "Mn")


def racine(mot):
    """Racine très grossière : on retire le pluriel (s, x). Rien de plus, pour rester simple."""
    return mot[:-1] if len(mot) > LONGUEUR_MIN_RACINE and mot[-1] in "sx" else mot


def mots(texte, vides=True, racines=True):
    liste = re.findall(r"[a-z0-9]+", sans_accents(texte))
    if vides:
        liste = [m for m in liste if m not in MOTS_VIDES]
    if racines:
        liste = [racine(m) for m in liste]
    return liste


class ModeleLSA:
    """TF-IDF écrit à la main, puis SVD de numpy."""

    def __init__(self, textes, vides=True, racines=True):
        self.vides, self.racines = vides, racines
        documents = [mots(t, vides, racines) for t in textes]
        self.vocabulaire = {m: i for i, m in enumerate(sorted({m for d in documents for m in d}))}
        n, v = len(documents), len(self.vocabulaire)
        comptes = np.zeros((n, v))
        for i, doc in enumerate(documents):
            for m in doc:
                comptes[i, self.vocabulaire[m]] += 1
        frequence_doc = (comptes > 0).sum(axis=0)
        # idf lissé : jamais nul, jamais de division par zéro
        self.idf = np.log((1 + n) / (1 + frequence_doc)) + 1
        self.A = self._normaliser(comptes * self.idf)
        self.U, self.S, self.Vt = np.linalg.svd(self.A, full_matrices=False)

    @staticmethod
    def _normaliser(matrice):
        normes = np.linalg.norm(matrice, axis=-1, keepdims=True)
        return np.divide(matrice, normes, out=np.zeros_like(matrice), where=normes > 0)

    def vecteur_requete(self, texte):
        """TF-IDF d'une question, avec l'idf du catalogue ; les mots inconnus sont ignorés."""
        v = np.zeros(len(self.vocabulaire))
        for m in mots(texte, self.vides, self.racines):
            if m in self.vocabulaire:
                v[self.vocabulaire[m]] += 1
        return self._normaliser(v * self.idf)

    def documents(self, k=None):
        """Les produits dans l'espace de rang k (k = None : l'espace des mots, sans SVD)."""
        return self.A if k is None else self.U[:, :k] * self.S[:k]

    def requete(self, texte, k=None):
        """La question dans le même espace. Vt est DÉJÀ transposée : V_k = Vt[:k].T."""
        q = self.vecteur_requete(texte)
        return q if k is None else q @ self.Vt[:k].T

    def scores(self, texte, k=None):
        """Cosinus entre la question et chaque produit (0 si la question est vide)."""
        d = self._normaliser(self.documents(k))
        q = self._normaliser(self.requete(texte, k))
        return d @ q

    def erreur_relative(self, k):
        """Erreur de la troncature au rang k, lue dans les valeurs singulières jetées (Eckart-Young)."""
        return float(np.sqrt(np.sum(self.S[k:] ** 2)) / np.sqrt(np.sum(self.S ** 2)))

    def rang_effectif(self, part=0.90):
        """Plus petit k dont les valeurs singulières portent `part` de l'énergie."""
        energie = np.cumsum(self.S ** 2) / np.sum(self.S ** 2)
        return int(np.argmax(energie >= part)) + 1
