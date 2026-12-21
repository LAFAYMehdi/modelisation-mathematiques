"""Tests du projet. Lancer depuis projet/ : python -m unittest discover tests -t . -v"""
import unittest

import networkx as nx
import numpy as np
from catalogue import DATA, charger_produits, charger_questions, nettoyer_categorie, nettoyer_description
from evaluer import candidats, preparer, rang_bonne_reponse
from lsa import ModeleLSA, mots, racine
from moindres_carres import courbures, descente, gradient, gradient_numerique, solution_directe
from produits_lies import matrice_transition, pagerank

TEXTES = [
    "Manteau chaud en laine pour l'hiver",
    "Robe légère en coton pour l'été",
    "Chaussures de marche étanches",
    "Manteau imperméable pour la pluie",
]
A_BESOIN_DES_DONNEES = unittest.skipUnless((DATA / "catalogue-lin-et-laine.json").exists(),
                                           "copier les deux fichiers de l'archive dans projet/data/")


SCORE_NUL = 1e-12


class TestMots(unittest.TestCase):
    def test_accents_majuscules_et_mots_vides(self):
        self.assertEqual(mots("Une Robe légère, pour l'été"), ["robe", "legere", "ete"])

    def test_pluriel_retire_mais_pas_les_mots_courts(self):
        self.assertEqual(racine("manteaux"), "manteau")
        self.assertEqual(racine("bas"), "bas")

    def test_sans_racines_ni_mots_vides(self):
        self.assertEqual(mots("des manteaux", vides=False, racines=False), ["des", "manteaux"])


class TestModele(unittest.TestCase):
    def setUp(self):
        self.modele = ModeleLSA(TEXTES)

    def test_lignes_normalisees(self):
        self.assertTrue(np.allclose(np.linalg.norm(self.modele.A, axis=1), 1))

    def test_svd_reconstruit_la_matrice(self):
        m = self.modele
        self.assertTrue(np.allclose((m.U * m.S) @ m.Vt, m.A))

    def test_eckart_young_erreur_mesuree_egale_erreur_theorique(self):
        m = self.modele
        for k in (1, 2, 3):
            reconstruit = (m.U[:, :k] * m.S[:k]) @ m.Vt[:k]
            mesuree = np.linalg.norm(m.A - reconstruit) / np.linalg.norm(m.A)
            self.assertAlmostEqual(mesuree, m.erreur_relative(k))

    def test_requete_identique_a_un_produit_donne_son_vecteur(self):
        # une question qui reprend mot pour mot un produit tombe sur sa ligne de U_k S_k
        m = self.modele
        for k in (2, 4):
            self.assertTrue(np.allclose(m.requete(TEXTES[1], k), m.documents(k)[1]))

    def test_rang_plein_ne_change_pas_le_classement(self):
        # k = rang plein : une rotation conserve les produits, la question perd seulement sa part hors
        # de leur espace. Les scores sont donc proportionnels et le classement identique.
        m = self.modele
        avec_svd = m.scores("manteau pour la pluie", len(m.S))
        sans_svd = m.scores("manteau pour la pluie")
        self.assertEqual(list(np.argsort(-avec_svd)), list(np.argsort(-sans_svd)))
        positifs = sans_svd > SCORE_NUL
        rapport = avec_svd[positifs] / sans_svd[positifs]
        self.assertTrue(np.allclose(rapport, rapport[0]))

    def test_oublier_que_vt_est_transposee_plante_ici_mais_pas_toujours(self):
        # Ici Vt (4 x mots) n'est pas carrée : l'oubli lève une erreur. Sur le TP1, Vt était carrée
        # et la même faute passait sans bruit (erreur 1.40 au lieu de 0.19).
        m = self.modele
        with self.assertRaises(ValueError):
            m.vecteur_requete("manteau chaud") @ m.Vt[:2]

    def test_question_sans_mot_connu(self):
        self.assertTrue(np.allclose(self.modele.scores("zzz qqq"), 0))

    def test_le_produit_le_plus_proche_est_le_bon(self):
        scores = self.modele.scores("manteau imperméable pluie")
        self.assertEqual(int(np.argmax(scores)), 3)

    def test_rang_effectif_dans_les_bornes(self):
        self.assertTrue(1 <= self.modele.rang_effectif(0.9) <= len(self.modele.S))


class TestPageRank(unittest.TestCase):
    def test_somme_a_un_et_accord_avec_networkx(self):
        modele = ModeleLSA(TEXTES)
        transition = matrice_transition(modele, None, voisins=2)
        self.assertTrue(np.allclose(transition.sum(axis=1), 1))
        rangs, _ = pagerank(transition)
        graphe = nx.from_numpy_array(transition, create_using=nx.DiGraph)
        reference = nx.pagerank(graphe, alpha=0.85, tol=1e-12)
        self.assertAlmostEqual(rangs.sum(), 1.0)
        for i in range(len(rangs)):
            self.assertAlmostEqual(rangs[i], reference[i], places=8)

    def test_pagerank_personnalise_favorise_le_depart(self):
        transition = matrice_transition(ModeleLSA(TEXTES), None, voisins=2)
        depart = np.array([1.0, 0, 0, 0])
        rangs, _ = pagerank(transition, 0.5, depart)
        self.assertEqual(int(np.argmax(rangs)), 0)


class TestRegression(unittest.TestCase):
    def setUp(self):
        self.modele = ModeleLSA(TEXTES)
        self.a = self.modele.A
        self.q = self.modele.vecteur_requete("manteau chaud pour la pluie")

    def test_gradient_analytique_egal_aux_differences_centrees(self):
        x = np.random.default_rng(0).normal(size=self.a.shape[0])
        ecart = np.abs(gradient(self.a, self.q, x, 0.1) - gradient_numerique(self.a, self.q, x, 0.1)).max()
        self.assertLess(ecart, 1e-7)

    def test_le_gradient_est_nul_a_la_solution_directe(self):
        x = solution_directe(self.a, self.q, 0.5)
        self.assertLess(np.abs(gradient(self.a, self.q, x, 0.5)).max(), 1e-12)

    def test_descente_converge_vers_la_solution_directe(self):
        _, grand_l = courbures(self.a, 0.5)
        x, _, ok = descente(self.a, self.q, 0.5, 1 / grand_l)
        self.assertTrue(ok)
        self.assertTrue(np.allclose(x, solution_directe(self.a, self.q, 0.5), atol=1e-8))

    def test_seuil_du_pas_deux_sur_l(self):
        _, grand_l = courbures(self.a, 0.5)
        _, _, en_dessous = descente(self.a, self.q, 0.5, 1.9 / grand_l, iterations_max=5000)
        _, _, au_dessus = descente(self.a, self.q, 0.5, 2.05 / grand_l, iterations_max=5000)
        self.assertTrue(en_dessous)
        self.assertFalse(au_dessus)


class TestFiltres(unittest.TestCase):
    PRODUITS = (
        {"prix": 30, "en_stock": True, "categorie": "Robes"},
        {"prix": 80, "en_stock": False, "categorie": "Robes"},
        {"prix": 40, "en_stock": True, "categorie": "Pulls"},
    )

    def test_filtres_combines(self):
        self.assertEqual(candidats(self.PRODUITS, {"prix_max": 50}), [0, 2])
        self.assertEqual(candidats(self.PRODUITS, {"en_stock": True, "categorie": "Robes"}), [0])

    def test_rang_bonne_reponse(self):
        question = {"acceptes": ["B", "C"]}
        self.assertEqual(rang_bonne_reponse(["A", "C", "B"], question), 2)
        self.assertIsNone(rang_bonne_reponse(["A", "D"], question))


class TestCatalogue(unittest.TestCase):
    def test_nettoyage_des_categories_et_du_html(self):
        for sale in ("ROBES", "Robe", " robes ", "robes"):
            self.assertEqual(nettoyer_categorie(sale), "Robes")
        self.assertEqual(nettoyer_description("Chaud&nbsp;et<br>doux &#39;ok&#39;"), "Chaud et doux 'ok'")

    @A_BESOIN_DES_DONNEES
    def test_une_seule_fiche_par_reference_et_retires_non_indexes(self):
        produits = charger_produits()
        refs = [p["ref"] for p in produits]
        self.assertEqual(len(refs), len(set(refs)))
        actifs = {p["ref"] for p in produits if p["actif"]}
        self.assertFalse(actifs & set(charger_questions()["retires"]))
        self.assertEqual(len(actifs), 67)

    @A_BESOIN_DES_DONNEES
    def test_les_16_questions_ont_une_reponse_dans_le_catalogue_actif(self):
        actifs, _, questions = preparer()
        refs = {p["ref"] for p in actifs}
        for q in questions["questions"]:
            self.assertTrue(set(q["acceptes"]) & refs, q["id"])


if __name__ == "__main__":
    unittest.main()
