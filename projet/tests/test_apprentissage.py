"""Tests des nombres duaux et de l'apprentissage des poids par champ."""
import math
import unittest

import duaux
import numpy as np
from apprentissage import CHAMPS, entrainer, gradient_perte, perte, rang_avec_poids, valeur_perte
from bruit import valeurs_singulieres_melangees
from catalogue import charger_produits, charger_questions
from questions_neuves import questions_neuves

LIGNES_1 = [[0.9, 0.1, 0.2, 0.0], [0.1, 0.8, 0.0, 0.3], [0.0, 0.0, 0.1, 0.9]]
LIGNES_2 = [[0.2, 0.2, 0.7, 0.1], [0.6, 0.1, 0.1, 0.1], [0.1, 0.5, 0.3, 0.2]]
DONNEES = [
    {"id": 1, "lignes": LIGNES_1, "refs": ["a", "b", "c"], "acceptes": [0]},
    {"id": 2, "lignes": LIGNES_2, "refs": ["a", "b", "c"], "acceptes": [0, 2]},
]


class TestDuaux(unittest.TestCase):
    def test_regles_de_derivation(self):
        x = duaux.Dual(2.0, 1.0)
        self.assertEqual((x * x).derivee, 4.0)
        self.assertEqual((1 / x).derivee, -0.25)
        self.assertEqual((x / x).derivee, 0.0)
        self.assertEqual((x ** 3).derivee, 12.0)
        self.assertEqual((-x).derivee, -1.0)
        self.assertEqual((3 - x).derivee, -1.0)

    def test_exp_et_log_egaux_a_la_derivee_analytique(self):
        x = duaux.Dual(1.5, 1.0)
        self.assertEqual(duaux.exp(x).derivee, math.exp(1.5))
        self.assertEqual(duaux.log(x).derivee, 1 / 1.5)

    def test_composition_log_exp_est_l_identite(self):
        r = duaux.log(duaux.exp(duaux.Dual(0.7, 1.0)))
        self.assertAlmostEqual(r.valeur, 0.7)
        self.assertAlmostEqual(r.derivee, 1.0)

    def test_gradient_de_deux_variables(self):
        grad = duaux.gradient(lambda v: v[0] * v[1] + v[0] * v[0], [3.0, 5.0])
        self.assertEqual(grad, [11.0, 3.0])


class TestApprentissage(unittest.TestCase):
    def test_gradient_duaux_egal_aux_differences_centrees(self):
        theta = np.array([0.1, -0.2, 0.3, 0.0])
        h = 1e-6
        centre = np.array([
            (valeur_perte(theta + h * e, DONNEES) - valeur_perte(theta - h * e, DONNEES)) / (2 * h)
            for e in np.eye(len(CHAMPS))
        ])
        self.assertLess(np.abs(gradient_perte(theta, DONNEES) - centre).max(), 1e-7)

    def test_la_perte_baisse_avec_un_petit_pas(self):
        _, historique = entrainer(DONNEES, 0.1, 50)
        self.assertLess(historique[-1], historique[0])

    def test_un_pas_trop_grand_est_detecte_comme_divergence(self):
        _, historique = entrainer(DONNEES, 1e6, 50)
        self.assertTrue(historique[-1] > historique[0] or not np.isfinite(historique[-1]))

    def test_perte_nulle_si_tous_les_candidats_sont_acceptes(self):
        lignes = [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]
        donnees = [{"id": 1, "lignes": lignes, "refs": ["a", "b"], "acceptes": [0, 1]}]
        self.assertAlmostEqual(perte([duaux.Dual(0.0)] * 4, donnees, 0.0).valeur, 0.0)

    def test_rang_avec_poids(self):
        self.assertEqual(rang_avec_poids([1, 0, 0, 0], DONNEES[0]), 1)
        self.assertEqual(rang_avec_poids([0, 0, 0, 1], DONNEES[0]), 3)   # seulement le champ « usages »


if __name__ == "__main__":
    unittest.main()


class TestQuestionsNeuves(unittest.TestCase):
    def test_references_acceptees_actives_et_connues(self):
        actifs = {p["ref"] for p in charger_produits() if p["actif"]}
        neuves = questions_neuves()
        self.assertEqual(len(neuves), 20)
        for q in neuves:
            self.assertTrue(q["acceptes"])
            self.assertTrue(set(q["acceptes"]) <= actifs, q["id"])

    def test_aucune_question_neuve_dans_les_anciennes(self):
        anciennes = {q["q"] for q in charger_questions()["questions"]}
        self.assertFalse(anciennes & {q["q"] for q in questions_neuves()})


class TestBruit(unittest.TestCase):
    def test_melange_renvoie_une_valeur_singuliere_par_colonne(self):
        matrice = np.array([[3.0, 0.0, 1.0], [0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
        rng = np.random.default_rng(0)
        valeurs = valeurs_singulieres_melangees(matrice, rng)
        self.assertEqual(len(valeurs), 3)
        self.assertTrue(np.all(valeurs >= 0))
