"""Tests de la partie Wiimote : AUC, part écartée, gradient, courbure avec biais, plis groupés, données."""
import unittest

import numpy as np
from wiimote import audit, relecture
from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains
from wiimote.entrainement_duaux import descente_duale, gradient_dual
from wiimote.validation import plis

MARGE = 1e-6
LONGUEUR_TELEPHONE = 8


class TestMesures(unittest.TestCase):
    def test_auc_parfaite_et_inverse(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(m.auc(np.array([0.1, 0.2, 0.8, 0.9]), y), 1.0)
        self.assertAlmostEqual(m.auc(np.array([0.9, 0.8, 0.2, 0.1]), y), 0.0)

    def test_auc_egalites_valent_un_demi(self):
        self.assertAlmostEqual(m.auc(np.ones(4), np.array([0, 1, 0, 1])), 0.5)

    def test_part_ecartee(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        # rappel 100 % : le seuil est au plus bas positif (0,6) ; six annonces sur dix sont au-dessus
        self.assertAlmostEqual(m.part_ecartee(score, y, rappel=1.0), 0.6)


class TestRegression(unittest.TestCase):
    def donnees(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(30, 4))
        y = (x[:, 0] + 0.3 * rng.normal(size=30) > 0).astype(float)
        return x, y

    def test_gradient_contre_differences_centrees(self):
        x, y = self.donnees()
        w, b, lam, h = np.array([0.3, -0.2, 0.1, 0.5]), 0.2, 0.01, 1e-6
        gw, gb = m.gradient(w, b, x, y, lam)
        for j in range(4):
            e = np.zeros(4)
            e[j] = h
            numerique = (m.perte(w + e, b, x, y, lam) - m.perte(w - e, b, x, y, lam)) / (2 * h)
            self.assertAlmostEqual(gw[j], numerique, places=6)
        numerique_b = (m.perte(w, b + h, x, y, lam) - m.perte(w, b - h, x, y, lam)) / (2 * h)
        self.assertAlmostEqual(gb, numerique_b, places=6)

    def test_courbure_tient_compte_du_biais(self):
        x = np.zeros((10, 3))
        # sans colonne de 1, L serait lam ; avec le biais, au moins 1/4 (pente max de la sigmoïde)
        self.assertGreater(m.courbure_max(x, 0.01), 0.25)

    def test_la_descente_atteint_le_meme_minimum_que_lbfgs(self):
        x, y = self.donnees()
        _, _, _, perte_descente = m.entrainer(x, y, 0.1)
        _, _, _, perte_lbfgs = m.entrainer_rapide(x, y, 0.1)
        self.assertLess(abs(perte_descente - perte_lbfgs), MARGE)

    def test_sous_2_sur_l_la_descente_converge_vers_le_meme_minimum(self):
        x, y = self.donnees()
        _, _, _, perte_ok = m.entrainer(x, y, 0.1, facteur_pas=1.0)
        _, _, _, perte_grand = m.entrainer(x, y, 0.1, facteur_pas=1.9)
        self.assertLess(abs(perte_ok - perte_grand), 1e-5)   # sous 2/L, la descente converge toujours


class TestDuaux(unittest.TestCase):
    def donnees(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(25, 3))
        return x, (x[:, 0] > 0).astype(float)

    def test_gradient_dual_egal_au_gradient_a_la_main(self):
        x, y = self.donnees()
        theta = np.array([0.2, -0.1, 0.4, 0.3])
        gw, gb = m.gradient(theta[:-1], theta[-1], x, y, 0.01)
        a_la_main = np.append(gw, gb)
        par_duaux = gradient_dual(theta, x.tolist(), y.tolist(), 0.01)
        self.assertTrue(np.allclose(par_duaux, a_la_main, atol=MARGE))

    def test_descente_duale_baisse_la_perte(self):
        x, y = self.donnees()
        _, perte_finale = descente_duale(x, y, 0.01, 1 / m.courbure_max(x, 0.01), 30)
        self.assertLess(perte_finale, m.perte(np.zeros(3), 0.0, x, y, 0.01))


class TestPlis(unittest.TestCase):
    def test_les_doublons_restent_ensemble_et_les_positifs_sont_repartis(self):
        groupe = np.repeat(np.arange(50), 2)
        y = np.zeros(100, dtype=int)
        y[:20] = 1                       # 10 groupes positifs
        numero = plis(y, groupe, 0, 5)
        for g in range(50):
            self.assertEqual(len(set(numero[groupe == g])), 1)
        for p in range(5):
            self.assertEqual(int(y[numero == p].sum()), 4)


class TestDonnees(unittest.TestCase):
    def test_forme_et_etiquettes(self):
        d = charger()
        self.assertEqual(d["comptes"].shape[0], len(d["y"]))
        self.assertEqual(d["comptes"].shape[1], len(d["vocabulaire"]))
        self.assertEqual(d["comptes"].shape, d["titre"].shape)
        sans = sans_incertains(d)
        self.assertTrue(set(np.unique(sans["y"])) <= {0, 1})
        self.assertEqual(int((d["y"] == -1).sum()), int((d["verdict"] == "incertain").sum()))

    def test_aucune_colonne_ne_ressemble_a_un_numero_de_telephone(self):
        mots = charger()["vocabulaire"]
        self.assertFalse([mot for mot in mots if mot.isdigit() and len(mot) >= LONGUEUR_TELEPHONE])


class TestRelectures(unittest.TestCase):
    def test_wilson_encadre_la_proportion(self):
        bas, haut = relecture.intervalle_wilson(4, 97)
        self.assertLess(bas, 4 / 97)
        self.assertGreater(haut, 4 / 97)
        self.assertGreaterEqual(bas, 0.0)

    def test_audit_est_coherent_avec_ses_effectifs(self):
        lignes = audit.lire()
        self.assertEqual(len(lignes), 111)
        self.assertEqual(sum(x["verdict_machine"] == "probable" for x in lignes), 11)
        # 4 « non » que je juge Plus et 2 « probable » que je juge non
        self.assertEqual(sum(audit.desaccord(x) for x in lignes), 6)
        # export anonymisé : ni identifiant d'annonce, ni lien
        self.assertTrue(all("LBC" not in str(x) and "http" not in str(x) for x in lignes))


if __name__ == "__main__":
    unittest.main()
