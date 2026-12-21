"""Entraîner une régression logistique AVEC des nombres duaux seulement, puis étudier le seuil du pas.

C'est le « mini-système de dérivation automatique par nombres duaux qui entraîne une régression logistique,
avec l'étude du seuil de pas » du sujet. Le gradient vient uniquement de duaux.py (aucune dérivée écrite à la
main). Comme les duaux sont lents (un passage par paramètre), le modèle est petit : 6 coordonnées de SVD, le
prix et le site, soit 8 variables, sur 70 % des annonces ; l'évaluation est sur les 30 % restants, jamais vus.
Résultat comparé à L-BFGS sur les mêmes variables. Écrit resultats_wiimote/entrainement_duaux.sortie.txt.
"""
import duaux
import numpy as np

from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains
from wiimote.validation import colonnes_en_plus, plis

LAMBDA = 1e-3
RANG = 6
ITERATIONS = 200
FACTEURS = (1.0, 2.0, 3.0, 5.0, 8.0)
PLIS = 10   # on coupe en dix plis et on garde trois plis (30 %) pour l'évaluation
PLIS_TEST = (0, 1, 2)
GRAINE = 0
ECART_CONVERGE = 1e-4
BORNE_DIVERGENCE = 1e6


def perte_duale(theta, lignes, etiquettes, lam):
    """Perte logistique moyenne + (lam / 2) * ||w||^2, écrite avec des Dual (theta = w puis b)."""
    total = duaux.Dual(0.0)
    for ligne, y in zip(lignes, etiquettes, strict=True):
        s = theta[-1]
        for t, valeur in zip(theta, ligne, strict=False):
            s = s + t * valeur
        total = total + duaux.log(duaux.Dual(1.0) + duaux.exp(s)) - s * y
    penalite = duaux.Dual(0.0)
    for t in theta[:-1]:
        penalite = penalite + t * t
    return total / len(etiquettes) + penalite * (lam / 2)


def gradient_dual(theta, lignes, etiquettes, lam):
    return np.array(duaux.gradient(lambda t: perte_duale(t, lignes, etiquettes, lam), list(theta)))


def descente_duale(lignes, etiquettes, lam, pas, iterations):
    """Descente à pas fixe depuis 0, gradient par duaux. Renvoie (theta, perte finale, inf si divergence)."""
    theta = np.zeros(lignes.shape[1] + 1)
    liste, y = lignes.tolist(), etiquettes.tolist()
    for _ in range(iterations):
        theta = theta - pas * gradient_dual(theta, liste, y, lam)
        if not np.isfinite(theta).all() or np.abs(theta).max() > BORNE_DIVERGENCE:
            return theta, float("inf")
    return theta, m.perte(theta[:-1], theta[-1], lignes, etiquettes, lam)


def variables(d, entrainement):
    """8 variables : 6 coordonnées de SVD (calculée sur l'entraînement seul), log du prix, site ; réduites."""
    idf = m.idf_de(d["comptes"][entrainement])
    x = m.tfidf(d["comptes"], idf)
    projection, _ = m.svd_projection(x[entrainement], RANG)
    z = np.hstack([x @ projection, colonnes_en_plus(d)])
    moyenne, ecart = z[entrainement].mean(axis=0), z[entrainement].std(axis=0)
    return (z - moyenne) / np.where(ecart == 0, 1, ecart)


def principal():
    d = sans_incertains(charger())
    y = d["y"].astype(float)
    numero = plis(d["y"], d["groupe"], GRAINE, PLIS)
    test = np.isin(numero, PLIS_TEST)
    entrainement = ~test
    z = variables(d, entrainement)
    ze, ye, zt, yt = z[entrainement], y[entrainement], z[test], y[test]
    print(f"{len(ye)} annonces d'entraînement ({int(ye.sum())} vraies Plus), "
          f"{len(yt)} de test ({int(yt.sum())}), {z.shape[1]} variables")

    w, b, _, perte_min = m.entrainer_rapide(ze, ye, LAMBDA)
    score_ref = m.scores(w, b, zt)
    courbure = m.courbure_max(ze, LAMBDA)
    print(f"L-BFGS : perte minimale {perte_min:.6f}, AUC test {m.auc(score_ref, yt):.3f}, "
          f"part écartée {m.part_ecartee(score_ref, yt):.2f}")
    print(f"L = {courbure:.3f}, pas 1/L = {1 / courbure:.3f}")

    print("\n=== Gradient dual contre gradient écrit à la main (en theta = 0)")
    theta0 = np.zeros(ze.shape[1] + 1)
    par_duaux = gradient_dual(theta0, ze.tolist(), ye.tolist(), LAMBDA)
    gw, gb = m.gradient(theta0[:-1], 0.0, ze, ye, LAMBDA)
    print(f"écart maximal : {np.abs(par_duaux - np.append(gw, gb)).max():.1e}")

    print(f"\n=== Descente avec gradient dual, {ITERATIONS} itérations, pas = facteur / L")
    print("facteur   perte finale   écart au minimum   AUC test   verdict")
    for facteur in FACTEURS:
        theta, perte = descente_duale(ze, ye, LAMBDA, facteur / courbure, ITERATIONS)
        if not np.isfinite(perte):
            print(f"{facteur:5.1f}   {'inf':>12}   {'':>16}   {'':>8}   diverge")
            continue
        ecart = perte - perte_min
        verdict = "converge" if ecart < ECART_CONVERGE else "ne converge pas (encore)"
        auc = m.auc(m.scores(theta[:-1], theta[-1], zt), yt)
        print(f"{facteur:5.1f}   {perte:12.6f}   {ecart:16.2e}   {auc:8.3f}   {verdict}", flush=True)


if __name__ == "__main__":
    principal()
