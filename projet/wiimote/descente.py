"""La descente de gradient du TP3 sur la vraie perte : gradient par duaux, seuil du pas, comparaison à L-BFGS.

1. Le gradient écrit à la main coïncide-t-il avec celui des nombres duaux (duaux.py) ?
2. Ma descente à pas 1/L atteint-elle le même minimum que L-BFGS ?
3. Seuil du pas : converge-t-elle jusqu'à 2/L et plus au-delà ?
Écrit resultats_wiimote/descente.sortie.txt (via la redirection du shell).
"""
import duaux
import numpy as np

from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains

LAMBDA = 1e-3
ECHANTILLON = 40
DIMENSIONS = 6
FACTEURS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0)
GRAINE = 0
ECART_CONVERGE = 1e-5
ECART_EN_ROUTE = 1e-2


def perte_duale(theta, x, y, lam):
    """La même perte écrite avec des nombres duaux : theta = (w_1..w_d, b)."""
    total = duaux.Dual(0.0)
    for ligne, etiquette in zip(x, y, strict=True):
        s = theta[-1]
        for j, valeur in enumerate(ligne):
            s = s + theta[j] * float(valeur)
        total = total + duaux.log(duaux.Dual(1.0) + duaux.exp(s)) - s * float(etiquette)
    penalite = sum((t * t for t in theta[:-1]), duaux.Dual(0.0)) * (lam / 2)
    return total / len(y) + penalite


def courbure_au_minimum(x, w, b, lam):
    """Plus grande valeur propre du hessien en (w, b) : AᵀDA / n + lam, avec D = p (1 - p) et A = [X, 1]."""
    augmentee = np.hstack([x, np.ones((len(x), 1))])
    p = m.sigmoide(x @ w + b)
    pondere = augmentee * np.sqrt(p * (1 - p))[:, None]
    return float(np.linalg.norm(pondere, 2) ** 2 / len(x) + lam)


def principal():
    d = sans_incertains(charger())
    x = m.tfidf(d["comptes"], m.idf_de(d["comptes"]))
    y = d["y"].astype(float)
    rng = np.random.default_rng(GRAINE)

    print("=== Gradient écrit à la main contre nombres duaux (40 annonces, 6 mots les plus fréquents)")
    colonnes = np.argsort(-(d["comptes"] > 0).sum(axis=0))[:DIMENSIONS]
    indices = rng.choice(len(y), ECHANTILLON, replace=False)
    xs, ys = x[np.ix_(indices, colonnes)], y[indices]
    theta = rng.normal(size=DIMENSIONS + 1) * 0.5
    par_duaux = duaux.gradient(lambda t: perte_duale(t, xs, ys, LAMBDA), list(theta))
    gw, gb = m.gradient(theta[:-1], theta[-1], xs, ys, LAMBDA)
    ecart = np.max(np.abs(np.append(gw, gb) - np.array(par_duaux)))
    print(f"écart maximal sur les {DIMENSIONS + 1} coordonnées : {ecart:.1e}")

    print(f"\n=== Ma descente à pas 1/L contre L-BFGS (lambda = {LAMBDA}, {len(y)} annonces)")
    courbure = m.courbure_max(x, LAMBDA)
    _, _, it_gd, perte_gd = m.entrainer(x, y, LAMBDA)
    _, _, it_lb, perte_lb = m.entrainer_rapide(x, y, LAMBDA)
    print(f"L = {courbure:.4f}, conditionnement L / lambda = {courbure / LAMBDA:.0f}")
    print(f"descente : {it_gd} itérations, perte {perte_gd:.6f}")
    print(f"L-BFGS : {it_lb} itérations, perte {perte_lb:.6f}")
    print(f"écart des pertes : {abs(perte_gd - perte_lb):.1e}")

    w_min, b_min, _, _ = m.entrainer_rapide(x, y, LAMBDA)
    courbure_minimum = courbure_au_minimum(x, w_min, b_min, LAMBDA)
    rapport = courbure / courbure_minimum
    print(f"\nCourbure au minimum : {courbure_minimum:.4f} (L en vaut {rapport:.1f} fois plus)")
    print(f"seuil de stabilité au minimum 2 / lambda_max(H*) = {2 / courbure_minimum:.1f}, soit "
          f"{2 / courbure_minimum * courbure:.1f} / L")
    print("\n=== Seuil du pas (20 000 itérations au plus), pas = facteur / L")
    print("facteur   perte finale   verdict")
    for facteur in FACTEURS:
        _, _, iterations, p = m.entrainer(x, y, LAMBDA, facteur_pas=facteur)
        if not np.isfinite(p):
            verdict = "diverge"
        elif p - perte_lb < ECART_CONVERGE:
            verdict = f"converge ({iterations} itérations)"
        elif p - perte_lb < ECART_EN_ROUTE:
            verdict = "converge, encore en route"
        else:
            verdict = "ne converge pas"
        print(f"{facteur:5.1f}   {p:12.6f}   {verdict}")


if __name__ == "__main__":
    principal()
