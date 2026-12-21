"""Que retient le modèle ? Mots qui pèsent le plus, et ce que valent le prix et le site à eux seuls.

Modèle entraîné sur toutes les annonces : c'est de la lecture, pas une mesure hors échantillon.
"""
import numpy as np

from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains

LAMBDA = 1e-4
MOTS = 12


def principal():
    d = sans_incertains(charger())
    y = d["y"]
    x = m.tfidf(d["comptes"], m.idf_de(d["comptes"]))
    w, _, _, _ = m.entrainer_rapide(x, y, LAMBDA)
    ordre = np.argsort(w)
    mots = d["vocabulaire"]
    print(f"{int(y.sum())} vraies Plus sur {len(y)} annonces ({y.mean():.1%}), lambda = {LAMBDA}")
    print("mots qui font monter le score :", " ".join(f"{mots[j]} ({w[j]:+.1f})" for j in ordre[::-1][:MOTS]))
    print("mots qui le font baisser      :", " ".join(f"{mots[j]} ({w[j]:+.1f})" for j in ordre[:MOTS]))
    prix = d["prix"]
    print(f"\nprix médian : vraies Plus {np.nanmedian(prix[y == 1]):.1f} €, "
          f"autres {np.nanmedian(prix[y == 0]):.1f} €")
    for site in ("LBC", "VIN"):
        masque = d["site"] == site
        print(f"{site} : {int(masque.sum())} annonces, {y[masque].mean():.1%} de vraies Plus")
    prix_complet = np.nan_to_num(prix, nan=np.nanmedian(prix))
    print(f"AUC du prix seul (plus c'est cher, plus c'est une Plus) : {m.auc(prix_complet, y):.3f}")


if __name__ == "__main__":
    principal()
