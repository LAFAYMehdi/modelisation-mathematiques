"""Le texte d'une annonce suffit-il à prédire ce que montrent ses photos ?

Étiquette : verdict de la lecture des photos (1 = Wii Remote Plus officielle, 0 = non ; « incertain » écarté).
On mesure, hors échantillon (5 plis, 5 répétitions, doublons de texte gardés du même côté) :
  - l'AUC ;
  - la part des annonces qu'on peut écarter sans lire leurs photos en gardant 95 % des vraies Plus.
Lambda et le rang k sont choisis à l'intérieur de chaque pli d'entraînement (validation interne).
Écrit resultats_wiimote/validation.csv et .sortie.txt.
"""
import csv
from pathlib import Path

import numpy as np

from wiimote import modeles as m
from wiimote.donnees import charger, sans_incertains

RESULTATS = Path(__file__).resolve().parent.parent / "resultats_wiimote"
PLIS = 5
REPETITIONS = 5
PLIS_INTERNES = 3
LAMBDAS = (1e-5, 1e-4, 1e-3)
RANGS = (10, 20, 40, 80, 160, 320)
MOTS_REGLE = ("plus", "motion", "inside", "motionplus")


def plis(y, groupe, graine, nombre):
    """Numéro de pli de chaque annonce : groupes entiers, positifs et négatifs répartis à égalité."""
    rng = np.random.default_rng(graine)
    numero = np.zeros(len(y), dtype=int)
    identifiants = np.unique(groupe)
    positif = {g: y[groupe == g].max() == 1 for g in identifiants}
    for etiquette in (True, False):
        liste = [g for g in identifiants if positif[g] == etiquette]
        rng.shuffle(liste)
        for rang, g in enumerate(liste):
            numero[groupe == g] = rang % nombre
    return numero


def meilleur(candidats, evaluer):
    """Le candidat dont l'AUC interne moyenne est la plus haute (l'évaluation reçoit le candidat)."""
    return max(candidats, key=evaluer)


def choisir_lambda(x, y, groupe, graine):
    interne = plis(y, groupe, graine, PLIS_INTERNES)

    def auc_moyenne(lam):
        valeurs = []
        for p in range(PLIS_INTERNES):
            app, val = interne != p, interne == p
            w, b, _, _ = m.entrainer_rapide(x[app], y[app], lam)
            valeurs.append(m.auc(m.scores(w, b, x[val]), y[val]))
        return float(np.mean(valeurs))

    return meilleur(LAMBDAS, auc_moyenne)


def choisir_k_et_lambda(x, y, groupe, graine, projection):
    interne = plis(y, groupe, graine, PLIS_INTERNES)

    def auc_moyenne(choix):
        k, lam = choix
        z = x @ projection[:, :k]
        valeurs = []
        for p in range(PLIS_INTERNES):
            app, val = interne != p, interne == p
            w, b, _, _ = m.entrainer_rapide(z[app], y[app], lam)
            valeurs.append(m.auc(m.scores(w, b, z[val]), y[val]))
        return float(np.mean(valeurs))

    return meilleur([(k, lam) for k in RANGS for lam in LAMBDAS], auc_moyenne)


def colonnes_en_plus(d):
    """Log du prix (manquants à la médiane, centré réduit) et site, pour la variante « + prix + site »."""
    prix = np.log1p(np.nan_to_num(d["prix"], nan=np.nanmedian(d["prix"])))
    prix = (prix - prix.mean()) / prix.std()
    return np.column_stack([prix, (d["site"] == "VIN").astype(float)])


def mesurer(score, y):
    return m.auc(score, y), m.part_ecartee(score, y)


def un_pli(d, entrainement, test, graine):
    y, groupe = d["y"], d["groupe"]
    idf = m.idf_de(d["comptes"][entrainement])
    x = m.tfidf(d["comptes"], idf)
    sortie = {}
    lam = choisir_lambda(x[entrainement], y[entrainement], groupe[entrainement], graine)
    w, b, _, _ = m.entrainer_rapide(x[entrainement], y[entrainement], lam)
    sortie["tfidf_complet"] = mesurer(m.scores(w, b, x[test]), y[test])

    projection, _ = m.svd_projection(x[entrainement], max(RANGS))
    k, lam_k = choisir_k_et_lambda(x[entrainement], y[entrainement], groupe[entrainement], graine, projection)
    z = x @ projection[:, :k]
    w, b, _, _ = m.entrainer_rapide(z[entrainement], y[entrainement], lam_k)
    sortie["svd_k_choisi"] = mesurer(m.scores(w, b, z[test]), y[test])
    sortie["k_choisi"] = k

    idf_t = m.idf_de(d["titre"][entrainement])
    xt = m.tfidf(d["titre"], idf_t)
    lam_t = choisir_lambda(xt[entrainement], y[entrainement], groupe[entrainement], graine)
    w, b, _, _ = m.entrainer_rapide(xt[entrainement], y[entrainement], lam_t)
    sortie["titre_seul"] = mesurer(m.scores(w, b, xt[test]), y[test])

    xp = np.hstack([x, colonnes_en_plus(d)])
    lam_p = choisir_lambda(xp[entrainement], y[entrainement], groupe[entrainement], graine)
    w, b, _, _ = m.entrainer_rapide(xp[entrainement], y[entrainement], lam_p)
    sortie["tfidf_prix_site"] = mesurer(m.scores(w, b, xp[test]), y[test])
    return sortie


def regle_maison(d):
    """Règle sans apprentissage : titre avec « plus », « motion » ou « inside ».

    Renvoie le rappel, la précision et la part écartée.
    """
    vocabulaire = list(d["vocabulaire"])
    colonnes = [vocabulaire.index(mot) for mot in MOTS_REGLE if mot in vocabulaire]
    prediction = d["titre"][:, colonnes].sum(axis=1) > 0
    y = d["y"] == 1
    vrais = (prediction & y).sum()
    return float(vrais / y.sum()), float(vrais / max(prediction.sum(), 1)), float(1 - prediction.mean())


def principal():
    d = sans_incertains(charger())
    RESULTATS.mkdir(exist_ok=True)
    lignes = []
    for repetition in range(REPETITIONS):
        numero = plis(d["y"], d["groupe"], repetition, PLIS)
        for p in range(PLIS):
            test = numero == p
            sortie = un_pli(d, ~test, test, repetition * PLIS + p)
            for modele, valeur in sortie.items():
                if modele == "k_choisi":
                    continue
                lignes.append({"repetition": repetition, "pli": p, "modele": modele,
                               "auc": valeur[0], "part_ecartee_rappel95": valeur[1], "k": sortie["k_choisi"]})
            print(f"répétition {repetition} pli {p} : "
                  + ", ".join(f"{nom} AUC {v[0]:.3f} / écarté {v[1]:.2f}" for nom, v in sortie.items()
                              if nom != "k_choisi"), flush=True)
    with (RESULTATS / "validation.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print()
    print(f"{len(d['y'])} annonces, {int(d['y'].sum())} vraies Plus ({d['y'].mean():.1%})")
    rappel, precision, ecarte = regle_maison(d)
    print(f"règle maison (titre avec plus / motion / inside) : rappel {rappel:.2f}, "
          f"précision {precision:.2f}, écarte {ecarte:.2f} des annonces")
    for modele in sorted({ligne["modele"] for ligne in lignes}):
        a = np.array([ligne["auc"] for ligne in lignes if ligne["modele"] == modele])
        e = np.array([ligne["part_ecartee_rappel95"] for ligne in lignes if ligne["modele"] == modele])
        print(f"{modele:16s} AUC {a.mean():.3f} ± {a.std():.3f}   part écartée à rappel 95 % : "
              f"{e.mean():.2f} ± {e.std():.2f}   ({len(a)} plis)")
    ks = [ligne["k"] for ligne in lignes if ligne["modele"] == "svd_k_choisi"]
    print("rang k choisi à l'intérieur des plis :", {k: ks.count(k) for k in sorted(set(ks))})


if __name__ == "__main__":
    principal()
