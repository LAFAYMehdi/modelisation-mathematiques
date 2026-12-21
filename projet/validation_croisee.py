"""Choisir la configuration sur 16 questions, c'est risquer de l'apprendre par coeur.

Avec 544 configurations possibles (texte, mots vides, racines, rang k) et seulement 16 questions, la
meilleure configuration sur les 16 est trop flatteuse. Même méthode que dans mon projet R5.10 : on
coupe les 16 questions en deux moitiés de 8 (12 870 façons), on choisit la configuration sur une moitié,
et on mesure sur l'autre, jamais vue.

Score d'une question : 2 si elle sort en tête, 1 si elle sort dans le top 5 sans être première, 0 sinon.
"""
import csv
import itertools

import numpy as np
from evaluer import RESULTATS, toutes_les_configurations


def scores_par_question(rangs):
    return (rangs == 1) * 2 + ((rangs > 1) * 1)


def lire_reference(choix="mpnet-simple"):
    """Rang de mpnet à chaque question (0 si raté), lu dans resultats/reference-mpnet.csv."""
    with (RESULTATS / "reference-mpnet.csv").open(encoding="utf8") as f:
        lignes = [ligne for ligne in csv.DictReader(f) if ligne["choix"] == choix]
    lignes.sort(key=lambda ligne: int(ligne["id"]))
    return np.array([int(ligne["rang_bonne_reponse"] or 0) for ligne in lignes])


def valider():
    configurations, rangs = toutes_les_configurations()
    score = scores_par_question(rangs)                       # (configurations, 16)
    reference = scores_par_question(lire_reference())        # (16,)
    n_questions = score.shape[1]
    # configuration « sans réglage » décidée à l'avance, avant de regarder les résultats
    defaut = {"composition": "simple", "mots_vides_retires": True, "racines": True, "k": "complet"}
    sans_reglage = configurations.index(defaut)

    test_choisie, test_sans_reglage, test_mpnet, choisies = [], [], [], []
    for moitie in itertools.combinations(range(n_questions), n_questions // 2):
        a = list(moitie)
        b = [q for q in range(n_questions) if q not in moitie]
        meilleure = int(np.argmax(score[:, a].sum(axis=1)))   # à égalité : la première de la liste
        choisies.append(meilleure)
        test_choisie.append(score[meilleure, b].sum())
        test_sans_reglage.append(score[sans_reglage, b].sum())
        test_mpnet.append(reference[b].sum())
    maximum = 2 * (n_questions // 2)
    print(f"{len(choisies)} coupes. Score sur la moitié jamais vue (maximum {maximum}) :")
    print(f"  configuration choisie sur l'autre moitié : {np.mean(test_choisie):.2f}")
    print(f"  configuration sans réglage (TF-IDF complet) : {np.mean(test_sans_reglage):.2f}")
    print(f"  mpnet (mon projet R5.10)                : {np.mean(test_mpnet):.2f}")
    en_sample = score.sum(axis=1)
    print(f"  pour mémoire, meilleure configuration sur les 16 (optimiste) : {en_sample.max() / 2:.2f}")
    gagne_mpnet = np.mean(np.array(test_choisie) > np.array(test_mpnet))
    egal_mpnet = np.mean(np.array(test_choisie) == np.array(test_mpnet))
    print(f"  coupes où le choix LSA bat mpnet : {gagne_mpnet:.0%}, égale : {egal_mpnet:.0%}")
    frequence = np.bincount(choisies, minlength=len(configurations))
    print("configurations choisies le plus souvent :")
    for i in np.argsort(-frequence)[:5]:
        print(f"  {frequence[i] / len(choisies):5.1%}  {configurations[i]}")
    RESULTATS.mkdir(exist_ok=True)
    with (RESULTATS / "validation-croisee.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["methode", "score_moyen_sur_moitie_jamais_vue", "maximum"])
        w.writerow(["LSA choisi sur l'autre moitie", f"{np.mean(test_choisie):.3f}", maximum])
        w.writerow(["TF-IDF complet sans reglage", f"{np.mean(test_sans_reglage):.3f}", maximum])
        w.writerow(["mpnet (R5.10)", f"{np.mean(test_mpnet):.3f}", maximum])


if __name__ == "__main__":
    valider()
