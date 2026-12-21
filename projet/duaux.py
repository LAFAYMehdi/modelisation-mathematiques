"""Nombres duaux : dériver automatiquement, sans formule de dérivée ni pas h (TP3, étape 2).

Un dual est a + b·eps avec eps² = 0 : `valeur` porte a et `derivee` porte b. Chaque opération applique
la règle de dérivation correspondante, donc évaluer une fonction sur Dual(x, 1) donne f(x) et f'(x) en
un seul passage. C'est le TP3 repris tel quel, avec en plus l'exponentielle et le logarithme dont la
fonction de coût du projet a besoin.
"""
import math


class Dual:
    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    @staticmethod
    def _promouvoir(autre):
        return autre if isinstance(autre, Dual) else Dual(autre)

    def __add__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __sub__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return Dual._promouvoir(autre) - self

    def __neg__(self):
        return Dual(-self.valeur, -self.derivee)

    def __mul__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur * autre.valeur, self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __truediv__(self, autre):
        autre = Dual._promouvoir(autre)
        denominateur = autre.valeur * autre.valeur
        return Dual(self.valeur / autre.valeur,
                    (self.derivee * autre.valeur - self.valeur * autre.derivee) / denominateur)

    def __rtruediv__(self, autre):
        return Dual._promouvoir(autre) / self

    def __pow__(self, n):
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·eps"


def exp(u):
    e = math.exp(u.valeur)
    return Dual(e, e * u.derivee)


def log(u):
    return Dual(math.log(u.valeur), u.derivee / u.valeur)


def gradient(fonction, point):
    """Gradient de `fonction` en `point` : un passage par coordonnée, la coordonnée dérivée porte 1."""
    grad = []
    for i in range(len(point)):
        duaux = [Dual(x, 1.0 if j == i else 0.0) for j, x in enumerate(point)]
        grad.append(fonction(duaux).derivee)
    return grad
