"""TP3 - Dériver, descendre, diverger (solutions)."""
import math

import numpy as np
from scipy.optimize import minimize


def f(x):
    return math.exp(math.sin(x))


def f_prime_exacte(x):
    return math.cos(x) * math.exp(math.sin(x))


x0 = 1.5
exacte = f_prime_exacte(x0)

print("=== Exercice 1.1 : meilleur pas h")
eps = np.finfo(float).eps
for nom, formule, zone in [
    ("avant", lambda h: (f(x0 + h) - f(x0)) / h, (-12, -2)),
    ("centrée", lambda h: (f(x0 + h) - f(x0 - h)) / (2 * h), (-12, -2)),
]:
    meilleur_h, meilleure_err = None, np.inf
    for h in np.logspace(zone[0], zone[1], 201):
        err = abs(formule(h) - exacte) / abs(exacte)
        if err < meilleure_err:
            meilleur_h, meilleure_err = h, err
    print(f"{nom:8s} : h optimal ~ {meilleur_h:.1e}, erreur relative {meilleure_err:.1e}")
print(f"sqrt(eps) = {math.sqrt(eps):.2e} | eps**(1/3) = {eps ** (1 / 3):.2e}")


class Dual:
    """Un nombre a + b·eps avec eps² = 0 : b porte la dérivée."""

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

    def __mul__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur * autre.valeur,
                    self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __sub__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return Dual._promouvoir(autre) - self

    def __pow__(self, n):
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    # Exercice 2.2 : la division
    # (u/v)' = (u' v - u v') / v²
    def __truediv__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur / autre.valeur,
                    (self.derivee * autre.valeur - self.valeur * autre.derivee)
                    / (autre.valeur * autre.valeur))

    def __rtruediv__(self, autre):
        return Dual._promouvoir(autre) / self

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·ε"


def sin(u):
    return Dual(math.sin(u.valeur), math.cos(u.valeur) * u.derivee)


def cos(u):
    return Dual(math.cos(u.valeur), -math.sin(u.valeur) * u.derivee)


def exp(u):
    return Dual(math.exp(u.valeur), math.exp(u.valeur) * u.derivee)


print("\n=== Exercice 2.1 : dual contre dérivée analytique, avec ==")
r = exp(sin(Dual(x0, 1.0)))
print("écart :", r.derivee - exacte, "| égalité exacte :", r.derivee == exacte)

print("\n=== Exercice 2.2 : division, t(x) = sin(x)/x en x = 2")
x = 2.0
t = sin(Dual(x, 1.0)) / Dual(x, 1.0)
analytique = math.cos(x) / x - math.sin(x) / x ** 2
print("t(2.0) =", t.valeur)
print("t'(2.0) =", t.derivee)
print("écart avec l'analytique :", t.derivee - analytique)


def gradient(fonction, point):
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(point.size):
        duaux = [Dual(valeur, 1.0 if j == i else 0.0) for j, valeur in enumerate(point)]
        grad[i] = fonction(duaux).derivee
    return grad


def rosenbrock(v):
    x, y = v[0], v[1]
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def valeur(v):
    r = rosenbrock(list(v))
    return r.valeur if isinstance(r, Dual) else r


print("\n=== Exercice 3.1 : gradient automatique contre gradient à la main")
p = np.array([-1.2, 1.0])
auto = gradient(rosenbrock, p)
main = np.array([-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2), 200 * (p[1] - p[0] ** 2)])
print("automatique :", auto, "| à la main :", main)
print("écarts :", np.abs(auto - main))


def descente(fonction, depart, pas, iterations):
    v = np.array(depart, dtype=float)
    for _ in range(iterations):
        v = v - pas * gradient(fonction, v)
    return v


print("\n=== Exercice 3.2 : descente à pas fixe contre BFGS (scipy)")
fin = descente(rosenbrock, [-1.2, 1.0], 2e-3, 5000)
print(f"pas fixe 2e-3, 5000 it. : f = {rosenbrock(fin):.6f} (5000 gradients)")
res = minimize(rosenbrock, [-1.2, 1.0],
               jac=lambda v: gradient(rosenbrock, v), method="BFGS")
print(f"BFGS : f = {res.fun:.3e} en {res.nit} itérations, {res.nfev} évaluations de f")


def descente_quadratique(c, pas, iterations=200, depart=(1.0, 1.0)):
    v = np.array(depart, dtype=float)
    for _ in range(iterations):
        v = v - pas * np.array([v[0], c * v[1]])
    return np.linalg.norm(v)


print("\n=== Exercice 4.1 : autour du seuil 2/L (c = 1, L = 1)")
for fraction in [1.0, 1.9, 2.0, 2.05]:
    print(f"η = {fraction:.2f}/L : ||x|| = {descente_quadratique(1.0, fraction):.3e}")
# Facteur par direction : 1 - eta*lambda.
#  eta = 1.9 -> -0.9   (|.| < 1 : converge)
#  eta = 2.0 -> -1     (|.| = 1 : saute d'un côté à l'autre, la norme ne change pas)
#  eta = 2.05 -> -1.05 (|.| > 1 : diverge)
#  eta = 1.0 -> 0      (converge en une itération)

print("\n=== Exercice 4.2 : conditionnement kappa, eta = 1.9/L")
for kappa in [1, 10, 30, 100]:
    L = max(1.0, kappa)
    norme = descente_quadratique(float(kappa), 1.9 / L)
    print(f"kappa = {kappa:3d} : ||x|| = {norme:.2e}")
# Facteurs : -0.9 (direction raide) et 1 - 1.9/kappa (direction molle).
# La direction molle ne devient limitante qu'à partir de kappa > 19.


# Au-delà de cette valeur, on considère que la suite diverge.
BORNE_DIVERGENCE = 1e8


def iterer(eta, depart=0.37, transitoire=20000, garder=200):
    x = depart
    for _ in range(transitoire):
        x = (1 - eta) * x + eta * x * x
        if not np.isfinite(x) or abs(x) > BORNE_DIVERGENCE:
            return None
    visitees = []
    for _ in range(garder):
        x = (1 - eta) * x + eta * x * x
        visitees.append(x)
    return np.array(visitees)


def nb_valeurs(eta):
    v = iterer(eta)
    return None if v is None else len(np.unique(np.round(v, 8)))


print("\n=== Exercice 5.1 : bifurcations")
for eta in [1.99, 2.01, 2.449, 2.45, 2.55, 2.57, 3.0, 3.0001]:
    n = nb_valeurs(eta)
    print(f"η = {eta:6.4f} : " + ("diverge" if n is None else f"{n} valeur(s) distincte(s)"))

print("\n=== Exercice 5.2 : lien avec la suite logistique")
for eta in [1.5, 2.3, 2.8]:
    A_ = -(eta + 1) / eta
    r = eta + 1
    u = 0.37
    x = A_ * u + 1         # changement de variable x = A*u + 1
    ecart = 0.0
    for _ in range(50):
        x = (1 - eta) * x + eta * x * x
        u = r * u * (1 - u)
        ecart = max(ecart, abs(x - (A_ * u + 1)))
    print(f"η = {eta} : écart max sur 50 itérations = {ecart:.1e}")

print("\n=== Essai perso : le meilleur pas fixe sur la quadratique x²/2 + c·y²/2")
# Les facteurs par direction sont 1 - eta et 1 - eta*c. Le pire des deux est minimal quand ils sont
# opposés : 1 - eta = -(1 - eta*c), soit eta = 2/(1 + c), et le facteur vaut (c - 1)/(c + 1).
# Résultat : à kappa = 10, le gain est énorme (1e-17 contre 1e-9), parce que 1.9/L donnait un facteur
# -0.9 sur la direction raide. À kappa = 30 et 100, il n'y a presque rien à gagner (0.935 contre 0.937
# par itération) : les deux pas sont limités par la direction molle, qui avance de 1 - eta*mu.
for kappa in [10, 30, 100]:
    c = float(kappa)
    eta_opt = 2 / (1 + c)
    facteur = (c - 1) / (c + 1)
    mesure = descente_quadratique(c, eta_opt)
    contre = descente_quadratique(c, 1.9 / c)
    print(f"kappa = {kappa:3d} : eta* = {eta_opt:.4f}, facteur {facteur:.3f}, "
          f"||x|| = {mesure:.1e} (contre {contre:.1e} avec 1.9/L)")
