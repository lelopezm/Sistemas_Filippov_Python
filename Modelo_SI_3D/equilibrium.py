# equilibrium.py
# ============================================================================
# Capa 3 - Geometria y analisis: equilibrios, rectas tangentes y
# pseudo-equilibrios.
#
# E11 (en f1):  S = (mu+theta)/alpha,  I = Delta/(mu+theta) - mu/alpha,
#               R = theta*I/mu    (= Delta*theta/(mu(mu+theta)) - theta/alpha)
#
# E12 (en f2), segun "Articulo con Dylber_261028_172735.pdf":
#   (1) Delta - mu*S - alpha*S*I = 0         =>  S = Delta/(mu + alpha*I)
#   (3) theta*I - mu*R = 0                   =>  R = theta*I/mu
#   (2) alpha*S*I - (mu+theta)*I - kappa = 0, sustituyendo S y
#       multiplicando por (mu + alpha*I):
#         alpha*Delta*I - (mu+theta)*I*(mu+alpha*I) = kappa*(mu+alpha*I)
#   =>  a*I^2 + b*I + c = 0  con
#         a = alpha*(mu+theta)
#         b = mu*(mu+theta) + alpha*kappa - alpha*Delta
#         c = kappa*mu
#   NOTA: el PDF escribe a = alpha*(theta-mu), b = theta*mu - mu^2 + ...,
#   c = -kappa*mu; eso viene de un error de signo al expandir
#   -(mu+theta)*I*(mu+alpha*I) = -mu^2 I - mu*alpha I^2 - theta*mu I
#   - theta*alpha I^2. Se verifico numericamente (fsolve) que la forma de
#   arriba es la correcta.
#
#   Existencia (I* = (-b +/- sqrt(b^2-4ac))/(2a)):
#     b^2-4ac < 0  -> f2 no tiene equilibrios
#     b^2-4ac = 0  -> un equilibrio, I* = -b/(2a)
#     b^2-4ac > 0  -> dos raices. Como a > 0 y c > 0, ambas tienen el
#                     mismo signo (producto c/a > 0): ambas positivas si
#                     b < 0 (alpha*(Delta-kappa) > mu*(mu+theta)), ambas
#                     negativas si b > 0. S* = Delta/(mu+alpha*I*) > 0 siempre.
#
# Un equilibrio es REAL si cae en la region de su propio campo
# (E11: I < xi, E12: I > xi) y VIRTUAL en caso contrario.
# ============================================================================

from dataclasses import dataclass  # Estructuras de datos

import numpy as np  # sqrt, isfinite, nan, arrays

from parameters import FilippovParams  # Parametros del modelo


@dataclass
class EquilibriumPoint:
    s: float        # Coordenada S
    i: float        # Coordenada I
    r: float        # Coordenada R
    exists: bool    # coordenadas reales y no negativas
    is_real: bool   # exists y ademas esta en la region del campo que lo genera


@dataclass
class Equilibria:
    e11: EquilibriumPoint
    e12_a: EquilibriumPoint   # raiz con signo "-" de la cuadratica (I menor)
    e12_b: EquilibriumPoint   # raiz con signo "+" de la cuadratica (I mayor)
    discriminante: float      # discriminante b^2 - 4ac de la cuadratica de E12
    n_e12: int = 0            # cuantos equilibrios de f2 existen (0, 1 o 2)


@dataclass
class TangentLines:
    """Rectas tangentes sobre el plano I = xi (paralelas al eje R)."""
    s_l1: float   # l1: S = (mu+theta)/alpha                     (f1 tangente)
    s_l2: float   # l2: S = ((mu+theta)*xi + kappa)/(alpha*xi)   (f2 tangente)
    xi: float     # Altura del plano


@dataclass
class PseudoEquilibrium:
    s: float        # S = Delta/(mu + alpha*xi): recta l3 del PDF
    r_star: float   # R = theta*xi/mu: unico punto de l3 con R' = 0 en sliding
    exists: bool    # s_l1 <= s <= s_l2 (condicion del PDF)


def compute_tangent_lines(p: FilippovParams) -> TangentLines:
    # f1_I = 0  =>  alpha*S*xi = (mu+theta)*xi  =>  S = (mu+theta)/alpha
    s1 = (p.mu + p.theta) / p.alpha
    # f2_I = 0  =>  alpha*S*xi = (mu+theta)*xi + kappa
    s2 = ((p.mu + p.theta) * p.xi + p.kappa) / (p.alpha * p.xi)
    return TangentLines(s_l1=s1, s_l2=s2, xi=p.xi)  # Argumentos por nombre (keyword)


def compute_pseudo_equilibrium(p: FilippovParams) -> PseudoEquilibrium:
    tl = compute_tangent_lines(p)
    # Punto fijo de S' = Delta - (mu + alpha*xi)*S
    s = p.Delta / (p.mu + p.alpha * p.xi)
    # Comparacion encadenada a <= b <= c; bool() lo pasa de bool NumPy a bool nativo
    return PseudoEquilibrium(s=s, r_star=p.theta * p.xi / p.mu,
                             exists=bool(tl.s_l1 <= s <= tl.s_l2))


def _make_point(s, i, r, real_if_below: bool, xi: float) -> EquilibriumPoint:
    # "Existe" si todo es finito (no NaN/inf) y no negativo (poblaciones)
    ok = bool(np.isfinite(s) and s >= 0 and i >= 0 and r >= 0)
    # Region propia: E11 vive en I < xi; E12 en I > xi
    in_own_region = (i < xi) if real_if_below else (i > xi)
    # float(...) pasa de numpy.float64 a float nativo; "ok and ..." es real solo si ademas esta en su region
    return EquilibriumPoint(float(s), float(i), float(r),
                            exists=ok, is_real=ok and bool(in_own_region))


def compute_equilibria(p: FilippovParams) -> Equilibria:
    # --- E11: I' = 0 con I != 0 da S = (mu+theta)/alpha; S' = 0 da I ---
    s11 = (p.mu + p.theta) / p.alpha
    i11 = p.Delta / (p.mu + p.theta) - p.mu / p.alpha
    r11 = p.theta * i11 / p.mu        # R' = 0  =>  R = theta*I/mu
    e11 = _make_point(s11, i11, r11, real_if_below=True, xi=p.xi)

    # --- E12: coeficientes de a*I^2 + b*I + c = 0 (ver encabezado) ---
    a, b, c = e12_coefficients(p)
    disc = b * b - 4 * a * c          # Discriminante; < 0 => sin raices reales
    nan = EquilibriumPoint(np.nan, np.nan, np.nan, exists=False, is_real=False)

    if disc < 0:
        # f2 no tiene equilibrios
        return Equilibria(e11, nan, nan, disc, n_e12=0)

    # disc = 0: raiz doble I* = -b/(2a); disc > 0: (-b -/+ sqrt(disc))/(2a)
    i12 = (-b + np.array([-1.0, 1.0]) * np.sqrt(disc)) / (2 * a)
    # Del PDF: S* = Delta/(mu + alpha*I*), R* = theta*I*/mu (vectorizado)
    s12 = p.Delta / (p.mu + p.alpha * i12)
    r12 = p.theta * i12 / p.mu
    pts = [_make_point(s12[k], i12[k], r12[k], real_if_below=False, xi=p.xi)
           for k in range(2)]
    if disc == 0:
        # Un solo equilibrio: se guarda en e12_b; e12_a queda vacio
        pts[0] = nan
    n = sum(pt.exists for pt in pts)  # Raices negativas no son equilibrios biologicos
    return Equilibria(e11, pts[0], pts[1], disc, n_e12=n)


def e12_coefficients(p: FilippovParams) -> tuple[float, float, float]:
    """Coeficientes (a, b, c) de a*I^2 + b*I + c = 0 para los equilibrios de f2."""
    a = p.alpha * (p.mu + p.theta)
    b = p.mu * (p.mu + p.theta) + p.alpha * p.kappa - p.alpha * p.Delta
    c = p.kappa * p.mu
    return a, b, c
