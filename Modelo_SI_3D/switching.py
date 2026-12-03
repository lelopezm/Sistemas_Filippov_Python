# switching.py
# ============================================================================
# Capa 4 - Clasificacion de Filippov sobre el plano Sigma: I = xi, usando las
# "derivadas de Lie" (Articulo con Dylber_261028_172735.pdf).
#
# Con H(S,I,R) = I - xi, grad H = (0,1,0), y sobre Sigma (I = xi):
#     L1 = L_{f1} H = <grad H, f1> = alpha*S*xi - (mu+theta)*xi
#     L2 = L_{f2} H = <grad H, f2> = alpha*S*xi - (mu+theta)*xi - kappa
# Solo dependen de S (no de R).
#
# Clasificacion:
#     L1*L2 > 0           -> Sigma_c  region de cruce
#     L1 > 0 y L2 < 0     -> Sigma_s  deslizamiento (sliding atractivo)
#     L1 < 0 y L2 > 0     -> Sigma_e  escape (sliding repulsivo)
#     L1*L2 = 0           -> tangencia (frontera entre regiones)
# Como L2 = L1 - kappa, con kappa > 0 siempre L2 < L1 y Sigma_e es vacia;
# se clasifica igual para que el codigo sea valido con cualquier kappa.
# ============================================================================

from dataclasses import dataclass  # Para la estructura de resultado
from enum import Enum              # Para crear una enumeracion tipada

import numpy as np  # Para la version vectorizada

from parameters import FilippovParams  # Parametros (capa 1)


class SwitchType(Enum):
    # Cada miembro tiene nombre (CROSSING) y valor ("crossing").
    # Comparar con SwitchType.X es mas seguro que comparar strings sueltos.
    CROSSING = "crossing"    # Sigma_c: la trayectoria atraviesa el plano
    SLIDING = "sliding"      # Sigma_s: queda atrapada sobre el plano (atractivo)
    ESCAPING = "escaping"    # Sigma_e: ambos campos se alejan del plano (repulsivo)
    TANGENCY = "tangency"    # L1 = 0 o L2 = 0: un campo es tangente al plano


@dataclass  # Sin frozen: mutable, aunque no se modifica despues de crearla
class SwitchAnalysis:
    L1: float                # Derivada de Lie L_{f1} H
    L2: float                # Derivada de Lie L_{f2} H
    switch_type: SwitchType  # Clasificacion resultante

    @property
    def L(self) -> float:
        """Producto L1*L2 (criterio de cruce)."""
        return self.L1 * self.L2


def lie_derivatives(s, p: FilippovParams):
    """(L1, L2) evaluadas sobre Sigma (I = xi). Acepta floats o arrays de S."""
    L1 = p.alpha * s * p.xi - (p.mu + p.theta) * p.xi
    L2 = L1 - p.kappa
    return L1, L2


def _classify(L1: float, L2: float) -> SwitchType:
    if L1 * L2 > 0:
        return SwitchType.CROSSING   # Sigma_c
    if L1 > 0 and L2 < 0:
        return SwitchType.SLIDING    # Sigma_s
    if L1 < 0 and L2 > 0:
        return SwitchType.ESCAPING   # Sigma_e
    return SwitchType.TANGENCY       # L1 = 0 o L2 = 0


def compute_switching_analysis(s: float, r: float, p: FilippovParams) -> SwitchAnalysis:
    # r no interviene (L1 y L2 solo dependen de S); se conserva en la firma
    # por si se cambia la superficie de conmutacion H.
    L1, L2 = lie_derivatives(s, p)
    return SwitchAnalysis(float(L1), float(L2), _classify(L1, L2))


def classify_array(s, p: FilippovParams):
    """Version vectorizada: devuelve (L1, L2) y un array de codigos
    (+1 cruce, -1 deslizamiento, -2 escape, 0 tangencia) para un array de S."""
    s = np.asarray(s, dtype=float)
    L1, L2 = lie_derivatives(s, p)
    # np.select elige, elemento a elemento, el valor de la primera condicion cierta
    codes = np.select([L1 * L2 > 0, (L1 > 0) & (L2 < 0), (L1 < 0) & (L2 > 0)],
                      [1, -1, -2], default=0)
    return (L1, L2), codes
