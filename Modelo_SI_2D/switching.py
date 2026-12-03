# switching.py
# ============================================================================
# Este archivo implementa el analisis de conmutacion de Filippov usando las
# "derivadas de Lie" (Articulo con Dylber_261028_172735.pdf).
#
# En un sistema Filippov, la frontera Sigma: H(x,y) = 0 divide el plano en
# regiones con dinamicas distintas. Sobre Sigma se definen las derivadas de
# Lie de H a lo largo de cada campo:
#
#   L1 = L_{f1} H = <nablaH, f(1)>,   L2 = L_{f2} H = <nablaH, f(2)>
#
# Con H = y - w y nablaH = (0, 1), sobre la frontera y = w:
#   L1 = (mu+theta)*w*(R0*x - 1)
#   L2 = (mu+theta)*w*(R0*x - 1) - u
#
# Clasificacion:
#   - L1*L2 > 0         : CROSSING (Sigma_c) - ambos campos al mismo lado
#   - L1 > 0 y L2 < 0   : SLIDING  (Sigma_s) - deslizamiento atractivo
#   - L1 < 0 y L2 > 0   : ESCAPING (Sigma_e) - deslizamiento repulsivo (escape)
#   - L1*L2 = 0         : TANGENCY - un campo es tangente a la frontera
# Como L2 = L1 - u, con u > 0 siempre L2 < L1 y Sigma_e es vacia; se
# clasifica igual para que el codigo sea valido con cualquier u.
#
# Referencia:
#   Piiroinen, P.T. & Kuznetsov, Y.A. (2008). An event-driven method
#   to simulate Filippov systems with accurate computing of sliding
#   motions. ACM TOMS, 34(3), Art. 13.
# ============================================================================

from dataclasses import dataclass  # Para crear la estructura de resultado
from enum import Enum              # Para crear enumeraciones tipadas

from dynamics import vector_field_1, vector_field_2  # Campos vectoriales
from parameters import FilippovParams                # Parametros del modelo


# ----------------------------------------------------------------------------
# SwitchType: Enumeracion de los tres tipos de comportamiento en la frontera
# ----------------------------------------------------------------------------
# Enum es una clase base para crear enumeraciones. Cada miembro tiene
# un nombre (CROSSING) y un valor ("crossing"). Esto permite comparaciones
# tipo-safe en vez de usar strings sueltos.
class SwitchType(Enum):
    CROSSING = "crossing"  # Sigma_c: la trayectoria cruza la frontera
    SLIDING = "sliding"    # Sigma_s: la trayectoria queda atrapada sobre la frontera
    ESCAPING = "escaping"  # Sigma_e: ambos campos se alejan de la frontera
    TANGENCY = "tangency"  # Un campo vectorial es tangente a la frontera


# ----------------------------------------------------------------------------
# SwitchAnalysis: Estructura que almacena el resultado del analisis
# ----------------------------------------------------------------------------
# dataclass crea automaticamente __init__, __repr__ y __eq__.
# Al no tener frozen=True, las instancias son mutables (aunque aqui
# no las modificamos despues de crearlas).
@dataclass
class SwitchAnalysis:
    L1: float           # Derivada de Lie L_{f1} H = <nablaH, f(1)> (= f1_y en y = w)
    L2: float           # Derivada de Lie L_{f2} H = <nablaH, f(2)> (= f2_y en y = w)
    switch_type: SwitchType  # Clasificacion: CROSSING, SLIDING, ESCAPING o TANGENCY

    @property
    def L(self) -> float:
        """Producto L1*L2 (criterio de cruce)."""
        return self.L1 * self.L2


# ----------------------------------------------------------------------------
# lie_derivatives: L1 y L2 sobre la frontera y = w
# ----------------------------------------------------------------------------
# Con nablaH = (0, 1): <nablaH, f> = 0*f_x + 1*f_y = f_y, evaluada en y = w.
def lie_derivatives(x: float, w: float, p: FilippovParams) -> tuple[float, float]:
    """Derivadas de Lie (L1, L2) de H = y - w a lo largo de f(1) y f(2)."""
    L1 = vector_field_1(x, w, p)[1]   # (mu+theta)*w*(R0*x - 1)
    L2 = vector_field_2(x, w, p)[1]   # L1 - u
    return L1, L2


# ----------------------------------------------------------------------------
# compute_switching_analysis: Clasificacion de un punto de la frontera
# ----------------------------------------------------------------------------
# Geometricamente:
#   - L1 > 0 y L2 > 0 (o ambos < 0): los dos campos cruzan (Sigma_c)
#   - L1 > 0 y L2 < 0: f1 sube, f2 baja -> la trayectoria queda atrapada (Sigma_s)
#   - L1 < 0 y L2 > 0: f1 baja, f2 sube -> ambos se alejan (Sigma_e)
#   - L1 = 0: f1 tangente (punto T1); L2 = 0: f2 tangente (punto T2)
def compute_switching_analysis(x: float, w: float, p: FilippovParams) -> SwitchAnalysis:
    """Calcula las derivadas de Lie L1, L2 y clasifica el punto (x, w)."""
    L1, L2 = lie_derivatives(x, w, p)

    if L1 * L2 > 0:
        stype = SwitchType.CROSSING    # Sigma_c
    elif L1 > 0 and L2 < 0:
        stype = SwitchType.SLIDING     # Sigma_s
    elif L1 < 0 and L2 > 0:
        stype = SwitchType.ESCAPING    # Sigma_e
    else:
        stype = SwitchType.TANGENCY    # L1 = 0 o L2 = 0

    return SwitchAnalysis(L1=L1, L2=L2, switch_type=stype)
