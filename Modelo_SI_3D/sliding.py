# sliding.py
# ============================================================================
# Capa 5 - Dinamica de deslizamiento sobre el plano I = xi.
#
# La dinamica reducida (S,R) es LINEAL y desacoplada, por lo que tiene
# solucion cerrada:
#     S(t) = S* + (S0 - S*) exp(-(mu + alpha*xi) t),   S* = Delta/(mu+alpha*xi)
#     R(t) = R* + (R0 - R*) exp(-mu t),                R* = theta*xi/mu
# El tiempo de salida por la recta tangente l1 (S = s_l1) o l2 (S = s_l2)
# se despeja analiticamente. Esto reemplaza a solve_ivp con eventos: es
# exacto y completamente vectorizado.
# ============================================================================

from dataclasses import dataclass  # Estructura de resultado

import numpy as np  # exp, log, linspace sobre arrays

from equilibrium import TangentLines                 # Posiciones de l1 y l2
from parameters import FilippovParams, SolverParams  # Configuracion


@dataclass
class SlidingResult:
    s_traj: np.ndarray   # S(t) muestreado (array de n_sliding puntos)
    r_traj: np.ndarray   # R(t) muestreado
    t_traj: np.ndarray   # Tiempos de muestreo
    s_fin: float         # S donde termina el sliding
    r_fin: float         # R donde termina el sliding
    reached_l1: bool     # salio por la recta tangente l1 (hacia I < xi)
    reached_l2: bool     # salio por la recta tangente l2 (hacia I > xi)


def integrate_sliding(s0: float, r0: float, tangent: TangentLines,
                      fp: FilippovParams, sp: SolverParams) -> SlidingResult:
    # Constante de decaimiento de S: S' = Delta - k_s*S  =>  S(t) tiende a Delta/k_s
    k_s = fp.mu + fp.alpha * fp.xi
    s_star = fp.Delta / k_s              # Punto fijo de S sobre el plano
    r_star = fp.theta * fp.xi / fp.mu    # Punto fijo de R sobre el plano

    # S evoluciona monotonamente hacia s_star: sale por l1 si baja hasta
    # s_l1, o por l2 si sube hasta s_l2; si s_star esta entre ambas, queda
    # atrapado (pseudo-equilibrio) y se integra hasta tiempo_max.
    t_exit = sp.tiempo_max               # Por defecto: no hay salida, se corre hasta el tiempo maximo
    reached_l1 = reached_l2 = False      # Asignacion encadenada: ambas variables = False
    # Se prueban las dos salidas posibles; cada elemento es una tupla (S de salida, es_l1)
    for s_exit, is_l1 in ((tangent.s_l1, True), (tangent.s_l2, False)):
        num = s0 - s_star                # Distancia inicial al punto fijo
        den = s_exit - s_star            # Distancia de la salida al punto fijo
        # (S-S*) = (S0-S*)e^{-k t}  =>  alcanzable solo si num/den > 1 (mismo lado y mas lejos)
        if den != 0 and num / den > 1.0:
            t = np.log(num / den) / k_s  # Despeje: t = ln((S0-S*)/(Sexit-S*))/k_s
            if t < t_exit:               # Se queda con la salida mas temprana
                t_exit = t
                # reached_l1 = is_l1 ; reached_l2 es lo contrario
                reached_l1, reached_l2 = is_l1, not is_l1

    # np.linspace: n_sliding tiempos equiespaciados entre 0 y t_exit (ambos incluidos)
    t = np.linspace(0.0, t_exit, sp.n_sliding)
    # Solucion cerrada evaluada en TODOS los tiempos a la vez (np.exp actua sobre el array)
    s = s_star + (s0 - s_star) * np.exp(-k_s * t)
    r = r_star + (r0 - r_star) * np.exp(-fp.mu * t)
    # Se fija el ultimo punto exactamente en la recta tangente (evita error de redondeo)
    if reached_l1:
        s[-1] = tangent.s_l1   # indice -1 = ultimo elemento del array
    elif reached_l2:
        s[-1] = tangent.s_l2
    # float(...) convierte escalares NumPy a float nativo de Python
    return SlidingResult(s, r, t, float(s[-1]), float(r[-1]), reached_l1, reached_l2)
