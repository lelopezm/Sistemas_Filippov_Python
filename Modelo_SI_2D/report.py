# report.py
# ============================================================================
# Reporte en terminal de la simulacion: parametros, equilibrios, puntos
# tangentes, region de deslizamiento, pseudo-equilibrio y, para cada
# condicion inicial, la bitacora de pasos (integraciones, cruces,
# deslizamientos y tangencias) registrada por solver.simulate().
# ============================================================================

import math

from equilibrium import compute_equilibria, compute_tangent_points
from parameters import FilippovParams
from solver import SimulationResult
from switching import compute_switching_analysis

LINEA = "=" * 78


def _pt(p) -> str:
    """Formatea un punto (S, I)."""
    return f"(S={p[0]:.4f}, I={p[1]:.4f})"


def _estado(x: float, y: float, fp: FilippovParams, region_inferior: bool) -> str:
    """Estado de un equilibrio: real si cae en la region de su campo."""
    if math.isnan(x) or math.isnan(y):
        return "no existe"
    if x < 0 or y < 0:
        return "no factible (coordenada negativa)"
    propia = y < fp.w if region_inferior else y > fp.w
    return "real" if propia else "virtual"


def print_model_report(fp: FilippovParams) -> None:
    """Imprime parametros y la geometria del sistema (no depende de las CI)."""
    print(LINEA)
    print("MODELO SI 2D - SISTEMA DE FILIPPOV")
    print(LINEA)
    print(f"Parametros: R0={fp.R0}  mu={fp.mu}  theta={fp.theta}  u={fp.u}  w={fp.w}")
    print(f"Frontera Sigma: H(S, I) = I - {fp.w} = 0")

    eq = compute_equilibria(fp)
    print("\n--- Equilibrios ---")
    print(f"E1  (f1): {_pt((eq.x1, eq.y1))}  [{_estado(eq.x1, eq.y1, fp, True)}]")
    print(f"Discriminante de f2: {eq.discriminante:.6f}")
    print(f"E2a (f2): {_pt((eq.x2_1, eq.y2_1))}  [{_estado(eq.x2_1, eq.y2_1, fp, False)}]")
    print(f"E2b (f2): {_pt((eq.x2_2, eq.y2_2))}  [{_estado(eq.x2_2, eq.y2_2, fp, False)}]")

    tp = compute_tangent_points(fp.w, fp)
    print("\n--- Puntos tangentes (L1 = 0 o L2 = 0) ---")
    print(f"T1 (f1 tangente, L1 = 0): {_pt(tp.T1)}")
    print(f"T2 (f2 tangente, L2 = 0): {_pt(tp.T2)}")

    print("\n--- Derivadas de Lie sobre Sigma ---")
    print("L1 = (mu+theta)*w*(R0*S - 1),   L2 = L1 - u")
    lo, hi = sorted((tp.T1[0], tp.T2[0]))
    print(f"Sigma_s (deslizamiento, L1>0 y L2<0): S en ({lo:.4f}, {hi:.4f})")
    print(f"Sigma_c (cruce, L1*L2>0):             S < {lo:.4f}  o  S > {hi:.4f}")
    print("Sigma_e (escape, L1<0 y L2>0):        vacia (L2 = L1 - u < L1)")

    # Pseudo-equilibrio: cero de la dinamica deslizante S' = mu(1-S) - (mu+theta)R0 w S
    s_pe = fp.mu / (fp.mu + (fp.mu + fp.theta) * fp.R0 * fp.w)
    dentro = lo <= s_pe <= hi
    print(f"\nPseudo-equilibrio: {_pt((s_pe, fp.w))}  "
          f"[{'real (dentro de Sigma_s)' if dentro else 'virtual (fuera de Sigma_s)'}]")
    a = compute_switching_analysis(s_pe, fp.w, fp)
    print(f"  L1={a.L1:+.5f}  L2={a.L2:+.5f}")


def print_trajectory_report(k: int, res: SimulationResult) -> None:
    """Imprime la bitacora de una condicion inicial."""
    print("\n" + LINEA)
    print(f"CI{k}: {_pt(res.initial_point)}")
    print(LINEA)
    for n, ev in enumerate(res.events, start=1):
        linea = f"  {n:2d}. {ev.tipo:<22s} {_pt(ev.punto)}"
        if ev.punto_fin is not None:
            linea += f" -> {_pt(ev.punto_fin)}"
        if ev.duracion is not None:
            linea += f"  t={ev.duracion:.3f}"
        if ev.L1 is not None:
            linea += f"  L1={ev.L1:+.5f} L2={ev.L2:+.5f}"
        if ev.nota:
            linea += f"  [{ev.nota}]"
        print(linea)
    if res.tangent_hits:
        print("  Tangencias: " + ", ".join(_pt(p) for p in res.tangent_hits))
    print(f"  Conmutaciones: {res.num_switches}")
    print(f"  Punto final:   {_pt(res.final_point)}")
    print(f"  Fin:           {res.end_reason}")


def print_report(fp: FilippovParams, trajectories: list[SimulationResult]) -> None:
    print_model_report(fp)
    for k, res in enumerate(trajectories, start=1):
        print_trajectory_report(k, res)
    print(LINEA)
