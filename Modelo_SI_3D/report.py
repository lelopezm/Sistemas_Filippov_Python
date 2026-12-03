# report.py
# ============================================================================
# Reporte en terminal de la simulacion 3D: parametros, equilibrios (E11, E12),
# rectas tangentes l1, l2, region de deslizamiento, pseudo-equilibrio y, para
# cada condicion inicial, la bitacora de pasos (integraciones, cruces,
# deslizamientos y tangencias) registrada por solver.simulate().
# ============================================================================

from equilibrium import (compute_equilibria, compute_pseudo_equilibrium,
                         compute_tangent_lines, e12_coefficients)
from parameters import FilippovParams
from solver import SimulationResult
from switching import compute_switching_analysis

LINEA = "=" * 90


def _pt(p) -> str:
    """Formatea un punto (S, I, R)."""
    return f"(S={p[0]:.4f}, I={p[1]:.4f}, R={p[2]:.4f})"


def _estado(pt) -> str:
    return "real" if pt.is_real else ("virtual" if pt.exists else "no existe")


def print_model_report(fp: FilippovParams) -> None:
    """Imprime parametros y la geometria del sistema (no depende de las CI)."""
    print(LINEA)
    print("MODELO SIR 3D - SISTEMA DE FILIPPOV")
    print(LINEA)
    print(f"Parametros: Delta={fp.Delta}  mu={fp.mu}  alpha={fp.alpha}  "
          f"theta={fp.theta}  kappa={fp.kappa}  xi={fp.xi}")
    print(f"Frontera Sigma: H(S, I, R) = I - {fp.xi} = 0")

    eq = compute_equilibria(fp)
    a, b, c = e12_coefficients(fp)
    print("\n--- Equilibrios ---")
    print(f"E11 (f1): {_pt((eq.e11.s, eq.e11.i, eq.e11.r))}  [{_estado(eq.e11)}]")
    print(f"E12 (f2): {a:.5f}*I^2 + ({b:.5f})*I + {c:.5f} = 0")
    print(f"          b^2-4ac = {eq.discriminante:.6f}  ->  {eq.n_e12} equilibrio(s) en f2")
    for name, pt in (("E12a", eq.e12_a), ("E12b", eq.e12_b)):
        if pt.exists:
            print(f"{name}:     {_pt((pt.s, pt.i, pt.r))}  [{_estado(pt)}]")

    tl = compute_tangent_lines(fp)
    print("\n--- Rectas tangentes sobre Sigma (paralelas al eje R) ---")
    print(f"l1 (f1 tangente, L1 = 0): S = {tl.s_l1:.4f}, I = {fp.xi}")
    print(f"l2 (f2 tangente, L2 = 0): S = {tl.s_l2:.4f}, I = {fp.xi}")

    print("\n--- Derivadas de Lie sobre Sigma ---")
    print("L1 = alpha*S*xi - (mu+theta)*xi,   L2 = L1 - kappa")
    lo, hi = sorted((tl.s_l1, tl.s_l2))
    print(f"Sigma_s (deslizamiento, L1>0 y L2<0): S en ({lo:.4f}, {hi:.4f})")
    print(f"Sigma_c (cruce, L1*L2>0):             S < {lo:.4f}  o  S > {hi:.4f}")
    print("Sigma_e (escape, L1<0 y L2>0):        vacia (L2 = L1 - kappa < L1)")

    pe = compute_pseudo_equilibrium(fp)
    estado = "real (dentro de Sigma_s)" if pe.exists else "virtual (fuera de Sigma_s)"
    print(f"\nPseudo-equilibrio: {_pt((pe.s, fp.xi, pe.r_star))}  [{estado}]")
    an = compute_switching_analysis(pe.s, pe.r_star, fp)
    print(f"  L1={an.L1:+.5f}  L2={an.L2:+.5f}")


def print_trajectory_report(k: int, res: SimulationResult) -> None:
    """Imprime la bitacora de una condicion inicial."""
    print("\n" + LINEA)
    print(f"CI{k}: {_pt(res.initial_point)}")
    print(LINEA)
    for n, ev in enumerate(res.events, start=1):
        print(f"  {n:2d}. {ev.tipo:<18s} {_pt(ev.punto)}")
        detalle = []
        if ev.punto_fin is not None:
            detalle.append(f"-> {_pt(ev.punto_fin)}")
        if ev.duracion is not None:
            detalle.append(f"t={ev.duracion:.3f}")
        if ev.L1 is not None:
            detalle.append(f"L1={ev.L1:+.5f} L2={ev.L2:+.5f}")
        if ev.nota:
            detalle.append(f"[{ev.nota}]")
        if detalle:
            print("      " + "  ".join(detalle))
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
