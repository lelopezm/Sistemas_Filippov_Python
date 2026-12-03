# visualization.py
# ============================================================================
# Capa 7 - Retrato de fase 3D. Ejes:
#     X = S (Suceptibles),  Y = R (Removidos),  Z = I (Infectados)
# Con esta orientacion el plano de conmutacion I = xi es HORIZONTAL (como en
# el dibujo del articulo). Incluye:
#   - Plano de conmutacion I = xi, con la banda de deslizamiento sombreada
#   - Campos vectoriales (quiver) normalizados, evaluados con NumPy en bloque
#   - Rectas tangentes l1, l2 y recta de pseudo-equilibrios l3
#   - Trayectorias por color segun el sistema, condiciones iniciales
#   - Equilibrios E11, E12a, E12b con etiqueta (reales = relleno, virtuales = hueco)
#   - Ejes ampliados automaticamente para que quepan todos los puntos
#
# Los datos del modelo se manejan siempre en orden (S, I, R); solo al
# graficar se pasan como (S, R, I) para que I quede en el eje vertical.
# ============================================================================

from dataclasses import dataclass  # Caja de graficacion

import matplotlib.pyplot as plt  # Graficacion
import numpy as np               # Grillas y operaciones vectorizadas
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # Poligonos 3D (plano y banda)

from dynamics import vector_field_1, vector_field_2  # Campos (aceptan arrays)
from equilibrium import (compute_equilibria, compute_pseudo_equilibrium,
                         compute_tangent_lines)
from parameters import DomainParams, FilippovParams
from solver import SimulationResult


@dataclass(frozen=True)
class _PlotBox:
    """Limites de la grafica (pueden ser mayores que el dominio del solver)."""
    as_: float
    bs: float
    ai: float
    bi: float
    ar: float
    br: float


def _plot_box(fp: FilippovParams, dp: DomainParams, trajectories, margen=0.08) -> _PlotBox:
    """Amplia la caja del dominio para que quepan todos los puntos a dibujar:
    equilibrios existentes (reales o virtuales), pseudo-equilibrio y
    trayectorias. Se agrega un margen relativo para que no queden en el borde."""
    eq = compute_equilibria(fp)
    pe = compute_pseudo_equilibrium(fp)
    puntos = [(pt.s, pt.i, pt.r) for pt in (eq.e11, eq.e12_a, eq.e12_b) if pt.exists]
    puntos.append((pe.s, fp.xi, pe.r_star))
    for traj in trajectories:
        for seg in traj.segments:
            puntos.append((np.max(seg.s), np.max(seg.i), np.max(seg.r)))
            puntos.append((np.min(seg.s), np.min(seg.i), np.min(seg.r)))
    P = np.array(puntos, dtype=float)   # Filas (S, I, R)
    lo = np.minimum([dp.as_, dp.ai, dp.ar], P.min(axis=0))
    hi = np.maximum([dp.bs, dp.bi, dp.br], P.max(axis=0))
    pad = margen * (hi - lo)
    lo = np.where(lo < 0, lo - pad, lo)   # Solo se extiende abajo si hay negativos
    hi = hi + pad
    return _PlotBox(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def _make_vector_field_vectorizado(p, Sg, Ig, Rg, sistema):
    """Campo normalizado sobre una grilla 3D completa (una sola operacion NumPy)."""
    vf = vector_field_1 if sistema == 1 else vector_field_2   # Elige la funcion
    U, V, W = vf(Sg, Ig, Rg, p)          # (dS, dI, dR): 3 arrays 3D
    N = np.sqrt(U**2 + V**2 + W**2)      # Norma de cada vector, punto a punto
    N = np.where(N == 0, 1, N)           # Evita dividir por 0 (vector nulo queda nulo)
    return U / N, V / N, W / N           # Vectores de longitud 1 (solo importa la direccion)


def _plot_vector_fields(ax, fp, dp: _PlotBox, n=5):
    s = np.linspace(dp.as_, dp.bs, n)    # n valores de S en el dominio
    r = np.linspace(dp.ar, dp.br, n)     # n valores de R en el dominio
    # Region inferior (f1) y superior (f2); se evitan los puntos sobre el plano
    # [:-1] quita el ultimo valor (I = xi); [1:] quita el primero (I = xi)
    for sistema, i_vals, color in ((1, np.linspace(dp.ai, fp.xi, 3)[:-1], "red"),
                                   (2, np.linspace(fp.xi, dp.bi, 4)[1:], "blue")):
        Sg, Ig, Rg = np.meshgrid(s, i_vals, r, indexing="ij")
        dS, dI, dR = _make_vector_field_vectorizado(fp, Sg, Ig, Rg, sistema)
        # Ejes (X, Y, Z) = (S, R, I): posiciones y componentes en ese orden
        ax.quiver(Sg, Rg, Ig, dS, dR, dI, length=0.12, color=color,
                  linewidth=0.5, alpha=0.5, normalize=False)


def _plot_switching_plane(ax, fp, dp: _PlotBox):
    tl = compute_tangent_lines(fp)
    # np.clip recorta l1 y l2 al dominio, por si caen fuera de la caja
    s1 = np.clip(tl.s_l1, dp.as_, dp.bs)
    s2 = np.clip(tl.s_l2, dp.as_, dp.bs)
    # Vertices en orden de ejes (S, R, I), todos con I = xi (plano horizontal)
    plano = [(dp.as_, dp.ar, fp.xi), (dp.bs, dp.ar, fp.xi),
             (dp.bs, dp.br, fp.xi), (dp.as_, dp.br, fp.xi)]
    banda = [(s1, dp.ar, fp.xi), (s2, dp.ar, fp.xi),
             (s2, dp.br, fp.xi), (s1, dp.br, fp.xi)]
    # Plano completo (tenue) y banda de deslizamiento (naranja)
    ax.add_collection3d(Poly3DCollection([plano], facecolor="gray", alpha=0.12))
    ax.add_collection3d(Poly3DCollection([banda], facecolor="orange", alpha=0.30))

    r = np.array([dp.ar, dp.br])   # Las rectas van a lo largo del eje R (eje Y)
    ax.plot([tl.s_l1] * 2, r, [fp.xi] * 2, "g-", lw=2, label="Recta tangente l1")
    ax.plot([tl.s_l2] * 2, r, [fp.xi] * 2, "g--", lw=2, label="Recta tangente l2")

    pe = compute_pseudo_equilibrium(fp)
    if pe.exists:   # Solo se dibuja si se cumple la condicion del PDF
        ax.plot([pe.s] * 2, r, [fp.xi] * 2, color="purple", lw=2, label="Pseudo-equilibrios l3")
        # Rombo en el unico punto con R' = 0
        ax.scatter(pe.s, pe.r_star, fp.xi, color="purple", s=60, marker="D", zorder=9)


def _plot_equilibria(ax, fp):
    eq = compute_equilibria(fp)
    # (punto, nombre, color, marcador): marcadores distintos para no confundirlos
    for pt, label, color, marker in ((eq.e11, "E11", "cyan", "o"),
                                     (eq.e12_a, "E12a", "magenta", "s"),
                                     (eq.e12_b, "E12b", "magenta", "^")):
        if not pt.exists:
            continue    # Salta este equilibrio si no existe
        kind = "real" if pt.is_real else "virtual"
        # facecolor="none" deja el marcador hueco (virtual); relleno si es real
        ax.scatter(pt.s, pt.r, pt.i, s=110, marker=marker, edgecolor="k",
                   linewidths=1.2, zorder=10,
                   facecolor=color if pt.is_real else "none",
                   label=f"{label} ({kind})")
        # Etiqueta junto al punto con nombre y tipo
        ax.text(pt.s, pt.r, pt.i, f"  {label} ({kind})", fontsize=9,
                fontweight="bold", color="black", zorder=11)


def plot_phase_portrait(trajectories: list[SimulationResult], fp: FilippovParams,
                        dp: DomainParams, initial_conditions=None,
                        show_field: bool = True):
    fig = plt.figure(figsize=(11, 8))             # Figura de 11x8 pulgadas
    ax = fig.add_subplot(projection="3d")         # Ejes 3D

    # Caja de la grafica: el dominio ampliado para que quepan todos los puntos
    box = _plot_box(fp, dp, trajectories)

    if show_field:
        _plot_vector_fields(ax, fp, box)
    _plot_switching_plane(ax, fp, box)

    # Color por tipo de segmento
    colors = {"sistema1": "darkred", "sistema2": "darkblue", "sliding": "orange"}
    for traj in trajectories:
        for seg in traj.segments:
            ax.plot(seg.s, seg.r, seg.i, color=colors[seg.segment_type],
                    lw=2.0, alpha=0.9)
        if traj.tangent_hits:
            th = np.array(traj.tangent_hits)   # Filas (S, I, R)
            ax.scatter(th[:, 0], th[:, 2], th[:, 1], color="lime", s=70,
                       edgecolor="k", zorder=9)

    _plot_equilibria(ax, fp)

    if initial_conditions is not None and len(initial_conditions):
        ic = np.asarray(initial_conditions, dtype=float)   # Filas (S0, I0, R0)
        ax.scatter(ic[:, 0], ic[:, 2], ic[:, 1], color="black", s=40, zorder=8)
        for k, (s0, i0, r0) in enumerate(ic):
            ax.text(s0, r0, i0, f" CI{k + 1}", fontsize=8)

    # Set por comprension: tipos de segmento presentes (para no listar sistemas ausentes)
    seg_types = {seg.segment_type for t in trajectories for seg in t.segments}
    for key, label, lw in (("sistema1", "Sistema 1", 2.0), ("sistema2", "Sistema 2", 2.0),
                           ("sliding", "Deslizamiento", 3.0)):
        if key in seg_types:
            ax.plot([], [], color=colors[key], lw=lw, label=label)   # Solo entrada de leyenda

    ax.set_xlim(box.as_, box.bs)   # Eje X: S
    ax.set_ylim(box.ar, box.br)    # Eje Y: R
    ax.set_zlim(box.ai, box.bi)    # Eje Z: I
    ax.set_xlabel("Suceptibles (S)")
    ax.set_ylabel("Removidos (R)")
    ax.set_zlabel("Infectados (I)")
    ax.set_title("Filippov Dynamics 3D")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
    fig.tight_layout()   # Ajusta margenes para que nada se corte
    return fig
