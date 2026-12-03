# generar_figuras.py
# ============================================================================
# Regenera las figuras y salidas de terminal usadas en MANUAL_TECNICO.md.
#
#   python docs/Manual_Tecnico/generar_figuras.py
#
# Los modelos 2D y 3D tienen modulos con el mismo nombre (parameters.py,
# solver.py, ...), asi que cada modelo se ejecuta en un subproceso propio,
# con su carpeta como directorio de trabajo y en sys.path.
# ============================================================================

import contextlib
import io
import os
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
IMG = os.path.join(AQUI, "img")
SALIDAS = os.path.join(AQUI, "salidas")

# Colores (paleta categorica de referencia: azul = f(1), naranja = f(2))
AZUL, NARANJA, GRIS, TEXTO = "#257de0", "#f47230", "#9c9c9c", "#191919"


def _estilo(ax):
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.axhline(0, color=GRIS, lw=1)


def _main_headless(nombre_png):
    """Ejecuta main.main() sin abrir ventana, guarda la figura y devuelve el reporte."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import main
    plt.show = lambda: None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main.main()
    fig = plt.gcf()
    fig.set_size_inches(12, 8)
    fig.savefig(os.path.join(IMG, nombre_png), dpi=110, bbox_inches="tight")
    return fig, buf.getvalue()


# ---------------------------------------------------------------------------
# Modelo 2D
# ---------------------------------------------------------------------------
def modelo_2d():
    import matplotlib.pyplot as plt
    import numpy as np
    from equilibrium import compute_tangent_points
    from parameters import FilippovParams
    from switching import lie_derivatives

    _, reporte = _main_headless("2d_retrato_fase.png")
    with open(os.path.join(SALIDAS, "2d_reporte.txt"), "w", encoding="utf-8") as f:
        f.write(reporte)

    # Derivadas de Lie sobre Sigma: L1(S), L2(S)
    fp = FilippovParams()
    tp = compute_tangent_points(fp.w, fp)
    s = np.linspace(0, 1.6, 400)
    L1, L2 = lie_derivatives(s, fp.w, fp)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvspan(tp.T1[0], tp.T2[0], color="#fde3d3", label=r"$\Sigma_s$ (deslizamiento)")
    ax.plot(s, L1, color=AZUL, lw=2, label=r"$L_1 = \langle\nabla H, f^{(1)}\rangle$")
    ax.plot(s, L2, color=NARANJA, lw=2, label=r"$L_2 = \langle\nabla H, f^{(2)}\rangle$")
    for x, nombre in ((tp.T1[0], "T1"), (tp.T2[0], "T2")):
        ax.plot(x, 0, "o", ms=8, color=TEXTO)
        ax.annotate(f"{nombre}\nS={x:.4f}", (x, 0), textcoords="offset points",
                    xytext=(6, 10), fontsize=9, color=TEXTO)
    ax.text(0.25, 0.02, r"$\Sigma_c$ (cruce)", color=TEXTO, fontsize=10)
    ax.text(1.42, -0.045, r"$\Sigma_c$", color=TEXTO, fontsize=10)
    _estilo(ax)
    ax.set_xlabel("S (sobre la frontera I = w)")
    ax.set_ylabel("Derivada de Lie")
    ax.set_title(f"Modelo 2D: derivadas de Lie sobre la frontera I = {fp.w}")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "2d_derivadas_lie.png"), dpi=110)


# ---------------------------------------------------------------------------
# Modelo 3D
# ---------------------------------------------------------------------------
def modelo_3d():
    from dataclasses import replace

    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.optimize import fsolve

    from equilibrium import compute_equilibria, compute_tangent_lines, e12_coefficients
    from parameters import FilippovParams
    from switching import lie_derivatives

    fig, reporte = _main_headless("3d_retrato_fase.png")
    with open(os.path.join(SALIDAS, "3d_reporte.txt"), "w", encoding="utf-8") as f:
        f.write(reporte)
    # Segunda vista: desde arriba del plano I = xi (proyeccion S-R)
    # Proyeccion ortografica y sin el eje que queda "de frente" (se colapsa)
    ax3 = fig.axes[0]
    ax3.set_proj_type("ortho")
    zt, zl = ax3.get_zticks(), ax3.get_zlabel()
    ax3.view_init(elev=90, azim=-90)
    ax3.set_zticks([])
    ax3.set_zlabel("")
    ax3.set_title("Vista superior (plano S-R): I apunta hacia el lector")
    fig.savefig(os.path.join(IMG, "3d_vista_superior.png"), dpi=110, bbox_inches="tight")
    # Tercera vista: lateral (S-I), muestra la altura de los equilibrios
    ax3.set_zticks(zt)
    ax3.set_zlabel(zl)
    ax3.set_zlim(*ax3.get_zlim())
    ax3.view_init(elev=0, azim=-90)
    ax3.set_yticks([])
    ax3.set_ylabel("")
    ax3.set_title("Vista lateral (plano S-I): R apunta hacia el fondo")
    fig.savefig(os.path.join(IMG, "3d_vista_lateral.png"), dpi=110, bbox_inches="tight")

    fp = FilippovParams()

    # Derivadas de Lie sobre Sigma
    tl = compute_tangent_lines(fp)
    s = np.linspace(0, 2.0, 400)
    L1, L2 = lie_derivatives(s, fp)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvspan(tl.s_l1, tl.s_l2, color="#fde3d3", label=r"$\Sigma_s$ (deslizamiento)")
    ax.plot(s, L1, color=AZUL, lw=2, label=r"$L_1 = \alpha S\xi - (\mu+\theta)\xi$")
    ax.plot(s, L2, color=NARANJA, lw=2, label=r"$L_2 = L_1 - \kappa$")
    for x, nombre in ((tl.s_l1, "l1"), (tl.s_l2, "l2")):
        ax.plot(x, 0, "o", ms=8, color=TEXTO)
        ax.annotate(f"{nombre}\nS={x:.4f}", (x, 0), textcoords="offset points",
                    xytext=(6, 10), fontsize=9, color=TEXTO)
    ax.text(0.25, 0.03, r"$\Sigma_c$ (cruce)", color=TEXTO, fontsize=10)
    ax.text(1.65, 0.03, r"$\Sigma_c$", color=TEXTO, fontsize=10)
    _estilo(ax)
    ax.set_xlabel(r"S (sobre el plano I = $\xi$; no depende de R)")
    ax.set_ylabel("Derivada de Lie")
    ax.set_title(rf"Modelo 3D: derivadas de Lie sobre el plano I = {fp.xi}")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "3d_derivadas_lie.png"), dpi=110)

    # Existencia de E12 al variar kappa: raices I* de la cuadratica
    kappas = np.linspace(0.0, 0.35, 700)
    ia, ib, disc = [], [], []
    for k in kappas:
        eq = compute_equilibria(replace(fp, kappa=k))
        disc.append(eq.discriminante)
        ia.append(eq.e12_a.i if eq.e12_a.exists else np.nan)
        ib.append(eq.e12_b.i if eq.e12_b.exists else np.nan)
    disc = np.array(disc)
    k_crit = kappas[np.argmax(disc < 0)] if np.any(disc < 0) else None
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(kappas, ib, color=AZUL, lw=2, label="E12b (raiz +)")
    ax.plot(kappas, ia, color=NARANJA, lw=2, label="E12a (raiz -)")
    ax.axhline(fp.xi, color=GRIS, lw=1.2, ls="--")
    ax.text(0.005, fp.xi + 0.02, r"I = $\xi$: encima real / debajo virtual",
            color=TEXTO, fontsize=9)
    ax.axvline(fp.kappa, color=GRIS, lw=1, ls=":")
    ax.text(fp.kappa + 0.004, 1.05, rf"$\kappa$ usado = {fp.kappa}", color=TEXTO, fontsize=9)
    if k_crit is not None:
        ax.axvspan(k_crit, kappas[-1], color="#eeeeee")
        ax.text(k_crit + 0.01, 0.6, "$b^2-4ac<0$\nf(2) sin equilibrios",
                color=TEXTO, fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_xlabel(r"$\kappa$ (intensidad del control)")
    ax.set_ylabel("I* de los equilibrios de f(2)")
    ax.set_title("Modelo 3D: existencia de E12 segun el discriminante")
    ax.legend(loc="center left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "3d_existencia_e12.png"), dpi=110)

    # Validacion numerica de E12: cuadratica vs fsolve sobre f(2) = 0
    D, mu, al, th, K = fp.Delta, fp.mu, fp.alpha, fp.theta, fp.kappa

    def f2(v):
        return [D - mu * v[0] - al * v[0] * v[1],
                al * v[0] * v[1] - (mu + th) * v[1] - K,
                th * v[1] - mu * v[2]]

    a, b, c = e12_coefficients(fp)
    a_pdf, b_pdf, c_pdf = al * (th - mu), th * mu - mu**2 + al * D - al * K, -K * mu
    eq = compute_equilibria(fp)
    lineas = [f"k_critico (b^2-4ac = 0) ~ {k_crit:.4f}" if k_crit is not None else "",
              f"Cuadratica corregida: a={a:.5f} b={b:.5f} c={c:.5f}",
              f"  raices I: {[round(float(x), 6) for x in sorted(np.roots([a, b, c]).real)]}",
              f"Cuadratica del PDF:   a={a_pdf:.5f} b={b_pdf:.5f} c={c_pdf:.5f}",
              f"  raices I: {[round(float(x), 6) for x in sorted(np.roots([a_pdf, b_pdf, c_pdf]).real)]}"]
    for nombre, pt in (("E12a", eq.e12_a), ("E12b", eq.e12_b)):
        sol = fsolve(f2, [pt.s, pt.i, pt.r])
        lineas.append(f"{nombre} codigo: ({pt.s:.6f}, {pt.i:.6f}, {pt.r:.6f})  "
                      f"fsolve: ({sol[0]:.6f}, {sol[1]:.6f}, {sol[2]:.6f})  "
                      f"|f2| max = {np.abs(f2(sol)).max():.1e}")
    with open(os.path.join(SALIDAS, "3d_validacion_e12.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in ("2d", "3d"):
        # Subproceso: ya estamos dentro de la carpeta del modelo
        sys.path.insert(0, os.getcwd())
        modelo_2d() if sys.argv[1] == "2d" else modelo_3d()
    else:
        os.makedirs(IMG, exist_ok=True)
        os.makedirs(SALIDAS, exist_ok=True)
        for modelo, carpeta in (("2d", "Modelo_SI_2D"), ("3d", "Modelo_SI_3D")):
            print(f"Generando figuras del modelo {modelo.upper()}...")
            subprocess.run([sys.executable, os.path.abspath(__file__), modelo],
                           cwd=os.path.join(RAIZ, carpeta), check=True)
        print(f"Listo: {IMG}\n       {SALIDAS}")
