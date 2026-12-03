# main.py
# ============================================================================
# Capa 8 - Punto de entrada. Pipeline completo:
#   1. Configuracion  2. Condiciones iniciales  3. Simulacion (opcionalmente
#   en paralelo)  4. Retrato de fase 3D  5. Mostrar
#
# Para ejecutar: python main.py
# El guard __name__ == "__main__" es obligatorio en Windows si se usa
# backend="processes" (los procesos hijos reimportan este modulo).
# ============================================================================

import matplotlib.pyplot as plt  # Para mostrar la figura y manejar la ventana

from parameters import DomainParams, FilippovParams, SolverParams   # Configuracion
from report import print_report                                     # Reporte en terminal
from solver import simulate_many                                    # Simulacion por lotes
from visualization import plot_phase_portrait                       # Grafica 3D


def main():
    # PASO 1: instancias con los valores por defecto de parameters.py
    fp = FilippovParams()
    dp = DomainParams()
    # backend="serial" para pocas CI; "processes" compensa con muchas (ver bench.py)
    sp = SolverParams(backend="serial")

    # PASO 2: condiciones iniciales (S0, I0, R0), una tupla por trayectoria
    initial_conditions = [
        (0.55, 0.40, 0.10),   # CI1: arriba del plano, en f2
        (0.30, 0.40, 0.50),   # CI2: arriba, cerca de l1
        (0.10, 0.50, 0.20),   # CI3: arriba, lejos de l1
        (0.95, 0.28, 0.30),   # CI4: debajo del plano, en f1
    ]

    # PASO 3: simula todas las CI (serial o paralelo segun sp.backend)
    trajectories = simulate_many(initial_conditions, fp, dp, sp)

    # Reporte en terminal: equilibrios, rectas tangentes, deslizamientos y
    # los pasos de cada condicion inicial
    print_report(fp, trajectories)

    # PASO 4: construye el retrato de fase
    fig = plot_phase_portrait(trajectories, fp, dp, initial_conditions)

    # PASO 5: maximizar la ventana; cada backend de matplotlib usa una API distinta,
    # asi que se prueban en cascada y se ignora el error si ninguna aplica.
    mgr = plt.get_current_fig_manager()
    try:
        mgr.window.state("zoomed")        # TkAgg
    except Exception:
        try:
            mgr.window.showMaximized()    # Qt
        except Exception:
            pass

    plt.show()   # Bloquea hasta cerrar la ventana


# __name__ vale "__main__" solo cuando el archivo se ejecuta directamente
if __name__ == "__main__":
    main()
