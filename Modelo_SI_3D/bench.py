# bench.py - compara serial / hilos / procesos (no forma parte de la arquitectura)
import time                       # perf_counter: cronometro de alta resolucion
from dataclasses import replace   # Copia una dataclass inmutable cambiando algunos campos

import numpy as np

from parameters import DomainParams, FilippovParams, SolverParams
from solver import simulate_many

# Guard obligatorio: en Windows los procesos hijos reimportan este archivo
if __name__ == "__main__":
    fp, dp, base = FilippovParams(), DomainParams(), SolverParams()
    rng = np.random.default_rng(0)   # Generador aleatorio con semilla fija (reproducible)
    for n in (8, 64):                # Dos tamanos de lote
        # np.column_stack une 3 vectores de n valores en una matriz (n, 3): una CI por fila
        ics = np.column_stack([rng.uniform(0.05, 1.9, n), rng.uniform(0.05, 1.1, n),
                               rng.uniform(0.05, 1.4, n)])
        for backend in ("serial", "threads", "processes"):
            sp = replace(base, backend=backend)   # Misma config, otro backend
            t0 = time.perf_counter()
            res = simulate_many(ics, fp, dp, sp)
            # :6.2f = ancho 6, 2 decimales; :3d = entero en 3 columnas
            print(f"n={n:3d} {backend:9s} {time.perf_counter() - t0:6.2f} s")
