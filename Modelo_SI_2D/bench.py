# bench.py - compara serial / procesos en el modelo 2D (no forma parte de la arquitectura)
import time                       # perf_counter: cronometro de alta resolucion
from dataclasses import replace   # Copia una dataclass inmutable cambiando algunos campos

import numpy as np

from parameters import DomainParams, FilippovParams, SolverParams
from solver import simulate_many

# Guard obligatorio: en Windows los procesos hijos reimportan este archivo
if __name__ == "__main__":
    fp, dp, base = FilippovParams(), DomainParams(), SolverParams()
    rng = np.random.default_rng(0)   # Semilla fija: mismas CI en cada corrida
    for n in (8, 64):                # Dos tamanos de lote
        # Una CI (S0, I0) por fila, dentro del dominio [0,1] x [0,1]
        ics = np.column_stack([rng.uniform(0.05, 0.95, n), rng.uniform(0.05, 0.95, n)])
        for backend in ("serial", "processes"):
            sp = replace(base, backend=backend)   # Misma config, otro backend
            t0 = time.perf_counter()
            simulate_many(ics, fp, dp, sp)
            print(f"n={n:3d} {backend:9s} {time.perf_counter() - t0:6.2f} s")
