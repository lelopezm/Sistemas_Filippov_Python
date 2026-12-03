# parameters.py
# ============================================================================
# Capa 1 - Configuracion del modelo SIR-Filippov 3D (dataclasses inmutables).
#
#   f(1): S' = Delta - mu*S - alpha*S*I          (I < xi)
#         I' = alpha*S*I - (mu+theta)*I
#         R' = theta*I - mu*R
#   f(2): igual, pero I' lleva un termino de control extra  -kappa  (I > xi)
#
# Frontera de conmutacion: plano  H(S,I,R) = I - xi = 0.
#
# SINTAXIS: una dataclass es una clase cuyo __init__, __repr__ y __eq__ los
# genera Python a partir de las anotaciones "nombre: tipo = valor_por_defecto".
# ============================================================================

from dataclasses import dataclass  # Decorador que convierte una clase en dataclass


@dataclass(frozen=True)  # frozen=True: los atributos no se pueden modificar tras crear la instancia
class FilippovParams:
    # Delta: tasa de reclutamiento (entrada constante de suceptibles). float = numero decimal
    Delta: float = 0.6
    # mu: tasa de mortalidad natural; actua sobre S y sobre R
    mu: float = 0.2
    # alpha: tasa de transmision; el termino alpha*S*I es la ley de accion de masas
    alpha: float = 0.525
    # theta: tasa a la que los infectados pasan a removidos (alimenta a R)
    theta: float = 0.15
    # kappa: intensidad del control; solo se resta en I' cuando I > xi
    kappa: float = 0.1
    # xi: umbral de conmutacion; el plano I = xi separa las dos regiones
    xi: float = 0.3


@dataclass(frozen=True)
class DomainParams:
    # Caja [as_, bs] x [ai, bi] x [ar, br] en el espacio (S, I, R).
    # "as_" lleva guion bajo porque "as" es palabra reservada de Python.
    as_: float = 0.0   # limite inferior de S
    bs: float = 2.0    # limite superior de S
    ai: float = 0.0    # limite inferior de I
    bi: float = 1.2    # limite superior de I
    ar: float = 0.0    # limite inferior de R
    br: float = 1.5    # limite superior de R


@dataclass(frozen=True)
class SolverParams:
    tiempo_max: float = 50.0   # Tiempo maximo de integracion por segmento
    max_switches: int = 8      # Maximo de conmutaciones por trayectoria (evita bucles infinitos). int = entero
    max_step: float = 0.01     # Paso maximo de solve_ivp: paso chico => no se "salta" la frontera
    rtol: float = 1e-3         # Tolerancia relativa del integrador (1e-3 = 0.001, notacion cientifica)
    atol: float = 1e-6         # Tolerancia absoluta del integrador
    eps: float = 1e-6          # Empujon fuera del plano I = xi tras un cruce o sliding
    tol: float = 1e-8          # Tolerancia para detectar tangencias (hoy no se usa en el solver; se conserva por paridad con el 2D)
    n_sliding: int = 400       # Cantidad de puntos con que se muestrea el sliding (solucion analitica)

    # Paralelismo en simulate_many: "serial", "threads" o "processes"
    backend: str = "serial"        # str = cadena de texto
    # "int | None" (union de tipos, Python 3.10+): entero o None. None -> usar os.cpu_count()
    n_workers: int | None = None
