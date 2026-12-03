# dynamics.py
# ============================================================================
# Capa 2 - Campos vectoriales del modelo. Solo usan operaciones aritmeticas,
# por lo que funcionan igual con floats (integrador) y con arrays de NumPy
# (grillas de visualizacion, lotes de puntos) sin cambiar el codigo.
# Eso es "vectorizar": NumPy aplica +,-,* elemento a elemento sobre todo el
# array en codigo C, sin bucle Python.
# ============================================================================

from parameters import FilippovParams  # Dataclass con los parametros (solo se usa como tipo y para leer atributos)


def vector_field_1(s, i, r, p: FilippovParams):
    """f(1): region I < xi (sin control). Devuelve (dS, dI, dR)."""
    # dS/dt = Delta - mu*S - alpha*S*I : reclutamiento - muerte natural - nuevas infecciones
    ds = p.Delta - p.mu * s - p.alpha * s * i
    # dI/dt = alpha*S*I - (mu+theta)*I : nuevas infecciones - salida de infectados
    di = p.alpha * s * i - (p.mu + p.theta) * i
    # dR/dt = theta*I - mu*R : entran los removidos desde I - muerte natural
    dr = p.theta * i - p.mu * r
    return ds, di, dr  # Devuelve una tupla de 3 elementos (con arrays, una tupla de 3 arrays)


def vector_field_2(s, i, r, p: FilippovParams):
    """f(2): region I > xi (con control kappa en la ecuacion de I)."""
    # dS/dt: IDENTICA a f(1); el control no actua sobre S
    ds = p.Delta - p.mu * s - p.alpha * s * i
    # dI/dt: igual que f(1) pero restando el control kappa
    di = p.alpha * s * i - (p.mu + p.theta) * i - p.kappa
    # dR/dt: IDENTICA a f(1)
    dr = p.theta * i - p.mu * r
    return ds, di, dr


def sliding_field_2d(s, r, p: FilippovParams):
    """Dinamica reducida sobre el plano I = xi (sliding).
    S' y R' son identicas en f(1) y f(2) y ademas desacopladas (lineales):
        S' = Delta - (mu + alpha*xi)*S
        R' = theta*xi - mu*R
    """
    # Se sustituye I = xi en dS/dt: -mu*S - alpha*S*xi = -(mu + alpha*xi)*S
    ds = p.Delta - (p.mu + p.alpha * p.xi) * s
    # Se sustituye I = xi en dR/dt
    dr = p.theta * p.xi - p.mu * r
    return ds, dr  # Solo 2 componentes: I es constante sobre el plano
