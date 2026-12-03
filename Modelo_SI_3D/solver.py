# solver.py
# ============================================================================
# Capa 6 - Motor de simulacion event-driven (Piiroinen & Kuznetsov, 2008)
# para el sistema de Filippov 3D con frontera I = xi.
#
#   1. Elegir campo segun la region (I < xi -> f1, I > xi -> f2)
#   2. Integrar con solve_ivp hasta el evento I(t) = xi
#   3. Clasificar el punto con las derivadas de Lie L1, L2
#      (cruce Sigma_c / deslizamiento Sigma_s / escape Sigma_e / tangencia)
#   4. Cruce -> empujar al otro lado; deslizamiento -> sliding analitico
#      hasta l1 o l2; tangencia -> registrar y salir
#   5. Repetir hasta salir del dominio o agotar max_switches
#
# simulate_many() lanza varias condiciones iniciales, de forma serial o en
# paralelo (hilos o procesos) segun SolverParams.backend.
# ============================================================================

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # Pools de procesos/hilos
from dataclasses import dataclass, field  # field(default_factory=...) para listas por defecto

import numpy as np                      # Arrays
from scipy.integrate import solve_ivp   # Integrador de ODEs (Runge-Kutta adaptativo)

from dynamics import vector_field_1, vector_field_2  # Campos vectoriales
from equilibrium import compute_tangent_lines        # Rectas tangentes l1, l2
from parameters import DomainParams, FilippovParams, SolverParams  # Configuracion
from sliding import integrate_sliding                # Sliding analitico
from switching import SwitchType, compute_switching_analysis      # Clasificacion


@dataclass
class TrajectorySegment:
    s: np.ndarray       # Coordenadas S del tramo (array, no lista: sin conversion costosa)
    i: np.ndarray       # Coordenadas I del tramo
    r: np.ndarray       # Coordenadas R del tramo
    segment_type: str   # "sistema1", "sistema2" o "sliding"


@dataclass
class SimEvent:
    """Un paso de la simulacion (para el reporte en terminal)."""
    tipo: str                                          # "integracion f(1)", "cruce", ...
    punto: tuple[float, float, float]                  # (S, I, R) donde ocurre / inicio del tramo
    punto_fin: tuple[float, float, float] | None = None  # Fin del tramo
    duracion: float | None = None                      # Tiempo del tramo
    L1: float | None = None                            # Derivadas de Lie en el punto de Sigma
    L2: float | None = None
    nota: str = ""


# Nombre de cada clasificacion de la frontera para el reporte
_NOMBRE_FRONTERA = {
    SwitchType.CROSSING: "cruce (Sigma_c)",
    SwitchType.SLIDING: "llega a Sigma_s",
    SwitchType.ESCAPING: "escape (Sigma_e)",
    SwitchType.TANGENCY: "tangencia",
}


def _frontier_event(analysis, s, xi, r) -> SimEvent:
    return SimEvent(_NOMBRE_FRONTERA[analysis.switch_type], (float(s), xi, float(r)),
                    L1=analysis.L1, L2=analysis.L2)


def _sliding_event(s0, r0, slide, xi) -> SimEvent:
    if slide.reached_l1:
        nota = "sale por la recta tangente l1"
    elif slide.reached_l2:
        nota = "sale por la recta tangente l2"
    else:
        nota = "no alcanza l1 ni l2 (converge al pseudo-equilibrio)"
    return SimEvent("deslizamiento", (float(s0), xi, float(r0)),
                    (slide.s_fin, xi, slide.r_fin), duracion=float(slide.t_traj[-1]),
                    nota=nota)


@dataclass
class SimulationResult:
    # default_factory crea una lista NUEVA por instancia (un [] directo se compartiria entre todas)
    segments: list[TrajectorySegment] = field(default_factory=list)
    tangent_hits: list[tuple[float, float, float]] = field(default_factory=list)
    initial_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    final_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    num_switches: int = 0
    events: list[SimEvent] = field(default_factory=list)   # Bitacora de pasos
    end_reason: str = "se alcanzo max_switches"            # Motivo de fin


def _make_rhs(vf, fp):
    # Closure con floats: evita el overhead de arrays NumPy de 3 elementos
    # en cada llamada del integrador (lo que mas pesa en una trayectoria).
    # Una closure es una funcion interna que "recuerda" vf y fp del ambito externo.
    def rhs(t, V):
        # solve_ivp exige la firma (t, estado); V[0], V[1], V[2] = S, I, R
        return vf(V[0], V[1], V[2], fp)
    return rhs


def _exit_side(L1: float, L2: float, eps: float, xi: float) -> float:
    """Altura de reentrada tras tangencia: sigue el campo que no es tangente."""
    # Si L1 es el mas cercano a cero (f1 tangente), manda el signo de L2; y viceversa
    f = L2 if abs(L1) < abs(L2) else L1
    # Positivo -> sube (xi+eps); negativo -> baja (xi-eps)
    return xi + eps if f > 0 else xi - eps


def simulate(s0: float, i0: float, r0: float, fp: FilippovParams,
             dp: DomainParams, sp: SolverParams) -> SimulationResult:
    tangent = compute_tangent_lines(fp)                    # Se calcula una vez por trayectoria
    result = SimulationResult(initial_point=(s0, i0, r0))  # Resultado vacio con el punto inicial
    s_act, i_act, r_act = s0, i0, r0                       # Estado actual (desempaquetado multiple)

    # "_" : variable de bucle que no se usa; cada vuelta = una conmutacion
    for _ in range(sp.max_switches):

        # ---- PASO 1: region / caso exacto en la frontera ----
        if i_act < fp.xi:
            # Se guarda la FUNCION (sin llamarla) y el nombre del tipo de segmento
            vf, seg_type = vector_field_1, "sistema1"
        elif i_act > fp.xi:
            vf, seg_type = vector_field_2, "sistema2"
        else:
            # Exactamente sobre el plano: se clasifica el punto
            analysis = compute_switching_analysis(s_act, r_act, fp)
            result.events.append(_frontier_event(analysis, s_act, fp.xi, r_act))
            if analysis.switch_type == SwitchType.SLIDING:
                slide = integrate_sliding(s_act, r_act, tangent, fp, sp)
                result.events.append(_sliding_event(s_act, r_act, slide, fp.xi))
                # np.full_like crea un array del mismo tamano relleno con xi (I constante)
                result.segments.append(TrajectorySegment(
                    slide.s_traj, np.full_like(slide.s_traj, fp.xi),
                    slide.r_traj, "sliding"))
                s_act, r_act = slide.s_fin, slide.r_fin
                # Salida: por l1 f1 baja (I<xi); por l2 f2 sube (I>xi)
                i_act = fp.xi + sp.eps if slide.reached_l2 else fp.xi - sp.eps
                if not (slide.reached_l1 or slide.reached_l2):
                    result.end_reason = "queda en el pseudo-equilibrio (sliding)"
                    break   # atrapado en el pseudo-equilibrio: no hay mas que simular
            elif analysis.switch_type == SwitchType.TANGENCY:
                result.tangent_hits.append((s_act, fp.xi, r_act))  # Se registra la tangencia
                i_act = _exit_side(analysis.L1, analysis.L2, sp.eps, fp.xi)
            elif analysis.switch_type == SwitchType.ESCAPING:
                # Sigma_e: ambos campos se alejan del plano (solucion no unica);
                # por convencion se sigue f2 hacia arriba (L2 > 0)
                i_act = fp.xi + sp.eps
            else:
                # Cruce (Sigma_c): se empuja hacia donde apunta f1 (L1 y L2 mismo signo)
                i_act = fp.xi + sp.eps if analysis.L1 > 0 else fp.xi - sp.eps
            continue   # Salta al siguiente ciclo: ya no estamos sobre el plano

        # ---- PASO 2: evento de cruce de frontera ----
        # solve_ivp detecta ceros de esta funcion; xi=fp.xi fija el valor al definirla
        def crossing(t, V, xi=fp.xi):
            return V[1] - xi            # Se anula cuando I == xi
        crossing.terminal = True        # Atributo de funcion: detener la integracion al ocurrir
        # +1: solo cruces de abajo hacia arriba; -1: de arriba hacia abajo
        crossing.direction = 1 if i_act < fp.xi else -1

        # ---- PASO 3: integrar ----
        sol = solve_ivp(_make_rhs(vf, fp), [0, sp.tiempo_max],   # (funcion, intervalo de tiempo)
                        [s_act, i_act, r_act], events=crossing,  # (estado inicial, evento)
                        max_step=sp.max_step, rtol=sp.rtol, atol=sp.atol)
        # sol.status < 0: fallo; sol.y.shape[1]: numero de puntos guardados (sol.y es 3 x n)
        if sol.status < 0 or sol.y.shape[1] <= 1:
            result.end_reason = "integracion fallida o sin avance"
            break

        # ---- PASO 4: guardar segmento (arrays NumPy, sin .tolist()) ----
        # sol.y[k] es la fila k: la serie temporal de S (k=0), I (1) o R (2)
        result.segments.append(TrajectorySegment(sol.y[0], sol.y[1], sol.y[2], seg_type))
        result.events.append(SimEvent(
            "integracion f(1)" if seg_type == "sistema1" else "integracion f(2)",
            (float(s_act), float(i_act), float(r_act)),
            (float(sol.y[0, -1]), float(sol.y[1, -1]), float(sol.y[2, -1])),
            duracion=float(sol.t[-1])))

        # t_events[0] = tiempos en que se disparo el evento; vacio => no hubo cruce
        if sol.t_events[0].size == 0:
            campo = "f(1)" if seg_type == "sistema1" else "f(2)"
            result.end_reason = f"sin mas cruces: permanece en {campo} hasta t_max"
            break   # sin cruce: la trayectoria se queda en su region

        # ---- PASO 5: punto de cruce y clasificacion ----
        # sol.y[k, -1] = ultimo punto de la fila k = estado en el cruce
        s_act, i_act, r_act = sol.y[0, -1], sol.y[1, -1], sol.y[2, -1]
        analysis = compute_switching_analysis(s_act, r_act, fp)
        result.events.append(_frontier_event(analysis, s_act, fp.xi, r_act))

        if analysis.switch_type == SwitchType.CROSSING:
            # Venia de abajo -> sube; venia de arriba -> baja
            i_act = fp.xi + sp.eps if seg_type == "sistema1" else fp.xi - sp.eps
        elif analysis.switch_type == SwitchType.SLIDING:
            slide = integrate_sliding(s_act, r_act, tangent, fp, sp)
            result.events.append(_sliding_event(s_act, r_act, slide, fp.xi))
            result.segments.append(TrajectorySegment(
                slide.s_traj, np.full_like(slide.s_traj, fp.xi),
                slide.r_traj, "sliding"))
            s_act, r_act = slide.s_fin, slide.r_fin
            i_act = fp.xi + sp.eps if slide.reached_l2 else fp.xi - sp.eps
            if not (slide.reached_l1 or slide.reached_l2):
                result.num_switches += 1
                result.end_reason = "queda en el pseudo-equilibrio (sliding)"
                break   # atrapado en el pseudo-equilibrio
        elif analysis.switch_type == SwitchType.ESCAPING:
            # Inalcanzable desde una region (ambos campos se alejan de Sigma_e);
            # se mantiene por completitud: sigue f2 hacia arriba
            i_act = fp.xi + sp.eps
        else:
            result.tangent_hits.append((s_act, fp.xi, r_act))
            i_act = _exit_side(analysis.L1, analysis.L2, sp.eps, fp.xi)

        result.num_switches += 1

        # ---- PASO 6: limites del dominio ----
        # a <= x <= b encadenado: True si el punto sigue dentro de la caja
        if not (dp.as_ <= s_act <= dp.bs and dp.ai <= i_act <= dp.bi
                and dp.ar <= r_act <= dp.br):
            result.end_reason = "sale del dominio"
            break

    if result.segments:   # el ultimo segmento integrado manda sobre el empujon eps
        last = result.segments[-1]
        s_act, i_act, r_act = last.s[-1], last.i[-1], last.r[-1]
    result.final_point = (float(s_act), float(i_act), float(r_act))
    return result


# ----------------------------------------------------------------------------
# Simulacion por lotes (serial / hilos / procesos)
# ----------------------------------------------------------------------------
def _simulate_task(args) -> SimulationResult:
    # Funcion de nivel superior: necesaria para que ProcessPoolExecutor
    # pueda serializarla (pickle) en Windows (start method "spawn").
    # *args desempaqueta la tupla como argumentos posicionales de simulate()
    return simulate(*args)


def simulate_many(initial_conditions, fp: FilippovParams, dp: DomainParams,
                  sp: SolverParams) -> list[SimulationResult]:
    # Una tupla de argumentos por condicion inicial (lista por comprension)
    tasks = [(s0, i0, r0, fp, dp, sp) for s0, i0, r0 in initial_conditions]
    if sp.backend == "serial" or len(tasks) <= 1:
        return [_simulate_task(t) for t in tasks]
    # Diccionario que traduce el nombre del backend a la clase de pool
    pool = {"threads": ThreadPoolExecutor, "processes": ProcessPoolExecutor}[sp.backend]
    # "with" cierra el pool al terminar; ex.map reparte las tareas y conserva el orden
    with pool(max_workers=sp.n_workers) as ex:
        return list(ex.map(_simulate_task, tasks))
