# Sistemas_Filippov_Python

Repositorio de códigos en Python para sistemas no suaves tipo Filippov aplicados a modelos epidemiológicos con control discontinuo:

| Modelo | Variables | Frontera de conmutación | Control |
|---|---|---|---|
| `Modelo_SI_2D` | Susceptibles `S`, Infectados `I` | recta `H = I − w = 0` | `−u` en `I'` cuando `I > w` |
| `Modelo_SI_3D` | Susceptibles `S`, Infectados `I`, Removidos `R` | plano `H = I − ξ = 0` | `−κ` en `I'` cuando `I > ξ` |

> **Manual técnico completo** (matemática paso a paso, arquitectura, código, resultados de ejecución y validación de los dos modelos): [`docs/Manual_Tecnico/MANUAL_TECNICO.md`](docs/Manual_Tecnico/MANUAL_TECNICO.md), también en [PDF](docs/Manual_Tecnico/MANUAL_TECNICO.pdf).

---

## 1. Tecnologías

| Tecnología | Uso |
|---|---|
| **Python 3.10+** (probado con 3.12) | Lenguaje. Se usan `dataclasses`, `enum` y anotaciones `int \| None` (requiere 3.10 o superior) |
| **NumPy** | Arreglos y operaciones vectorizadas (campos vectoriales, grillas, raíces) |
| **SciPy** (`scipy.integrate.solve_ivp`) | Integración de las EDO (Runge–Kutta adaptativo) con detección de eventos de cruce de frontera |
| **Matplotlib** (incluye `mpl_toolkits.mplot3d`) | Retratos de fase 2D y 3D |
| `multiprocessing` / `concurrent.futures` (biblioteca estándar) | Simulación en paralelo de varias condiciones iniciales con procesos: cada proceso tiene su propio GIL. El 2D usa `multiprocessing.Pool`; el 3D, `concurrent.futures` |

Método numérico: simulación *event-driven* de sistemas de Filippov (Piiroinen & Kuznetsov, 2008), con clasificación de la frontera mediante las **derivadas de Lie**.

---

## 2. Instalación

1. Instalar Python 3.10 o superior: <https://www.python.org/downloads/>
2. Clonar o descargar el repositorio y entrar a la carpeta:

   ```bash
   git clone <url-del-repositorio>
   cd Sistemas_Filippov_Python
   ```

3. (Recomendado) Crear y activar un entorno virtual:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Windows (cmd)
   .venv\Scripts\activate.bat
   # Linux / macOS
   source .venv/bin/activate
   ```

4. Instalar las librerías:

   ```bash
   pip install -r requirements.txt
   ```

   o directamente:

   ```bash
   pip install numpy scipy matplotlib
   ```

---

## 3. Cómo ejecutar cada código

Cada modelo se ejecuta **desde su propia carpeta**, porque los módulos se importan entre sí por nombre (`from solver import ...`).

### Modelo SI 2D

```bash
cd Modelo_SI_2D
python main.py        # versión modular (recomendada)
python SImodel.py     # versión original en un solo archivo (referencia)
python bench.py       # opcional: compara tiempos serial / procesos
```

Imprime en la terminal un reporte con los parámetros, los equilibrios, los puntos tangentes `T1`, `T2`, las regiones Σc/Σs/Σe, el pseudo-equilibrio y, para cada condición inicial, la bitácora de pasos: integraciones en `f(1)`/`f(2)`, cruces, deslizamientos y tangencias, con las derivadas de Lie `L1`, `L2`, el punto final y el motivo de fin. Después abre una ventana con el retrato de fase `S`–`I`: campos vectoriales, frontera `I = w`, puntos tangentes `T1`, `T2`, zona de deslizamiento, equilibrios y trayectorias.

### Modelo SI 3D

```bash
cd Modelo_SI_3D
python main.py        # retrato de fase 3D
python bench.py       # opcional: compara tiempos serial / hilos / procesos
```

`main.py` imprime en la terminal el mismo tipo de reporte que el 2D: la cuadrática de E12 con su discriminante y cuántos equilibrios tiene `f(2)`, el estado de cada equilibrio (real / virtual / no existe), las rectas tangentes `l1`, `l2`, el pseudo-equilibrio y la bitácora de pasos de cada condición inicial. Después abre el retrato de fase 3D con los ejes **X = S, Y = R, Z = I**, de modo que el plano de conmutación `I = ξ` queda horizontal.

### Cambiar parámetros o condiciones iniciales

- **Parámetros del modelo, dominio e integrador:** `parameters.py` de cada modelo (`FilippovParams`, `DomainParams`, `SolverParams`).
- **Condiciones iniciales:** la lista `initial_conditions` en `main.py`.
- **Paralelismo:** `SolverParams(backend=...)` en `main.py`.
  - 2D: `"serial"` o `"processes"`.
  - 3D: `"serial"`, `"threads"` o `"processes"`.
  - Con pocas condiciones iniciales conviene `"serial"`. `"processes"` compensa con decenas de condiciones iniciales o más, porque en Windows arrancar cada proceso cuesta unos 0.5 s.
  - Los hilos no aceleran: el integrador llama a funciones Python puras y el GIL las ejecuta una a la vez.

---

## 4. Arquitectura

Ambos modelos siguen la misma **arquitectura en capas**. Cada capa solo depende de las capas inferiores:

```
 Capa 8  main.py           Punto de entrada: configura, simula, grafica
 Capa 7  visualization.py  Retrato de fase (Matplotlib)
         report.py         Reporte en terminal (equilibrios y bitácora de pasos)
 Capa 6  solver.py         Motor event-driven (solve_ivp + eventos)
 Capa 5  sliding.py        Dinámica de deslizamiento sobre la frontera
 Capa 4  switching.py      Derivadas de Lie y clasificación de la frontera
 Capa 3  equilibrium.py    Equilibrios, puntos/rectas tangentes, pseudo-equilibrios
 Capa 2  dynamics.py       Campos vectoriales f(1), f(2) y campo deslizante
 Capa 1  parameters.py     Configuración (dataclasses inmutables)
```

Flujo de una simulación (`solver.py`):

1. Se elige el campo según la región: `f(1)` si `I < umbral`, `f(2)` si `I > umbral`.
2. Se integra con `solve_ivp` hasta el evento `I(t) = umbral`.
3. En el punto de contacto se calculan las derivadas de Lie `L1`, `L2` y se clasifica el punto.
4. **Cruce**: se continúa al otro lado. **Deslizamiento**: se integra sobre la frontera hasta un punto tangente. **Tangencia**: se registra y se sale por el lado del campo no tangente.
5. Se repite hasta salir del dominio, agotar `max_switches` o llegar a un pseudo-equilibrio.

### Derivadas de Lie (clasificación de la frontera Σ)

Con `∇H = (0, 1)` en 2D o `(0, 1, 0)` en 3D, sobre Σ:

```
L1 = L_{f(1)} H = <∇H, f(1)>        L2 = L_{f(2)} H = <∇H, f(2)>
```

| Condición | Región | `SwitchType` |
|---|---|---|
| `L1·L2 > 0` | Σc: cruce | `CROSSING` |
| `L1 > 0` y `L2 < 0` | Σs: deslizamiento (atractivo) | `SLIDING` |
| `L1 < 0` y `L2 > 0` | Σe: escape (repulsivo) | `ESCAPING` |
| `L1·L2 = 0` | tangencia | `TANGENCY` |

### Modelo_SI_2D

```
f(1):  S' = μ(1 − S) − (μ+θ)·R0·S·I              (I < w)
       I' = (μ+θ)·I·(R0·S − 1)
f(2):  igual, pero I' lleva −u                   (I > w)

L1 = (μ+θ)·w·(R0·S − 1),   L2 = L1 − u
```

| Archivo | Contenido |
|---|---|
| `parameters.py` | `R0, μ, θ, u, w`; dominio `[0,1]×[0,1]`; tolerancias del integrador |
| `dynamics.py` | `vector_field_1`, `vector_field_2`, `sliding_field_1d` |
| `equilibrium.py` | Equilibrios de `f(1)` y `f(2)`; puntos tangentes `T1`, `T2` |
| `switching.py` | `lie_derivatives`, `compute_switching_analysis` |
| `sliding.py` | Integración 1D sobre `I = w` hasta `T1` o `T2` (`solve_ivp` con eventos) |
| `solver.py` | `simulate`: bucle de conmutación; `simulate_many`: lote serial o en paralelo con `multiprocessing.Pool`; registra cada paso en `events` y el motivo de fin en `end_reason` |
| `visualization.py` | Retrato de fase 2D |
| `report.py` | Reporte en terminal |
| `main.py` | Punto de entrada |
| `bench.py` | Comparación de rendimiento serial / procesos (no forma parte de la arquitectura) |
| `SImodel.py` | Implementación original en un solo script (referencia) |
| `ARQUITECTURA_Modelo_SI.md` | Documentación detallada de la arquitectura |
| `docs/` | Artículo (LaTeX/PDF), flujograma y referencias |

### Modelo_SI_3D

```
f(1):  S' = Δ − μS − αSI                         (I < ξ)
       I' = αSI − (μ+θ)I
       R' = θI − μR
f(2):  igual, pero I' lleva −κ                   (I > ξ)

L1 = αSξ − (μ+θ)ξ,   L2 = L1 − κ
```

**Equilibrios:**

- **E11 (en f(1)):** `S = (μ+θ)/α`, `I = Δ/(μ+θ) − μ/α`, `R = θI/μ`.
- **E12 (en f(2)):** `S* = Δ/(μ+αI*)`, `R* = θI*/μ`, donde `I*` es raíz de

  ```
  α(μ+θ)·I² + (μ(μ+θ) + ακ − αΔ)·I + κμ = 0
  ```

  - Si `b² − 4ac < 0`, no hay equilibrios.
  - Si `b² − 4ac = 0`, hay uno.
  - Si `b² − 4ac > 0`, hay dos raíces del mismo signo, positivas cuando `α(Δ−κ) > μ(μ+θ)`.

  Un equilibrio es **real** si cae en la región de su propio campo y **virtual** en caso contrario.

| Archivo | Contenido |
|---|---|
| `parameters.py` | `Δ, μ, α, θ, κ, ξ`; caja `(S, I, R)`; integrador y `backend` de paralelismo |
| `dynamics.py` | `vector_field_1`, `vector_field_2`, `sliding_field_2d` (aceptan floats o arrays) |
| `equilibrium.py` | E11, E12 (cuadrática), rectas tangentes `l1`, `l2`, pseudo-equilibrio |
| `switching.py` | `lie_derivatives`, `compute_switching_analysis`, `classify_array` (vectorizado) |
| `sliding.py` | Deslizamiento sobre `I = ξ` con solución analítica cerrada (dinámica lineal en `S`, `R`) |
| `solver.py` | `simulate` y `simulate_many` (serial / hilos / procesos); registra cada paso en `events` y el motivo de fin en `end_reason` |
| `visualization.py` | Retrato de fase 3D (X = S, Y = R, Z = I): plano, banda de deslizamiento, rectas, equilibrios |
| `report.py` | Reporte en terminal |
| `main.py` | Punto de entrada |
| `bench.py` | Comparación de rendimiento entre backends (no forma parte de la arquitectura) |
| `docs/` | Notas del artículo (derivadas de Lie y equilibrios de `f(i)`) |

---

## 5. Referencias

- Filippov, A. F. (1988). *Differential Equations with Discontinuous Righthand Sides*. Kluwer.
- Piiroinen, P. T. & Kuznetsov, Y. A. (2008). An event-driven method to simulate Filippov systems with accurate computing of sliding motions. *ACM TOMS*, 34(3), Art. 13.
