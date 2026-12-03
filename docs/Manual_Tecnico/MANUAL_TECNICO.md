# Manual técnico: simulación de sistemas de Filippov

**Modelo SI 2D y modelo SIR 3D con control discontinuo**

Repositorio `Sistemas_Filippov_Python` · Diciembre de 2026

---

## Contenido

1. [Cómo leer este manual](#1-cómo-leer-este-manual)
2. [Fundamentos matemáticos (paso a paso)](#2-fundamentos-matemáticos-paso-a-paso)
3. [Modelo SI 2D](#3-modelo-si-2d)
4. [Modelo SIR 3D](#4-modelo-sir-3d)
5. [Tecnologías y por qué se usan](#5-tecnologías-y-por-qué-se-usan)
6. [Arquitectura del software](#6-arquitectura-del-software)
7. [Lógica del simulador (algoritmo event-driven)](#7-lógica-del-simulador-algoritmo-event-driven)
8. [Recorrido por el código](#8-recorrido-por-el-código)
9. [Paralelismo y GIL](#9-paralelismo-y-gil)
10. [Instalación y ejecución](#10-instalación-y-ejecución)
11. [Resultados de la ejecución](#11-resultados-de-la-ejecución)
12. [Validación realizada](#12-validación-realizada)
13. [Cómo modificar o extender el código](#13-cómo-modificar-o-extender-el-código)
14. [Limitaciones conocidas y trabajo futuro](#14-limitaciones-conocidas-y-trabajo-futuro)
15. [Referencias](#15-referencias)

---

## 1. Cómo leer este manual

Este documento explica **qué modela el código, cuál es la matemática detrás, cómo está construido el software y por qué se tomó cada decisión**, de modo que otra persona pueda revisarlo, reproducir los resultados y modificarlo.

| Si usted quiere... | Lea |
|---|---|
| Entender el problema matemático | Secciones 2, 3 y 4 |
| Ejecutar el código | Sección 10 |
| Revisar o modificar el código | Secciones 6, 7 y 8 |
| Ver qué produce el código | Sección 11 |
| Saber qué tan confiable es | Secciones 12 y 14 |

**Estructura del repositorio:**

```text
Sistemas_Filippov_Python/
|-- README.md                  Instalacion y ejecucion (resumen)
|-- requirements.txt           Librerias: numpy, scipy, matplotlib
|-- docs/Manual_Tecnico/       ESTE manual
|   |-- MANUAL_TECNICO.md      Manual (Markdown)
|   |-- MANUAL_TECNICO.pdf     Manual (PDF, misma informacion)
|   |-- generar_figuras.py     Regenera las figuras y salidas del manual
|   |-- generar_pdf.py         Convierte este Markdown en PDF (Pandoc + LaTeX)
|   |-- img/                   Figuras
|   `-- salidas/               Salidas de terminal de la ejecucion
|-- Modelo_SI_2D/              Modelo SI en el plano (S, I)
`-- Modelo_SI_3D/              Modelo SIR en el espacio (S, I, R)
```

**Convenciones.** Las variables del modelo son $S$ (susceptibles), $I$ (infectados) y $R$ (removidos). En el código del modelo 2D, $S$ e $I$ se llaman `x` e `y`. El umbral de conmutación se llama $w$ en el 2D y $\xi$ (`xi`) en el 3D; la intensidad del control se llama $u$ en el 2D y $\kappa$ (`kappa`) en el 3D.

---

## 2. Fundamentos matemáticos (paso a paso)

Esta sección presenta la teoría común a los dos modelos. Las secciones 3 y 4 la aplican a cada uno.

### 2.1 ¿Qué es un sistema de Filippov?

Un sistema de Filippov es una ecuación diferencial cuyo lado derecho **cambia de forma de manera discontinua** al cruzar una superficie. El espacio de estados se divide en dos regiones, $\Omega_1$ y $\Omega_2$, separadas por una superficie $\Sigma$:

$$
\dot{x} =
\begin{cases}
f^{(1)}(x), & x \in \Omega_1,\\[2pt]
f^{(2)}(x), & x \in \Omega_2.
\end{cases}
$$

La superficie se describe con una función escalar $H$:

$$
\Sigma = \{x : H(x) = 0\},\qquad \Omega_1 = \{H < 0\},\qquad \Omega_2 = \{H > 0\}.
$$

**Interpretación epidemiológica.** En los dos modelos, $H = I - \text{umbral}$. Mientras los infectados están por debajo del umbral rige $f^{(1)}$ (sin control). Cuando lo superan rige $f^{(2)}$, que es igual a $f^{(1)}$ salvo un término de control que resta infectados (tratamiento, aislamiento, etc.). Es una política de control "por umbral": solo se interviene cuando la epidemia supera cierto nivel.

**¿Por qué no basta con un integrador normal?** Porque en $\Sigma$ el campo no está definido de forma única. Pueden pasar tres cosas: que la trayectoria **cruce** la superficie, que quede **atrapada deslizándose** sobre ella o que la **toque tangencialmente**. Un integrador estándar no distingue estos casos: oscila numéricamente alrededor de $\Sigma$ o se la salta. Por eso el código detecta la llegada a $\Sigma$ y decide qué hacer usando las **derivadas de Lie**.

### 2.2 Gradiente de la superficie

En ambos modelos la superficie es un umbral sobre $I$:

| Modelo | $H$ | $\nabla H$ | $\Sigma$ |
|---|---|---|---|
| 2D | $H(S,I) = I - w$ | $(0,\ 1)$ | recta horizontal $I = w$ |
| 3D | $H(S,I,R) = I - \xi$ | $(0,\ 1,\ 0)$ | plano $I = \xi$ |

El gradiente $\nabla H$ es un vector **perpendicular** a $\Sigma$ que apunta hacia $\Omega_2$ (hacia donde $I$ crece).

### 2.3 Derivadas de Lie

Sobre $\Sigma$ se definen las **derivadas de Lie** de $H$ a lo largo de cada campo:

$$
L_1 = \mathcal{L}_{f^{(1)}} H(x) = \langle \nabla H,\ f^{(1)}(x)\rangle,
\qquad
L_2 = \mathcal{L}_{f^{(2)}} H(x) = \langle \nabla H,\ f^{(2)}(x)\rangle .
$$

**Qué significan.** $L_i$ es la velocidad con la que cambia $H$ si el sistema siguiera el campo $f^{(i)}$. Geométricamente es la **componente de $f^{(i)}$ perpendicular a $\Sigma$**:

- $L_i > 0$: el campo $f^{(i)}$ apunta hacia $\Omega_2$ (hacia arriba, $I$ crece).
- $L_i < 0$: el campo $f^{(i)}$ apunta hacia $\Omega_1$ (hacia abajo, $I$ decrece).
- $L_i = 0$: el campo $f^{(i)}$ es **tangente** a $\Sigma$.

Como $\nabla H$ solo tiene componente en $I$, el producto escalar se reduce a la ecuación de $I$ evaluada sobre la frontera:

$$
L_i = \dot I^{(i)}\big|_{I = \text{umbral}} .
$$

### 2.4 Clasificación de los puntos de la frontera

Con los signos de $L_1$ y $L_2$ se clasifica cada punto de $\Sigma$:

| Condición | Región | Qué pasa | En el código |
|---|---|---|---|
| $L_1 \cdot L_2 > 0$ | $\Sigma_c$: **cruce** | los dos campos apuntan al mismo lado; la trayectoria atraviesa $\Sigma$ | `SwitchType.CROSSING` |
| $L_1 > 0$ y $L_2 < 0$ | $\Sigma_s$: **deslizamiento** (atractivo) | $f^{(1)}$ empuja hacia arriba y $f^{(2)}$ hacia abajo; la trayectoria queda atrapada en $\Sigma$ | `SwitchType.SLIDING` |
| $L_1 < 0$ y $L_2 > 0$ | $\Sigma_e$: **escape** (repulsivo) | los dos campos se alejan de $\Sigma$; la solución no es única | `SwitchType.ESCAPING` |
| $L_1 \cdot L_2 = 0$ | **tangencia** | algún campo es tangente; es el borde entre regiones | `SwitchType.TANGENCY` |

```text
   Sigma_c (cruce)        Sigma_s (deslizamiento)     Sigma_e (escape)
                                    |                       ^
        ^     ^                     v   f(2)                |   f(2)
   -----|-----|------        ---------------------     ---------------------
        |     |                     ^   f(1)                |   f(1)
      f(1)  f(2)                    |                       v
```

**Observación importante para estos modelos.** En los dos modelos el control solo resta una constante en la ecuación de $I$, así que

$$
L_2 = L_1 - (\text{control}) \quad\Longrightarrow\quad L_2 < L_1 \ \text{ siempre que el control sea positivo}.
$$

Por eso **$\Sigma_e$ es vacía** (nunca puede ocurrir $L_1 < 0 < L_2$). El código la clasifica igual para seguir siendo válido si alguien cambia el modelo.

### 2.5 Dinámica de deslizamiento (método convexo de Filippov)

En $\Sigma_s$ la trayectoria no puede seguir ni $f^{(1)}$ ni $f^{(2)}$, porque los dos la devuelven a la frontera. Filippov define el movimiento sobre $\Sigma$ como una **combinación convexa** de los dos campos:

$$
f_s = \lambda\, f^{(1)} + (1-\lambda)\, f^{(2)},\qquad \lambda \in [0,1],
$$

y elige $\lambda$ para que $f_s$ sea tangente a $\Sigma$, es decir $\langle \nabla H, f_s\rangle = 0$:

$$
\lambda L_1 + (1-\lambda) L_2 = 0
\quad\Longrightarrow\quad
\lambda = \frac{L_2}{L_2 - L_1},
\qquad
f_s = \frac{L_2 f^{(1)} - L_1 f^{(2)}}{L_2 - L_1}.
$$

En $\Sigma_s$ se tiene $L_1 > 0 > L_2$, así que $\lambda \in (0,1)$ y la combinación es válida.

**Simplificación en estos modelos.** Como $f^{(1)}$ y $f^{(2)}$ solo difieren en la componente $I$, las demás componentes de $f_s$ son **idénticas** a las de $f^{(1)}$, y la componente $I$ es cero. Paso a paso, en el 3D con $f^{(2)} = f^{(1)} - \kappa\, e_I$:

$$
f_s = \lambda f^{(1)} + (1-\lambda)\big(f^{(1)} - \kappa e_I\big) = f^{(1)} - (1-\lambda)\kappa\, e_I .
$$

Como $L_2 - L_1 = -\kappa$, se obtiene $1 - \lambda = L_1/\kappa$, y la componente $I$ queda $L_1 - L_1 = 0$. Conclusión: **sobre $\Sigma$ basta con integrar las ecuaciones de $S$ (y $R$) con $I$ fijo en el umbral.** El código usa exactamente esto (`sliding_field_1d` en el 2D y `sliding_field_2d` en el 3D).

El deslizamiento termina cuando la trayectoria llega a un **punto de tangencia** ($L_1 = 0$ o $L_2 = 0$): ahí deja de estar en $\Sigma_s$ y sale hacia la región del campo que no es tangente.

### 2.6 Equilibrios reales, virtuales y pseudo-equilibrios

- **Equilibrio de $f^{(i)}$:** punto donde $f^{(i)}(x) = 0$.
- **Real:** si está dentro de la región donde rige su campo ($\Omega_1$ para $f^{(1)}$, $\Omega_2$ para $f^{(2)}$). Es un equilibrio del sistema completo.
- **Virtual:** si está en la otra región. Ahí rige el otro campo, así que **no** es un equilibrio del sistema, aunque sí influye en la dirección de las trayectorias.
- **Pseudo-equilibrio:** punto de $\Sigma_s$ donde la dinámica deslizante se anula ($f_s = 0$). Si cae dentro de $\Sigma_s$ es real; si cae fuera, es virtual y la trayectoria desliza hasta un punto de tangencia y sale.

---

## 3. Modelo SI 2D

Carpeta `Modelo_SI_2D/`. Modelo SI normalizado (la población total se mide como fracción).

### 3.1 Ecuaciones y parámetros

$$
f^{(1)}:\
\begin{cases}
\dot S = \mu(1-S) - (\mu+\theta) R_0 S I\\
\dot I = (\mu+\theta) I (R_0 S - 1)
\end{cases}
\quad (I < w)
\qquad\qquad
f^{(2)}:\
\begin{cases}
\dot S = \mu(1-S) - (\mu+\theta) R_0 S I\\
\dot I = (\mu+\theta) I (R_0 S - 1) - u
\end{cases}
\quad (I > w)
$$

| Parámetro | Código | Valor | Significado |
|---|---|---|---|
| $R_0$ | `R0` | 1.5 | Número básico de reproducción |
| $\mu$ | `mu` | 0.2 | Tasa de natalidad/mortalidad natural |
| $\theta$ | `theta` | 0.15 | Mortalidad adicional por la enfermedad |
| $u$ | `u` | 0.1 | Intensidad del control (activo solo si $I > w$) |
| $w$ | `w` | 0.3 | Umbral de conmutación |

**Lectura de cada término:**

- $\mu(1-S)$: reclutamiento de susceptibles por nacimientos menos sus muertes naturales.
- $(\mu+\theta) R_0 S I$: nuevos contagios (ley de acción de masas). En este modelo la tasa de transmisión se escribe como $\beta = (\mu+\theta) R_0$.
- $(\mu+\theta) I (R_0 S - 1)$: los infectados crecen si $R_0 S > 1$ y decrecen si $R_0 S < 1$.
- $-u$: el control retira infectados a tasa constante cuando $I > w$.

**Región factible.** Como el modelo está normalizado, solo tiene sentido biológico la región $S \ge 0$, $I \ge 0$, $S + I \le 1$. En el retrato de fase es el triángulo bajo la recta diagonal negra.

### 3.2 Derivadas de Lie y puntos de tangencia

Con $H = I - w$ y $\nabla H = (0,1)$, se evalúa $\dot I$ en $I = w$:

$$
L_1(S) = (\mu+\theta)\, w\, (R_0 S - 1),
\qquad
L_2(S) = L_1(S) - u .
$$

**Puntos de tangencia** (donde cada derivada se anula):

$$
L_1 = 0 \iff S = \frac{1}{R_0}
\quad\Rightarrow\quad T_1 = \Big(\tfrac{1}{R_0},\ w\Big),
$$

$$
L_2 = 0 \iff (\mu+\theta) w (R_0 S - 1) = u \iff S = \frac{1}{R_0}\Big(1 + \frac{u}{(\mu+\theta) w}\Big)
\quad\Rightarrow\quad T_2 = (S_{T_2},\ w).
$$

Como $L_1$ es creciente en $S$ y $L_2 = L_1 - u$:

- $S < S_{T_1}$: $L_1 < 0$ y $L_2 < 0$. Es $\Sigma_c$; las trayectorias **bajan** a través de $\Sigma$.
- $S_{T_1} < S < S_{T_2}$: $L_1 > 0 > L_2$. Es $\Sigma_s$, **deslizamiento**.
- $S > S_{T_2}$: $L_1 > 0$ y $L_2 > 0$. Es $\Sigma_c$; las trayectorias **suben**.

![Derivadas de Lie del modelo 2D sobre la frontera $I = w$. La banda sombreada es la región de deslizamiento entre T1 y T2.](img/2d_derivadas_lie.png)

### 3.3 Dinámica deslizante y pseudo-equilibrio

Por la sección 2.5, sobre $I = w$ solo se integra la ecuación de $S$:

$$
\dot S = \mu(1-S) - (\mu+\theta) R_0\, w\, S .
$$

Es una ecuación lineal con punto fijo

$$
S_{pe} = \frac{\mu}{\mu + (\mu+\theta) R_0 w}.
$$

El pseudo-equilibrio $(S_{pe}, w)$ es **real** si $S_{T_1} \le S_{pe} \le S_{T_2}$. Si no lo es, $S$ se mueve monótonamente hacia $S_{pe}$ y la trayectoria sale de $\Sigma$ por el punto de tangencia que encuentre primero.

### 3.4 Equilibrios

**Equilibrio de $f^{(1)}$.** De $\dot I = 0$ con $I \ne 0$ se obtiene $R_0 S - 1 = 0$, es decir $S = 1/R_0$. Sustituyendo en $\dot S = 0$:

$$
\mu\Big(1 - \tfrac{1}{R_0}\Big) = (\mu+\theta) I
\quad\Rightarrow\quad
E_1 = \Big(\frac{1}{R_0},\ \frac{\mu (R_0 - 1)}{(\mu+\theta) R_0}\Big).
$$

**Equilibrios de $f^{(2)}$.**

- *Paso 1.* Sumando $\dot S = 0$ y $\dot I = 0$ se cancelan los términos de contagio: $\mu(1-S) - (\mu+\theta) I - u = 0$, de donde
  $$I = \frac{\mu(1-S) - u}{\mu+\theta}.$$
- *Paso 2.* Se sustituye en $\dot S = 0$: $\mu(1-S) - R_0 S\,\big(\mu(1-S) - u\big) = 0$.
- *Paso 3.* Se expande y ordena:
  $$\mu R_0\, S^2 - (\mu + \mu R_0 - u R_0)\, S + \mu = 0 .$$
- *Paso 4.* Con $a = \mu R_0$, $b = -(\mu + \mu R_0 - u R_0)$ y $c = \mu$, si el discriminante $b^2 - 4ac \ge 0$ hay dos raíces $S^*$ y cada una da su $I^*$ por el paso 1. Si es negativo, $f^{(2)}$ no tiene equilibrios.

### 3.5 Valores con los parámetros por defecto

| Elemento | Fórmula | Valor | Estado |
|---|---|---|---|
| $E_1$ | $\big(1/R_0,\ \mu(R_0-1)/((\mu+\theta)R_0)\big)$ | $(0.6667,\ 0.1905)$ | **real** ($0.1905 < w$) |
| Discriminante de $f^{(2)}$ | $b^2 - 4ac$ | $-0.1175$ | $f^{(2)}$ **sin equilibrios** |
| $T_1$ | $(1/R_0,\ w)$ | $(0.6667,\ 0.3)$ | |
| $T_2$ | ver 3.2 | $(1.3016,\ 0.3)$ | fuera de la región factible ($S > 1$) |
| $\Sigma_s$ | $S_{T_1} < S < S_{T_2}$ | $S \in (0.6667,\ 1.3016)$ | |
| Pseudo-equilibrio | $S_{pe}$ | $(0.5594,\ 0.3)$ | **virtual** ($S_{pe} < S_{T_1}$) |

Como el pseudo-equilibrio queda a la izquierda de $T_1$, toda trayectoria que entra en $\Sigma_s$ desliza hacia la izquierda, sale por $T_1$ hacia la región de $f^{(1)}$ y termina en $E_1$.

---

## 4. Modelo SIR 3D

Carpeta `Modelo_SI_3D/`. Modelo con tres compartimentos: susceptibles, infectados y removidos.

### 4.1 Ecuaciones y parámetros

$$
f^{(1)}:\
\begin{cases}
\dot S = \Delta - \mu S - \alpha S I\\
\dot I = \alpha S I - (\mu+\theta) I\\
\dot R = \theta I - \mu R
\end{cases}
\quad (I < \xi)
\qquad\qquad
f^{(2)}:\
\begin{cases}
\dot S = \Delta - \mu S - \alpha S I\\
\dot I = \alpha S I - (\mu+\theta) I - \kappa\\
\dot R = \theta I - \mu R
\end{cases}
\quad (I > \xi)
$$

| Parámetro | Código | Valor | Significado |
|---|---|---|---|
| $\Delta$ | `Delta` | 0.6 | Reclutamiento constante de susceptibles |
| $\mu$ | `mu` | 0.2 | Mortalidad natural (en $S$ y $R$) |
| $\alpha$ | `alpha` | 0.525 | Tasa de transmisión |
| $\theta$ | `theta` | 0.15 | Paso de infectados a removidos |
| $\kappa$ | `kappa` | 0.1 | Intensidad del control (si $I > \xi$) |
| $\xi$ | `xi` | 0.3 | Umbral de conmutación |

**Relación con el modelo 2D.** Con estos valores $\alpha = (\mu+\theta) R_0 = 0.35 \times 1.5 = 0.525$, así que la tasa de contagio coincide con la del 2D. Por eso las rectas tangentes del 3D están en los mismos valores de $S$ que los puntos $T_1$, $T_2$ del 2D. La diferencia es que el 3D no está normalizado ($\Delta = 0.6 \neq \mu$) y tiene el compartimento $R$.

**La ecuación de $R$ no influye en las demás.** $R$ no aparece en $\dot S$ ni en $\dot I$, así que la dinámica de $(S, I)$ no depende de $R$. A su vez, $R$ simplemente sigue a $I$: en equilibrio, $R = \theta I / \mu$.

### 4.2 Derivadas de Lie y rectas tangentes

Con $H = I - \xi$ y $\nabla H = (0, 1, 0)$:

$$
L_1 = \alpha S \xi - (\mu+\theta)\xi,
\qquad
L_2 = \alpha S \xi - (\mu+\theta)\xi - \kappa = L_1 - \kappa .
$$

Las dos dependen **solo de $S$** (no de $R$), así que los conjuntos donde se anulan son **rectas** sobre el plano $\Sigma$, paralelas al eje $R$:

$$
l_1:\ L_1 = 0 \iff S = \frac{\mu+\theta}{\alpha},
\qquad
l_2:\ L_2 = 0 \iff S = \frac{(\mu+\theta)\xi + \kappa}{\alpha \xi}.
$$

La franja del plano entre $l_1$ y $l_2$ es $\Sigma_s$ (deslizamiento). A la izquierda de $l_1$ las trayectorias cruzan hacia abajo y a la derecha de $l_2$ cruzan hacia arriba.

![Derivadas de Lie del modelo 3D sobre el plano $I = \xi$. Al depender solo de S, la región de deslizamiento es una franja del plano entre las rectas l1 y l2.](img/3d_derivadas_lie.png)

### 4.3 Dinámica deslizante (solución cerrada)

Sobre $I = \xi$, por la sección 2.5:

$$
\dot S = \Delta - (\mu + \alpha\xi) S,
\qquad
\dot R = \theta\xi - \mu R .
$$

Son dos ecuaciones **lineales y desacopladas**, con solución exacta:

$$
S(t) = S^* + (S_0 - S^*)\, e^{-(\mu+\alpha\xi)t},\quad S^* = \frac{\Delta}{\mu + \alpha\xi};
\qquad
R(t) = R^* + (R_0 - R^*)\, e^{-\mu t},\quad R^* = \frac{\theta\xi}{\mu}.
$$

**Tiempo de salida.** La trayectoria sale de $\Sigma_s$ cuando $S(t)$ llega a la recta de salida $S_{\text{salida}}$ ($l_1$ o $l_2$). Despejando:

$$
S_{\text{salida}} - S^* = (S_0 - S^*)\, e^{-k t}
\quad\Rightarrow\quad
t_{\text{salida}} = \frac{1}{k}\ln\!\left(\frac{S_0 - S^*}{S_{\text{salida}} - S^*}\right),\qquad k = \mu + \alpha\xi .
$$

Solo existe si el cociente es mayor que 1, es decir, si la recta de salida está entre $S_0$ y $S^*$. El código prueba $l_1$ y $l_2$ y toma la salida más temprana. Por eso **el 3D no necesita integrar numéricamente el deslizamiento** (ver 8.4).

**Pseudo-equilibrio.** $S^*$ define la recta $l_3$ ($S = S^*$ sobre $\Sigma$). El único punto de $l_3$ con $\dot R = 0$ es

$$
P_{pe} = \Big(\frac{\Delta}{\mu + \alpha\xi},\ \xi,\ \frac{\theta\xi}{\mu}\Big),
$$

que es real si $S^* \in [S_{l_1},\ S_{l_2}]$.

### 4.4 Equilibrio de $f^{(1)}$: $E_{11}$

- *Paso 1.* $\dot I = I\,(\alpha S - (\mu+\theta)) = 0$. Con $I \neq 0$ se obtiene $S = (\mu+\theta)/\alpha$.
- *Paso 2.* De $\dot S = 0$: $I = \dfrac{\Delta - \mu S}{\alpha S} = \dfrac{\Delta}{\mu+\theta} - \dfrac{\mu}{\alpha}$.
- *Paso 3.* De $\dot R = 0$: $R = \theta I/\mu$.

$$
E_{11} = \left(\frac{\mu+\theta}{\alpha},\ \frac{\Delta}{\mu+\theta} - \frac{\mu}{\alpha},\ \frac{\theta}{\mu}\Big(\frac{\Delta}{\mu+\theta} - \frac{\mu}{\alpha}\Big)\right).
$$

(Con $I = 0$ se obtiene el equilibrio libre de enfermedad $(\Delta/\mu, 0, 0)$, que el código no calcula; ver sección 14.)

### 4.5 Equilibrios de $f^{(2)}$: $E_{12}$ (deducción completa)

Se parte del sistema $f^{(2)} = 0$:

$$
\begin{aligned}
&(1)\quad \Delta - \mu S - \alpha S I = 0\\
&(2)\quad \alpha S I - (\mu+\theta) I - \kappa = 0\\
&(3)\quad \theta I - \mu R = 0
\end{aligned}
$$

- **Paso 1.** De (1): $S(\mu + \alpha I) = \Delta$, es decir
  $$S = \frac{\Delta}{\mu + \alpha I}.$$
- **Paso 2.** De (3):
  $$R = \frac{\theta I}{\mu}.$$
- **Paso 3.** Se sustituye $S$ en (2):
  $$\alpha \frac{\Delta}{\mu + \alpha I} I - (\mu+\theta) I = \kappa .$$
- **Paso 4.** Se multiplica por $(\mu + \alpha I)$:
  $$\alpha\Delta I - (\mu+\theta) I (\mu + \alpha I) = \kappa(\mu + \alpha I).$$
- **Paso 5.** Se expande con cuidado el segundo término. **Este es el paso donde las notas del artículo tienen un error de signo:**
  $$-(\mu+\theta) I(\mu + \alpha I) = -\mu^2 I - \mu\alpha I^2 - \theta\mu I - \theta\alpha I^2 .$$
- **Paso 6.** Se agrupa por potencias de $I$:
  $$\alpha\Delta I - \mu^2 I - \theta\mu I - \alpha(\mu+\theta) I^2 = \kappa\mu + \alpha\kappa I .$$
- **Paso 7.** Se pasa todo a un lado y se multiplica por $-1$:
  $$\boxed{\ \alpha(\mu+\theta)\, I^2 + \big(\mu(\mu+\theta) + \alpha\kappa - \alpha\Delta\big)\, I + \kappa\mu = 0\ }$$
  con
  $$a = \alpha(\mu+\theta),\qquad b = \mu(\mu+\theta) + \alpha\kappa - \alpha\Delta,\qquad c = \kappa\mu .$$
- **Paso 8.** Las raíces son $I^* = \dfrac{-b \pm \sqrt{b^2 - 4ac}}{2a}$, y para cada una
  $$S^* = \frac{\Delta}{\mu + \alpha I^*},\qquad R^* = \frac{\theta I^*}{\mu}.$$

> **Corrección respecto a las notas del artículo** (`Modelo_SI_3D/docs/Articulo con Dylber_261028_172735.pdf`, página 2). Las notas escriben $+\theta\mu I + \theta\alpha I^2$ en el paso 5, y por eso llegan a $a = \alpha(\theta - \mu)$, $b = \theta\mu - \mu^2 + \alpha\Delta - \alpha\kappa$, $c = -\kappa\mu$. Con esos coeficientes las raíces (0.0799 y 9.539) **no** anulan $f^{(2)}$. Con los corregidos (0.1170 y 0.9307) sí; ver la sección 12. El código usa los coeficientes corregidos.

#### Existencia de equilibrios de $f^{(2)}$

Como $a > 0$ y $c > 0$:

- El **producto** de las raíces es $c/a > 0$, así que las dos tienen **el mismo signo**.
- La **suma** de las raíces es $-b/a$, así que son positivas si $b < 0$ y negativas si $b > 0$.

Por lo tanto:

| Caso | Resultado |
|---|---|
| $b^2 - 4ac < 0$ | $f^{(2)}$ **no tiene equilibrios** |
| $b^2 - 4ac = 0$ y $b < 0$ | **un** equilibrio, $I^* = -b/(2a)$ |
| $b^2 - 4ac > 0$ y $b < 0$, es decir $\alpha(\Delta - \kappa) > \mu(\mu+\theta)$ | **dos** equilibrios $E_{12a}$ (raíz $-$) y $E_{12b}$ (raíz $+$) |
| $b > 0$ | raíces negativas: **ningún** equilibrio con sentido biológico |

Note que $S^* = \Delta/(\mu + \alpha I^*) > 0$ siempre que $I^* \ge 0$, así que la positividad depende solo de $I^*$. Esto también **corrige la afirmación de las notas** de que, con discriminante positivo, una raíz es negativa "porque $\theta > \mu$": con la cuadrática correcta ambas raíces son positivas en ese caso.

Cada equilibrio de $f^{(2)}$ es **real** si $I^* > \xi$ y **virtual** si $I^* < \xi$.

La figura siguiente muestra cómo cambian las dos raíces al aumentar el control $\kappa$ (los demás parámetros fijos):

![Raíces $I^*$ de los equilibrios de $f^{(2)}$ al variar $\kappa$. Las dos ramas se juntan en $\kappa \approx 0.1677$, donde el discriminante se anula; para $\kappa$ mayores $f^{(2)}$ no tiene equilibrios. La línea discontinua es el umbral $\xi$.](img/3d_existencia_e12.png)

Observaciones de la figura:

- Con $\kappa = 0$ (sin control), $E_{12b}$ coincide con $E_{11}$ ($I = 1.333$) y $E_{12a}$ con el equilibrio libre de enfermedad ($I = 0$).
- Al aumentar $\kappa$, $E_{12b}$ baja y $E_{12a}$ sube hasta juntarse en $\kappa \approx 0.1677$ (bifurcación silla-nodo).
- Con el valor usado, $\kappa = 0.1$, $E_{12b}$ está por encima de $\xi$ (**real**) y $E_{12a}$ por debajo (**virtual**).

### 4.6 Valores con los parámetros por defecto

| Elemento | Valor $(S, I, R)$ | Estado |
|---|---|---|
| $E_{11}$ | $(0.6667,\ 1.3333,\ 1.0000)$ | **virtual** ($I > \xi$: cae donde rige $f^{(2)}$) |
| Cuadrática de $E_{12}$ | $0.18375\, I^2 - 0.19250\, I + 0.02 = 0$, discriminante $0.022356$ | dos equilibrios |
| $E_{12a}$ | $(2.2953,\ 0.1170,\ 0.0877)$ | **virtual** ($I < \xi$) |
| $E_{12b}$ | $(0.8713,\ 0.9307,\ 0.6980)$ | **real** |
| $l_1$ | $S = 0.6667$ | |
| $l_2$ | $S = 1.3016$ | |
| Pseudo-equilibrio | $(1.6783,\ 0.3,\ 0.2250)$ | **virtual** ($S^* > S_{l_2}$) |

Como el pseudo-equilibrio está a la derecha de $l_2$, en $\Sigma_s$ la variable $S$ **crece**, la trayectoria sale por $l_2$ hacia arriba (región de $f^{(2)}$) y termina en $E_{12b}$.

---

## 5. Tecnologías y por qué se usan

| Tecnología | Versión probada | Para qué se usa | Por qué se eligió |
|---|---|---|---|
| **Python** | 3.12.5 (requiere 3.10 o superior) | Lenguaje de todo el proyecto | Estándar en cómputo científico y legible para estudiantes. El código usa anotaciones de unión de tipos (por ejemplo `int` o `None`), que requieren 3.10 o superior |
| **NumPy** | 2.4.6 | Arreglos, raíces, operaciones vectorizadas | Los campos vectoriales se escriben una sola vez y funcionan igual con un número (integrador) y con una grilla completa (gráficas), sin bucles de Python |
| **SciPy** (`solve_ivp`) | 1.15.2 | Integrar las EDO | Runge-Kutta adaptativo (RK45) con **detección de eventos**: detiene la integración exactamente cuando $I(t)$ toca el umbral, que es lo que necesita un sistema de Filippov |
| **Matplotlib** (+ `mplot3d`) | 3.10.1 | Retratos de fase 2D y 3D | Estándar de facto; `streamplot` (2D), `quiver` y `Poly3DCollection` (3D) cubren todo lo que se dibuja |
| `dataclasses` (estándar) | | Parámetros y resultados | Clases de datos con poco código. `frozen=True` evita modificar parámetros por accidente y permite enviarlos a otros procesos |
| `enum` (estándar) | | Tipos de punto de frontera | `SwitchType.SLIDING` es más seguro que comparar textos sueltos como `"sliding"` |
| `multiprocessing` / `concurrent.futures` (estándar) | | Simular varias condiciones iniciales en paralelo | Cada proceso tiene su propio intérprete y su propio GIL; ver sección 9 |

**Herramientas de documentación:** Pandoc y LaTeX (MiKTeX) se usaron solo para producir el PDF de este manual; no son necesarios para ejecutar el código.

---

## 6. Arquitectura del software

### 6.1 Arquitectura en capas

Los dos modelos tienen la **misma estructura**: un archivo por responsabilidad, organizados en capas. Cada capa solo usa las de abajo, nunca las de arriba.

```text
+---------------------------------------------------------------+
| Capa 8  main.py           Punto de entrada: configura,        |
|                           simula, reporta y grafica           |
+---------------------------------------------------------------+
| Capa 7  visualization.py  Retrato de fase (Matplotlib)        |
|         report.py         Reporte en terminal                 |
+---------------------------------------------------------------+
| Capa 6  solver.py         Motor event-driven + simulate_many  |
+---------------------------------------------------------------+
| Capa 5  sliding.py        Movimiento sobre la frontera        |
+---------------------------------------------------------------+
| Capa 4  switching.py      Derivadas de Lie y clasificacion    |
+---------------------------------------------------------------+
| Capa 3  equilibrium.py    Equilibrios, tangencias,            |
|                           pseudo-equilibrio                   |
+---------------------------------------------------------------+
| Capa 2  dynamics.py       Campos f(1), f(2) y campo deslizante|
+---------------------------------------------------------------+
| Capa 1  parameters.py     Configuracion (dataclasses)         |
+---------------------------------------------------------------+
```

**Por qué en capas:**

- **Separación de responsabilidades.** La matemática (capas 2 a 5) no sabe nada de gráficas, y las gráficas no saben cómo se integra. Se puede cambiar una sin tocar la otra.
- **Revisión por partes.** Para revisar las derivadas de Lie basta leer `switching.py` (unas 80 líneas).
- **Reutilización.** El solver se usa igual desde `main.py`, `bench.py` y `generar_figuras.py`.
- **Paralelismo.** Como el solver no imprime ni grafica, se puede ejecutar en otros procesos sin problemas.

### 6.2 Dependencias entre módulos

```text
main.py
 |-- parameters.py
 |-- solver.py ------------+-- dynamics.py ------- parameters.py
 |                         |-- equilibrium.py ---- parameters.py
 |                         |-- sliding.py -------- dynamics.py (2D), equilibrium.py
 |                         `-- switching.py ------ dynamics.py (2D), parameters.py
 |-- report.py ------------ equilibrium.py, switching.py, solver.py (tipos)
 `-- visualization.py ----- dynamics.py, equilibrium.py, solver.py (tipos)
```

No hay dependencias circulares.

### 6.3 Estructuras de datos principales

| Estructura | Archivo | Contenido |
|---|---|---|
| `FilippovParams` | `parameters.py` | Parámetros del modelo (inmutable) |
| `DomainParams` | `parameters.py` | Caja de simulación; si una trayectoria sale de ella, se detiene |
| `SolverParams` | `parameters.py` | Tolerancias, `max_step`, `tiempo_max`, `max_switches`, `eps`, `backend`, `n_workers` |
| `SwitchAnalysis` | `switching.py` | `L1`, `L2`, `switch_type` y la propiedad `L = L1*L2` |
| `TrajectorySegment` | `solver.py` | Un tramo continuo: coordenadas y tipo (`sistema1`, `sistema2`, `sliding`) |
| `SimEvent` | `solver.py` | Un paso de la bitácora: tipo, punto, punto final, duración, `L1`, `L2`, nota |
| `SimulationResult` | `solver.py` | Segmentos, tangencias, punto inicial y final, conmutaciones, bitácora (`events`) y motivo de fin (`end_reason`) |
| `Equilibria` / `EquilibriumPoint` (3D) | `equilibrium.py` | Coordenadas, `exists`, `is_real`, discriminante y `n_e12` |

### 6.4 Diferencias entre el 2D y el 3D

| Aspecto | 2D | 3D |
|---|---|---|
| Variables | $(S, I)$ | $(S, I, R)$ |
| Frontera | recta $I = w$ | plano $I = \xi$ |
| Tangencias | puntos $T_1$, $T_2$ | rectas $l_1$, $l_2$ |
| Deslizamiento | integración numérica 1D con `solve_ivp` y eventos | **solución analítica cerrada** (exacta y vectorizada) |
| Equilibrios de $f^{(2)}$ | cuadrática en $S$ | cuadrática en $I$ (sección 4.5) |
| Paralelismo | `serial` / `processes` (`multiprocessing.Pool`) | `serial` / `threads` / `processes` (`concurrent.futures`) |
| Ejes de la gráfica | $X = S$, $Y = I$ | $X = S$, $Y = R$, $Z = I$ (el plano $I = \xi$ queda horizontal) |
| Límites de los ejes | fijos al dominio | se amplían para que quepan todos los equilibrios |

---

## 7. Lógica del simulador (algoritmo event-driven)

El simulador sigue el método *event-driven* de Piiroinen y Kuznetsov (2008): integrar normalmente dentro de cada región y **detenerse en cada contacto con la frontera** para decidir qué hacer.

### 7.1 Diagrama de flujo

```text
                 +-------------------------------+
                 | Inicio: punto (S0, I0[, R0])   |
                 +---------------+---------------+
                                 |
          +--------------------->v
          |      +-------------------------------+
          |      | Esta I exactamente en el      |  si  +----------------------+
          |      | umbral?                       |----->| Clasificar con L1,L2 |
          |      +---------------+---------------+      | (ver tabla 7.2)      |
          |                      | no                   +----------+-----------+
          |                      v                                 |
          |      +-------------------------------+                 |
          |      | Elegir campo: f(1) si I<umbral|                 |
          |      |               f(2) si I>umbral|                 |
          |      +---------------+---------------+                 |
          |                      v                                 |
          |      +-------------------------------+                 |
          |      | solve_ivp hasta el evento     |                 |
          |      | I(t) = umbral (terminal)      |                 |
          |      +---------------+---------------+                 |
          |                      v                                 |
          |      +-------------------------------+  no   +-----------------------+
          |      | Hubo evento?                  |------>| FIN: se queda en su   |
          |      +---------------+---------------+       | region hasta t_max    |
          |                      | si                    +-----------------------+
          |                      v                                 |
          |      +-------------------------------+                 |
          |      | Calcular L1, L2 en el punto   |<----------------+
          |      +---------------+---------------+
          |                      v
          |   +---------+-----------------+------------+-------------+
          |   | Cruce   | Deslizamiento   | Tangencia  | Escape      |
          |   | empujar | mover sobre la  | registrar, | seguir f(2) |
          |   | +/- eps | frontera hasta  | salir por  | (convencion)|
          |   | al otro | una tangencia y | el campo   |             |
          |   | lado    | salir (+/- eps) | no tangente|             |
          |   +----+----+--------+--------+-----+------+------+------+
          |        +-------------+--------------+-------------+
          |                      v
          |      +-------------------------------+  si   +-----------------------+
          |      | Salio del dominio o llego a   |------>| FIN                   |
          |      | max_switches o al pseudo-eq.? |       +-----------------------+
          |      +---------------+---------------+
          |                      | no
          +----------------------+
```

> El flujograma anterior, `Modelo_SI_2D/docs/flujograma.png`, clasifica con el producto $L = f_{1y} f_{2y}$ y no contempla $\Sigma_e$. El diagrama de arriba es el que corresponde al código actual.

### 7.2 Qué hace el simulador en cada caso

| Caso | Acción | Lado de salida |
|---|---|---|
| Cruce ($\Sigma_c$) | Pone la trayectoria a distancia `eps` del otro lado | Si venía de abajo sube, si venía de arriba baja |
| Deslizamiento ($\Sigma_s$) | Integra el movimiento sobre la frontera (2.5) hasta $T_1/T_2$ o $l_1/l_2$ | Por $T_1$ o $l_1$ sale hacia $f^{(1)}$ (abajo); por $T_2$ o $l_2$ hacia $f^{(2)}$ (arriba). Si no alcanza ninguna, queda en el pseudo-equilibrio |
| Tangencia | La registra en `tangent_hits` | Sigue el signo del campo que **no** es tangente (el de mayor $\lvert L_i\rvert$) |
| Escape ($\Sigma_e$) | Convención: sigue $f^{(2)}$ hacia arriba | Inalcanzable en estos modelos (2.4); se deja por completitud |

### 7.3 Parámetros del solver y por qué tienen esos valores

| Parámetro | Valor | Por qué |
|---|---|---|
| `max_step` | 0.01 | Paso máximo pequeño para que el integrador no "salte" la frontera sin detectar el evento. Cambiarlo altera los resultados del artículo |
| `rtol`, `atol` | 1e-3, 1e-6 | Valores por defecto de `solve_ivp` |
| `eps` | 1e-6 | Empujón fuera de la frontera tras un cruce o deslizamiento. Sin él, la trayectoria quedaría exactamente sobre el umbral y el siguiente paso no sabría qué campo usar |
| `tiempo_max` | 50 | Tiempo máximo **por tramo**. Si en ese tiempo no hay cruce, se considera que la trayectoria se quedó en su región |
| `max_switches` | 8 | Límite de conmutaciones para evitar bucles infinitos (por ejemplo, oscilaciones alrededor de la frontera) |
| `direction` del evento | +1 o -1 | Desde abajo solo se buscan cruces hacia arriba y viceversa, para no detectar el punto de partida como evento |

### 7.4 Motivos de fin (`end_reason`)

- `sin mas cruces: permanece en f(k) hasta t_max`: la trayectoria se estabilizó en una región (normalmente en un equilibrio real).
- `sale del dominio`: abandonó la caja `DomainParams`.
- `queda en el pseudo-equilibrio (sliding)`: desliza y no alcanza ninguna recta de salida (3D).
- `se alcanzo max_switches`: superó el número máximo de conmutaciones.
- `integracion fallida o sin avance`: `solve_ivp` falló o no avanzó.

---

## 8. Recorrido por el código

Rutas relativas a la carpeta de cada modelo. Los fragmentos son copia del código actual, resumidos.

### 8.1 `parameters.py`: configuración

```python
@dataclass(frozen=True)
class FilippovParams:      # 3D
    Delta: float = 0.6
    mu: float = 0.2
    alpha: float = 0.525
    theta: float = 0.15
    kappa: float = 0.1
    xi: float = 0.3
```

**Por qué `frozen=True`:** los parámetros no deben cambiar durante una simulación. Para probar otro valor se crea una copia: `replace(fp, kappa=0.2)`.

### 8.2 `dynamics.py`: campos vectoriales

```python
def vector_field_2(s, i, r, p):          # 3D
    ds = p.Delta - p.mu * s - p.alpha * s * i
    di = p.alpha * s * i - (p.mu + p.theta) * i - p.kappa
    dr = p.theta * i - p.mu * r
    return ds, di, dr
```

**Por qué sin `if` ni bucles:** solo con operaciones aritméticas, la misma función sirve para un punto (integrador) y para una grilla de NumPy (flechas de la gráfica).

### 8.3 `switching.py`: derivadas de Lie y clasificación

```python
def lie_derivatives(s, p):               # 3D
    L1 = p.alpha * s * p.xi - (p.mu + p.theta) * p.xi
    L2 = L1 - p.kappa
    return L1, L2

def _classify(L1, L2):
    if L1 * L2 > 0:        return SwitchType.CROSSING   # Sigma_c
    if L1 > 0 and L2 < 0:  return SwitchType.SLIDING    # Sigma_s
    if L1 < 0 and L2 > 0:  return SwitchType.ESCAPING   # Sigma_e
    return SwitchType.TANGENCY                          # L1 = 0 o L2 = 0
```

En el 2D, `lie_derivatives(x, w, p)` evalúa la componente $\dot I$ de `vector_field_1` y `vector_field_2` en $(x, w)$, que es exactamente $\langle\nabla H, f^{(i)}\rangle$ con $\nabla H = (0,1)$. El 3D además tiene `classify_array`, una versión vectorizada con `np.select` que clasifica muchos valores de $S$ a la vez.

### 8.4 `sliding.py`: movimiento sobre la frontera

**3D (analítico):** aplica las fórmulas de la sección 4.3.

```python
for s_exit, is_l1 in ((tangent.s_l1, True), (tangent.s_l2, False)):
    num = s0 - s_star
    den = s_exit - s_star
    if den != 0 and num / den > 1.0:          # salida alcanzable
        t = np.log(num / den) / k_s           # tiempo de salida
        if t < t_exit:
            t_exit = t
            reached_l1, reached_l2 = is_l1, not is_l1
t = np.linspace(0.0, t_exit, sp.n_sliding)
s = s_star + (s0 - s_star) * np.exp(-k_s * t)  # solucion exacta
r = r_star + (r0 - r_star) * np.exp(-fp.mu * t)
```

**Por qué analítico:** es exacto (sin error de integración), más rápido y se evalúa de una vez con NumPy.

**2D (numérico):** integra $\dot S = \mu(1-S) - (\mu+\theta)R_0 w S$ con `solve_ivp` y dos eventos terminales: llegada a $T_1$ (`t_events[0]`) y a $T_2$ (`t_events[1]`).

### 8.5 `equilibrium.py`: equilibrios (3D)

```python
def e12_coefficients(p):
    a = p.alpha * (p.mu + p.theta)
    b = p.mu * (p.mu + p.theta) + p.alpha * p.kappa - p.alpha * p.Delta
    c = p.kappa * p.mu
    return a, b, c

# en compute_equilibria:
i12 = (-b + np.array([-1.0, 1.0]) * np.sqrt(disc)) / (2 * a)  # las 2 raices
s12 = p.Delta / (p.mu + p.alpha * i12)                         # S* (del PDF)
r12 = p.theta * i12 / p.mu                                      # R*
```

`_make_point` marca cada punto como existente si sus coordenadas son finitas y no negativas, y como real si además está en la región de su campo. `n_e12` cuenta cuántos equilibrios de $f^{(2)}$ existen.

### 8.6 `solver.py`: motor de simulación

Fragmento central (3D, resumido):

```python
def crossing(t, V, xi=fp.xi):
    return V[1] - xi                    # se anula cuando I == xi
crossing.terminal = True                # detener la integracion
crossing.direction = 1 if i_act < fp.xi else -1

sol = solve_ivp(_make_rhs(vf, fp), [0, sp.tiempo_max], [s_act, i_act, r_act],
                events=crossing, max_step=sp.max_step, rtol=sp.rtol, atol=sp.atol)
...
analysis = compute_switching_analysis(s_act, r_act, fp)
result.events.append(_frontier_event(analysis, s_act, fp.xi, r_act))
if analysis.switch_type == SwitchType.CROSSING:
    i_act = fp.xi + sp.eps if seg_type == "sistema1" else fp.xi - sp.eps
elif analysis.switch_type == SwitchType.SLIDING:
    slide = integrate_sliding(s_act, r_act, tangent, fp, sp)
    ...
```

- `_make_rhs` crea una *closure* que adapta el campo a la firma `(t, estado)` de `solve_ivp`. En el 3D devuelve una tupla de números en lugar de un arreglo, lo que reduce el costo de cada una de las miles de llamadas.
- Cada paso se guarda en `result.events` (bitácora) y el motivo de fin en `result.end_reason`. El solver **no imprime nada**, para poder usarlo en procesos paralelos; `report.py` imprime después.
- `simulate_many` simula una lista de condiciones iniciales en serie o en paralelo (sección 9).

### 8.7 `report.py`: reporte en terminal

Imprime primero lo que depende solo de los parámetros (equilibrios, tangencias, regiones $\Sigma_c/\Sigma_s/\Sigma_e$, pseudo-equilibrio) y luego la bitácora de cada condición inicial. Ver la sección 11.

### 8.8 `visualization.py`: gráficas

- **2D:** líneas de corriente (`streamplot`) rojas para $f^{(1)}$ y azules para $f^{(2)}$, frontera (continua en $\Sigma_s$, punteada en $\Sigma_c$), $T_1$, $T_2$, equilibrios, condiciones iniciales y la recta $S + I = 1$.
- **3D:** flechas normalizadas (`quiver`), plano $I = \xi$ con la franja $\Sigma_s$ en naranja, rectas $l_1$, $l_2$ (y $l_3$ si el pseudo-equilibrio es real), trayectorias coloreadas por tipo de tramo y equilibrios con marcador y etiqueta propios (círculo $E_{11}$, cuadrado $E_{12a}$, triángulo $E_{12b}$; relleno si es real, hueco si es virtual).
  - Los datos se manejan siempre en orden $(S, I, R)$ y solo al dibujar se pasan como $(S, R, I)$, para que $I$ quede en el eje vertical.
  - `_plot_box` amplía los ejes para que quepan todos los equilibrios y trayectorias, **sin** cambiar `DomainParams`, que el solver usa para decidir cuándo se sale del dominio.

### 8.9 Archivos auxiliares

| Archivo | Para qué |
|---|---|
| `bench.py` (2D y 3D) | Compara tiempos serial / procesos (y hilos en 3D). No forma parte de la arquitectura |
| `Modelo_SI_2D/SImodel.py` | Implementación original en un solo archivo, conservada como referencia. **No** tiene los cambios recientes (derivadas de Lie, reporte, paralelismo) |
| `Modelo_SI_2D/ARQUITECTURA_Modelo_SI.md` | Documentación anterior del 2D; este manual la complementa y actualiza |
| `docs/Manual_Tecnico/generar_figuras.py` | Regenera todas las figuras y salidas de este manual |
| `docs/Manual_Tecnico/generar_pdf.py` | Convierte el manual a PDF (requiere Pandoc y LaTeX) |

---

## 9. Paralelismo y GIL

### 9.1 El problema

Cada condición inicial es **independiente**, así que se pueden simular a la vez. Casi todo el tiempo de una trayectoria se va en que `solve_ivp` llama miles de veces a la función del campo vectorial, que es **Python puro** (unas 5000 llamadas por tramo de $t = 50$ con `max_step = 0.01`).

En CPython, el **GIL** (*Global Interpreter Lock*) solo deja que un hilo ejecute código Python a la vez. Por eso:

- **Hilos (`threads`):** no aceleran; compiten por el GIL y en la práctica son **más lentos** que en serie.
- **Procesos (`processes`):** cada proceso es un intérprete separado con **su propio GIL**, así que sí usan varios núcleos a la vez. Es la forma práctica de "evitar" el GIL. El costo es que en Windows cada proceso arranca de cero e importa NumPy y SciPy (alrededor de 0.5 s).

### 9.2 Mediciones

Equipo de prueba: Windows 11, 16 núcleos lógicos, Python 3.12.5. Condiciones iniciales aleatorias con semilla fija (`bench.py`).

**Modelo 2D** (`multiprocessing.Pool`):

| Trayectorias | serial | procesos |
|---|---|---|
| 8 | 3.02 s | 2.08 s |
| 64 | 24.07 s | **5.86 s** (unas 4 veces más rápido) |

**Modelo 3D** (`concurrent.futures`):

| Trayectorias | serial | hilos | procesos |
|---|---|---|---|
| 8 | 2.92 s | 6.18 s | 3.17 s |
| 64 | 25.14 s | 51.43 s | **6.01 s** |

### 9.3 Recomendación

- Pocas condiciones iniciales (como las 4 de `main.py`): `backend="serial"` (valor por defecto).
- Decenas o más (mallas de condiciones iniciales, barridos de parámetros): `backend="processes"`.
- No usar hilos.
- El script que use procesos debe tener `if __name__ == "__main__":` al final, porque en Windows cada proceso hijo vuelve a importar el archivo principal. `main.py` y `bench.py` ya lo tienen.

El modo paralelo devuelve **exactamente** los mismos resultados que el serial (verificado: mismos puntos finales y misma bitácora en cada trayectoria).

---

## 10. Instalación y ejecución

### 10.1 Instalación

```bash
# 1. Python 3.10 o superior: https://www.python.org/downloads/
# 2. Entrar a la carpeta del repositorio
cd Sistemas_Filippov_Python

# 3. (Recomendado) entorno virtual
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS

# 4. Librerias
pip install -r requirements.txt   # numpy, scipy, matplotlib
```

### 10.2 Ejecución

Cada modelo se ejecuta **desde su propia carpeta**, porque los módulos se importan entre sí por nombre:

```bash
cd Modelo_SI_2D
python main.py        # reporte en terminal + retrato de fase 2D
python bench.py       # opcional: tiempos serial / procesos

cd ../Modelo_SI_3D
python main.py        # reporte en terminal + retrato de fase 3D
python bench.py       # opcional: tiempos serial / hilos / procesos
```

Para regenerar las figuras y salidas de este manual (desde la raíz del repositorio):

```bash
python docs/Manual_Tecnico/generar_figuras.py
python docs/Manual_Tecnico/generar_pdf.py      # opcional: requiere Pandoc y LaTeX
```

---

## 11. Resultados de la ejecución

Resultados con los parámetros por defecto y las condiciones iniciales de cada `main.py`. Las salidas completas están en `docs/Manual_Tecnico/salidas/`.

### 11.1 Modelo 2D

**Salida en terminal** (`salidas/2d_reporte.txt`):

```text
==============================================================================
MODELO SI 2D - SISTEMA DE FILIPPOV
==============================================================================
Parametros: R0=1.5  mu=0.2  theta=0.15  u=0.1  w=0.3
Frontera Sigma: H(S, I) = I - 0.3 = 0

--- Equilibrios ---
E1  (f1): (S=0.6667, I=0.1905)  [real]
Discriminante de f2: -0.117500
E2a (f2): (S=nan, I=nan)  [no existe]
E2b (f2): (S=nan, I=nan)  [no existe]

--- Puntos tangentes (L1 = 0 o L2 = 0) ---
T1 (f1 tangente, L1 = 0): (S=0.6667, I=0.3000)
T2 (f2 tangente, L2 = 0): (S=1.3016, I=0.3000)

--- Derivadas de Lie sobre Sigma ---
L1 = (mu+theta)*w*(R0*S - 1),   L2 = L1 - u
Sigma_s (deslizamiento, L1>0 y L2<0): S en (0.6667, 1.3016)
Sigma_c (cruce, L1*L2>0):             S < 0.6667  o  S > 1.3016
Sigma_e (escape, L1<0 y L2>0):        vacia (L2 = L1 - u < L1)

Pseudo-equilibrio: (S=0.5594, I=0.3000)  [virtual (fuera de Sigma_s)]
  L1=-0.01689  L2=-0.11689

==============================================================================
CI1: (S=0.5500, I=0.4000)
==============================================================================
   1. integracion f(2)       (S=0.5500, I=0.4000) -> (S=0.5428, I=0.3000)  t=0.817
   2. cruce (Sigma_c)        (S=0.5428, I=0.3000)  L1=-0.01951 L2=-0.11951
   3. integracion f(1)       (S=0.5428, I=0.3000) -> (S=0.6667, I=0.1905)  t=50.000
  Conmutaciones: 1
  Punto final:   (S=0.6667, I=0.1905)
  Fin:           sin mas cruces: permanece en f(1) hasta t_max

==============================================================================
CI4: (S=0.9500, I=0.2800)
==============================================================================
   1. integracion f(1)       (S=0.9500, I=0.2800) -> (S=0.8854, I=0.3000)  t=0.525
   2. llega a Sigma_s        (S=0.8854, I=0.3000)  L1=+0.03445 L2=-0.06555
   3. deslizamiento          (S=0.8854, I=0.3000) -> (S=0.6667, I=0.3000)  t=3.110  [sale por T1]
   4. integracion f(1)       (S=0.6667, I=0.3000) -> (S=0.6667, I=0.1905)  t=50.000
  Conmutaciones: 1
  Punto final:   (S=0.6667, I=0.1905)
  Fin:           sin mas cruces: permanece en f(1) hasta t_max
```

(CI2 y CI3 se comportan como CI1; ver el archivo completo.)

![Retrato de fase del modelo 2D. Rojo: f(1); azul: f(2); naranja: deslizamiento. La frontera es continua en la zona de deslizamiento y punteada en la de cruce. La diagonal es el borde de la región factible S + I = 1.](img/2d_retrato_fase.png)

**Interpretación:**

- **CI1, CI2 y CI3** empiezan con $I > w$ (control activo). $f^{(2)}$ las baja hasta la frontera en $S < S_{T_1}$, donde $L_1$ y $L_2$ son negativos ($\Sigma_c$), así que **cruzan** hacia abajo y $f^{(1)}$ las lleva a $E_1$.
- **CI4** empieza con $I < w$. $f^{(1)}$ la sube hasta la frontera en $S = 0.8854$, dentro de $\Sigma_s$ ($L_1 > 0 > L_2$), así que **desliza**. Como el pseudo-equilibrio es virtual ($S_{pe} = 0.5594 < S_{T_1}$), $S$ decrece hasta $T_1$, donde sale hacia $f^{(1)}$ y termina en $E_1$.
- **Conclusión del 2D:** con estos parámetros el control logra que la infección se estabilice en $I = 0.1905$, **por debajo del umbral** $w = 0.3$.

### 11.2 Modelo 3D

**Salida en terminal** (`salidas/3d_reporte.txt`, primera parte y CI2):

```text
==========================================================================================
MODELO SIR 3D - SISTEMA DE FILIPPOV
==========================================================================================
Parametros: Delta=0.6  mu=0.2  alpha=0.525  theta=0.15  kappa=0.1  xi=0.3
Frontera Sigma: H(S, I, R) = I - 0.3 = 0

--- Equilibrios ---
E11 (f1): (S=0.6667, I=1.3333, R=1.0000)  [virtual]
E12 (f2): 0.18375*I^2 + (-0.19250)*I + 0.02000 = 0
          b^2-4ac = 0.022356  ->  2 equilibrio(s) en f2
E12a:     (S=2.2953, I=0.1170, R=0.0877)  [virtual]
E12b:     (S=0.8713, I=0.9307, R=0.6980)  [real]

--- Rectas tangentes sobre Sigma (paralelas al eje R) ---
l1 (f1 tangente, L1 = 0): S = 0.6667, I = 0.3
l2 (f2 tangente, L2 = 0): S = 1.3016, I = 0.3

--- Derivadas de Lie sobre Sigma ---
L1 = alpha*S*xi - (mu+theta)*xi,   L2 = L1 - kappa
Sigma_s (deslizamiento, L1>0 y L2<0): S en (0.6667, 1.3016)
Sigma_c (cruce, L1*L2>0):             S < 0.6667  o  S > 1.3016
Sigma_e (escape, L1<0 y L2>0):        vacia (L2 = L1 - kappa < L1)

Pseudo-equilibrio: (S=1.6783, I=0.3000, R=0.2250)  [virtual (fuera de Sigma_s)]
  L1=+0.15934  L2=+0.05934

==========================================================================================
CI2: (S=0.3000, I=0.4000, R=0.5000)
==========================================================================================
   1. integracion f(2)   (S=0.3000, I=0.4000, R=0.5000)
      -> (S=0.6064, I=0.3000, R=0.4677)  t=0.719
   2. cruce (Sigma_c)    (S=0.6064, I=0.3000, R=0.4677)
      L1=-0.00949 L2=-0.10949
   3. integracion f(1)   (S=0.6064, I=0.3000, R=0.4677)
      -> (S=0.7246, I=0.3000, R=0.4523)  t=0.327
   4. llega a Sigma_s    (S=0.7246, I=0.3000, R=0.4523)
      L1=+0.00913 L2=-0.09087
   5. deslizamiento      (S=0.7246, I=0.3000, R=0.4523)
      -> (S=1.3016, I=0.3000, R=0.3602)  t=2.598  [sale por la recta tangente l2]
   6. integracion f(2)   (S=1.3016, I=0.3000, R=0.3602)
      -> (S=0.8713, I=0.9307, R=0.6980)  t=50.000
  Conmutaciones: 2
  Punto final:   (S=0.8713, I=0.9307, R=0.6980)
  Fin:           sin mas cruces: permanece en f(2) hasta t_max
```

**Resumen de las cuatro condiciones iniciales:**

| CI | Inicio $(S, I, R)$ | Recorrido | Final |
|---|---|---|---|
| 1 | $(0.55,\ 0.40,\ 0.10)$ | $f^{(2)}$, llega a $\Sigma_s$, desliza, sale por $l_2$, $f^{(2)}$ | $E_{12b}$ |
| 2 | $(0.30,\ 0.40,\ 0.50)$ | $f^{(2)}$, cruce hacia abajo, $f^{(1)}$, llega a $\Sigma_s$, desliza, sale por $l_2$, $f^{(2)}$ | $E_{12b}$ |
| 3 | $(0.10,\ 0.50,\ 0.20)$ | igual que CI2 | $E_{12b}$ |
| 4 | $(0.95,\ 0.28,\ 0.30)$ | $f^{(1)}$, llega a $\Sigma_s$, desliza, sale por $l_2$, $f^{(2)}$ | $E_{12b}$ |

![Retrato de fase del modelo 3D ($X = S$, $Y = R$, $Z = I$). El plano gris es $I = \xi$ y la franja naranja es la región de deslizamiento entre l1 y l2. Relleno = equilibrio real; hueco = virtual.](img/3d_retrato_fase.png)

![Vista superior (proyección S-R). Se ven los tramos de deslizamiento (naranja) dentro de la franja entre l1 y l2 y la salida por l2.](img/3d_vista_superior.png)

![Vista lateral (proyección S-I). Se ve la altura de cada equilibrio respecto del plano $I = \xi$: $E_{11}$ y $E_{12b}$ por encima, $E_{12a}$ por debajo.](img/3d_vista_lateral.png)

**Interpretación:**

- $E_{11}$ es **virtual**: está en $I = 1.33 > \xi$, donde rige $f^{(2)}$, así que no es un equilibrio del sistema.
- Todas las trayectorias llegan a $\Sigma_s$ y deslizan con $S$ **creciente**, porque el pseudo-equilibrio está más allá de $l_2$ ($S^* = 1.678 > 1.3016$). Salen por $l_2$ hacia arriba y $f^{(2)}$ las lleva al único equilibrio real, $E_{12b}$.
- **Conclusión del 3D:** con $\kappa = 0.1$ el control **no basta** para mantener la infección bajo el umbral: se estabiliza en $I = 0.93$, por encima de $\xi = 0.3$. Según la sección 4.5, para $\kappa > 0.1677$ el campo $f^{(2)}$ ya no tiene equilibrios; qué ocurre en ese caso se puede explorar con el simulador cambiando `kappa`.

---

## 12. Validación realizada

| Qué se verificó | Cómo | Resultado |
|---|---|---|
| Fórmula de $E_{12}$ | Se resolvió $f^{(2)} = 0$ directamente con `scipy.optimize.fsolve`, partiendo de cada equilibrio | Coincide con el código en 6 decimales; residuo $\max\lvert f^{(2)}\rvert < 10^{-16}$ |
| Cuadrática de las notas del artículo | Mismas raíces con `np.roots` | Da 0.0799 y 9.539, que no son equilibrios: confirma el error de signo |
| Valores de $E_1$, $T_1$, $T_2$, $E_{11}$, $l_1$, $l_2$ y pseudo-equilibrios | Cálculo a mano con las fórmulas de las secciones 3 y 4 | Coinciden con el reporte |
| Coherencia de la simulación | Las trayectorias terminan en el equilibrio real que predice la teoría | 2D: todas en $E_1$; 3D: todas en $E_{12b}$ |
| Paralelismo | Mismas condiciones iniciales en serie y en procesos | Resultados idénticos |

Salida de la validación de $E_{12}$ (`salidas/3d_validacion_e12.txt`):

```text
k_critico (b^2-4ac = 0) ~ 0.1677
Cuadratica corregida: a=0.18375 b=-0.19250 c=0.02000
  raices I: [0.116952, 0.930667]
Cuadratica del PDF:   a=-0.02625 b=0.25250 c=-0.02000
  raices I: [0.079871, 9.539176]
E12a codigo: (2.295334, 0.116952, 0.087714)  fsolve: (2.295334, 0.116952, 0.087714)  |f2| max = 5.6e-17
E12b codigo: (0.871333, 0.930667, 0.698000)  fsolve: (0.871333, 0.930667, 0.698000)  |f2| max = 2.8e-17
```

---

## 13. Cómo modificar o extender el código

| Quiero... | Dónde | Cómo |
|---|---|---|
| Cambiar parámetros | `parameters.py` | Editar los valores por defecto, o en `main.py`: `FilippovParams(kappa=0.2)` |
| Cambiar o agregar condiciones iniciales | `main.py` | Lista `initial_conditions` |
| Simular muchas condiciones en paralelo | `main.py` | Pasar `backend="processes"` a `SolverParams` |
| Hacer un barrido de un parámetro | script nuevo | Bucle con `replace(fp, kappa=k)` y `compute_equilibria` o `simulate_many` (ver `generar_figuras.py`) |
| Cambiar el modelo (otras ecuaciones) | `dynamics.py` | Cambiar los campos y luego actualizar, **en este orden**: `switching.py` ($L_1$, $L_2$), `equilibrium.py` (tangencias y equilibrios) y `sliding.py` (dinámica deslizante) |
| Cambiar la superficie de conmutación | `switching.py`, `solver.py`, `sliding.py` | Cambiar $\nabla H$ en las derivadas de Lie, la función del evento `crossing` y la dinámica sobre $\Sigma$ |
| Cambiar la gráfica | `visualization.py` | Las funciones `_plot_*` están separadas por elemento |
| Actualizar las figuras del manual | `docs/Manual_Tecnico/` | Ejecutar `generar_figuras.py` (sección 10.2) |

---

## 14. Limitaciones conocidas y trabajo futuro

1. **Estabilidad no calculada.** El código no calcula el jacobiano ni los valores propios de los equilibrios; la estabilidad se infiere de las simulaciones.
2. **Equilibrio libre de enfermedad.** No se calcula ni se dibuja: $(1, 0)$ en el 2D y $(\Delta/\mu, 0, 0)$ en el 3D.
3. **2D, $T_2$ fuera de la gráfica.** Con los valores por defecto $T_2$ está en $S = 1.3016$, fuera de la región factible y de los ejes $[0,1]$, y su etiqueta aparece fuera de la figura.
4. **2D, recta $S + I = 1$ escrita a mano.** La diagonal se dibuja con `plt.plot([0,1], [1,0])` dentro de `plot_phase_portrait`, fija para el dominio $[0,1]^2$.
5. **2D, deslizamiento numérico.** La ecuación deslizante del 2D también es lineal, así que podría resolverse analíticamente como en el 3D.
6. **Empujón `eps`.** Cerca de una tangencia, el empujón de $10^{-6}$ podría clasificar mal un punto. En el 3D, el parámetro `tol` existe pero no se usa.
7. **Tiempo por tramo.** El "punto final" es el estado en $t = 50$ del último tramo, una aproximación del equilibrio, no el equilibrio exacto.
8. **Sin pruebas automáticas.** La validación de la sección 12 se hizo con scripts. Se recomienda convertirla en pruebas con `pytest`.
9. **Documentación anterior desactualizada.** `SImodel.py`, `ARQUITECTURA_Modelo_SI.md` y `flujograma.png` del 2D son anteriores a las derivadas de Lie.
10. **Notas del artículo.** El error de signo de la sección 4.5 debe corregirse en el documento del artículo.

---

## 15. Referencias

- Filippov, A. F. (1988). *Differential Equations with Discontinuous Righthand Sides*. Kluwer Academic Publishers.
- Piiroinen, P. T., y Kuznetsov, Y. A. (2008). An event-driven method to simulate Filippov systems with accurate computing of sliding motions. *ACM Transactions on Mathematical Software*, 34(3), artículo 13.
- Notas del artículo: `Modelo_SI_3D/docs/Articulo con Dylber_261028_172735.pdf` (derivadas de Lie y equilibrios de $f^{(i)}$).
- Documentación de SciPy, `scipy.integrate.solve_ivp`: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html>
- Documentación de Python, `multiprocessing`: <https://docs.python.org/3/library/multiprocessing.html>
