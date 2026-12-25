El examen de 2024 pide dos cosas: **definir** política, valoración y política óptima, y **calcular** a mano una iteración de políticas en un proceso de decisión de Markov pequeño. Las secciones 2 a 4 cubren justo eso.

## 1. La idea

Un **agente** interactúa con un **entorno**. En cada paso observa el estado s, elige una acción a y recibe una recompensa r y un nuevo estado s′. Su objetivo es maximizar la recompensa **acumulada**, no la inmediata.

![Bucle entre agente y entorno: acción en un sentido, nuevo estado y recompensa en el otro](./figuras/t4_bucle.png)

|  | Supervisado | Por refuerzo |
| --- | --- | --- |
| Información disponible | La respuesta correcta de cada ejemplo | Solo recompensas, a veces con retraso |
| Datos | Fijos | Dependen de lo que hace el agente |
| Decisiones | Independientes | En secuencia: una afecta a las siguientes |

**Por qué no basta un plan.** En la búsqueda clásica la solución es una secuencia de acciones. Aquí el efecto de cada acción es incierto y la secuencia puede salirse del camino. La solución es una **política**, que dice qué hacer en cada estado posible.

### Ejemplo que usa toda la asignatura: la cuadrícula

Un robot se mueve en una cuadrícula de 4×3. Cada acción (arriba, abajo, izquierda, derecha) funciona con probabilidad 0,8, y con 0,1 para cada lado se desvía en ángulo recto. Si choca, se queda donde está. La casilla (2,2) está bloqueada, (4,3) es terminal con recompensa +1 y (4,2) es terminal con −1. Cualquier otro movimiento cuesta −0,04.

## 2. Procesos de decisión de Markov (MDP)

Un MDP consta de:

- Un conjunto de estados S.
- Para cada estado s, un conjunto de acciones aplicables A(s).
- Un modelo de transición P(s′ | s, a): probabilidad de llegar a s′ aplicando a en s.
- Una recompensa R(s, a, s′).
- Un factor de descuento γ entre 0 y 1.

**Propiedad de Markov:** el efecto de una acción solo depende del estado actual y de esa acción, no de lo ocurrido antes.

Un **episodio** es una secuencia que acaba en un estado terminal. Un terminal se trata como un estado del que no se sale y que da recompensa 0, así que su valor es 0.

> **Trampa de los enunciados.** La recompensa puede depender del estado al que se **llega** (notación R(\_, \_, s′)) o del estado del que se **sale** (notación R(s)). Las cuentas cambian. Léelo antes de empezar.

### 2.1 Retorno

Es la suma de recompensas con descuento:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = \sum_{k=0}^{\infty}\gamma^k R_{t+k+1}
$$

- Con γ = 0 solo importa la recompensa inmediata. Cuanto más cerca de 1, más pesa el futuro.
- Si γ < 1 y las recompensas no superan Rmax en valor absoluto, el retorno tampoco supera Rmax/(1 − γ), por la suma de la serie geométrica.

**Ejemplo.** En la cuadrícula, con γ = 0,9, el camino (1,1), (1,2), (1,3), (2,3), (3,3), (4,3) tiene retorno −0,04·(1 + 0,9 + 0,81 + 0,729) + 0,6561 = 0,5185.

### 2.2 Política

Una **política** π es una función que asigna a cada estado s una acción π(s) de A(s). También puede ser probabilística: π(a|s) es la probabilidad de elegir a en s.

El número de políticas deterministas es el **producto** de los tamaños de A(s) sobre todos los estados.

### 2.3 Valoración de estados y de acciones

$$
V^{\pi}(s) = E_{\pi}[\,G_t \mid S_t = s\,], \qquad Q^{\pi}(s,a) = E_{\pi}[\,G_t \mid S_t = s, A_t = a\,]
$$

- **V<sup>π</sup>(s):** retorno medio esperado si se empieza en s y se sigue π siempre.
- **Q<sup>π</sup>(s, a):** lo mismo, pero aplicando a en el primer paso y siguiendo π después.

### 2.4 Política óptima

La valoración óptima de un estado es la mejor que puede lograr alguna política:

$$
V(s) = \max_{\pi} V^{\pi}(s), \qquad \pi^*(s) = \arg\max_{a\in A(s)} Q(s,a)
$$

Una **política óptima** π\* alcanza ese máximo en todos los estados a la vez. Puede haber varias, pero todas tienen la misma valoración.

## 3. Ecuaciones de Bellman

Relacionan el valor de un estado con el de sus sucesores.

**Para una política fija** (predicción):

$$
V^{\pi}(s) = \sum_{s'} P(s'\mid s,\pi(s))\,\big[R(s,\pi(s),s') + \gamma V^{\pi}(s')\big]
$$

Hay una ecuación y una incógnita por estado. Es un sistema **lineal**.

**Para la valoración óptima** (control):

$$
V(s) = \max_{a\in A(s)} \sum_{s'} P(s'\mid s,a)\,\big[R(s,a,s') + \gamma V(s')\big]
$$

El máximo hace que el sistema **no sea lineal**, y se resuelve de forma iterativa.

**Cómo escribir cada ecuación sin equivocarse:** para cada estado al que se puede llegar, un sumando *probabilidad × (recompensa + γ × valor del destino)*. Comprueba que las probabilidades suman 1.

## 4. Programación dinámica: cuando se conoce el modelo

**Predicción** es calcular V<sup>π</sup>. **Control** es encontrar π\*. La programación dinámica resuelve ambos si se conocen P y R.

### 4.1 Evaluación iterativa de una política

En lugar de resolver el sistema, se parte de V₀ cualquiera y se aplica la ecuación de V<sup>π</sup> repetidamente. Converge a V<sup>π</sup>.

### 4.2 Iteración de valores

1. V₀(s) arbitrario, por ejemplo 0 (obligatorio 0 en los terminales).
2. Repetir para todos los estados, usando los valores de la iteración **anterior**:

$$
V_{i+1}(s) \leftarrow \max_{a\in A(s)} \sum_{s'} P(s'\mid s,a)\,\big[R(s,a,s') + \gamma V_i(s')\big]
$$

3. Parar cuando el mayor cambio sea menor que un umbral ε.
4. Obtener la política con el argmax.

Converge más rápido cuanto menor es γ.

### 4.3 Iteración de políticas

1. Empezar con una política π cualquiera.
2. **Valoración:** calcular V<sup>π</sup> resolviendo el sistema lineal.
3. **Mejora:** para cada estado, calcular Q<sup>π</sup>(s, a) para todas sus acciones:

$$
Q^{\pi}(s,a) = \sum_{s'} P(s'\mid s,a)\,\big[R(s,a,s') + \gamma V^{\pi}(s')\big]
$$

4. Si alguna acción supera **estrictamente** a V<sup>π</sup>(s), cambiar π(s) por la mejor.
5. Si ha cambiado algún estado, volver al paso 2. Si no, π es óptima.

Termina siempre, porque hay un número finito de políticas y cada una es mejor que la anterior.

> **Atajo.** Q<sup>π</sup>(s, π(s)) es siempre igual a V<sup>π</sup>(s). Solo hay que calcular las acciones que la política no usa. Si además calculas la otra, sirve de comprobación.

|  | Iteración de valores | Iteración de políticas |
| --- | --- | --- |
| Qué se actualiza | V | π |
| Coste de cada iteración | Bajo | Alto: hay que calcular V<sup>π</sup> |
| Número de iteraciones | Muchas | Pocas |
| Cuándo para | Cambio menor que ε | La política no cambia |

### 4.4 La cuadrícula resuelta

Con γ = 1 y recompensa −0,04, los valores óptimos son:

| Fila | Columna 1 | Columna 2 | Columna 3 | Columna 4 |
| --- | --- | --- | --- | --- |
| 3 | 0,852 (derecha) | 0,908 (derecha) | 0,958 (derecha) | +1 |
| 2 | 0,802 (arriba) | bloqueada | 0,700 (arriba) | −1 |
| 1 | 0,745 (arriba) | 0,695 (izquierda) | 0,651 (izquierda) | 0,428 (izquierda) |

![Cuadrícula con el valor óptimo y la acción óptima de cada casilla](./figuras/t4_cuadricula.png)

Para el estado (1,1):

- Arriba: 0,8·(−0,04 + 0,8016) + 0,1·(−0,04 + 0,7453) + 0,1·(−0,04 + 0,6953) = **0,745**
- Izquierda 0,711, abajo 0,700 y derecha 0,671.

Fíjate en (3,1): conviene ir hacia la izquierda y dar el rodeo largo, para no arriesgarse a caer en −1.

> **Errata en las diapositivas.** Para la acción derecha en (1,1) aparece 0,6307, calculado con otros valores. Con los de la tabla es 0,6709. La conclusión no cambia.

### 4.5 Límites

No escala bien con muchos estados y necesita conocer P y R. En un problema real de aprendizaje por refuerzo no se conocen: hay que **aprender interactuando**.

## 5. Monte Carlo: aprender de episodios completos

### 5.1 Predicción

Se generan muchos episodios siguiendo π y V(s) se estima como la **media de los retornos** obtenidos desde s. No hacen falta las probabilidades: los episodios más probables aparecen más veces.

1. Generar un episodio completo.
2. Recorrerlo **del final al principio** con G ← γG + r.
3. En la primera visita a cada estado, añadir G a su lista de retornos.
4. V(s) = media de la lista.

*Primera visita* cuenta un retorno por estado y episodio. *Cada visita* cuenta todos. Ambas convergen.

### 5.2 Media incremental

No hace falta guardar todos los retornos:

$$
V(s) \leftarrow V(s) + \alpha\,\big[G - V(s)\big]
$$

Con α = 1/n es la media exacta. Con α constante pesan más los episodios recientes. Esta forma se repite en todo el tema: **estimación nueva = vieja + α · (objetivo − vieja)**. Solo cambia el objetivo.

### 5.3 Control

Sin modelo, V no basta para elegir acción, porque el argmax necesita P. Por eso se aprende **Q(s, a)** directamente.

## 6. Exploración y explotación

- **Explotar:** elegir la acción que ahora parece mejor.
- **Explorar:** probar otras por si son mejores.

Solo explotar puede estancarse en algo mediocre; solo explorar no aprovecha lo aprendido. El compromiso habitual es la política **ε-voraz**:

$$
\pi(a\mid s) = \begin{cases} 1-\varepsilon+\dfrac{\varepsilon}{|A(s)|} & \text{si } a \text{ es la mejor acción según } Q\\[2mm] \dfrac{\varepsilon}{|A(s)|} & \text{en otro caso}\end{cases}
$$

La mejor acción también puede salir en el sorteo al azar, y de ahí su término adicional. En la práctica ε empieza alto y va bajando.

## 7. Diferencias temporales (TD)

Monte Carlo espera al final del episodio. TD actualiza **en cada paso**, usando la estimación del estado siguiente:

$$
V(s) \leftarrow V(s) + \alpha\,\big[\,r + \gamma V(s') - V(s)\,\big]
$$

Lo que va entre corchetes es el **error TD**. Si s′ es terminal, V(s′) = 0.

|  | Programación dinámica | Monte Carlo | TD |
| --- | --- | --- | --- |
| Necesita el modelo | Sí | No | No |
| Cuándo actualiza | Por barridos | Al acabar el episodio | En cada paso |
| Usa otras estimaciones (*bootstrapping*) | Sí | No | Sí |
| Varianza | Ninguna | Alta | Menor, a cambio de sesgo |
| Tareas sin final | Sí | No | Sí |

### 7.1 SARSA

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\,r + \gamma Q(s',a') - Q(s,a)\,\big]
$$

a′ es la acción que **realmente se va a ejecutar** en s′, elegida con la política ε-voraz. El nombre viene de la tupla (s, a, r, s′, a′).

### 7.2 Q-learning

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,\big]
$$

Usa la **mejor** acción de s′, aunque luego se ejecute otra.

|  | SARSA | Q-learning |
| --- | --- | --- |
| Tipo | On-policy: aprende el valor de la política que sigue | Off-policy: aprende la óptima mientras sigue otra |
| Objetivo | r + γQ(s′, a′) | r + γ máx Q(s′, ·) |
| Comportamiento | Más prudente: tiene en cuenta los tropiezos de la exploración | Más directo hacia la óptima, con más riesgo al explorar |

Ambos convergen a la política óptima si se visitan todos los pares (s, a) infinitas veces y α decrece adecuadamente. SARSA necesita además que ε tienda a 0.

## 8. Métodos aproximados

Con millones de estados no cabe una tabla. Se aproxima Q con una función de parámetros θ, que además generaliza a estados no visitados.

**Aproximación lineal** con características fᵢ:

$$
Q(s,a;\theta) = \sum_i \theta_i f_i(s,a), \qquad \delta = r + \gamma\max_{a'}Q(s',a';\theta) - Q(s,a;\theta), \qquad \theta_i \leftarrow \theta_i + \alpha\,\delta\,f_i(s,a)
$$

Es la misma regla que en regresión lineal (Tema 2): tasa × error × entrada.

**DQN (Deep Q-Network):** Q es una red neuronal. Dos ideas la hacen estable:

- **Replay buffer:** se guardan transiciones y se entrena con muestras al azar, para romper la correlación entre pasos consecutivos.
- **Red objetivo:** una copia de la red con pesos θ⁻, actualizada cada cierto tiempo, calcula el objetivo r + γ máx Q(s′, a′; θ⁻). Así el objetivo no se mueve a cada paso.

## 9. Búsqueda directa de políticas

En vez de aprender Q, se parametriza la política π(a|s; θ) y se maximiza el retorno esperado J(θ):

$$
\nabla_\theta J(\theta) = E\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t\mid s_t)\,G_t\Big], \qquad \theta \leftarrow \theta + \alpha\,\nabla_\theta J(\theta)
$$

Se refuerzan las acciones que llevaron a retornos altos. Como se maximiza, es **ascenso** por el gradiente. Las diapositivas lo llaman descenso, pero la fórmula lleva el signo +.

- **REINFORCE:** usa el retorno Gₜ de episodios completos (Monte Carlo). Sencillo y con mucha varianza.
- **Actor-critic:** el *actor* es la política y el *critic* aprende una función de valor que juzga sus acciones y reduce la varianza.

Ventajas: admite acciones continuas y políticas estocásticas. Inconvenientes: alta varianza y convergencia más lenta.

## 10. Qué método usar

| Situación | Método |
| --- | --- |
| Conozco P y R, pocos estados | Iteración de valores o de políticas |
| No conozco el modelo, episodios cortos | Monte Carlo |
| No conozco el modelo, quiero actualizar en cada paso | SARSA o Q-learning |
| Demasiados estados | Q-learning aproximado o DQN |
| Acciones continuas | REINFORCE o actor-critic |

## 11. Definiciones para el examen

- **Política:** función π sobre los estados con π(s) en A(s). Indica qué acción aplicar en cada estado.
- **Valoración de un estado respecto de una política:** V<sup>π</sup>(s) = E\[Gₜ | Sₜ = s\] siguiendo π. Es la media, ponderada por su probabilidad, de los retornos con descuento de todas las secuencias que π puede generar desde s.
- **Política óptima:** π\* tal que V<sup>π*</sup>(s) ≥ V<sup>π</sup>(s) para todo estado s y toda política π. Se obtiene con π\*(s) = argmax sobre a de Q(s, a).

## 12. Antes de dar el tema por sabido

- [ ] Escribo las dos ecuaciones de Bellman y explico por qué una es lineal y la otra no.
- [ ] Planteo y resuelvo el sistema de V<sup>π</sup> con 3 o 4 estados.
- [ ] Hago una iteración de valores y una de políticas, y sé cuándo para cada una.
- [ ] Compruebo si la recompensa es de llegada o de salida.
- [ ] Distingo SARSA de Q-learning con un ejemplo numérico.
- [ ] Calculo las probabilidades de una política ε-voraz.
- [ ] Explico para qué sirven el replay buffer y la red objetivo.
