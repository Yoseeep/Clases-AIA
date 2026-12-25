Incluye el ejercicio de examen (1,1 puntos), los problemas 3 a 6 del boletín y cinco ejercicios propios sobre lo que el boletín no practica: retorno, Monte Carlo, TD, SARSA, Q-learning y aproximación lineal. Los problemas 1 y 2 del boletín no están incluidos.

**Fórmulas que se repiten:**

$$
V^{\pi}(s) = \sum_{s'}P(s'\mid s,\pi(s))\,[R+\gamma V^{\pi}(s')], \qquad Q^{\pi}(s,a) = \sum_{s'}P(s'\mid s,a)\,[R+\gamma V^{\pi}(s')]
$$

**Método para una iteración de políticas:**

1. Mirar si la recompensa es del estado de llegada o del de salida.
2. Escribir una ecuación por estado para V<sup>π</sup> y resolver, empezando por las que tengan menos incógnitas.
3. Calcular Q de las acciones que la política no usa.
4. Cambiar solo donde Q sea estrictamente mayor que V<sup>π</sup>.
5. Si algo cambió, el algoritmo sigue; si no, la política es óptima.

## Parte A. Examen

### Ejercicio 1. Definiciones e iteración de políticas (1,1 puntos)

**Enunciado, apartado 1 (0,4).** Definir y explicar política, valoración de un estado respecto de una política y política óptima.

**Enunciado, apartado 2.** Estados s₁, s₂, s₃, con γ = 0,5 y recompensas R(s₁) = 3, R(s₂) = −3, R(s₃) = 0,5.

| Estado | Acción | Transiciones |
| --- | --- | --- |
| s₁ | a₁ | s₂ siempre |
| s₁ | a₂ | s₁ o s₃, 1/2 cada uno |
| s₂ | a₁ | s₁ siempre |
| s₂ | a₃ | s₁, s₂ o s₃, 1/3 cada uno |
| s₃ | a₂ | s₂ con 0,25 y s₁ con 0,75 |
| s₃ | a₃ | s₃ con 1/3 y s₂ con 2/3 |

Con la política π₁ = (s₁: a₁, s₂: a₁, s₃: a₂): **(a)** plantea y resuelve el sistema que da su valoración, y **(b)** aplica una iteración de políticas. ¿Termina el algoritmo? Ayuda: V(s₁) = 2, V(s₂) = −2 y V(s₃) = 1.

<!-- solución -->

**Respuesta modelo.**

- **Política:** función π definida sobre los estados, con π(s) en A(s). Indica qué acción aplicar en cada estado. Hace falta porque, con efectos inciertos, una secuencia fija de acciones no garantiza nada.
- **Valoración de s respecto de π:** V<sup>π</sup>(s) = E\[Gₜ | Sₜ = s\], el retorno con descuento que se espera de media si se parte de s y se aplica siempre π.
- **Política óptima:** la que cumple V<sup>π*</sup>(s) ≥ V<sup>π</sup>(s) para todo s y toda π. Se obtiene como π\*(s) = argmax sobre a de Q(s, a).

**Qué recompensa se usa.** R(s) depende de un solo estado. La ayuda del enunciado dice que V(s₁) = 2, V(s₂) = −2 y V(s₃) = 1, y eso solo cuadra si R(s) se recibe **al salir de s**. Con la recompensa de llegada saldría V(s₁) = −2 y V(s₂) = 2.

**(a) Sistema para π₁** = (s₁: a₁, s₂: a₁, s₃: a₂) (0,35):

- V(s₁) = 3 + 0,5·V(s₂)
- V(s₂) = −3 + 0,5·V(s₁)
- V(s₃) = 0,5 + 0,5·\[0,25·V(s₂) + 0,75·V(s₁)\]

Sustituyendo la segunda en la primera: V(s₁) = 3 − 1,5 + 0,25·V(s₁), de donde 0,75·V(s₁) = 1,5.

**V(s₁) = 2, V(s₂) = −2, V(s₃) = 0,5 + 0,5·(−0,5 + 1,5) = 1.** Coincide con la ayuda.

**(b) Una iteración de políticas** (0,35):

| Estado | Acción actual | Alternativa | Mejor |
| --- | --- | --- | --- |
| s₁ | Q(a₁) = 2 | Q(a₂) = 3 + 0,5·\[0,5·2 + 0,5·1\] = **3,75** | a₂, cambia |
| s₂ | Q(a₁) = **−2** | Q(a₃) = −3 + 0,5·(2 − 2 + 1)/3 = −2,83 | a₁ |
| s₃ | Q(a₂) = **1** | Q(a₃) = 0,5 + 0,5·\[1/3·1 + 2/3·(−2)\] = 0 | a₂ |

**Resultado: π₂ = (s₁: a₂, s₂: a₁, s₃: a₂). El algoritmo continúa**, porque la política ha cambiado en s₁ y hay que valorar la nueva.

**Comprobación (no se pide).** Con π₂, V = (4,73; −0,63; 2,20) y ninguna alternativa mejora, así que en la siguiente iteración para y π₂ es óptima.

## Parte B. Boletín

### Ejercicio 2. Problema 3: la empresa y la publicidad

**Enunciado.** Una empresa puede ser rica (R) o pobre (P) y conocida (C) o desconocida (D). En cada campaña decide invertir en publicidad (P) o no (NP). Salir de un estado rico da 10 y salir de uno pobre da 0. γ = 0,9.

- **a)** Plantéalo como un proceso de decisión de Markov.
- **b)** Valora la política “invertir siempre”.
- **c)** Escribe las ecuaciones de Bellman.
- **d)** Aplica una iteración de políticas empezando por “invertir siempre”.

<!-- solución -->

**a) Como MDP.** Estados RC, RD, PC y PD; acciones P y NP en todos; recompensa según el estado de **salida**.

| Estado | NP | P | Recompensa |
| --- | --- | --- | --- |
| RC | RC 1/2, RD 1/2 | PC 1 | 10 |
| RD | RD 1/2, PD 1/2 | PD 1/2, PC 1/2 | 10 |
| PC | PD 1/2, RC 1/2 | PC 1 | 0 |
| PD | PD 1 | PD 1/2, PC 1/2 | 0 |

**b) V<sup>π</sup> para “invertir siempre”.**

- V(PC) = 0 + 0,9·V(PC), luego V(PC) = 0
- V(PD) = 0,45·V(PD) + 0,45·V(PC), luego V(PD) = 0
- V(RC) = 10 + 0,9·V(PC) = 10
- V(RD) = 10 + 0,45·V(PD) + 0,45·V(PC) = 10

**V<sup>π</sup> = (RC 10, RD 10, PC 0, PD 0).**

**c) Ecuaciones de Bellman.** Primero NP y después P:

- V(RC) = 10 + 0,9·máx{ 0,5V(RC) + 0,5V(RD) ; V(PC) }
- V(RD) = 10 + 0,9·máx{ 0,5V(RD) + 0,5V(PD) ; 0,5V(PD) + 0,5V(PC) }
- V(PC) = 0,9·máx{ 0,5V(PD) + 0,5V(RC) ; V(PC) }
- V(PD) = 0,9·máx{ V(PD) ; 0,5V(PD) + 0,5V(PC) }

**d) Una iteración de políticas desde π₀ = invertir siempre.**

| Estado | Q(NP) | Q(P) | π₁ |
| --- | --- | --- | --- |
| RC | 10 + 0,9·(5 + 5) = **19** | 10 | NP |
| RD | 10 + 0,9·(5 + 0) = **14,5** | 10 | NP |
| PC | 0,9·(0 + 5) = **4,5** | 0 | NP |
| PD | 0 | 0 | P (empate) |

**π₁ = no invertir en RC, RD y PC, e invertir en PD.**

> **El empate en PD.** El algoritmo solo cambia la acción si otra es estrictamente mejor, así que se queda P. La solución de clase elige NP. Con el argmax a secas ambas valen, pero P es la buena: con NP, una empresa pobre y desconocida se queda así para siempre. Valorando π₁ sale V = (54,2; 44,0; 38,6; 31,6) y ya no hay mejoras: es óptima.

### Ejercicio 3. Problema 4

**Enunciado.** Recompensa de **llegada**: −3 en s₁, −2 en s₂, 1 en s₃ y 1 en s₄. γ = 0,5.

| Estado | Acción | Transiciones |
| --- | --- | --- |
| s₁ | a₁ | s₃ con 0,2 y s₄ con 0,8 |
| s₁ | a₂ | s₁, s₂, s₃, 1/3 cada uno |
| s₂ | a₃ | s₁ siempre |
| s₃ | a₂ | s₃ con 1/3 y s₄ con 2/3 |
| s₃ | a₃ | s₁, s₂, s₄, 1/3 cada uno |
| s₄ | a₁ | s₃ o s₄, 1/2 cada uno |

- **a)** Valora la política π₁ que aplica a₁ en s₁ y a₂ en s₃.
- **b)** Aplica una iteración de valores desde V₀ = (−2, −1, 1, 2).
- **c)** Explica cómo se obtiene la política óptima a partir de V.

<!-- solución -->

**a) Valorar π₁**, que aplica a₁ en s₁ y a₂ en s₃ (en s₂ y s₄ solo hay una acción):

- V(s₁) = 0,2·\[1 + 0,5V(s₃)\] + 0,8·\[1 + 0,5V(s₄)\] = 1 + 0,1V(s₃) + 0,4V(s₄)
- V(s₂) = −3 + 0,5V(s₁)
- V(s₃) = 1 + (1/6)V(s₃) + (1/3)V(s₄)
- V(s₄) = 1 + 0,25V(s₃) + 0,25V(s₄)

Las dos últimas solo dependen de s₃ y s₄:

- De la tercera, multiplicando por 6: 5V(s₃) = 6 + 2V(s₄).
- De la cuarta, multiplicando por 4: 3V(s₄) = 4 + V(s₃).
- Despejando V(s₃) = 3V(s₄) − 4 y sustituyendo: 15V(s₄) − 20 = 6 + 2V(s₄), luego V(s₄) = 2 y V(s₃) = 2.

**V = (2, −2, 2, 2).**

**b) Una iteración de valores** desde V₀ = (−2, −1, 1, 2). Primero se calcula *recompensa + γV₀* de cada destino, que se reutiliza en todas las cuentas:

| Destino | R + 0,5·V₀ |
| --- | --- |
| s₁ | −3 − 1 = −4 |
| s₂ | −2 − 0,5 = −2,5 |
| s₃ | 1 + 0,5 = 1,5 |
| s₄ | 1 + 1 = 2 |

- s₁: a₁ da 0,2·1,5 + 0,8·2 = **1,9**; a₂ da (−4 − 2,5 + 1,5)/3 = −1,667
- s₂: a₃ da **−4**
- s₃: a₂ da 1,5/3 + 2·2/3 = **1,833**; a₃ da (−4 − 2,5 + 2)/3 = −1,5
- s₄: a₁ da 0,5·1,5 + 0,5·2 = **1,75**

**V₁ = (1,9; −4; 1,833; 1,75).**

**c) Política óptima a partir de V.** Para cada estado se calcula Q(s, a) = Σ P(s′|s, a)·\[R + γV(s′)\] con todas sus acciones y se elige la de mayor valor: π\*(s) = argmax sobre a de Q(s, a).

### Ejercicio 4. Problema 5

**Enunciado.** Recompensa de **llegada**: 1 en s₁, 2 en s₂, 3 en s₃ y 10 en s₄. γ = 0,9.

| Estado | Acción | Transiciones |
| --- | --- | --- |
| s₁ | a₁ | s₂ o s₃, 1/2 cada uno |
| s₂ | a₁ | s₃ siempre |
| s₂ | a₂ | s₄ o s₂, 1/2 cada uno |
| s₃ | a₁ | s₁ siempre |
| s₄ | a₁ | s₄ siempre |

- **a)** ¿Cuántas políticas hay?
- **b)** Escribe las ecuaciones que valoran la política “siempre a₁”.
- **c)** Escribe las ecuaciones de Bellman.
- **d)** Calcula V(s₂) tras dos iteraciones de valores desde 0.

<!-- solución -->

**a) Número de políticas:** 1·2·1·1 = **2**. Solo se puede elegir en s₂.

**b) Ecuaciones para π = siempre a₁:**

- V(s₁) = 0,5·\[2 + 0,9V(s₂)\] + 0,5·\[3 + 0,9V(s₃)\]
- V(s₂) = 3 + 0,9V(s₃)
- V(s₃) = 1 + 0,9V(s₁)
- V(s₄) = 10 + 0,9V(s₄)

La última se resuelve sola: 0,1·V(s₄) = 10, luego **V(s₄) = 100**. Es Rmax/(1 − γ), el retorno de recibir 10 para siempre. Las demás dan 20,41, 20,43 y 19,37.

**c) Ecuaciones de Bellman.** Iguales, salvo la de s₂, que lleva el máximo:

V(s₂) = máx{ 3 + 0,9V(s₃) ; 0,5·\[10 + 0,9V(s₄)\] + 0,5·\[2 + 0,9V(s₂)\] }

**d) V(s₂) tras dos iteraciones de valores desde 0.**

*Iteración 1* (solo cuentan las recompensas):

- s₁: 0,5·2 + 0,5·3 = 2,5
- s₂: máx{3 ; 0,5·10 + 0,5·2} = 6
- s₃: 1
- s₄: 10

*Iteración 2* para s₂:

- a₁: 3 + 0,9·1 = 3,9
- a₂: 0,5·(10 + 9) + 0,5·(2 + 5,4) = 9,5 + 3,7 = 13,2

**V₂(s₂) = 13,2.**

### Ejercicio 5. Problema 6

**Enunciado.** Recompensa de **llegada**: 3 en s₁, 0 en s₂, 0 en s₃ y 2 en s₄. γ = 0,5.

| Estado | Acción | Transiciones |
| --- | --- | --- |
| s₁ | a₁ | s₂ siempre |
| s₁ | a₂ | s₁, s₂, s₃, 1/3 cada uno |
| s₂ | a₁ | s₁ siempre |
| s₂ | a₃ | s₁ con 0,75 y s₄ con 0,25 |
| s₃ | a₃ | s₁ o s₂, 1/2 cada uno |
| s₄ | a₂ | s₁, s₂, s₃, 1/3 cada uno |

- **a)** ¿Cuántas políticas hay?
- **b)** Valora la política π₁ que aplica a₁ en s₁ y en s₂.
- **c)** Escribe las ecuaciones de Bellman.
- **d)** ¿Qué acción queda en s₁ tras una iteración de políticas?

<!-- solución -->

**a) Número de políticas:** 2·2·1·1 = **4**.

**b) Valorar π₁** (a₁ en s₁ y en s₂):

- V(s₁) = 0 + 0,5V(s₂)
- V(s₂) = 3 + 0,5V(s₁)
- V(s₃) = 0,5·\[3 + 0,5V(s₁)\] + 0,5·\[0 + 0,5V(s₂)\]
- V(s₄) = (1/3)·\[3 + 0,5V(s₁) + 0,5V(s₂) + 0,5V(s₃)\]

De las dos primeras, V(s₂) = 3 + 0,25V(s₂), luego V(s₂) = 4 y V(s₁) = 2. Después V(s₃) = 0,5·4 + 0,5·2 = 3 y V(s₄) = (3 + 1 + 2 + 1,5)/3 = 2,5.

**V = (2, 4, 3, 2,5)**, es decir, V(s₁) = 2, V(s₂) = 4, V(s₃) = 3 y V(s₄) = 2,5.

**c) Ecuaciones de Bellman.**

- V(s₁) = máx{ 0,5V(s₂) ; (1/3)·\[3 + 0,5V(s₁) + 0,5V(s₂) + 0,5V(s₃)\] }
- V(s₂) = máx{ 3 + 0,5V(s₁) ; 0,75·\[3 + 0,5V(s₁)\] + 0,25·\[2 + 0,5V(s₄)\] }
- V(s₃) y V(s₄), como en el apartado b.

**d) Acción de s₁ tras una iteración de políticas.**

- Q(s₁, a₁) = V(s₁) = 2
- Q(s₁, a₂) = (3 + 1 + 2 + 1,5)/3 = 2,5

**Se cambia a a₂.** En s₂ se mantiene a₁, porque Q(s₂, a₃) = 0,75·4 + 0,25·3,25 = 3,81, menor que 4. La política resultante ya es óptima.

## Parte C. Ejercicios propios

### Ejercicio 6. Retorno y Monte Carlo

**Enunciado.** En la cuadrícula, con γ = 1, se observan tres episodios. Estimar V con Monte Carlo de primera visita. Llegar a (4,3) da +1, a (4,2) da −1 y cualquier otro paso, −0,04.

1. (4,1), (3,1), (4,1), (4,2)
2. (3,2), (3,3), (3,2), (3,3), (4,3)
3. (1,2), (1,2), (1,3), (2,3), (3,3), (3,2), (3,3), (4,3)

<!-- solución -->

**Método.** Con γ = 1, el retorno desde un estado es la recompensa final menos 0,04 por cada paso no final que quede.

| Estado | Retornos de primera visita | V |
| --- | --- | --- |
| (4,1) | Ep. 1: −1 − 2·0,04 = −1,08 | −1,08 |
| (3,1) | Ep. 1: −1 − 0,04 = −1,04 | −1,04 |
| (3,2) | Ep. 2: 1 − 3·0,04 = 0,88. Ep. 3: 1 − 0,04 = 0,96 | 0,92 |
| (3,3) | Ep. 2: 1 − 2·0,04 = 0,92. Ep. 3: 0,92 | 0,92 |
| (1,2) | Ep. 3: 1 − 6·0,04 = 0,76 | 0,76 |
| (1,3) | Ep. 3: 1 − 4·0,04 = 0,84 | 0,84 |
| (2,3) | Ep. 3: 1 − 3·0,04 = 0,88 | 0,88 |

Es el ejemplo de las diapositivas. Allí (1,3) aparece con 0,83, que es una errata.

En (4,1) solo cuenta la primera visita. Con “cada visita” se añadiría el retorno −1 de la segunda y la media sería −1,04.

### Ejercicio 7. Un paso de TD

**Enunciado.** V(A) = 1, V(B) = 3. Se observa A → B con r = 2. γ = 0,9, α = 0,1.

¿Cómo cambia V(A)?

<!-- solución -->

1. Objetivo: r + γV(B) = 2 + 2,7 = 4,7
2. Error TD: 4,7 − 1 = 3,7
3. **V(A) = 1 + 0,1·3,7 = 1,37**

Solo cambia V(A). Si B fuera terminal, el objetivo sería solo r = 2.

### Ejercicio 8. SARSA frente a Q-learning

**Enunciado.** Q(s, a) = 2. Al aplicar a se obtiene r = 1 y se llega a s′, donde Q(s′, izq) = 3 y Q(s′, der) = 5. La política ε-voraz elige izq para el siguiente paso. γ = 0,9, α = 0,5.

¿Cuánto vale el nuevo Q(s, a) con SARSA? ¿Y con Q-learning?

<!-- solución -->

|  | Objetivo | Nuevo Q(s, a) |
| --- | --- | --- |
| SARSA | 1 + 0,9·**3** = 3,7 | 2 + 0,5·(3,7 − 2) = **2,85** |
| Q-learning | 1 + 0,9·**5** = 5,5 | 2 + 0,5·(5,5 − 2) = **3,75** |

SARSA usa la acción que se va a ejecutar, aunque sea exploratoria. Q-learning usa el máximo. Si la política hubiera elegido der, los dos darían 3,75.

### Ejercicio 9. Política ε-voraz

**Enunciado.** Cuatro acciones con Q = 1, 4, 2 y 0. ε = 0,2. Probabilidad de cada acción.

<!-- solución -->

- Cada acción recibe ε/4 = 0,05 por el sorteo.
- La mejor, la segunda, recibe además 1 − ε = 0,8.

**Probabilidades: 0,05, 0,85, 0,05 y 0,05.** Suman 1.

### Ejercicio 10. Q-learning con aproximación lineal

**Enunciado.** Q(s, a; θ) = θ₁f₁ + θ₂f₂, con θ = (1; −0,5) y f(s, a) = (2, 1). Se obtiene r = 1 y el máximo de Q en s′ es 2. γ = 0,9, α = 0,1.

Aplica una actualización de los pesos θ.

<!-- solución -->

1. Q(s, a) = 1·2 − 0,5·1 = 1,5
2. δ = 1 + 0,9·2 − 1,5 = 1,3
3. θ₁ = 1 + 0,1·1,3·2 = 1,26 y θ₂ = −0,5 + 0,1·1,3·1 = −0,37

**θ = (1,26; −0,37).** La nueva estimación es 2,15, más cerca del objetivo 2,8. A diferencia de la tabla, este cambio afecta a **todos** los pares (s, a) que comparten esas características.

## Errores que más puntos cuestan

- [ ] Confundir recompensa de llegada y de salida.
- [ ] Olvidar multiplicar por γ el valor del estado siguiente.
- [ ] En iteración de valores, mezclar valores nuevos con los de la iteración anterior.
- [ ] Cambiar la acción cuando hay empate y decir que la política ha mejorado.
- [ ] Contestar “para” cuando la política acaba de cambiar.
- [ ] Usar el máximo en SARSA o la acción ejecutada en Q-learning.
