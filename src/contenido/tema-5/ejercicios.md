La Parte A resuelve completa la evaluación continua de mayo de 2024 (6,5 puntos). La Parte B cuenta los parámetros de las redes de las prácticas y la Parte C tiene ejercicios propios de cálculo a mano.

**Fórmulas que se repiten:**

| Qué | Fórmula |
| --- | --- |
| Tamaño tras conv o pooling | ⌊(n + 2p − f)/s⌋ + 1 |
| Parámetros de Conv2D | (f·f·canales de entrada + 1)·filtros |
| Parámetros de una densa | (entradas + 1)·neuronas |
| Pooling, Flatten, Dropout | 0 parámetros |

## Parte A. Evaluación continua, mayo de 2024

### Ejercicio 1. Tipos de RNN (1 punto)

Una plataforma de streaming tiene cuatro problemas. Elige para cada uno la arquitectura de RNN adecuada: one-to-many, many-to-one, many-to-many o encoder-decoder.

- **a)** Generar una review a partir del nombre de la serie.
- **b)** Convertir una review en una puntuación con estrellas.
- **c)** Localizar en las reviews los nombres de actores, directores y películas.
- **d)** Traducir reviews al castellano.

<!-- solución -->

**Teoría que se usa.** Se mira cuántos elementos tiene la entrada, cuántos la salida y si las longitudes coinciden.

| Problema | Arquitectura | Por qué |
| --- | --- | --- |
| a) Generar una review a partir del nombre de la serie | **One-to-many** | Una entrada (el nombre, tratado como un único elemento) y una secuencia de palabras como salida. Cada palabra generada se usa como entrada del paso siguiente |
| b) Pasar de una review a estrellas | **Many-to-one** | Entra una secuencia y sale un solo valor, calculado con el último estado oculto |
| c) Localizar nombres de actores, directores y películas | **Many-to-many con igual longitud** | Una etiqueta por palabra (reconocimiento de entidades). Conviene que sea bidireccional |
| d) Traducir reviews al castellano | **Encoder-decoder** | Entrada y salida son secuencias de longitud distinta. Primero se lee toda la frase y después se genera la traducción |

El enunciado escribe “Encoder-Encoder”; el nombre correcto es encoder-decoder.

### Ejercicio 2. Preguntas conceptuales (1 punto)

- **a)** ¿Por qué el preprocesado es diferente en las redes neuronales y en los modelos clásicos?
- **b)** ¿Por qué se dice que las redes profundas necesitan muchos datos?
- **c)** ¿Es siempre cierto? ¿Y qué significa que tienen gran potencia?
- **d)** ¿Son más propensas al sobreajuste que los modelos clásicos?

<!-- solución -->

**a) El preprocesado es diferente en redes neuronales.** En el aprendizaje clásico, gran parte del trabajo es extraer y seleccionar características a mano. Las redes profundas las aprenden solas a partir de datos casi en bruto (píxeles, palabras). El preprocesado se reduce a dar formato: escalar las entradas, unificar tamaños, convertir texto en índices y rellenar secuencias.

**b) Por qué necesitan muchos datos.** Tienen muchísimos parámetros y además deben aprender las características. Con pocos ejemplos pueden memorizarlos, es decir, sobreajustar.

**c) ¿Es siempre cierto?** No. Se pueden entrenar con pocos datos si se usa:

- **Transfer learning:** partir de una red preentrenada y ajustar solo las últimas capas.
- **Aumento de datos.**
- Regularización, dropout y early stopping, o una red pequeña si el problema es sencillo.

**c bis) ¿Qué significa que tienen gran potencia?** Que tienen una enorme capacidad para representar funciones. Por el teorema de aproximación universal, una red con una capa oculta suficientemente grande puede aproximar cualquier función continua. Al apilar capas no lineales, además, construyen representaciones cada vez más abstractas.

**d) ¿Son más propensos al sobreajuste?** En general sí, precisamente por esa capacidad: con tantos parámetros pueden ajustar también el ruido. Depende de la cantidad de datos y se controla con dropout, aumento de datos, early stopping y regularización.

### Ejercicio 3. Texto con RNN (1 punto)

- **a)** ¿Qué papel tienen los diccionarios de palabras?
- **b)** ¿Qué es una capa de embedding? ¿Se incluye siempre en una RNN?
- **c)** ¿Por qué se usan LSTM y GRU? ¿Qué limitación tienen las unidades vanilla?
- **d)** ¿Qué aportan las arquitecturas bidireccionales?

<!-- solución -->

**a) Papel de los diccionarios.** La red solo opera con números. El diccionario asigna un entero a cada palabra del vocabulario y permite convertir frases en secuencias de índices, y al revés al generar texto. Se suele limitar a las palabras más frecuentes; las demás se asignan a un símbolo de desconocida (`UNK`).

**b) Capa de embedding.** Es una tabla entrenable con un vector denso por palabra. Recibe el índice y devuelve su vector. Frente a one-hot, reduce mucho la dimensión y sitúa cerca las palabras de uso parecido. **No siempre se incluye:** en series temporales o audio la entrada ya es numérica, y en texto se podría usar one-hot o vectores ya calculados.

**c) LSTM y GRU.** La limitación de la unidad vanilla es la memoria corta: al retropropagar por muchos pasos, el gradiente se multiplica repetidamente por factores menores que 1 y se desvanece. No aprende dependencias lejanas. LSTM y GRU añaden puertas que deciden qué conservar, qué añadir y qué mostrar, y una memoria que se actualiza con sumas, por la que el gradiente fluye mejor.

**d) Bidireccionales.** Una RNN lee la secuencia hacia delante y otra hacia atrás, y la salida combina las dos. Cada posición dispone de contexto pasado y futuro, lo que mejora tareas como el etiquetado de palabras. Inconvenientes: necesita la secuencia completa y duplica los parámetros.

### Ejercicio 4. CNN para detectar ballenas (1 punto)

**Arquitectura del enunciado:**

| Capa | Configuración |
| --- | --- |
| Conv2D 1 | 12 kernels 3×3, stride 1, con padding |
| Pool 1 | 2×2, stride 2 |
| Conv2D 2 | 24 kernels 3×3, stride 1, sin padding |
| Pool 2 | 2×2, stride 2 |
| Densa 1 | 1000 neuronas |
| Densa 2 | Capa de salida |

- **a)** Identifica los dos grandes bloques de la red y explica para qué sirve cada uno.
- **b)** Con una imagen de entrada (200, 200, 4), obtén el tamaño de salida de cada capa.

<!-- solución -->

**a) Los dos bloques.**

- **Extracción de características** (convoluciones y pooling): transforma la imagen en mapas que indican dónde aparecen ciertos patrones. Las primeras capas detectan bordes y texturas; las siguientes, formas.
- **Clasificación** (Flatten y densas): combina esas características y decide si hay ballena.

**b) Tamaños**, con entrada (200, 200, 4):

| Punto | Capa | Cálculo | Tamaño |
| --- | --- | --- | --- |
| b | Conv2D 1 | (200 + 2 − 3)/1 + 1 = 200 | **(200, 200, 12)** |
| c | Pool 1 | (200 − 2)/2 + 1 = 100 | **(100, 100, 12)** |
| d | Conv2D 2 | (100 − 3)/1 + 1 = 98 | **(98, 98, 24)** |
| e | Pool 2 | (98 − 2)/2 + 1 = 49 | **(49, 49, 24)** |

Los canales de salida de una convolución son su número de kernels, sin importar los de entrada.

### Ejercicio 5. Parámetros, activación e inicialización (1 punto)

Para cada capa de la CNN del ejercicio 4, obtén el número de parámetros, la activación más adecuada y la inicialización de pesos que usarías.

<!-- solución -->

**Paso previo.** Entre Pool 2 y Densa 1 hay un Flatten: 49·49·24 = 57.624 valores.

| Capa | Cálculo | Parámetros | Activación | Inicialización |
| --- | --- | --- | --- | --- |
| Conv2D 1 | (3·3·**4** + 1)·12 = 37·12 | **444** | ReLU | He |
| Pool 1 |  | **0** | Ninguna | Ninguna |
| Conv2D 2 | (3·3·**12** + 1)·24 = 109·24 | **2.616** | ReLU | He |
| Pool 2 |  | **0** | Ninguna | Ninguna |
| Densa 1 | (57.624 + 1)·1000 | **57.625.000** | ReLU | He |
| Densa 2 | (1000 + 1)·1 | **1.001** | Sigmoide | Glorot |

**Total: 57.629.061.** Casi todo está en Densa 1.

![CNN de las ballenas con el tamaño de salida y los parámetros de cada capa](./figuras/t5_cnn.png)

**Justificación.** ReLU no satura para z > 0 y evita que el gradiente desaparezca; He está pensada para ella. La salida es una probabilidad (hay ballena o no), por eso una neurona con sigmoide, para la que se usa Glorot. El pooling no tiene pesos que inicializar.

Si se eligieran dos neuronas de salida con softmax, serían (1000 + 1)·2 = 2.002 parámetros. También es válido.

> **Trampa.** La imagen tiene 4 canales, no 3. Y en Conv2D 2 los canales de entrada son los 12 que produjo Conv2D 1.

### Ejercicio 6. Aumento de datos (0,5 puntos)

- **a)** ¿Por qué el aumento de datos suele usarse junto con dropout?
- **b)** ¿En qué consiste? ¿Qué transformaciones usarías con las imágenes de ballenas?

<!-- solución -->

**a) ¿Por qué junto con dropout?** Los dos combaten el sobreajuste por vías distintas y se complementan. El aumento de datos actúa sobre los **datos**, con más variedad. Pero las imágenes generadas proceden de las mismas originales y están muy correlacionadas, por lo que puede no bastar. Dropout actúa sobre la **red**, impidiendo que dependa de unas pocas neuronas.

**b) En qué consiste.** Se aplican transformaciones aleatorias a las imágenes de entrenamiento que cambian los píxeles pero no la etiqueta. Para ballenas vistas desde satélite:

- **Volteos horizontales y verticales, y giros de cualquier ángulo.** Desde arriba no hay orientación privilegiada, a diferencia de lo que ocurre con fotos de perros.
- **Desplazamientos y zoom moderado:** la ballena puede estar en cualquier sitio y a distinta escala.
- **Brillo y contraste:** cambian la hora, las nubes y el reflejo del mar.

Hay que evitar recortes que dejen fuera la ballena, porque la etiqueta dejaría de ser correcta.

### Ejercicio 7. Convolución a mano (1 punto)

**Enunciado.** I = $\begin{pmatrix}0 & 2 & 0 \\ 1 & 1 & 1 \\ 2 & 0 & 2\end{pmatrix}$ y K = $\begin{pmatrix}1 & 0 \\ 0 & -1\end{pmatrix}$. Sin padding y con stride 1.

- **a)** Calcula el resultado de aplicar K sobre I.
- **b)** Aplica ReLU a ese resultado.

<!-- solución -->

**Tamaño:** (3 − 2)/1 + 1 = 2, así que la salida es 2×2. Con este K, cada resultado es *esquina superior izquierda menos esquina inferior derecha* de la ventana.

| Ventana | Zona de I | Cálculo | Resultado |
| --- | --- | --- | --- |
| Arriba izquierda | $\begin{pmatrix}0 & 2 \\ 1 & 1\end{pmatrix}$ | 0·1 + 2·0 + 1·0 + 1·(−1) | −1 |
| Arriba derecha | $\begin{pmatrix}2 & 0 \\ 1 & 1\end{pmatrix}$ | 2·1 + 0·0 + 1·0 + 1·(−1) | 1 |
| Abajo izquierda | $\begin{pmatrix}1 & 1 \\ 2 & 0\end{pmatrix}$ | 1·1 + 1·0 + 2·0 + 0·(−1) | 1 |
| Abajo derecha | $\begin{pmatrix}1 & 1 \\ 0 & 2\end{pmatrix}$ | 1·1 + 1·0 + 0·0 + 2·(−1) | −1 |

**a) Resultado:** $\begin{pmatrix}-1 & 1 \\ 1 & -1\end{pmatrix}$

**b) Tras ReLU**, máx(0, z) en cada elemento: **$\begin{pmatrix}0 & 1 \\ 1 & 0\end{pmatrix}$**

## Parte B. Las redes de las prácticas

### Ejercicio 8. MLP para Fashion-MNIST

**Enunciado.** Imágenes de 28×28 y capas densas de 300, 100 y 10 neuronas. Contar parámetros y elegir salida y pérdida.

<!-- solución -->

| Capa | Cálculo | Parámetros |
| --- | --- | --- |
| Flatten | 28·28 = 784 | 0 |
| Densa 300 | (784 + 1)·300 | 235.500 |
| Densa 100 | (300 + 1)·100 | 30.100 |
| Densa 10 | (100 + 1)·10 | 1.010 |
| **Total** |  | **266.610** |

Son 10 clases excluyentes: **softmax** y entropía cruzada categórica (`sparse_categorical_crossentropy` si las etiquetas son enteros).

Con Glorot uniforme, los pesos de la primera capa empiezan entre −L y L, con L = √(6/(784 + 300)) = 0,0744.

### Ejercicio 9. CNN de perros y gatos

**Enunciado.** Entrada 150×150×3. Tres bloques de Conv 3×3 sin padding y max pooling 2×2, con 16, 32 y 64 filtros. Después, densa de 512 y densa de 1.

Calcula el tamaño de salida y los parámetros de cada capa.

<!-- solución -->

| Capa | Tamaño de salida | Parámetros |
| --- | --- | --- |
| Conv 16 | 148×148×16 | (9·3 + 1)·16 = 448 |
| Pool | 74×74×16 | 0 |
| Conv 32 | 72×72×32 | (9·16 + 1)·32 = 4.640 |
| Pool | 36×36×32 | 0 |
| Conv 64 | 34×34×64 | (9·32 + 1)·64 = 18.496 |
| Pool | 17×17×64 | 0 |
| Flatten | 18.496 | 0 |
| Densa 512 | 512 | (18.496 + 1)·512 = 9.470.464 |
| Densa 1 | 1 | 513 |
| **Total** |  | **9.494.561** |

Que 18.496 salga dos veces es casualidad: una vez son parámetros y otra, valores tras el Flatten.

### Ejercicio 10. RNN para análisis de sentimiento

**Enunciado.** Vocabulario de 10.001 índices, embedding de dimensión 8, una capa recurrente de 16 unidades y salida binaria. Comparar unidades.

<!-- solución -->

**Bloque común:** n·(n + m) + n = 16·(16 + 8) + 16 = 400.

| Capa | Cálculo | Parámetros |
| --- | --- | --- |
| Embedding | 10.001·8 | 80.008 |
| RNN simple | 1·400 | 400 |
| GRU clásica | 3·400 | 1.200 |
| GRU de Keras | 3·(16·24 + 2·16) | 1.248 |
| LSTM | 4·400 | 1.600 |
| Densa 1 | 16 + 1 | 17 |

Es many-to-one: basta el último estado oculto, sin `return_sequences`. Salida sigmoide y entropía cruzada binaria.

## Parte C. Ejercicios propios

### Ejercicio 11. Un paso completo de retropropagación

**Enunciado.** Dos entradas, dos neuronas ocultas con ReLU y una salida sigmoide. x = (1, 0), y = 1, η = 0,1 y sesgos 0. Pesos de la neurona oculta 1: (0,5; −0,5). De la 2: (1, 1). Pesos de salida: (1, −1).

Haz un paso completo: hacia delante, hacia atrás y actualización.

<!-- solución -->

**1. Hacia delante.**

- z₁ = 0,5·1 − 0,5·0 = 0,5 y z₂ = 1·1 + 1·0 = 1. Con ReLU, a = (0,5; 1).
- z de salida = 1·0,5 − 1·1 = −0,5. ŷ = σ(−0,5) = 0,3775.
- L = −ln 0,3775 = **0,974**

**2. Error en la salida.** δ = ŷ − y = 0,3775 − 1 = −0,6225

**3. Gradientes de la salida.** δ × activación de origen: (−0,6225·0,5; −0,6225·1) = (−0,3112; −0,6225). Sesgo: −0,6225.

**4. Errores ocultos.** δ × peso de salida × ReLU′(z), que vale 1 porque z > 0:

- Neurona 1: −0,6225·1·1 = −0,6225
- Neurona 2: −0,6225·(−1)·1 = 0,6225

**5. Gradientes ocultos.** Error × entrada. Como x = (1, 0), solo cambian los pesos de la primera entrada: −0,6225 y 0,6225.

**6. Actualizar** con w − 0,1·gradiente:

| Parámetros | Antes | Después |
| --- | --- | --- |
| Salida | (1; −1), sesgo 0 | (1,0311; −0,9378), sesgo 0,0622 |
| Oculta 1 | (0,5; −0,5), sesgo 0 | (0,5622; −0,5), sesgo 0,0622 |
| Oculta 2 | (1; 1), sesgo 0 | (0,9378; 1), sesgo −0,0622 |

**7. Comprobar.** Ahora a = (0,6245; 0,8755), z = −0,115, ŷ = 0,471 y L = **0,752**. La pérdida ha bajado.

> Los errores ocultos se calculan con los pesos de salida **antiguos**. Se actualiza todo al final.

### Ejercicio 12. Softmax y entropía cruzada

**Enunciado.** Puntuaciones (2; 1; 0,1). Clase correcta: la primera.

Calcula las probabilidades, la pérdida y el gradiente.

<!-- solución -->

1. Exponenciales: 7,389, 2,718 y 1,105. Suma 11,212.
2. Probabilidades: **0,659, 0,242 y 0,099**.
3. Pérdida: −ln 0,659 = **0,417**.
4. Gradiente respecto a las puntuaciones, ŷ − y: (−0,341; 0,242; 0,099). Sube la correcta y baja las otras.

### Ejercicio 13. Pooling

**Enunciado.** Aplicar max y average pooling 2×2 con stride 2 a:

|  |  |  |  |
| --- | --- | --- | --- |
| 1 | 6 | 0 | 3 |
| 2 | 4 | 7 | 1 |
| 5 | 1 | 8 | 0 |
| 3 | 2 | 4 | 6 |

<!-- solución -->

- **Max:** $\begin{pmatrix}6 & 7 \\ 5 & 8\end{pmatrix}$
- **Average:** $\begin{pmatrix}13/4 & 11/4 \\ 11/4 & 18/4\end{pmatrix}$ = $\begin{pmatrix}3{,}25 & 2{,}75 \\ 2{,}75 & 4{,}5\end{pmatrix}$

### Ejercicio 14. Tamaño de salida

Calcula el tamaño de salida de cada convolución:

| n | f | p | s |
| --- | --- | --- | --- |
| 7 | 3 | 0 | 1 |
| 7 | 3 | 0 | 2 |
| 7 | 3 | 1 | 2 |
| 32 | 5 | 2 | 1 |
| 8 | 3 | 0 | 2 |

<!-- solución -->

| n | f | p | s | Cálculo | Salida |
| --- | --- | --- | --- | --- | --- |
| 7 | 3 | 0 | 1 | 4 + 1 | 5 |
| 7 | 3 | 0 | 2 | 4/2 + 1 | 3 |
| 7 | 3 | 1 | 2 | 6/2 + 1 | 4 |
| 32 | 5 | 2 | 1 | 31 + 1 | 32 (`same`) |
| 8 | 3 | 0 | 2 | ⌊2,5⌋ + 1 | 3 |

En el último caso la división no es exacta: se redondea hacia abajo y la última columna no se usa.

### Ejercicio 15. Una RNN paso a paso

**Enunciado.** Estado de una sola unidad: hₜ = tanh(0,5·hₜ₋₁ + 1·xₜ), h₀ = 0, x = (1, 0, 2).

Calcula h₁, h₂ y h₃.

<!-- solución -->

- h₁ = tanh(0 + 1) = **0,762**
- h₂ = tanh(0,5·0,762 + 0) = tanh(0,381) = **0,363**
- h₃ = tanh(0,5·0,363 + 2) = tanh(2,182) = **0,975**

En el paso 2 la entrada es 0 y aun así h₂ no lo es: la red **recuerda** el primer elemento, aunque con menos fuerza. Ese desgaste explica la memoria corta de la RNN simple.

### Ejercicio 16. Gradiente que desaparece

**Enunciado.** Cota del factor que aporta la sigmoide al gradiente tras 5 y 10 capas, suponiendo pesos de valor 1.

<!-- solución -->

La derivada máxima es σ′(0) = 0,25:

- 5 capas: 0,25⁵ = **0,00098**
- 10 capas: 0,25¹⁰ = **0,00000095**

Las primeras capas reciben, en el mejor caso, una millonésima parte del gradiente. Con ReLU y z > 0 la derivada es 1 y el producto no se reduce.

### Ejercicio 17. Momentum

**Enunciado.** Minimizar f(θ) = θ² desde θ = 1 con η = 0,1, β = 0,9 y v = 0. Tres pasos.

<!-- solución -->

El gradiente es 2θ. Regla: v ← 0,9v − 0,1·2θ, θ ← θ + v.

| Paso | Gradiente | v | θ | θ con SGD simple |
| --- | --- | --- | --- | --- |
| 1 | 2 | −0,2 | 0,8 | 0,8 |
| 2 | 1,6 | −0,18 − 0,16 = −0,34 | 0,46 | 0,64 |
| 3 | 0,92 | −0,306 − 0,092 = −0,398 | 0,062 | 0,512 |

Momentum avanza más rápido porque acumula velocidad en la misma dirección. A cambio, puede pasarse del mínimo y oscilar.

## Errores que más puntos cuestan

- [ ] Olvidar el sesgo (+1) al contar parámetros.
- [ ] Usar el alto y el ancho de la imagen en los parámetros de una convolución.
- [ ] Olvidar el Flatten antes de la primera densa.
- [ ] Cambiar el número de canales al hacer pooling.
- [ ] Poner softmax con una sola neurona: siempre daría 1.
- [ ] Asignar parámetros al pooling o al dropout.
