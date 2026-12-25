En el examen este tema cae de dos maneras: preguntas cortas de concepto (regularización, SVM y kernels, ensembles) y un ejercicio de cálculo a mano con un paso de descenso por el gradiente en regresión logística. Las secciones 3, 5 y 6 son las que más conviene dominar.

## 1. Qué es el aprendizaje supervisado

Tenemos un conjunto de entrenamiento D con N ejemplos (x, y). Cada x es un vector de n características y cada y es la respuesta conocida. Buscamos una función h que, dada una x nueva, prediga bien su y.

- **Regresión:** y es un número (precio, temperatura).
- **Clasificación:** y es una clase (spam o no spam). Es binaria si hay dos clases y multiclase si hay más.

El esquema es siempre el mismo:

1. Elegir la forma de h, que depende de unos parámetros w.
2. Elegir una función de pérdida L(w) que mida cuánto se equivoca h en D.
3. Buscar los w que minimizan L(w).
4. Medir el rendimiento con datos que no se han usado para entrenar (Tema 3).

### El truco del sesgo

Un modelo lineal calcula w₀ + w₁x₁ + … + wₙxₙ. Para escribirlo como un producto escalar se añade a cada ejemplo una característica ficticia x₀ = 1:

$$
h_w(x) = w \cdot x = \sum_{i=0}^{n} w_i x_i, \qquad x_0 = 1
$$

w₀ se llama sesgo o término independiente. **En todos los ejercicios, lo primero es añadir ese 1 delante de cada ejemplo.**

## 2. Regresión lineal

### 2.1 Pérdida cuadrática

$$
ECM(w) = \frac{1}{N}\sum_{j=1}^{N}\left(y_j - w\cdot x_j\right)^2
$$

Algunas diapositivas usan solo la suma, sin dividir por N. El mínimo es el mismo, porque dividir por una constante no cambia dónde está. Lee qué te piden: “error cuadrático medio” lleva la división y “suma de errores al cuadrado” no.

### 2.2 Solución exacta con una variable

Derivando respecto a w₀ y w₁ e igualando a cero se obtiene:

$$
w_1 = \frac{N\sum x_j y_j - \sum x_j \sum y_j}{N\sum x_j^2 - \left(\sum x_j\right)^2}, \qquad w_0 = \frac{\sum y_j - w_1\sum x_j}{N}
$$

### 2.3 Solución exacta con varias variables

Si X es la matriz con un ejemplo por fila (con su columna de unos) e y el vector de respuestas, la **ecuación normal** es:

$$
w = (X^T X)^{-1} X^T y
$$

Es exacta, pero hay que invertir una matriz de tamaño (n+1)×(n+1), que cuesta del orden de n³. Con muchas características, o si XᵀX no es invertible, se usa descenso por el gradiente.

### 2.4 Descenso por el gradiente

El gradiente apunta hacia donde la pérdida crece más rápido, así que se avanza en sentido contrario:

$$
w \leftarrow w - \eta\,\nabla L(w)
$$

η es la **tasa de aprendizaje**. Si es muy pequeña, converge despacio. Si es muy grande, puede oscilar o divergir.

Para la pérdida cuadrática la derivada de un ejemplo es −2(y − w·x)xᵢ. El 2 se suele absorber en η, y queda la regla que usa la asignatura:

$$
w_i \leftarrow w_i + \eta \sum_{j}\left(y_j - w\cdot x_j\right)x_{j,i}
$$

Se lee así: **peso nuevo = peso viejo + tasa × (real − predicho) × entrada**.

| Variante | Ejemplos por actualización | Actualizaciones por época | Comportamiento |
| --- | --- | --- | --- |
| Batch | Los N | 1 | Dirección exacta y cada paso caro |
| Estocástico (SGD) | 1 | N | Pasos baratos y ruidosos |
| Mini-batch | m | N/m | Compromiso; el más usado |

Una **época** es una pasada completa por el conjunto de entrenamiento.

> **Trampa habitual.** En SGD y en mini-batch, los pesos cambian después de cada actualización. El segundo ejemplo se evalúa con los pesos nuevos, no con los iniciales. En batch, todos los errores se calculan con los mismos pesos.

> **Errata en las diapositivas.** En la derivada de una de ellas aparece w₁x − w₀; debe ser w₁x + w₀.

## 3. Sobreajuste y regularización

- **Sobreajuste:** el modelo aprende el ruido del entrenamiento. Error bajo en entrenamiento y alto en datos nuevos.
- **Subajuste:** el modelo es demasiado simple. Error alto en ambos.

Una señal de sobreajuste en un modelo lineal son los pesos muy grandes. La **regularización** añade a la pérdida una penalización por tamaño:

$$
L_{reg}(w) = L(w) + \lambda\,R(w)
$$

| Tipo | Penalización R(w) | Efecto |
| --- | --- | --- |
| L2 (Ridge) | Σ wᵢ² | Encoge todos los pesos, rara vez hasta 0 |
| L1 (Lasso) | Σ abs(wᵢ) | Lleva pesos exactamente a 0: selecciona características |
| Elastic net | Mezcla de L1 y L2 | Selección con más estabilidad si hay variables correlacionadas |

λ controla el equilibrio. Con λ = 0 no hay regularización. Con λ muy grande todos los pesos tienden a 0 y aparece subajuste. λ es un **hiperparámetro**: se elige con validación, no con el conjunto de test.

**Por qué L1 anula pesos.** La derivada de abs(w) vale ±1 por pequeño que sea w, así que empuja hacia 0 con fuerza constante. La de w² es 2w, que se apaga cuando w se acerca a 0.

Con L2 la actualización pasa a ser (absorbiendo constantes):

$$
w_i \leftarrow w_i + \eta\left[\sum_j (y_j - w\cdot x_j)\,x_{j,i} - \lambda w_i\right]
$$

El sesgo w₀ normalmente no se penaliza, porque solo desplaza el modelo y no lo hace más complejo.

| En scikit-learn | Parámetro | Sentido |
| --- | --- | --- |
| `Ridge`, `Lasso`, `SGDClassifier` | `alpha` | Es λ: más alpha, más regularización |
| `LogisticRegression`, `SVC` | `C` | Funciona como 1/λ: más C, **menos** regularización |

## 4. Clasificadores lineales y perceptrón

### 4.1 Geometría

Un clasificador lineal binario separa el espacio con el hiperplano w·x = 0. En dos dimensiones es una recta, en tres un plano.

- El signo de w·x dice a qué lado está el punto.
- El vector (w₁, …, wₙ), sin el sesgo, es perpendicular a la frontera.
- La distancia con signo de un punto a la frontera es w·x / ‖(w₁, …, wₙ)‖. **w₀ no entra en la norma.**

Un conjunto es **linealmente separable** si existe un hiperplano que deja cada clase a un lado.

### 4.2 Perceptrón

Usa la función umbral: predice o = 1 si w·x ≥ 0 y o = 0 en otro caso. Se inicializan los pesos y se repite para cada ejemplo:

$$
w \leftarrow w + \eta\,(y - o)\,x
$$

| y | o | y − o | Qué ocurre |
| --- | --- | --- | --- |
| 1 | 1 | 0 | Acierto: no cambia |
| 0 | 0 | 0 | Acierto: no cambia |
| 1 | 0 | 1 | Se suma ηx: w·x sube |
| 0 | 1 | −1 | Se resta ηx: w·x baja |

**Teorema de convergencia:** si los datos son linealmente separables, el perceptrón encuentra un separador en un número finito de pasos. Si no lo son, no se estabiliza nunca.

**Limitaciones:** solo dice la clase, sin confianza, y se conforma con cualquier hiperplano que separe, aunque pase pegado a los datos. La regresión logística arregla lo primero y las SVM lo segundo.

## 5. Regresión logística

A pesar del nombre, **es un clasificador**.

### 5.1 De la probabilidad a la sigmoide

Queremos que un modelo lineal dé la probabilidad p de la clase positiva. Como p está entre 0 y 1 y w·x puede ser cualquier número, se modela el logaritmo de la razón de probabilidades (log-odds):

$$
\ln\frac{p}{1-p} = w\cdot x \quad\Longrightarrow\quad p = \sigma(w\cdot x) = \frac{1}{1+e^{-w\cdot x}}
$$

Propiedades de la sigmoide que se usan a mano:

- σ(0) = 0,5, que es justo la frontera de decisión.
- σ(−z) = 1 − σ(z).
- Su derivada es σ′(z) = σ(z)(1 − σ(z)), con máximo 0,25 en z = 0.

| z | 0 | 1 | 2 | 3 | 5 |
| --- | --- | --- | --- | --- | --- |
| σ(z) | 0,50 | 0,73 | 0,88 | 0,95 | 0,99 |
| σ(−z) | 0,50 | 0,27 | 0,12 | 0,05 | 0,01 |

Se predice clase 1 si σ(w·x) ≥ 0,5, que equivale a w·x ≥ 0. Por eso **su frontera también es lineal**.

![Función umbral del perceptrón frente a la sigmoide de la regresión logística](./figuras/t2_sigmoide.png)

### 5.2 Pérdida: entropía cruzada

Es el logaritmo de la verosimilitud cambiado de signo:

$$
L(w) = -\sum_{j}\Big[y_j\ln\sigma(w\cdot x_j) + (1-y_j)\ln\big(1-\sigma(w\cdot x_j)\big)\Big]
$$

En cada ejemplo solo sobrevive un término:

- Si y = 1, la pérdida es −ln σ(z).
- Si y = 0, la pérdida es −ln(1 − σ(z)).

En ambos casos es **−ln de la probabilidad que el modelo da a la clase correcta**. Un acierto seguro cuesta casi 0 y un fallo seguro cuesta mucho.

No se usa el error cuadrático porque, combinado con la sigmoide, da una función no convexa. La entropía cruzada es convexa y no tiene mínimos locales peores que el global.

### 5.3 Gradiente

Al derivar, la derivada de la sigmoide se cancela con la del logaritmo y queda la misma forma que en regresión lineal:

$$
w_i \leftarrow w_i + \eta\sum_j\big(y_j - \sigma(w\cdot x_j)\big)\,x_{j,i}
$$

**Procedimiento para el examen:**

1. Añadir x₀ = 1 a cada ejemplo y pasar las clases a 1 (positiva) y 0 (negativa).
2. Calcular z = w·x para cada ejemplo.
3. Calcular σ(z).
4. Calcular el error e = y − σ(z).
5. Multiplicar e por el vector x completo, incluido el 1.
6. Sumar los vectores (batch o mini-batch) o quedarse con uno (SGD).
7. w nuevo = w + η × suma.

### 5.4 Más de dos clases

- **One vs Rest (OvR):** K clasificadores binarios, uno por clase contra el resto. Gana el de mayor puntuación.
- **Regresión logística multinomial (softmax):** un vector de pesos por clase y una única distribución de probabilidad:

$$
P(y=k\mid x) = \frac{e^{w_k\cdot x}}{\sum_{c=1}^{K} e^{w_c\cdot x}}
$$

Ejemplo: con puntuaciones 2, 1 y 0, e² = 7,389, e¹ = 2,718 y e⁰ = 1. La suma es 11,107 y las probabilidades son 0,665, 0,245 y 0,090.

En OvR las probabilidades de cada clasificador no tienen por qué sumar 1; en softmax sí.

## 6. k vecinos más cercanos (kNN)

No ajusta parámetros: guarda los datos y trabaja al predecir.

1. Calcular la distancia del punto nuevo a todos los de entrenamiento.
2. Quedarse con los k más cercanos.
3. Clasificación: clase mayoritaria. Regresión: media de sus valores.

$$
d_{euclidea}(x,x') = \sqrt{\sum_i (x_i-x'_i)^2}, \qquad d_{Manhattan}(x,x') = \sum_i |x_i-x'_i|
$$

- **k pequeño:** frontera irregular, sensible al ruido, riesgo de sobreajuste.
- **k grande:** frontera suave, riesgo de subajuste. Con k = N siempre gana la clase mayoritaria.
- Con dos clases conviene k impar para evitar empates.
- Se puede ponderar el voto por la inversa de la distancia.

Ventajas: sencillo y sin entrenamiento. Inconvenientes: predecir es lento, exige **escalar las características** y empeora con muchas dimensiones, porque todos los puntos acaban a distancias parecidas.

## 7. Ensembles

Combinar varios modelos suele mejorar a uno solo, siempre que acierten más que el azar y **sus errores sean poco dependientes**.

Ejemplo: 1000 clasificadores independientes que aciertan el 51 %. La probabilidad de que la mayoría estricta acierte es aproximadamente 0,73 (las diapositivas redondean a 75 %). En la práctica los modelos se entrenan con datos parecidos, no son independientes y la mejora es menor.

### 7.1 Votación

- **Hard voting:** gana la clase con más votos.
- **Votación ponderada:** cada voto vale el peso de su clasificador.
- **Soft voting:** se promedian las probabilidades y gana la mayor. Tiene en cuenta la confianza.

### 7.2 Bagging

*Bootstrap aggregating*: se entrena el mismo algoritmo con distintas muestras del entrenamiento, tomadas **con reemplazo**, y se vota o se promedia. Reduce la varianza, por lo que va bien con modelos inestables como los árboles profundos.

Cada muestra deja fuera cerca del 37 % de los ejemplos (*out-of-bag*), que sirven para evaluar sin separar datos. Si se muestrea sin reemplazo se llama *pasting*.

### 7.3 Random Forest

Bagging de árboles de decisión con una segunda fuente de azar: en cada nodo solo se considera un **subconjunto aleatorio de características** para elegir la división. Así los árboles se parecen menos y el promedio mejora más. También permite estimar la importancia de cada característica.

## 8. Máquinas de vectores soporte (SVM)

### 8.1 Margen máximo

De todos los hiperplanos que separan las clases, la SVM elige el que deja el **mayor margen** hasta los puntos más cercanos. Aquí las clases son y = +1 e y = −1 y el sesgo se escribe aparte como b.

Se fija la escala para que los puntos más cercanos cumplan w·x + b = ±1. Entonces la anchura del margen es 2/‖w‖, y maximizarla equivale a:

$$
\min_{w,b}\ \frac{1}{2}\lVert w\rVert^2 \quad\text{sujeto a}\quad y_j\,(w\cdot x_j + b)\ge 1 \quad \forall j
$$

Los puntos que tocan el margen son los **vectores soporte**. Son los únicos que determinan la frontera: si quitas cualquier otro, la solución no cambia.

![Hiperplano de margen máximo, con los vectores soporte rodeados](./figuras/t2_svm.png)

### 8.2 Forma dual

$$
\max_{\alpha}\ \sum_j \alpha_j - \frac12\sum_{j,k}\alpha_j\alpha_k\,y_j y_k\,(x_j\cdot x_k), \qquad \alpha_j\ge 0,\quad \sum_j \alpha_j y_j = 0
$$

Solo los vectores soporte tienen αⱼ > 0, y la predicción es:

$$
h(x) = signo\Big(\sum_{j}\alpha_j y_j\,(x_j\cdot x) + b\Big)
$$

Lo importante es que los datos **solo aparecen dentro de productos escalares**. Eso permite el truco del kernel.

### 8.3 Margen blando

Si hay ruido o las clases se solapan, se permite que algunos puntos violen el margen con holguras ξⱼ ≥ 0:

$$
\min_{w,b,\xi}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_j \xi_j \quad\text{sujeto a}\quad y_j\,(w\cdot x_j + b)\ge 1-\xi_j
$$

- **C grande:** castiga mucho las violaciones, margen estrecho, riesgo de sobreajuste.
- **C pequeño:** tolera violaciones, margen ancho, más regularización.

En la forma dual el único cambio es 0 ≤ αⱼ ≤ C (en las diapositivas aparece con desigualdad estricta; el valor C está permitido).

### 8.4 Truco del kernel

Si los datos no son separables, se pueden llevar con una función φ a un espacio de más dimensiones donde sí lo sean. Una frontera lineal allí equivale a una curva en el espacio original.

Un **kernel** es una función K que calcula el producto escalar en ese espacio **sin construir φ**:

$$
K(x,x') = \varphi(x)\cdot\varphi(x')
$$

Ejemplo en dos dimensiones con K(x, x′) = (x·x′)². Desarrollando el cuadrado:

(x₁x′₁ + x₂x′₂)² = x₁²x′₁² + 2x₁x₂x′₁x′₂ + x₂²x′₂²

Es el producto escalar de φ(x) = (x₁², √2·x₁x₂, x₂²) y φ(x′). Con x = (1, 2) y x′ = (3, 1), el kernel da (3 + 2)² = 25, y por el camino largo sale 9 + 12 + 4 = 25.

| Kernel | Fórmula | Parámetros |
| --- | --- | --- |
| Lineal | x·x′ | Ninguno |
| Polinómico | (γ x·x′ + r)<sup>d</sup> | Grado d, γ, r |
| RBF o gaussiano | exp(−γ‖x − x′‖²) | γ: a mayor γ, influencia más local y más riesgo de sobreajuste |
| Sigmoide | tanh(γ x·x′ + r) | γ, r |

En el RBF es habitual escribir γ = 1/(2σ²). El espacio al que corresponde tiene dimensión infinita, y aun así K se calcula con una sola exponencial.

**Condición de Mercer:** K es un kernel válido si es simétrica y su matriz de valores sobre cualquier conjunto de puntos es semidefinida positiva.

Las SVM necesitan características escaladas. Para multiclase se combinan clasificadores binarios (OvR u OvO).

## 9. Clasificación de textos

### 9.1 De texto a vector

Se fija un vocabulario y cada documento es un vector con una componente por término. Se pierde el orden de las palabras (*bolsa de palabras*).

- **tf:** número de veces que el término t aparece en el documento D.
- **df:** número de documentos que contienen t.
- **idf:** log(N / df). Vale 0 si el término sale en todos los documentos.

$$
tfidf_{t,D} = tf_{t,D}\cdot \log\frac{N}{df_t}
$$

El tf-idf da peso a lo que es frecuente en el documento y raro en la colección. La base del logaritmo solo cambia la escala. Las diapositivas usan base 10.

Antes se suele normalizar: minúsculas, quitar palabras vacías (*stop words*) y reducir a la raíz (*stemming*).

### 9.2 Similitud del coseno

$$
sim(D,D') = \frac{\sum_i d_i\,d'_i}{\sqrt{\sum_i d_i^2}\,\sqrt{\sum_i {d'_i}^2}}
$$

Mide el ángulo y no la longitud, así que un documento largo no queda penalizado. Con pesos no negativos va de 0 (nada en común) a 1 (misma dirección).

**Ejemplo de clase.** Consulta “oro plata camión”, con idf 0,1761 para oro y camión y 0,4771 para plata. Las similitudes son:

| Documento | Similitud | Puesto |
| --- | --- | --- |
| D2: la entrega de la plata llegó en el camión color plata | 0,756 | 1 |
| D3: el cargamento de oro llegó en un camión | 0,327 | 2 |
| D1: cargamento de oro dañado por el fuego | 0,080 | 3 |

En la diapositiva pone 0,00801 para D1; es una errata, son 0,0801. Con kNN sobre textos se eligen los k documentos **más similares**, es decir, los de mayor coseno.

### 9.3 Naive Bayes multinomial

Aplica Bayes suponiendo que las palabras son independientes entre sí dada la clase:

$$
c_{NB} = \arg\max_{c}\ P(c)\prod_{t\in V} P(t\mid c)^{n_t}
$$

nₜ es el número de veces que t aparece en el documento nuevo. Las probabilidades se estiman contando:

$$
P(c) = \frac{N_c}{N}, \qquad P(t\mid c) = \frac{T_{c,t}+1}{\sum_{s\in V}T_{c,s} + |V|}
$$

- Nc: documentos de la clase c.
- T(c, t): apariciones de t en todos los documentos de la clase c.
- El +1 y el +|V| son el **suavizado de Laplace**. Sin él, una sola palabra no vista en una clase haría 0 todo el producto.

Para evitar números diminutos se suman logaritmos en vez de multiplicar. El ganador es el mismo.

**Procedimiento:**

1. Fijar V y su tamaño.
2. Calcular P(c) para cada clase.
3. Contar cuántas palabras de V hay en total en cada clase.
4. Calcular P(t|c) con Laplace para los términos del documento nuevo.
5. Multiplicar, repitiendo cada término tantas veces como aparezca.
6. Elegir la clase con mayor resultado. Las palabras fuera de V se ignoran.

## 10. Comparación rápida

| Modelo | Frontera | Da probabilidad | Necesita escalado | Hiperparámetros principales |
| --- | --- | --- | --- | --- |
| Perceptrón | Lineal | No | Recomendable | η |
| Regresión logística | Lineal | Sí | Recomendable | C o alpha, tipo de penalización |
| kNN | No lineal | Aproximada (proporción de votos) | Sí | k, distancia |
| Random Forest | No lineal | Sí (promedio) | No | Número de árboles, profundidad, características por nodo |
| SVM | Lineal, o no lineal con kernel | No directamente | Sí | C, kernel, γ |
| Naive Bayes | Lineal en los logaritmos | Sí, poco calibrada | No | Suavizado |

## 11. Antes de dar el tema por sabido

- [ ] Escribo de memoria la regla de actualización y sé qué cambia entre regresión lineal, perceptrón y logística (solo la función que se aplica a w·x).
- [ ] Distingo batch, SGD y mini-batch, y sé con qué pesos se calcula cada error.
- [ ] Calculo la entropía cruzada como −ln de la probabilidad de la clase correcta.
- [ ] Explico qué hacen L1 y L2 y cómo se elige λ.
- [ ] Explico margen, vectores soporte, C y truco del kernel.
- [ ] Sé qué añade Random Forest al bagging.
- [ ] Calculo tf-idf, coseno y Naive Bayes con Laplace.
