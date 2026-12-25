Están resueltos los 9 ejercicios del boletín y todas las preguntas de exámenes de 2023, 2024 y 2025 sobre este tema. Los vectores con decimales se escriben separados por punto y coma. Todos los resultados están comprobados por ordenador.

**Fórmulas que se repiten:**

| Qué | Fórmula |
| --- | --- |
| Predicción lineal | z = w·x, con x₀ = 1 |
| Actualización en regresión lineal | w ← w + η Σ (y − z) x |
| Actualización en regresión logística | w ← w + η Σ (y − σ(z)) x |
| Actualización del perceptrón | w ← w + η (y − o) x, con o = 1 si z ≥ 0 |
| Entropía cruzada | Suma de −ln(probabilidad dada a la clase correcta) |

## Parte A. Boletín

### Ejercicio 1. Recta de mínimos cuadrados

**Enunciado.** Temperaturas en A: −1, 3, 7, 9. En B: 2, 4, 7, 12. Obtener la recta que predice B a partir de A y predecir B cuando A = 0.

<!-- solución -->

**Teoría que se usa.** Solución exacta de la regresión lineal con una variable:

$$
w_1 = \frac{N\sum xy - \sum x\sum y}{N\sum x^2 - (\sum x)^2}, \qquad w_0 = \frac{\sum y - w_1\sum x}{N}
$$

**Paso 1. Tabla de sumas.**

| x | y | x·y | x² |
| --- | --- | --- | --- |
| −1 | 2 | −2 | 1 |
| 3 | 4 | 12 | 9 |
| 7 | 7 | 49 | 49 |
| 9 | 12 | 108 | 81 |
| **18** | **25** | **167** | **140** |

**Paso 2. Pendiente.** w₁ = (4·167 − 18·25) / (4·140 − 18²) = (668 − 450) / (560 − 324) = 218/236 = 0,924

**Paso 3. Término independiente.** w₀ = (25 − 0,9237·18) / 4 = 8,373/4 = 2,093

**Resultado.** B = 2,093 + 0,924·A. Para A = 0 se predice **2,09 grados**.

**Comprobación.** Las predicciones son 1,17, 4,86, 8,56 y 10,41, con suma de errores al cuadrado 6,41. Para representarla bastan dos puntos: (0; 2,09) y (9; 10,41). La recta pasa siempre por el punto medio de los datos, (4,5; 6,25).

![Recta de mínimos cuadrados con los cuatro datos, sus errores y la predicción para A = 0](./figuras/t2_recta.png)

### Ejercicio 2. Error, gradiente y actualización de un peso

**Enunciado.** Datos (1, 2, 1) → 4, (0, −1, 2) → 0 y (−1, 3, 2) → 2. Todos los pesos valen 1. Calcular el error cuadrático medio, el gradiente respecto de w₂ y una actualización de w₂ con η = 0,01.

<!-- solución -->

**Paso 1. Predicciones y errores.** Como todos los pesos son 1, h = 1 + x₁ + x₂ + x₃.

| x con el 1 | y | h | y − h | (y − h)² |
| --- | --- | --- | --- | --- |
| (1, 1, 2, 1) | 4 | 5 | −1 | 1 |
| (1, 0, −1, 2) | 0 | 2 | −2 | 4 |
| (1, −1, 3, 2) | 2 | 5 | −3 | 9 |

**Error cuadrático medio = 14/3 = 4,667.**

**Paso 2. Gradiente respecto de w₂.** Derivando la suma de errores al cuadrado:

$$
\frac{\partial}{\partial w_2}\sum_j (y_j-h_j)^2 = -2\sum_j (y_j-h_j)\,x_{j,2}
$$

La suma es (−1)·2 + (−2)·(−1) + (−3)·3 = −2 + 2 − 9 = −9. Por tanto la derivada es −2·(−9) = **18**. Si se deriva la media, 18/3 = 6.

**Paso 3. Actualización.** Con la regla de clase, que absorbe el 2 en η:

w₂ = 1 + 0,01·(−9) = **0,91**

> **Sobre el factor 2.** Si usas el gradiente completo de la suma sale 1 − 0,01·18 = 0,82. Los dos son coherentes con su definición. En el examen, usa la regla de las diapositivas y escribe “el factor 2 se absorbe en η”.

Tiene sentido que w₂ baje: el modelo predice de más en los tres casos.

### Ejercicio 3. Una época de SGD y de mini-batch

**Enunciado.** Datos (−3, 2) → 3, (1, 1) → 0, (2, −2) → 2 y (0, 3) → −1. Pesos w = (1, −1, 2) y η = 0,1.

- **a)** Calcula el error cuadrático medio con los pesos actuales.
- **b)** Haz una época de descenso por el gradiente estocástico y calcula el nuevo error.
- **c)** Haz una época con mini-batch de tamaño 2 y calcula el nuevo error.
- **d)** Con regularización L1 y λ = 1, ¿cuánto vale el coste de esos pesos?

<!-- solución -->

**Teoría que se usa.** Una época recorre los cuatro ejemplos. SGD actualiza tras cada uno, así que hace 4 actualizaciones. Con mini-batch de tamaño 2 son 2.

**a) Error con los pesos iniciales.** h = 1 − x₁ + 2x₂.

| x | y | h | y − h | Cuadrado |
| --- | --- | --- | --- | --- |
| (1, −3, 2) | 3 | 1 + 3 + 4 = 8 | −5 | 25 |
| (1, 1, 1) | 0 | 1 − 1 + 2 = 2 | −2 | 4 |
| (1, 2, −2) | 2 | 1 − 2 − 4 = −5 | 7 | 49 |
| (1, 0, 3) | −1 | 1 − 0 + 6 = 7 | −8 | 64 |

Suma 142. **Error cuadrático medio = 142/4 = 35,5.**

**b) Una época con SGD.** Cada fila usa los pesos que dejó la anterior.

| Ejemplo | h con los pesos actuales | e = y − h | Cambio 0,1·e·x | Pesos nuevos |
| --- | --- | --- | --- | --- |
| (1, −3, 2) | 8 | −5 | (−0,5; 1,5; −1) | (0,5; 0,5; 1) |
| (1, 1, 1) | 2 | −2 | (−0,2; −0,2; −0,2) | (0,3; 0,3; 0,8) |
| (1, 2, −2) | 0,3 + 0,6 − 1,6 = −0,7 | 2,7 | (0,27; 0,54; −0,54) | (0,57; 0,84; 0,26) |
| (1, 0, 3) | 0,57 + 0 + 0,78 = 1,35 | −2,35 | (−0,235; 0; −0,705) | (0,335; 0,84; −0,445) |

Con los pesos finales las predicciones son −3,075, 0,73, 2,905 y −1. La suma de cuadrados es 38,26 y el **error cuadrático medio, 9,56**.

**c) Una época con mini-batch de tamaño 2.**

*Grupo 1*, ejemplos 1 y 2, ambos con los pesos iniciales, errores −5 y −2:

- Σ e·x = −5·(1, −3, 2) − 2·(1, 1, 1) = (−7, 13, −12)
- w = (1, −1, 2) + 0,1·(−7, 13, −12) = (0,3; 0,3; 0,8)

*Grupo 2*, ejemplos 3 y 4, con los pesos nuevos:

- h₃ = −0,7, e₃ = 2,7. h₄ = 0,3 + 2,4 = 2,7, e₄ = −3,7.
- Σ e·x = 2,7·(1, 2, −2) − 3,7·(1, 0, 3) = (−1; 5,4; −16,5)
- w = (0,3; 0,3; 0,8) + 0,1·(−1; 5,4; −16,5) = **(0,2; 0,84; −0,85)**

Suma de cuadrados 53,64 y **error cuadrático medio 13,41**.

**d) Coste con L1 y λ = 1.** La penalización de los pesos iniciales es |1| + |−1| + |2| = 4. El coste es 35,5 + 4 = **39,5** con error medio, o 142 + 4 = 146 con la suma. Si no se penaliza el sesgo, la penalización es 3.

> **Ojo con la solución en PDF de clase.** Da un error inicial de 28,5 porque calcula mal el último ejemplo (el error es −8, no −6), y hace una sola actualización en lugar de una época completa.

### Ejercicio 4. Perceptrón, regresión logística y distancia a la frontera

**Enunciado.** w = (1, −1, 2, 0, −2, 1). Clasificar cinco ejemplos con un perceptrón y dar la probabilidad con regresión logística.

Los ejemplos son (2, −2, −3, 3, 4), (−9, −4, −2, 2, 3), (−10, −5, −9, 1, 6), (−9, −4, −7, 3, 3) y (1, −1, −1, 1, 4). Justifica las probabilidades según la distancia de cada ejemplo a la frontera.

<!-- solución -->

**Teoría que se usa.** El perceptrón mira el signo de z y la logística aplica σ(z). La distancia con signo es z/‖(w₁, …, w₅)‖, y aquí la norma es √(1 + 4 + 0 + 4 + 1) = √10 = 3,162.

z = 1 − x₁ + 2x₂ − 2x₄ + x₅

| x | z | Perceptrón | σ(z) | Distancia |
| --- | --- | --- | --- | --- |
| (2, −2, −3, 3, 4) | 1 − 2 − 4 − 6 + 4 = −7 | 0 | 0,0009 | −2,21 |
| (−9, −4, −2, 2, 3) | 1 + 9 − 8 − 4 + 3 = 1 | 1 | 0,731 | 0,32 |
| (−10, −5, −9, 1, 6) | 1 + 10 − 10 − 2 + 6 = 5 | 1 | 0,993 | 1,58 |
| (−9, −4, −7, 3, 3) | 1 + 9 − 8 − 6 + 3 = −1 | 0 | 0,269 | −0,32 |
| (1, −1, −1, 1, 4) | 1 − 1 − 2 − 2 + 4 = 0 | 1 (por ser ≥ 0) | 0,5 | 0 |

**Justificación.** σ es creciente en z y z es proporcional a la distancia. El quinto ejemplo está justo en la frontera y recibe 0,5. El primero está lejos en el lado negativo y su probabilidad es casi 0. El segundo y el cuarto están a la misma distancia en lados opuestos y sus probabilidades suman 1.

### Ejercicio 5. Actualización del perceptrón

**Enunciado.** w = (1, 1, 1), ejemplo (1, 1) de clase 0.

¿Cómo quedan los pesos después de una actualización del perceptrón?

<!-- solución -->

1. Con el sesgo, x = (1, 1, 1) y z = 3 ≥ 0, así que predice o = 1.
2. La clase real es 0: hay error, y − o = −1.
3. w ← w + η·(−1)·(1, 1, 1).

**Resultado.** Con η = 0,1, w = **(0,9; 0,9; 0,9)**. Con η = 1, w = (0, 0, 0). El enunciado no fija η, así que indícalo tú. La suma z baja de 3 a 2,7, en la dirección correcta. Si hubiera acertado, los pesos no cambiarían.

### Ejercicio 6. Regresión logística con mini-batch

**Enunciado.** (1, 0) y (0, 0) positivos, (−1, 1) y (0, −1) negativos. w = (−0,5; 0,5; −0,5), tamaño de mini-batch 2 y η = 0,1.

- **a)** Calcula la entropía cruzada de w.
- **b)** Aplica una actualización con mini-batch y calcula la nueva entropía cruzada.
- **c)** ¿En qué sentido es un algoritmo de optimización?

<!-- solución -->

**a) Entropía cruzada inicial.** z = −0,5 + 0,5x₁ − 0,5x₂.

| x | y | z | σ(z) | Prob. de su clase | −ln |
| --- | --- | --- | --- | --- | --- |
| (1, 0) | 1 | 0 | 0,5 | 0,5 | 0,693 |
| (−1, 1) | 0 | −1,5 | 0,182 | 0,818 | 0,201 |
| (0, −1) | 0 | 0 | 0,5 | 0,5 | 0,693 |
| (0, 0) | 1 | −0,5 | 0,378 | 0,378 | 0,974 |

**Total: 2,562.**

**b) Una actualización.** Tomamos el primer mini-batch, (1, 0) y (−1, 1):

- Errores: 1 − 0,5 = 0,5 y 0 − 0,182 = −0,182.
- Σ e·x = 0,5·(1, 1, 0) − 0,182·(1, −1, 1) = (0,318; 0,682; −0,182)
- w = (−0,5; 0,5; −0,5) + 0,1·(0,318; 0,682; −0,182) = **(−0,468; 0,568; −0,518)**

**Nueva entropía cruzada sobre los cuatro ejemplos: 2,509.** Ha bajado.

Si se completa la época con (0, −1) y (0, 0), los errores son −0,5125 y 0,615, la suma es (0,1025; 0; 0,5125), w = (−0,458; 0,568; −0,467) y la entropía cruzada baja a 2,488.

**c) ¿Por qué es optimización?** Hay una función objetivo, la verosimilitud de los datos, que se quiere maximizar (o su logaritmo negado, la entropía cruzada, que se quiere minimizar). Las variables son los pesos, y el descenso por el gradiente es el método iterativo que busca el óptimo.

### Ejercicio 7. Votación en un Random Forest

Tres árboles, con pesos 0,8, 0,7 y 0,6, votan así:

| Ejemplo | Votos |
| --- | --- |
| A | X, Y, X |
| B | Y, Y, X |
| C | X, X, Y |

Obtén la clase por votación mayoritaria y por votación ponderada. ¿Qué ventajas tiene el bosque frente a un solo árbol?

<!-- solución -->

**Votación mayoritaria y ponderada** con pesos 0,8, 0,7 y 0,6:

| Ejemplo | Votos | Mayoría | Peso de X | Peso de Y | Ponderada |
| --- | --- | --- | --- | --- | --- |
| A | X, Y, X | **X** | 0,8 + 0,6 = 1,4 | 0,7 | **X** |
| B | Y, Y, X | **Y** | 0,6 | 0,8 + 0,7 = 1,5 | **Y** |
| C | X, X, Y | **X** | 0,8 + 0,7 = 1,5 | 0,6 | **X** |

Aquí coinciden siempre. Con tres árboles, el voto ponderado solo contradice a la mayoría si un peso supera a la suma de los otros dos, y 0,8 < 0,7 + 0,6.

**Ventajas frente a un árbol:** menos varianza y sobreajuste, más robustez al ruido, y una estimación de la confianza según la proporción de votos. A cambio, se pierde interpretabilidad y cuesta más entrenar.

### Ejercicio 8. Textos: Naive Bayes y kNN

**Enunciado.** D1 es ⊕; D2, D3 y D4 son ⊖. Vocabulario T = {lobos, herbívoros, comen, cabras}. Clasificar D5: “los lobos son carnívoros y comen cabras”.

- D1: “los lobos son carnívoros y comen ovejas”
- D2: “las vacas son herbívoros y comen hierba”
- D3: “las ovejas son herbívoros y comen hierba”
- D4: “las cabras son herbívoros y comen hierba”

Se pide:

- **a)** Clasificar D5 con Naive Bayes y suavizado de Laplace.
- **b)** Dar la representación vectorial de cada documento.
- **c)** Clasificar D5 con kNN, k = 3 y distancia euclídea.

<!-- solución -->

**Vectores de conteo** en el orden de T:

| Documento | lobos | herbívoros | comen | cabras | Clase |
| --- | --- | --- | --- | --- | --- |
| D1 | 1 | 0 | 1 | 0 | ⊕ |
| D2 | 0 | 1 | 1 | 0 | ⊖ |
| D3 | 0 | 1 | 1 | 0 | ⊖ |
| D4 | 0 | 1 | 1 | 1 | ⊖ |
| D5 | 1 | 0 | 1 | 1 | ? |

**a) Naive Bayes.**

1. Probabilidades a priori: P(⊕) = 1/4, P(⊖) = 3/4.
2. Ocurrencias totales de términos de T: 2 en ⊕ y 2 + 2 + 3 = 7 en ⊖. Con Laplace se suma |T| = 4, así que los denominadores son 6 y 11.

| Término de D5 | P(t dado ⊕) | P(t dado ⊖) |
| --- | --- | --- |
| lobos | (1+1)/6 = 2/6 | (0+1)/11 = 1/11 |
| comen | (1+1)/6 = 2/6 | (3+1)/11 = 4/11 |
| cabras | (0+1)/6 = 1/6 | (1+1)/11 = 2/11 |

3. ⊕: 1/4 · 2/6 · 2/6 · 1/6 = 1/216 = 0,00463
4. ⊖: 3/4 · 1/11 · 4/11 · 2/11 = 6/1331 = 0,00451

**Naive Bayes clasifica D5 como ⊕**, por muy poco (50,7 % frente a 49,3 % al normalizar).

**b) Representación tf-idf.** N = 4. idf(lobos) = log₁₀(4/1) = 0,602; idf(herbívoros) = log₁₀(4/3) = 0,125; idf(comen) = log₁₀(4/4) = 0; idf(cabras) = 0,602. Cada componente se multiplica por su idf:

- D1 = (0,602; 0; 0; 0)
- D2 = D3 = (0; 0,125; 0; 0)
- D4 = (0; 0,125; 0; 0,602)
- D5 = (0,602; 0; 0; 0,602)

“comen” queda a 0 porque sale en todos los documentos y no distingue nada.

**c) kNN con k = 3 y distancia euclídea.**

| Documento | Distancia con conteos | Distancia con tf-idf | Clase |
| --- | --- | --- | --- |
| D1 | 1 | 0,602 | ⊕ |
| D4 | √2 = 1,414 | 0,615 | ⊖ |
| D2 | √3 = 1,732 | 0,860 | ⊖ |
| D3 | √3 = 1,732 | 0,860 | ⊖ |

Los tres vecinos son D1, D4 y uno de D2 o D3. El empate da igual porque ambos son ⊖. **kNN clasifica D5 como ⊖** (2 votos a 1).

Los dos métodos discrepan, y no es un error: kNN está condicionado por que solo haya un ejemplo positivo, mientras que Naive Bayes valora mucho que “lobos” solo aparezca en ⊕.

### Ejercicio 9. Naive Bayes multinomial

**Enunciado.** D1, D2 y D3 son de deporte; D4 y D5, de música. Clasificar “estrella equipo estrella estrella equipo canción ganador”.

- D1: “equipo estrella equipo estrella éxito”
- D2: “equipo equipo gol éxito”
- D3: “equipo éxito gol ganador”
- D4: “estrella canción canción éxito”
- D5: “éxito estrella equipo canción”

<!-- solución -->

1. V = {equipo, estrella, éxito, gol, ganador, canción}, así que |V| = 6.
2. P(deporte) = 3/5, P(música) = 2/5.
3. Palabras totales: deporte 5 + 4 + 4 = 13, música 4 + 4 = 8. Denominadores: 19 y 14.

| Término | Veces en el documento | Deporte | Música |
| --- | --- | --- | --- |
| estrella | 3 | (2+1)/19 = 3/19 | (2+1)/14 = 3/14 |
| equipo | 2 | (5+1)/19 = 6/19 | (1+1)/14 = 2/14 |
| canción | 1 | (0+1)/19 = 1/19 | (3+1)/14 = 4/14 |
| ganador | 1 | (1+1)/19 = 2/19 | (0+1)/14 = 1/14 |

4. Deporte: 3/5 · (3/19)³ · (6/19)² · 1/19 · 2/19 = 1,305·10⁻⁶
5. Música: 2/5 · (3/14)³ · (2/14)² · 4/14 · 1/14 = 1,639·10⁻⁶

**Resultado: música** (55,7 % al normalizar).

> **Trampa.** El denominador suma *palabras* de la clase, no documentos, y cada probabilidad se eleva al número de veces que la palabra sale en el documento nuevo.

## Parte B. Preguntas de examen

### Ejercicio 10. Regresión logística como optimización (2023 y 2024)

¿Por qué aprender los pesos en regresión logística es un problema de optimización? Explica qué se busca, qué se optimiza y con qué técnica.

<!-- solución -->

**Respuesta modelo.** Se buscan los pesos w del modelo h(x) = σ(w·x). Se pretende **maximizar la verosimilitud** de los datos de entrenamiento, que equivale a **minimizar la entropía cruzada** (el logaritmo de la verosimilitud cambiado de signo). No hay fórmula cerrada para el mínimo, y se usa **descenso por el gradiente**: se parte de unos pesos iniciales y se avanza repetidamente en sentido contrario al gradiente, w ← w + η Σ (y − σ(w·x)) x, hasta que la mejora es despreciable. Como la entropía cruzada es convexa, no hay mínimos locales peores que el global.

### Ejercicio 11. Parámetros penalty y alpha (2023)

¿Qué significan `penalty` y `alpha` en una regresión logística? ¿Cómo se ajustan? ¿Cómo se da la estimación final del rendimiento?

<!-- solución -->

**Qué significan.** `penalty` es el tipo de regularización: `l2`, `l1` o `elasticnet`. `alpha` es la constante λ que multiplica a esa penalización: cuanto mayor, más pequeños se obligan a ser los pesos.

**Cómo se ajustan.** Con búsqueda en rejilla y validación cruzada, solo sobre entrenamiento:

```python
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0)

modelo = make_pipeline(StandardScaler(),
                       SGDClassifier(loss="log_loss", random_state=0))
rejilla = {"sgdclassifier__penalty": ["l1", "l2"],
           "sgdclassifier__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}

busqueda = GridSearchCV(modelo, rejilla, cv=5)
busqueda.fit(X_train, y_train)

print(busqueda.best_params_)
print(busqueda.score(X_test, y_test))   # estimación final
```

**Estimación final.** Se evalúa una sola vez en el conjunto de test, que no ha intervenido en el ajuste. `best_score_` no sirve como estimación final, porque es el máximo de varias pruebas y sale optimista.

En scikit-learn `alpha` es el nombre que usa `SGDClassifier`. En `LogisticRegression` el parámetro es `C`, que funciona como 1/λ.

### Ejercicio 12. Actualización batch (2023, 1 punto)

**Enunciado.** D = {(1, 0), (0, −1), (−1, 1)}, con (−1, 1) negativo. w = (1, −1, −1), η = 0,1, σ(2) = 0,88 y σ(1) = 0,73.

Aplica una actualización de pesos con la versión batch del descenso por el gradiente.

<!-- solución -->

| x con el 1 | y | z = 1 − x₁ − x₂ | σ(z) | e = y − σ(z) | e·x |
| --- | --- | --- | --- | --- | --- |
| (1, 1, 0) | 1 | 0 | 0,5 | 0,5 | (0,5; 0,5; 0) |
| (1, 0, −1) | 1 | 2 | 0,88 | 0,12 | (0,12; 0; −0,12) |
| (1, −1, 1) | 0 | 1 | 0,73 | −0,73 | (−0,73; 0,73; −0,73) |

Suma: (−0,11; 1,23; −0,85)

w = (1, −1, −1) + 0,1·(−0,11; 1,23; −0,85) = **(0,989; −0,877; −1,085)**

**Comprobación.** La entropía cruzada baja de 2,133 a 1,915.

### Ejercicio 13. Regularización y lasso (2024, 0,9 puntos)

¿En qué consiste la regularización de un modelo lineal y para qué sirve? ¿Qué es lasso y qué efecto suele tener sobre los pesos?

<!-- solución -->

**Respuesta modelo.** La regularización añade a la función de pérdida un término λ·R(w) que penaliza los pesos grandes. Su finalidad es evitar el sobreajuste: el modelo ya no solo busca ajustarse a los datos, también debe ser sencillo. λ se elige con validación.

Lasso es la regularización L1, con R(w) = Σ|wᵢ|. Su efecto característico es que **lleva muchos pesos exactamente a cero**, con lo que descarta características y da modelos dispersos y más interpretables. La L2 encoge los pesos, pero rara vez los anula.

### Ejercicio 14. Aciertos, entropía cruzada y un paso de SGD (2024, 1,5 puntos)

**Enunciado.** D = {(1, 0), (0, −1), (−1, 1), (0, 0)}, con (1, 0) y (−1, 1) negativos. w = (−1, 1, 2), η = 0,1, σ(−3) = 0,05, σ(1) = 0,73 y σ(−1) = 0,27.

- **a)** Calcula la proporción de aciertos con esos pesos.
- **b)** Calcula la entropía cruzada.
- **c)** Aplica una actualización con la versión estocástica.
- **d)** Después de actualizar, ¿será menor la entropía cruzada? ¿Y mayor la proporción de aciertos?

<!-- solución -->

| Ejemplo | y | z = −1 + x₁ + 2x₂ | σ(z) | Predice | ¿Acierta? | −ln de su clase |
| --- | --- | --- | --- | --- | --- | --- |
| (1, 0) | 0 | 0 | 0,5 | 1 | No | 0,693 |
| (0, −1) | 1 | −3 | 0,05 | 0 | No | 2,996 |
| (−1, 1) | 0 | 0 | 0,5 | 1 | No | 0,693 |
| (0, 0) | 1 | −1 | 0,27 | 0 | No | 1,309 |

**a) Proporción de aciertos: 0/4 = 0**, tomando clase 1 cuando σ(z) ≥ 0,5. Si se asigna 0 en el empate, sería 2/4. Escribe el criterio que uses.

**b) Entropía cruzada:** −2 ln 0,5 − ln 0,05 − ln 0,27 = **5,69** (5,75 sin redondear las sigmoides).

**c) Un paso de SGD.** Se elige **un** ejemplo al azar. Si sale (0, −1):

- e = 1 − 0,05 = 0,95
- w = (−1, 1, 2) + 0,1·0,95·(1, 0, −1) = **(−0,905; 1; 1,905)**

| Si sale | w nuevo | Entropía cruzada | Aciertos |
| --- | --- | --- | --- |
| (1, 0) | (−1,05; 0,95; 2) | 5,784, sube | 1/4 |
| (0, −1) | (−0,905; 1; 1,905) | 5,548, baja | 0/4 |
| (−1, 1) | (−1,05; 1,05; 1,95) | 5,713, baja | 1/4 |
| (0, 0) | (−0,927; 1; 2) | 5,700, baja | 0/4 |

**d) ¿Mejora seguro?** No. El paso usa el gradiente de un solo ejemplo y, con η pequeña, solo asegura que baje la pérdida **de ese ejemplo**. La entropía cruzada total suele bajar, pero puede subir, como ocurre con (1, 0). La proporción de aciertos cambia a saltos: solo varía si algún punto cruza la frontera, así que puede quedar igual aunque la entropía cruzada mejore.

### Ejercicio 15. Hiperplano de separación (2025, 0,75 puntos)

¿Qué es el hiperplano de separación en regresión logística? ¿Qué relación tiene con la probabilidad que devuelve el modelo?

<!-- solución -->

**Respuesta modelo.** Es el conjunto de puntos con w·x = 0 (incluido el sesgo). Divide el espacio en dos lados, y la clase se decide según en cuál cae el ejemplo. Sobre el hiperplano la probabilidad es σ(0) = 0,5. En el lado positivo es mayor que 0,5 y tiende a 1 al alejarse; en el negativo es menor y tiende a 0. La probabilidad depende de la distancia con signo d al hiperplano: p = σ(d·‖w‖), con la norma calculada sin el sesgo.

### Ejercicio 16. Ensembles, bagging y Random Forest (2025, 1 punto)

¿Qué es un ensemble? ¿En qué consiste bagging? Además de bagging, ¿qué hace Random Forest para que los árboles no estén muy correlacionados?

<!-- solución -->

**Respuesta modelo.** Un ensemble combina las predicciones de varios modelos, por votación en clasificación o por promedio en regresión, para obtener uno mejor que cada uno por separado. Bagging entrena el mismo algoritmo sobre muestras distintas del entrenamiento, obtenidas con reemplazo (bootstrap), y agrega los resultados. Reduce la varianza. En Random Forest, además, en cada nodo solo se considera un subconjunto aleatorio de características para elegir la división. Así, una característica muy predictiva no domina todos los árboles y sus errores están menos correlacionados.

### Ejercicio 17. Kernels en SVM (2025, 1 punto)

¿Qué es un kernel, cómo se usa en una máquina de vectores soporte y qué ventajas da?

<!-- solución -->

**Respuesta modelo.** Un kernel es una función K(x, x′) que da el producto escalar de las imágenes de x y x′ en otro espacio, normalmente de más dimensiones: K(x, x′) = φ(x)·φ(x′). En la forma dual de la SVM, tanto el entrenamiento como la predicción dependen de los datos solo a través de productos escalares, y basta con sustituirlos por K:

$$
h(x) = signo\Big(\sum_j \alpha_j y_j\,K(x_j,x) + b\Big)
$$

Ventajas: permite fronteras no lineales en el espacio original manteniendo un problema de optimización convexo, y no hay que calcular φ(x), lo que sería muy caro o imposible (con RBF el espacio tiene dimensión infinita). Ejemplos: polinómico y RBF.

### Ejercicio 18. Aciertos y paso batch con tres características (2025, 0,75 puntos)

**Enunciado.** D = {(1, −1, 1), (0, −1, 1), (−1, 2, 0)}; solo el segundo es positivo. w = (−1, 1, 2, 0), η = 0,1.

- **a)** Calcula la tasa de aciertos con esos pesos.
- **b)** Aplica una actualización con la versión batch. Basta con dejar las operaciones indicadas.
- **c)** ¿Qué ventajas tienen mini-batch y la versión estocástica frente a batch?

<!-- solución -->

| x con el 1 | y | z = −1 + x₁ + 2x₂ | σ(z) | Predice | Acierta | e |
| --- | --- | --- | --- | --- | --- | --- |
| (1, 1, −1, 1) | 0 | −2 | 0,119 | 0 | Sí | −0,119 |
| (1, 0, −1, 1) | 1 | −3 | 0,047 | 0 | No | 0,953 |
| (1, −1, 2, 0) | 0 | 2 | 0,881 | 1 | No | −0,881 |

**a) Tasa de aciertos: 1/3 = 33,3 %.**

**b) Actualización.** Tal como se puede dejar en el examen:

w = (−1, 1, 2, 0) + 0,1·\[ −σ(−2)·(1, 1, −1, 1) + (1 − σ(−3))·(1, 0, −1, 1) − σ(2)·(1, −1, 2, 0) \]

Haciendo las cuentas, la suma entre corchetes es (−0,047; 0,762; −2,595; 0,833) y w = **(−1,005; 1,076; 1,741; 0,083)**.

**c) Ventajas de mini-batch y SGD.** Cada actualización es mucho más barata porque no recorre todos los datos, así que se empieza a mejorar antes. No necesitan todo el conjunto en memoria y admiten datos que van llegando. El ruido puede ayudar a salir de mínimos locales en funciones no convexas. Mini-batch, además, aprovecha las operaciones vectorizadas y es más estable que SGD puro.

## Errores que más puntos cuestan

- [ ] Olvidar el 1 del sesgo al multiplicar e·x.
- [ ] Usar los pesos iniciales para todos los ejemplos en SGD.
- [ ] Cambiar el signo: es (real − predicho) y se suma.
- [ ] Usar z en lugar de σ(z) en regresión logística.
- [ ] Incluir w₀ en la norma al calcular distancias.
- [ ] Olvidar el +|V| del denominador en Laplace.
