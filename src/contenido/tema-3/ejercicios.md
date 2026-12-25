Contiene los 11 ejercicios del boletín y las preguntas de examen de 2023 y 2025. En el examen de 2024 las preguntas de este tema aparecen como código de scikit-learn y están resueltas en el Tema 1.

**Fórmulas que se repiten:**

| Qué | Fórmula |
| --- | --- |
| Min-max | (x − mín) / (máx − mín) |
| Estandarización | (x − μ) / σ |
| Precisión | TP / (TP + FP); en multiclase, diagonal / columna |
| Recall | TP / (TP + FN); en multiclase, diagonal / fila |
| F1 | 2PR / (P + R) = 2TP / (2TP + FP + FN) |

## Parte A. Boletín

### Ejercicio 1. Valores faltantes

**Enunciado.** Edad: 25, 40, ?, 35, 50, ?. Ingresos: 30000, ?, 45000, 50000, 55000, ?. Imputar la edad con la media y los ingresos con la mediana.

¿Cuándo es preferible la media y cuándo la mediana? ¿Qué alternativas hay?

<!-- solución -->

**a) Edad.** Media de los conocidos: (25 + 40 + 35 + 50)/4 = 150/4 = **37,5**. Se asigna a los clientes 3 y 6.

**b) Ingresos.** Ordenados: 30000, 45000, 50000, 55000. Al ser cuatro, la mediana es la media de los dos centrales: (45000 + 50000)/2 = **47500**. Se asigna a los clientes 2 y 6.

**c) ¿Media o mediana?** La media, si la distribución es aproximadamente simétrica y sin atípicos. La mediana, si hay atípicos o asimetría, como suele pasar con los ingresos: un solo sueldo enorme mueve mucho la media y casi nada la mediana.

**d) Alternativas.** Eliminar filas o columnas, imputar el valor más frecuente si es categórica, predecir el valor con kNN o regresión a partir de las otras columnas, o añadir una columna que indique que el dato faltaba.

### Ejercicio 2. Min-max y estandarización

**Enunciado.** Altura: 170, 160, 180, 150, 175. Peso: 70, 65, 90, 50, 80.

Normaliza las dos variables con min-max y con estandarización. ¿Cuándo conviene usar cada una?

<!-- solución -->

**Paso 1. Estadísticos.**

|  | Mín | Máx | μ | Varianza | σ |
| --- | --- | --- | --- | --- | --- |
| Altura | 150 | 180 | 835/5 = 167 | (9 + 49 + 169 + 289 + 64)/5 = 116 | 10,770 |
| Peso | 50 | 90 | 355/5 = 71 | (1 + 36 + 361 + 441 + 81)/5 = 184 | 13,565 |

**Paso 2. Aplicar las fórmulas.** Para el ID 1: min-max (170 − 150)/30 = 0,667 y z = (170 − 167)/10,770 = 0,279.

| ID | Altura min-max | Altura z | Peso min-max | Peso z |
| --- | --- | --- | --- | --- |
| 1 | 0,667 | 0,279 | 0,5 | −0,074 |
| 2 | 0,333 | −0,650 | 0,375 | −0,442 |
| 3 | 1 | 1,207 | 1 | 1,401 |
| 4 | 0 | −1,578 | 0 | −1,548 |
| 5 | 0,833 | 0,743 | 0,75 | 0,664 |

Con la desviación muestral (dividiendo por 4) σ sería 12,042 y 15,166, y los z algo menores. Aquí se usa la poblacional, como `StandardScaler`.

**c) Cuándo usar cada una.** Min-max cuando se necesita un rango acotado y no hay atípicos. La estandarización cuando puede haber atípicos o el método trabaja mejor con datos centrados (PCA, SVM, modelos lineales regularizados).

### Ejercicio 3. PCA con una matriz 2×2

**Enunciado.** Σ = $\begin{pmatrix}4 & 2 \\ 2 & 3\end{pmatrix}$. Valores propios, vectores propios normalizados, nueva base y componentes necesarias para el 90 % de la varianza.

<!-- solución -->

**a) Valores propios.** Se resuelve det(Σ − λI) = 0:

$$
(4-\lambda)(3-\lambda) - 4 = \lambda^2 - 7\lambda + 8 = 0 \ \Rightarrow\ \lambda = \frac{7\pm\sqrt{17}}{2}
$$

**λ₁ = 5,562 y λ₂ = 1,438.** Suman 7 (la traza) y su producto es 8 (el determinante).

**b) Vectores propios.** Para λ₁, la primera fila de (Σ − λ₁I)v = 0 es:

- (4 − 5,562)·a + 2·b = 0, de donde b = 0,781·a.
- Con a = 1, v = (1; 0,781) y su norma es √(1 + 0,610) = 1,269.
- **v₁ = (0,788; 0,615)**

Para λ₂: (4 − 1,438)·a + 2·b = 0, de donde b = −1,281·a. Al normalizar, **v₂ = (0,615; −0,788)**.

Comprobación: v₁·v₂ = 0,788·0,615 − 0,615·0,788 = 0. El signo de cada vector es arbitrario.

**c) Nueva base.** Es {v₁, v₂}. Un dato centrado x se representa como (x·v₁, x·v₂), es decir:

- PC1 = 0,788·x₁ + 0,615·x₂
- PC2 = 0,615·x₁ − 0,788·x₂

En esa base la covarianza es diagonal, con λ₁ y λ₂: las componentes no están correlacionadas.

**d) Componentes.** PC1 explica 5,562/7 = 79,5 % y PC2 el 20,5 % restante. Con una no se llega al 90 %, así que hacen falta **las dos** y en este caso no hay reducción.

### Ejercicio 4. Varianza explicada

**Enunciado.** PC1 65 %, PC2 25 %, PC3 10 %.

- **a)** Calcula la varianza acumulada de las dos primeras componentes.
- **b)** ¿Cuántas hacen falta para conservar al menos el 90 %?
- **c)** ¿Qué ventajas tiene reducir la dimensión con PCA?
- **d)** ¿Cuándo no conviene aplicarlo?

<!-- solución -->

- **a)** 65 + 25 = **90 %**.
- **b)** Con una hay 65 % y con dos 90 %, que cumple “al menos el 90 %”. **Dos componentes.**
- **c) Ventajas:** entrenamiento más rápido, menos redundancia, menos ruido, menor riesgo de sobreajuste y posibilidad de visualizar.
- **d) Cuándo no:** si hay que interpretar las variables, si las relaciones no son lineales, si la varianza está repartida por igual, si las variables casi no están correlacionadas o si la información útil para clasificar está en direcciones de poca varianza.

### Ejercicio 5. Validación cruzada estratificada

**Enunciado.** 10 instancias, k = 5. Clase A: 1, 2, 4, 6, 8. Clase B: 3, 5, 7, 9, 10.

- **a)** Reparte los datos en 5 pliegues que mantengan la proporción de clases.
- **b)** ¿Cuántas veces se entrena el modelo y con cuántas instancias?
- **c)** Los aciertos de cada pliegue son 80 %, 70 %, 75 %, 85 % y 90 %. Calcula la media y la desviación típica.

<!-- solución -->

**a) Pliegues.** Hay 5 de cada clase, así que cada pliegue lleva una de A y una de B. Una solución válida entre muchas:

| Pliegue | IDs |
| --- | --- |
| 1 | 1, 3 |
| 2 | 2, 5 |
| 3 | 4, 7 |
| 4 | 6, 9 |
| 5 | 8, 10 |

**b)** El modelo se entrena **5 veces**, cada una con **8 instancias**, y se evalúa con las 2 restantes.

**c)** Media: (80 + 70 + 75 + 85 + 90)/5 = **80 %**. Desviaciones al cuadrado: 0, 100, 25, 25, 100; suman 250. σ = √(250/5) = **7,07 %**. Con N − 1 sería 7,91 %.

### Ejercicio 6. Holdout frente a validación cruzada

**Enunciado.** 1000 instancias. Método 1: holdout 80/20. Método 2: validación cruzada con k = 5.

- **a)** ¿Cuántas veces se entrena el modelo con cada método?
- **b)** En la validación cruzada, ¿cuántas instancias se usan para entrenar y cuántas para evaluar en cada iteración?
- **c)** Los aciertos de los pliegues son 78 %, 80 %, 77 %, 82 % y 79 %. Calcula la media y la desviación típica.
- **d)** ¿Qué ventajas tiene la validación cruzada frente a holdout?

<!-- solución -->

- **a)** Holdout entrena **1 vez**; la validación cruzada, **5 veces**. Si luego se reentrena el modelo definitivo con todos los datos, hay que sumar uno en cada caso.
- **b)** En cada iteración, **800 para entrenar y 200 para probar**.
- **c)** Media: (78 + 80 + 77 + 82 + 79)/5 = **79,2 %**. Cuadrados: 1,44 + 0,64 + 4,84 + 7,84 + 0,04 = 14,8. σ = √(14,8/5) = **1,72 %** (1,92 % con N − 1).
- **d)** La estimación no depende de un único reparto, todos los datos sirven para entrenar y para validar, y la desviación indica lo estable que es el modelo. A cambio cuesta k veces más.

### Ejercicio 7. Métricas binarias

**Enunciado.** TP = 40, TN = 50, FP = 10, FN = 20.

- **a)** Calcula la tasa de aciertos.
- **b)** Calcula la precisión.
- **c)** Calcula el recall.
- **d)** Calcula el F1.
- **e)** Interpreta el equilibrio entre precisión y recall.

<!-- solución -->

- **a)** Tasa de aciertos = 90/120 = **0,75**
- **b)** Precisión = 40/50 = **0,8**
- **c)** Recall = 40/60 = **0,667**
- **d)** F1 = 2·0,8·0,667/(0,8 + 0,667) = **0,727**. Comprobación: 80/(80 + 10 + 20) = 0,727.
- **e)** Es más preciso que exhaustivo. Cuando dice “positivo” acierta 8 de cada 10 veces, pero se le escapa un tercio de los positivos. Si interesa detectar más, conviene bajar el umbral.

### Ejercicio 8. Umbral de decisión

Un clasificador da estos resultados según el umbral:

| Umbral | Precisión | Recall |
| --- | --- | --- |
| 0,3 | 0,60 | 0,90 |
| 0,5 | 0,75 | 0,75 |
| 0,7 | 0,90 | 0,60 |

- **a)** Calcula el F1 con cada umbral.
- **b)** ¿Qué ocurre al subir el umbral?
- **c)** ¿Cuándo conviene un umbral bajo y cuándo uno alto?

<!-- solución -->

| Umbral | Precisión | Recall | F1 |
| --- | --- | --- | --- |
| 0,3 | 0,60 | 0,90 | 2·0,54/1,5 = **0,72** |
| 0,5 | 0,75 | 0,75 | **0,75** |
| 0,7 | 0,90 | 0,60 | 2·0,54/1,5 = **0,72** |

**b)** Al subir el umbral, el modelo es más exigente: aumenta la precisión y baja el recall. El F1 es máximo en 0,5, donde están equilibrados.

**c)** Umbral bajo cuando un falso negativo es grave: cribado de enfermedades o fraude que luego revisa una persona. Umbral alto cuando lo grave es el falso positivo: enviar correos a spam o bloquear cuentas automáticamente.

### Ejercicio 9. Contar a partir de las predicciones

**Enunciado.** 30 instancias con clase real y predicha.

| Real | Predicha | Instancias |
| --- | --- | --- |
| pos | pos | 1, 2, 9, 15, 16, 19, 21, 24, 25, 29 |
| neg | neg | 3, 6, 8, 12, 14, 17, 27 |
| pos | neg | 4, 10, 13, 18, 23, 30 |
| neg | pos | 5, 7, 11, 20, 22, 26, 28 |

Calcula la precisión, el recall y el F1.

<!-- solución -->

**Paso 1. Contar.**

|  | Instancias | Total |
| --- | --- | --- |
| TP (pos, pos) | 1, 2, 9, 15, 16, 19, 21, 24, 25, 29 | 10 |
| FN (pos, neg) | 4, 10, 13, 18, 23, 30 | 6 |
| FP (neg, pos) | 5, 7, 11, 20, 22, 26, 28 | 7 |
| TN (neg, neg) | 3, 6, 8, 12, 14, 17, 27 | 7 |

Suman 30.

**Paso 2.** Precisión = 10/17 = **0,588**. Recall = 10/16 = **0,625**. F1 = 20/(20 + 7 + 6) = **0,606**. La tasa de aciertos es 17/30 = 0,567, poco mejor que el azar.

### Ejercicio 10. Elegir entre dos clasificadores

**Enunciado.** Matrices $\begin{pmatrix}380 & 40 \\ 20 & 60\end{pmatrix}$ y $\begin{pmatrix}350 & 70 \\ 5 & 75\end{pmatrix}$. La primera fila son los negativos reales y la primera columna, los predichos negativos.

Calcula precisión, recall y F1 de los dos. ¿Cuál es mejor? ¿Cuál usarías si la clase positiva fuera una enfermedad grave?

<!-- solución -->

**Paso 1. Identificar.** Con ese orden, la matriz es $\begin{pmatrix}\mathrm{TN} & \mathrm{FP} \\ \mathrm{FN} & \mathrm{TP}\end{pmatrix}$.

|  | Clasificador 1 | Clasificador 2 |
| --- | --- | --- |
| TP, FP, FN | 60, 40, 20 | 75, 70, 5 |
| Precisión | 60/100 = 0,6 | 75/145 = 0,517 |
| Recall | 60/80 = 0,75 | 75/80 = 0,9375 |
| F1 | 120/180 = **0,667** | 150/225 = **0,667** |
| Tasa de aciertos | 440/500 = 0,88 | 425/500 = 0,85 |

**Resultado.** Empatan en F1. El primero es más preciso y el segundo detecta más positivos. Si la clase positiva es una enfermedad grave, conviene **el segundo**: deja escapar 5 enfermos en vez de 20. Sus falsos positivos se descartan después con más pruebas.

### Ejercicio 11. Matriz de cuatro clases

**Enunciado.** Filas = clase real, columnas = predicción.

|  | Pred. 1 | Pred. 2 | Pred. 3 | Pred. 4 | Total real |
| --- | --- | --- | --- | --- | --- |
| Real 1 | 210 | 23 | 12 | 2 | 247 |
| Real 2 | 4 | 185 | 23 | 12 | 224 |
| Real 3 | 12 | 21 | 190 | 2 | 225 |
| Real 4 | 4 | 14 | 5 | 281 | 304 |
| **Total predicho** | 230 | 243 | 230 | 297 | 1000 |

Calcula precisión, recall y F1 de cada clase, y la media ponderada de las tres métricas.

<!-- solución -->

**Precisión = diagonal / columna. Recall = diagonal / fila.**

| Clase | Precisión | Recall | F1 | Peso |
| --- | --- | --- | --- | --- |
| 1 | 210/230 = 0,913 | 210/247 = 0,850 | 0,881 | 0,247 |
| 2 | 185/243 = 0,761 | 185/224 = 0,826 | 0,792 | 0,224 |
| 3 | 190/230 = 0,826 | 190/225 = 0,844 | 0,835 | 0,225 |
| 4 | 281/297 = 0,946 | 281/304 = 0,924 | 0,935 | 0,304 |
| **Media ponderada** | **0,870** | **0,866** | **0,867** | 1 |

La precisión ponderada es 0,247·0,913 + 0,224·0,761 + 0,225·0,826 + 0,304·0,946 = 0,870. El recall ponderado coincide con la tasa de aciertos, 866/1000.

## Parte B. Preguntas de examen

### Ejercicio 12. Validación cruzada (2023, 0,75 puntos)

Describe la validación cruzada: para qué se usa y en qué consiste. ¿Cuándo es preferible el método holdout?

<!-- solución -->

**Respuesta modelo.** La validación cruzada sirve para estimar el rendimiento de un modelo sobre datos no vistos, y se usa sobre todo para comparar modelos y elegir hiperparámetros. Se dividen los datos en k partes, y k veces se entrena con k − 1 y se evalúa con la que queda, cambiándola cada vez. La estimación es la media de las k puntuaciones.

Holdout es preferible cuando hay **muchos datos**, porque una sola partición ya da una estimación fiable, o cuando entrenar es tan costoso que no compensa repetirlo k veces.

### Ejercicio 13. ¿Sobre qué clase es más fiable? (2023, 1 punto)

**Enunciado.** Filas = real, columnas = predicho.

|  | Pred. 1 | Pred. 2 | Pred. 3 | Total real |
| --- | --- | --- | --- | --- |
| Real 1 | 302 | 23 | 14 | 339 |
| Real 2 | 40 | 298 | 2 | 340 |
| Real 3 | 12 | 4 | 305 | 321 |
| **Total predicho** | 354 | 325 | 321 | 1000 |

¿Sobre cuál de las tres clases es más fiable el clasificador? Justifícalo intuitiva y cuantitativamente.

<!-- solución -->

**Intuitivamente.** Las tres clases tienen tamaño parecido. La fila y la columna de la clase 3 son las que menos errores tienen: 16 ejemplos de clase 3 mal clasificados y 16 de otras clases tomados por 3. La confusión principal está entre la 1 y la 2.

**Cuantitativamente.**

| Clase | Precisión | Recall | F1 |
| --- | --- | --- | --- |
| 1 | 302/354 = 0,853 | 302/339 = 0,891 | 0,872 |
| 2 | 298/325 = 0,917 | 298/340 = 0,876 | 0,896 |
| 3 | 305/321 = 0,950 | 305/321 = 0,950 | **0,950** |

**Resultado: la clase 3**, la mejor en las tres métricas.

### Ejercicio 14. Componentes principales (2025, 0,5 puntos)

**Afirmación:** “Las componentes principales son aquellas características originales que más influyen en las predicciones”.

¿Es correcta? Justifica la respuesta.

<!-- solución -->

**Falsa**, por dos razones. Las componentes principales no son características originales, sino **combinaciones lineales** de todas ellas. Y se ordenan por la **varianza** de los datos que recogen, sin tener en cuenta la variable que se predice ni ningún modelo.

### Ejercicio 15. ¿Supervisado o no supervisado? (2025, 0,5 puntos)

¿El análisis de componentes principales es una técnica de aprendizaje supervisado o no supervisado?

<!-- solución -->

**No supervisado.** PCA solo usa la matriz de características (su covarianza). No intervienen las etiquetas.

### Ejercicio 16. Intercambiar positiva y negativa (2025, 0,5 puntos)

**Afirmación:** “Si la clase positiva se considera negativa y viceversa, la precisión pasa a ser el recall y viceversa”.

¿Es correcta? Justifica la respuesta.

<!-- solución -->

**Falsa.** Al intercambiar las clases, TP pasa a ser TN y FP pasa a ser FN, y al revés:

- La nueva precisión es TN/(TN + FN), que no es el recall TP/(TP + FN).
- El nuevo recall es TN/(TN + FP), la especificidad, que no es la precisión TP/(TP + FP).

**Contraejemplo** con TP = 40, TN = 50, FP = 10, FN = 20: P = 0,8 y R = 0,667. Tras el cambio, P = 50/70 = 0,714 y R = 50/60 = 0,833.

Lo que sí intercambia precisión y recall es trasponer la matriz, es decir, cambiar clase real por clase predicha.

### Ejercicio 17. Matriz de tres clases (2025, 1 punto)

Con esta matriz de confusión (filas = clase real, columnas = predicción):

|  | Pred. 1 | Pred. 2 | Pred. 3 | Total real |
| --- | --- | --- | --- | --- |
| Real 1 | 255 | 32 | 11 | 298 |
| Real 2 | 22 | 325 | 3 | 350 |
| Real 3 | 27 | 25 | 300 | 352 |
| **Total predicho** | 304 | 382 | 314 | 1000 |

- **a)** Calcula la tasa de aciertos.
- **b)** Calcula el F1 de la clase 2.
- **c)** Calcula el promedio ponderado del recall.

<!-- solución -->

**a) Tasa de aciertos:** (255 + 325 + 300)/1000 = **0,88**.

**b) F1 de la clase 2:** P = 325/382 = 0,851 y R = 325/350 = 0,929. F1 = 2·325/(382 + 350) = 650/732 = **0,888**.

**c) Recall ponderado:**

$$
\frac{298}{1000}\cdot\frac{255}{298} + \frac{350}{1000}\cdot\frac{325}{350} + \frac{352}{1000}\cdot\frac{300}{352} = \frac{880}{1000} = 0{,}88
$$

Los totales de fila se cancelan, y por eso **coincide con la tasa de aciertos**. Conviene escribirlo: ahorra cuentas y demuestra que se entiende.

## Errores que más puntos cuestan

- [ ] Cambiar filas por columnas al calcular precisión y recall.
- [ ] No comprobar qué representa cada fila antes de identificar TP, FP, FN y TN.
- [ ] Usar la media aritmética en lugar de la armónica en F1.
- [ ] Olvidar normalizar los vectores propios.
- [ ] Decir que se ajustan hiperparámetros con el conjunto de test.
