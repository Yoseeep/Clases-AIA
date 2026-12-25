En los tres exámenes de clase (2023, 2024 y 2025) hay código de scikit-learn que aplica este tema, y en 2023 y 2025 cae además un ejercicio con una **matriz de confusión de tres clases**. También se han preguntado PCA y validación cruzada.

## 1. Fases de un proyecto de aprendizaje

1. Entender el problema y elegir la métrica que importa.
2. Obtener y explorar los datos.
3. **Separar el conjunto de test** y no volver a mirarlo hasta el final.
4. Preprocesar.
5. Entrenar varios modelos y ajustar sus hiperparámetros con validación.
6. Evaluar una vez en test.
7. Poner en marcha y vigilar.

**Regla de oro:** todo lo que se aprende de los datos (medias, mínimos, componentes, categorías) se calcula **solo con entrenamiento** y luego se aplica a validación y test. Si no, hay fuga de información (*data leakage*) y la estimación sale optimista. Un `Pipeline` de scikit-learn lo garantiza.

## 2. Preprocesado

### 2.1 Valores faltantes

| Opción | Cuándo |
| --- | --- |
| Eliminar filas | Hay pocas afectadas |
| Eliminar la columna | Faltan casi todos sus valores |
| Imputar la media | Numérica, distribución simétrica y sin atípicos |
| Imputar la mediana | Numérica con atípicos o asimétrica |
| Imputar el más frecuente | Categórica |
| Imputar con un modelo (kNN, regresión) | Hay relación con otras columnas |
| Añadir una columna indicadora | Que falte el dato ya es informativo |

### 2.2 Características categóricas

- **Codificación ordinal:** un entero por categoría. Solo si hay un orden real (bajo < medio < alto).
- **One-hot:** una columna 0/1 por categoría. Para categorías sin orden (color, ciudad).

Codificar rojo = 0, verde = 1, azul = 2 haría creer al modelo que el azul está más lejos del rojo que el verde.

### 2.3 Escalado

$$
x'_{minmax} = \frac{x-x_{min}}{x_{max}-x_{min}}, \qquad z = \frac{x-\mu}{\sigma}
$$

|  | Min-max | Estandarización |
| --- | --- | --- |
| Resultado | Entre 0 y 1 | Media 0 y desviación 1 |
| Atípicos | Muy sensible: uno solo aplasta al resto | Menos sensible |
| Uso típico | Se necesita un rango fijo (píxeles) | Modelos lineales, SVM, PCA |

Necesitan escalado kNN, SVM, PCA y los modelos entrenados con descenso por el gradiente o con regularización. No lo necesitan los árboles ni los Random Forest, porque solo comparan cada característica con un umbral.

> **Detalle de cálculo.** La desviación típica poblacional divide por N y es la que usa `StandardScaler`. La muestral divide por N − 1 y es la que da `.std()` en pandas. Indica cuál usas.

## 3. Análisis de componentes principales (PCA)

### 3.1 Idea

PCA busca **nuevas direcciones perpendiculares entre sí**, ordenadas de más a menos varianza de los datos. Proyectando sobre las primeras se reduce la dimensión perdiendo la menor información posible.

- Cada componente es una **combinación lineal** de las características originales, no una de ellas.
- Es **no supervisado**: no usa las etiquetas y.

![Nube de puntos con la primera componente principal en la dirección de máxima varianza y la segunda perpendicular](./figuras/t3_pca.png)

### 3.2 Algoritmo

1. Centrar los datos restando la media de cada característica (y dividir por σ si tienen escalas distintas).
2. Calcular la matriz de covarianza:

$$
\Sigma = \frac{1}{N}X^TX
$$

3. Calcular sus valores propios λ y sus vectores propios v, que cumplen Σv = λv.
4. Ordenarlos de mayor a menor λ. El vector propio de mayor λ es la primera componente.
5. Formar W con los k primeros como columnas y proyectar:

$$
X_{nuevo} = X\,W
$$

Dividir por N o por N − 1 en el paso 2 cambia los λ, pero no las direcciones ni los porcentajes. En la práctica se usa la descomposición en valores singulares (SVD) de X, que da las mismas direcciones con más estabilidad numérica.

### 3.3 Cuántas componentes elegir

La varianza explicada por la componente i es:

$$
\frac{\lambda_i}{\sum_j \lambda_j}
$$

Se toma el menor k cuya varianza acumulada alcance el objetivo, por ejemplo el 90 %. También vale buscar el “codo” en la gráfica o tratar k como hiperparámetro.

### 3.4 Valores propios de una matriz 2×2

Es lo que se hace a mano. Para $\begin{pmatrix}a & b \\ b & d\end{pmatrix}$:

$$
\lambda^2 - (a+d)\,\lambda + (ad-b^2) = 0
$$

Es λ² − traza·λ + determinante = 0. Después se resuelve (Σ − λI)v = 0 y se divide v por su norma. Comprobaciones: los λ suman la traza, su producto es el determinante y los dos vectores propios son perpendiculares.

### 3.5 Ventajas y límites

**A favor:** acelera el entrenamiento, elimina redundancia entre variables correlacionadas, reduce ruido y permite dibujar los datos en 2D.

**En contra:** las componentes son difíciles de interpretar, solo capta relaciones lineales, es sensible a la escala, y la dirección con más varianza no tiene por qué ser la que mejor separa las clases.

## 4. Evaluar bien: cómo repartir los datos

Evaluar con los datos de entrenamiento no sirve: un modelo que los memorice sacaría un 100 %.

| Conjunto | Para qué |
| --- | --- |
| Entrenamiento | Aprender los parámetros (los pesos w) |
| Validación | Elegir modelo e hiperparámetros (λ, k, C) |
| Test | Estimación final, **una sola vez** |

### 4.1 Holdout

Un único reparto, por ejemplo 80/20. Es rápido y adecuado con **muchos datos** o modelos muy caros de entrenar. Su inconveniente es que el resultado depende del reparto que haya tocado.

### 4.2 Validación cruzada con k pliegues

1. Dividir los datos en k partes de tamaño parecido.
2. Repetir k veces: entrenar con k − 1 partes y evaluar con la restante.
3. Dar la media de las k puntuaciones y su desviación típica.

Cada ejemplo se usa para validar exactamente una vez y para entrenar k − 1 veces. Lo habitual es k = 5 o k = 10. Cuesta k entrenamientos, pero la estimación es más estable. Es preferible con **pocos datos**.

### 4.3 Variantes

| Método | En qué consiste |
| --- | --- |
| Estratificado | Cada pliegue conserva las proporciones de clases. Imprescindible con clases desbalanceadas |
| Dejar uno fuera (LOO) | k = N. Aprovecha todos los datos, pero hay que entrenar N veces |
| Divisiones aleatorias (ShuffleSplit) | Varios repartos independientes. Un ejemplo puede no salir nunca en validación |
| Bootstrap | Se muestrean N ejemplos con reemplazo para entrenar y se evalúa con los que no han salido, cerca del 36,8 % |

### 4.4 Ajuste de hiperparámetros

- **GridSearchCV:** prueba todas las combinaciones de una rejilla.
- **RandomizedSearchCV:** prueba un número fijo de combinaciones al azar. Mejor cuando hay muchos hiperparámetros.

Con 4 valores de C, 3 de γ y 5 pliegues se hacen 4·3·5 = 60 entrenamientos, más uno final con todos los datos de entrenamiento y la mejor combinación.

## 5. Métricas de clasificación binaria

### 5.1 Matriz de confusión

|  | Predicho positivo | Predicho negativo |
| --- | --- | --- |
| **Real positivo** | TP | FN |
| **Real negativo** | FP | TN |

La segunda letra dice lo que predijo el modelo y la primera, si acertó. FN: predijo negativo y se equivocó.

> **Trampa.** El orden de filas y columnas cambia de un ejercicio a otro. Scikit-learn pone primero la clase 0, así que su matriz es $\begin{pmatrix}\mathrm{TN} & \mathrm{FP} \\ \mathrm{FN} & \mathrm{TP}\end{pmatrix}$. Lee siempre qué representa cada una.

### 5.2 Las métricas

$$
Acc = \frac{TP+TN}{TP+TN+FP+FN}, \quad P = \frac{TP}{TP+FP}, \quad R = \frac{TP}{TP+FN}, \quad F_1 = \frac{2PR}{P+R}, \quad FPR = \frac{FP}{FP+TN}
$$

| Métrica | Pregunta que responde | Prioritaria cuando |
| --- | --- | --- |
| Tasa de aciertos | ¿Qué proporción acierto en total? | Clases equilibradas y errores de coste parecido |
| Precisión | De los que marco como positivos, ¿cuántos lo son? | Un falso positivo es caro (mandar a spam un correo importante) |
| Recall o sensibilidad | De los positivos reales, ¿cuántos detecto? | Un falso negativo es caro (no detectar una enfermedad) |
| F1 | ¿Hay equilibrio entre precisión y recall? | Clases desbalanceadas |
| FPR | De los negativos reales, ¿cuántos marco por error? | Para la curva ROC |

F1 es la **media armónica**: si una de las dos es baja, F1 es baja. Con P = 1 y R = 0,1 la media aritmética sería 0,55 y F1 es 0,18. También se puede calcular directamente:

$$
F_1 = \frac{2\,TP}{2\,TP+FP+FN}
$$

**Por qué no basta la tasa de aciertos.** Con 990 positivos y 10 negativos, decir siempre “positivo” acierta el 99 % y no sirve para nada.

**Ejemplo de clase (spam, 20 correos).** TP = 6, FP = 2, TN = 9, FN = 3. Aciertos 15/20 = 0,75; P = 6/8 = 0,75; R = 6/9 = 0,667; F1 = 0,706; FPR = 2/11 = 0,18.

### 5.3 El umbral

Muchos modelos dan una probabilidad y se predice positivo si supera un umbral, normalmente 0,5.

- **Subir el umbral:** se marcan menos positivos. El recall baja o se mantiene, y la precisión suele subir.
- **Bajar el umbral:** se marcan más positivos. El recall sube o se mantiene, y la precisión suele bajar.

### 5.4 Curvas ROC y PR

- **Curva ROC:** para cada umbral, un punto con FPR en el eje horizontal y recall en el vertical. El ideal es la esquina superior izquierda. La diagonal equivale a elegir al azar.
- **Curva PR:** recall en horizontal y precisión en vertical. El ideal es la esquina superior derecha. Es más informativa si hay pocos positivos.
- **AUC:** área bajo la curva ROC. Vale 1 si es perfecto y 0,5 si es azar. Es la probabilidad de que el modelo puntúe más alto a un positivo elegido al azar que a un negativo elegido al azar.

En el ejemplo del spam, el umbral 0,5 da el punto (2/11, 6/9). Al bajar a 0,25 pasa a (4/11, 7/9): detecta un spam más a cambio de dos falsos positivos más.

![Puntos de la curva ROC del detector de spam para los umbrales 0,5 y 0,25](./figuras/t3_roc.png)

## 6. Métricas con más de dos clases

Con filas = clase real y columnas = clase predicha, cada clase se trata como positiva y las demás como negativas:

- **Precisión de i** = elemento de la diagonal / suma de su **columna**.
- **Recall de i** = elemento de la diagonal / suma de su **fila**.
- **F1 de i** = 2PR/(P + R).
- **Tasa de aciertos** = suma de la diagonal / total.

> **Regla para recordarlo.** La precisión mira lo *predicho* (columna) y el recall lo *real* (fila). Si el enunciado pone la clase real en las columnas, se intercambian.

Para resumir en un número:

| Promedio | Cómo |
| --- | --- |
| Macro | Media simple de las clases. Todas pesan igual |
| Ponderado | Media con peso = ejemplos reales de cada clase / total |
| Micro | Se suman TP, FP y FN de todas las clases y se calcula una vez |

$$
M_{ponderada} = \sum_i \frac{|C_i|}{N}\,M_i
$$

**Atajo para el examen:** el recall ponderado siempre coincide con la tasa de aciertos, porque los totales de fila se cancelan.

## 7. Todo junto en scikit-learn

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0)

prepro = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     columnas_numericas),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")),
     columnas_categoricas),
])

modelo = make_pipeline(prepro, LogisticRegression(max_iter=1000))
rejilla = {"logisticregression__C": [0.01, 0.1, 1, 10]}
busqueda = GridSearchCV(modelo, rejilla, cv=5, scoring="f1_weighted")
busqueda.fit(X_train, y_train)          # preprocesado y ajuste, solo con train

print(busqueda.best_params_)
print(classification_report(y_test, busqueda.predict(X_test)))
```

El preprocesado va **dentro** del pipeline para que, en cada pliegue, las medianas y las medias se calculen sin ver los datos de validación.

## 8. Antes de dar el tema por sabido

- [ ] Elijo entre media, mediana y moda, y entre ordinal y one-hot, y lo justifico.
- [ ] Escribo las fórmulas de min-max y estandarización.
- [ ] Hago PCA a mano con una matriz 2×2 y elijo el número de componentes.
- [ ] Explico holdout y validación cruzada, y cuándo conviene cada uno.
- [ ] Distingo validación de test.
- [ ] Calculo precisión, recall y F1 por clase con una matriz 3×3, sin confundir filas y columnas.
- [ ] Explico qué pasa con precisión y recall al mover el umbral.
