Reúne las preguntas de este tema en los exámenes de 2023, 2024 y 2025, más una selección de los cuadernos de prácticas. Todas las salidas de NumPy y pandas se han comprobado ejecutando el código.

**Cómo usarlo:** tapa la solución, escribe primero la forma (`shape`) del resultado y después los valores.

## Bloque A. NumPy

### Ejercicio 1. Productos, máscaras y medias (examen marzo 2023, 1 punto)

```python
A = np.array([[3,1,2],[4,1,9],[9,8,6],[3,5,1]])
B = np.array([0,2,1,3])
C = np.array([2,-1,0])
```

Indica el resultado de `np.dot(A,C)`, `np.dot(B,A)`, `A[3,C>=0]`, `A[B]`, `A[B,C>0]` y `np.mean(A,axis=1)`.

<!-- solución -->

**Teoría que se usa.** En `np.dot` las dimensiones interiores deben coincidir. Una máscara booleana selecciona las posiciones con True. Un array de enteros selecciona filas en ese orden. A tiene forma (4,3), B tiene forma (4,) y C tiene forma (3,).

**a) `np.dot(A,C)`**: (4,3)·(3,) da (4,). Es cada fila de A por C.

- Fila 0: 3·2 + 1·(−1) + 2·0 = 5
- Fila 1: 4·2 + 1·(−1) + 9·0 = 7
- Fila 2: 9·2 + 8·(−1) + 6·0 = 10
- Fila 3: 3·2 + 5·(−1) + 1·0 = 1

**Resultado:** `[5, 7, 10, 1]`

**b) `np.dot(B,A)`**: (4,)·(4,3) da (3,). Es B por cada columna de A.

- Columna 0: 0·3 + 2·4 + 1·9 + 3·3 = 26
- Columna 1: 0·1 + 2·1 + 1·8 + 3·5 = 25
- Columna 2: 0·2 + 2·9 + 1·6 + 3·1 = 27

**Resultado:** `[26, 25, 27]`

**c) `A[3,C>=0]`**: `C>=0` es `[True, False, True]`. De la fila 3, que es `[3,5,1]`, quedan las columnas 0 y 2.

**Resultado:** `[3, 1]`

**d) `A[B]`**: filas 0, 2, 1 y 3, en ese orden.

**Resultado:** `[[3,1,2],[9,8,6],[4,1,9],[3,5,1]]`

**e) `A[B,C>0]`**: `C>0` es `[True, False, False]`, es decir, la columna 0. Se toma la columna 0 de las filas 0, 2, 1 y 3.

**Resultado:** `[3, 9, 4, 3]`, de forma (4,). Sale un vector y no una matriz, porque las dos listas de índices se emparejan.

**f) `np.mean(A,axis=1)`**: una media por fila: 6/3, 14/3, 23/3 y 9/3.

**Resultado:** `[2, 4.667, 7.667, 3]`

### Ejercicio 2. Traspuesta, máscaras y argmin (examen marzo 2024, 1 punto)

```python
A = np.array([[2,1,3,3],[3,4,-2,7],[8,-1,8,6]])   # (3,4)
B = np.array([-2,2,-1,3])                         # (4,)
C = np.array([1,2,0])                             # (3,)
```

Indica el resultado de `np.dot(A.T,C)`, `A[C][:2,B>0]` y `np.argmin(A,axis=1)`.

<!-- solución -->

**a) `np.dot(A.T,C)`**: `A.T` es (4,3) y C es (3,), así que da (4,). Cada fila de `A.T` es una columna de A.

- Columna 0 de A: 2·1 + 3·2 + 8·0 = 8
- Columna 1: 1·1 + 4·2 + (−1)·0 = 9
- Columna 2: 3·1 + (−2)·2 + 8·0 = −1
- Columna 3: 3·1 + 7·2 + 6·0 = 17

**Resultado:** `[8, 9, -1, 17]`

**b) `A[C][:2,B>0]`**: se resuelve por partes, de izquierda a derecha.

1. `A[C]` toma las filas 1, 2 y 0: `[[3,4,-2,7],[8,-1,8,6],[2,1,3,3]]`.
2. `:2` se queda con las dos primeras de ese resultado.
3. `B>0` es `[False, True, False, True]`: columnas 1 y 3.

**Resultado:** `[[4,7],[-1,6]]`

**c) `np.argmin(A,axis=1)`**: la **posición** del mínimo de cada fila. Los mínimos son 1 (posición 1), −2 (posición 2) y −1 (posición 1).

**Resultado:** `[1, 2, 1]`

### Ejercicio 3. Filtros y recuentos (examen marzo 2025, 1 punto)

```python
A = np.array([[3,1,0],[3,-6,-2],[-4,3,5],[-2,-9,1]])
B = np.arange(16).reshape(4,4)
```

Indica el resultado de `A[2:,A[1]<0]`, `(A[A[0]]>0).sum(axis=1)` y `np.dot(np.min(B,axis=0),np.max(B,axis=1))`.

<!-- solución -->

**a) `A[2:,A[1]<0]`**: `A[1]` es `[3,-6,-2]`, y la condición da `[False, True, True]`. Se toman las filas 2 y 3, columnas 1 y 2.

**Resultado:** `[[3,5],[-9,1]]`

**b) `(A[A[0]]>0).sum(axis=1)`**

1. `A[0]` es `[3,1,0]` y se usa como lista de filas.
2. `A[A[0]]` son las filas 3, 1 y 0: `[[-2,-9,1],[3,-6,-2],[3,1,0]]`.
3. `>0` da True en los positivos, y al sumar por filas se cuentan: 1, 1 y 2. El 0 no es positivo.

**Resultado:** `[1, 1, 2]`

**c) `np.dot(np.min(B,axis=0),np.max(B,axis=1))`**: B contiene del 0 al 15 en 4 filas.

- Mínimo de cada columna: `[0,1,2,3]`
- Máximo de cada fila: `[3,7,11,15]`
- Producto escalar: 0·3 + 1·7 + 2·11 + 3·15 = 7 + 22 + 45

**Resultado:** `74`

### Ejercicio 4. Vectorizar el descenso por el gradiente (examen marzo 2024, 1,5 puntos)

La actualización batch en regresión lineal es la siguiente. Escríbela en NumPy con **una única fórmula** para todo el vector w, con X (unos en la primera columna) e y ya dados.

$$
w_i \leftarrow w_i + \eta \sum_{j=1}^{N} x_i^{(j)}\left(y^{(j)} - h_w(x^{(j)})\right), \qquad 0 \le i \le n
$$

<!-- solución -->

**Paso 1. Predicciones.** `np.dot(X, w)` tiene forma (N, n+1)·(n+1,) = (N,): todas las predicciones a la vez.

**Paso 2. Errores.** `y - np.dot(X, w)` también es (N,).

**Paso 3. Sumatorio.** Para cada peso i hay que multiplicar los errores por la columna i de X y sumar. Eso es el vector de errores por cada columna: (N,)·(N, n+1) = (n+1,).

```python
w = w + eta * np.dot(y - np.dot(X, w), X)
# equivalente: w = w + eta * X.T @ (y - X @ w)
```

**Comprobación:** el resultado tiene la misma forma que w, como debe ser.

### Ejercicio 5. Operaciones sin bucles (cuaderno de NumPy)

Resuelve cada apartado con NumPy y sin escribir ningún bucle:

- **a)** Normalizar una matriz para que su mínimo sea 0 y su máximo 1.
- **b)** Crear una matriz n×n con unos en el borde y ceros dentro.
- **c)** Crear un tablero de ajedrez 8×8 con ceros y unos.
- **d)** Ordenar un array de nombres según otro array de edades.
- **e)** Cambiar el signo de los elementos entre 3 y 8.

<!-- solución -->

**a) Normalizar una matriz para que su mínimo sea 0 y su máximo 1.**

```python
M = np.array([[1,4,-4,-4],[4,1,-5,1],[2,-3,0,-4]])
N = (M - M.min()) / (M.max() - M.min())
```

El mínimo es −5 y el máximo 4, así que el rango es 9. El primer elemento queda (1+5)/9 = 0,667.

**b) Matriz n×n con unos en el borde y ceros dentro.**

```python
def borde(n):
    M = np.ones((n, n))
    M[1:-1, 1:-1] = 0      # todo menos la primera y la última fila y columna
    return M
```

**c) Tablero de ajedrez 8×8.**

```python
M = np.zeros((8, 8), dtype=int)
M[::2, ::2] = 1            # filas pares, columnas pares
M[1::2, 1::2] = 1          # filas impares, columnas impares
```

**d) Nombres ordenados por edad.** `np.argsort(edades)` da las posiciones de menor a mayor edad, que se usan como índice:

```python
nombres[np.argsort(edades)]
```

**e) Cambiar el signo de los elementos entre 3 y 8.**

```python
M = np.where((M >= 3) & (M <= 8), -M, M)
```

Se usa `&` y no `and`, porque la comparación se hace elemento a elemento, y los paréntesis son obligatorios.

## Bloque B. pandas

### Ejercicio 6. Selección y valores faltantes (examen marzo 2024, 1 punto)

```python
d = {"X": {"A": 71, "B": -45},
     "Y": {"B": 23, "C": 41, "D": 78},
     "Z": {"A": 9, "D": 5}}
datos = pd.DataFrame(d)
```

Indica el resultado de `datos[:"C"].iloc[1:,:-1]`, `datos.isnull().sum()` y `datos["Z"] = datos["Z"].fillna(datos["Z"].mean())`.

<!-- solución -->

**Paso previo: dibujar el DataFrame.** Las claves externas son columnas, las internas son el índice, y lo que falta es NaN.

|  | X | Y | Z |
| --- | --- | --- | --- |
| A | 71 | NaN | 9 |
| B | −45 | 23 | NaN |
| C | NaN | 41 | NaN |
| D | NaN | 78 | 5 |

**a) `datos[:"C"].iloc[1:,:-1]`**

1. `datos[:"C"]` es slicing por etiqueta e **incluye** C: filas A, B y C.
2. `.iloc[1:, :-1]` va por posición: quita la primera fila (A) y la última columna (Z).

|  | X | Y |
| --- | --- | --- |
| B | −45 | 23 |
| C | NaN | 41 |

**b) `datos.isnull().sum()`**: faltantes por columna. **Resultado:** X = 2, Y = 1, Z = 2.

**c) `datos["Z"] = datos["Z"].fillna(datos["Z"].mean())`**: la media ignora los NaN, así que es (9 + 5)/2 = 7. La columna Z pasa a ser 9, 7, 7, 5. La instrucción es una asignación: modifica `datos` y no muestra nada.

### Ejercicio 7. Un DataFrame paso a paso (examen marzo 2025, 1 punto)

```python
d = {"Edad": {"Juan":24, "Luis":29, "Eva":21, "Ana":18},
     "Teléfono": {"Jose":3456, "Juan":9921, "Eva":1223, "Inés":5111},
     "Salario": {"Juan":1200, "Eva":2200, "Inés":1600, "Luis":1300},
     "Hijos": {"Juan":0, "Inés":1, "Eva":4, "Luis":0, "Pedro":3, "Jose":2}}
```

Indica cómo va quedando `DF` después de cada operación:

```python
DF = pd.DataFrame(d, index=["Inés","Eva","Jose","Pedro"])
DF["Ratio"] = DF["Salario"]/DF["Hijos"]
DF.drop("Pedro", inplace=True)
DF["Edad"] = DF["Edad"].fillna(20)
DF["Salario"] = DF["Salario"].fillna(DF["Salario"].mean())
```

Después, indica el resultado de `DF.loc[:"Eva"].iloc[1:,:-1]` y de `DF.isnull().sum()`.

<!-- solución -->

**Paso 1. `DF = pd.DataFrame(d, index=["Inés","Eva","Jose","Pedro"])`**. Solo aparecen esas cuatro filas, en ese orden. Juan, Luis y Ana se descartan.

**Paso 2. `DF["Ratio"] = DF["Salario"]/DF["Hijos"]`**. 1600/1 = 1600 y 2200/4 = 550. Con salario NaN, el resultado es NaN.

|  | Edad | Teléfono | Salario | Hijos | Ratio |
| --- | --- | --- | --- | --- | --- |
| Inés | NaN | 5111 | 1600 | 1 | 1600 |
| Eva | 21 | 1223 | 2200 | 4 | 550 |
| Jose | NaN | 3456 | NaN | 2 | NaN |
| Pedro | NaN | NaN | NaN | 3 | NaN |

**Paso 3. `DF.drop("Pedro", inplace=True)`**. Desaparece la fila de Pedro.

**Paso 4. `fillna(20)` en Edad**. Inés y Jose pasan a tener 20.

**Paso 5. `fillna` con la media en Salario**. La media de 1600 y 2200 es 1900, que se asigna a Jose.

|  | Edad | Teléfono | Salario | Hijos | Ratio |
| --- | --- | --- | --- | --- | --- |
| Inés | 20 | 5111 | 1600 | 1 | 1600 |
| Eva | 21 | 1223 | 2200 | 4 | 550 |
| Jose | 20 | 3456 | 1900 | 2 | NaN |

> **Trampa:** el Ratio de Jose **sigue siendo NaN**. Se calculó antes de rellenar el salario y pandas no recalcula columnas como una hoja de cálculo.

**`DF.loc[:"Eva"].iloc[1:,:-1]`**: `loc[:"Eva"]` da Inés y Eva; `iloc[1:]` deja solo Eva; `:-1` quita Ratio.

**Resultado:** la fila de Eva con Edad 21, Teléfono 1223, Salario 2200 e Hijos 4.

**`DF.isnull().sum()`**: todo 0 salvo Ratio, que vale 1.

### Ejercicio 8. Notas ponderadas (cuaderno de pandas)

Por alumno hay `Ev1_Practica`, `Ev1_Teoria`, `Ev2_Practica` y `Ev2_Teoria`. La teoría pesa un 65 % y la práctica un 35 %. Aprueba quien tiene al menos 5 en teoría y en práctica en ambas evaluaciones.

<!-- solución -->

```python
practica = df[["Ev1_Practica", "Ev2_Practica"]]
teoria   = df[["Ev1_Teoria", "Ev2_Teoria"]]

df["Notas_Finales"] = 0.35*practica.mean(axis=1) + 0.65*teoria.mean(axis=1)

notas = ["Ev1_Practica","Ev1_Teoria","Ev2_Practica","Ev2_Teoria"]
todo_aprobado = (df[notas] >= 5).all(axis=1)
df["Estado_Final"] = np.where(todo_aprobado, "Aprobado", "Suspenso")
```

**Ejemplo a mano.** Con notas 8, 6, 7 y 5: práctica media 7,5, teoría media 5,5, y nota final 0,35·7,5 + 0,65·5,5 = 6,2. Todas son al menos 5, así que aprueba. Con 4, 9, 9 y 9 la nota final es 8,125, pero suspende por el 4.

> **Corrección al cuaderno.** En `ejercicios_pandas_enunciado.ipynb` el estado se calcula comparando con 5 las medias **ya multiplicadas** por 0,35 y 0,65. La práctica ponderada nunca pasa de 3,5, así que esa versión suspende a todo el mundo. Hay que comparar las notas sin ponderar.

### Ejercicio 9. Agrupar y unir (propio)

Con esta tabla en el DataFrame `ped`:

| cliente | zona | importe |
| --- | --- | --- |
| Ana | Sur | 20 |
| Luis | Norte | 50 |
| Ana | Sur | 30 |
| Eva | Sur | 10 |
| Luis | Norte | 70 |

- **a)** Obtén la media y la suma del importe por zona.
- **b)** Quédate con los pedidos del Sur de más de 15.
- **c)** Une `ped` con una tabla `edades` que solo tiene a Ana (21) y a Eva (30). ¿Qué cambia entre `how="left"` y `how="inner"`?

<!-- solución -->

**a) `ped.groupby("zona")["importe"].agg(["mean","sum"])`**: Norte tiene 50 y 70 (media 60, suma 120); Sur tiene 20, 30 y 10 (media 20, suma 60).

**b) `ped[(ped["importe"]>15) & (ped["zona"]=="Sur")]`**: las dos filas de Ana.

**c)** Si `edades` contiene solo a Ana (21) y Eva (30), `pd.merge(ped, edades, on="cliente", how="left")` conserva las cinco filas y deja NaN en la edad de Luis. Con `how="inner"`, las dos filas de Luis desaparecen.

## Bloque C. scikit-learn

### Ejercicio 10. Regresión logística de principio a fin (exámenes 2023 y 2024, 1 punto)

**Pasos para obtener un modelo de regresión logística sobre X, y con hiperparámetros por defecto, y su rendimiento estimado.**

<!-- solución -->

1. Separar entrenamiento y prueba, con estratificación por ser clasificación.
2. Ajustar un escalador **solo** con entrenamiento y transformar ambos conjuntos.
3. Entrenar con los datos de entrenamiento escalados.
4. Evaluar con los datos de prueba escalados.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

esc = StandardScaler().fit(X_train)
modelo = LogisticRegression().fit(esc.transform(X_train), y_train)
rendimiento = modelo.score(esc.transform(X_test), y_test)
```

**Qué justificar por escrito:** se evalúa con datos no usados para aprender; se escala porque la regresión logística se optimiza de forma iterativa y scikit-learn la regulariza por defecto; y se escala la prueba con la media y desviación de entrenamiento.

### Ejercicio 11. Pipeline de preprocesado (examen marzo 2025, 1 punto)

**`Datos` tiene la columna "A", numérica con faltantes (rellenar con la media y llevar a \[0, 1\]), y la "B", simbólica sin orden (rellenar con el más frecuente y pasar a numérica).**

<!-- solución -->

**Decisiones:** media → `SimpleImputer(strategy="mean")`. Entre 0 y 1 → `MinMaxScaler`. Más frecuente → `SimpleImputer(strategy="most_frequent")`. Categórica **sin orden** → `OneHotEncoder`; un código ordinal inventaría un orden que no existe.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

num = Pipeline([("imputa", SimpleImputer(strategy="mean")),
                ("escala", MinMaxScaler())])
cat = Pipeline([("imputa", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(sparse_output=False,
                                         handle_unknown="ignore"))])

prepro = ColumnTransformer([("num", num, ["A"]), ("cat", cat, ["B"])])
resultado = prepro.fit_transform(Datos)     # array de NumPy
```

**Comprobación con un ejemplo.** A = 10, NaN, 30, 20 y B = rojo, azul, NaN, rojo. La media de A es 20 y el más frecuente de B es rojo. El resultado, con columnas A, azul y rojo, es:

| A escalada | azul | rojo |
| --- | --- | --- |
| 0 | 0 | 1 |
| 0,5 | 1 | 0 |
| 1 | 0 | 1 |
| 0,5 | 0 | 1 |

### Ejercicio 12. Random forest con ajuste (examen marzo 2025, 1 punto)

**Buscar el mejor número de árboles y profundidad máxima, estimar el rendimiento y predecir datos nuevos.**

<!-- solución -->

```python
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# 1. Reservar un conjunto de prueba que no interviene en el ajuste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Valores candidatos
rejilla = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}

# 3. Búsqueda con validación cruzada
busqueda = GridSearchCV(RandomForestClassifier(random_state=42),
                        rejilla, cv=5, scoring="accuracy")
busqueda.fit(X_train, y_train)
mejor = busqueda.best_estimator_

# 4. Rendimiento estimado
rendimiento = mejor.score(X_test, y_test)

# 5. Predicciones sobre datos nuevos
predicciones = mejor.predict(X_nuevos)
```

**Cuántos entrenamientos se hacen:** 3 · 4 = 12 combinaciones por 5 pliegues son 60, más el reentrenamiento final de la mejor, 61.

**Qué justificar:** los hiperparámetros se eligen con validación cruzada dentro de entrenamiento, y el rendimiento se da sobre la prueba. No hace falta escalar, porque los árboles comparan cada característica con un umbral y no les afecta la escala.
