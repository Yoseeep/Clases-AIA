En el examen este tema cae como «indica el resultado de esta operación» (NumPy y pandas) y «describe la secuencia de pasos en scikit-learn». Lo que hay que dominar es el indexado, el significado de `axis` y el orden correcto de `fit`, `transform` y `predict`.

## 1. NumPy

### 1.1 Arrays, forma y ejes

Un array es una tabla de números del mismo tipo. Su atributo `shape` da el tamaño de cada dimensión: una matriz de 4 filas y 3 columnas tiene `shape` (4, 3), y un vector de 3 elementos tiene `shape` (3,), sin ser ni fila ni columna.

| Función | Qué crea |
| --- | --- |
| `np.array([[1,2],[3,4]])` | Array a partir de listas |
| `np.zeros((2,3))`, `np.ones((2,3))` | Matriz de ceros o de unos |
| `np.full((2,3), 7)` | Matriz con un valor constante |
| `np.arange(a, b, paso)` | De a hasta b, **sin incluir b** |
| `np.linspace(a, b, n)` | n valores equiespaciados, **incluyendo b** |
| `M.reshape(2, -1)` | Mismos datos con otra forma; -1 significa «calcúlalo tú» |
| `M.T` | Traspuesta |

**Regla del eje.** El eje que indicas es el que desaparece:

- `axis=0` recorre las filas hacia abajo y deja un resultado **por columna**.
- `axis=1` recorre las columnas hacia la derecha y deja un resultado **por fila**.

Una matriz (4, 3) con `mean(axis=1)` da un vector de 4 elementos; con `mean(axis=0)`, uno de 3.

### 1.2 Las cuatro formas de indexar

| Tipo | Ejemplo | Qué devuelve |
| --- | --- | --- |
| Básico | `A[1,2]`, `A[1]` | Un elemento; la fila 1 entera |
| Slicing | `A[2:, ::2]` | Filas desde la 2; columnas pares. Es una **vista**: si la modificas, cambia A |
| Con lista de enteros (fancy) | `A[[0,2,1]]` | Las filas 0, 2 y 1, en ese orden. Es una **copia** |
| Booleano | `A[:, C>0]` | Las columnas donde la condición es verdadera. Es una **copia** |

> **Lo que más cae:** `A[B]`, con B un array de enteros, selecciona **filas completas** en el orden que marque B, y puede repetirlas. Los índices negativos cuentan desde el final (-1 es la última).

> **Trampa:** en `A[B, C>0]` hay dos listas de índices a la vez. NumPy convierte la máscara en posiciones y **empareja** las dos listas elemento a elemento (con broadcasting). No calcula todas las combinaciones de filas y columnas. Para obtener la submatriz se escribe `A[B][:, C>0]`.

### 1.3 Broadcasting

Permite operar arrays de formas distintas. Se comparan las formas **de derecha a izquierda**; dos dimensiones son compatibles si son iguales o si una de ellas es 1.

- (4, 3) con (3,) funciona: el vector se aplica a cada fila.
- (4, 3) con (4,) falla: 3 y 4 no coinciden. Hay que usar `v.reshape(4,1)`.

Por eso `(A - A.mean(axis=0)) / A.std(axis=0)` estandariza cada columna sin bucles.

### 1.4 Producto escalar y matricial

En `np.dot(M, N)` (equivalente a `M @ N` con vectores y matrices) deben coincidir las dimensiones interiores:

| Formas | Resultado | Cómo se calcula |
| --- | --- | --- |
| (3,) · (3,) | Un número | Suma de productos |
| (4,3) · (3,) | (4,) | Cada **fila** de M por el vector |
| (4,) · (4,3) | (3,) | El vector por cada **columna** de M |
| (4,3) · (3,2) | (4,2) | Filas por columnas |

En cambio, `M * N` multiplica **elemento a elemento**.

### 1.5 Funciones que conviene reconocer

| Función | Qué hace |
| --- | --- |
| `np.sum`, `np.mean`, `np.std`, `np.min`, `np.max` | Agregaciones, con `axis` opcional |
| `np.argmin`, `np.argmax` | La **posición** del mínimo o máximo, no su valor |
| `np.argsort(v)` | Los índices que ordenarían v; `w[np.argsort(v)]` ordena w según v |
| `np.where(cond, a, b)` | Toma a donde se cumple la condición y b donde no |
| `np.cumsum(v)` | Suma acumulada |
| `np.unique(v, return_counts=True)` | Valores distintos y su frecuencia |

`(M > 0).sum()` cuenta los elementos positivos, porque True vale 1 y False vale 0.

## 2. pandas

### 2.1 Series y DataFrame

Una **Series** es una columna con índice. Un **DataFrame** es un conjunto de Series que comparten índice. Al crear un DataFrame con un diccionario de diccionarios, las claves externas son las **columnas** y las internas el **índice**. Donde falta un dato aparece `NaN`.

> **Detalle de tipos:** `NaN` es un número real, así que una columna de enteros con un hueco pasa a `float64` y sus valores se ven como 21.0.

Si se pasa `index=[...]` al crearlo, solo aparecen esas filas y en ese orden.

### 2.2 Selección: `loc` frente a `iloc`

| Expresión | Criterio | ¿Incluye el final? |
| --- | --- | --- |
| `df["col"]` | Una columna, como Series |  |
| `df[["c1","c2"]]` | Varias columnas, como DataFrame |  |
| `df.loc["a":"c", "X"]` | **Etiquetas** | **Sí** |
| `df.iloc[0:2, 1]` | **Posiciones** | **No** |
| `df[:"C"]` | Slicing de filas por etiqueta | **Sí** |
| `df[df["X"] > 5]` | Filas que cumplen una condición |  |

Para combinar condiciones se usan `&`, `|` y `~`, con paréntesis: `df[(df["X"]>5) & (df["Y"]=="Sur")]`.

### 2.3 Valores faltantes

| Método | Efecto |
| --- | --- |
| `df.isnull().sum()` | Número de faltantes **por columna** |
| `df.dropna()` | Elimina las filas con algún faltante |
| `df["X"].fillna(df["X"].mean())` | Rellena con la media, que se calcula **ignorando** los NaN |
| `df.ffill()`, `df.bfill()` | Propaga el valor anterior o el siguiente |

Cualquier operación aritmética con `NaN` da `NaN`.

> **Sobre los apuntes de clase:** el PDF de pandas usa `fillna(method="ffill")`. Esa forma está retirada en las versiones recientes; usa `df.ffill()`. Además, en su listado de ejemplo la línea comentada como «forward fill» lleva escrito `bfill`: es una errata, aunque la salida que muestra sí es la correcta.

### 2.4 Transformar, agrupar y combinar

- `df["nueva"] = df["a"] / df["b"]` crea una columna.
- `df.drop("fila")` elimina una fila; `df.drop(columns=["c"])`, una columna. **Devuelve una copia** salvo con `inplace=True`.
- `df.groupby("zona")["importe"].agg(["mean","sum"])` divide por grupos, calcula y junta los resultados.
- `pd.merge(d1, d2, on="id", how="inner")` une por una clave, como un JOIN de SQL. `how` puede ser inner, left, right u outer.
- `pd.concat([d1, d2])` apila tablas sin usar claves.
- `df.pivot(index=..., columns=..., values=...)` pasa de formato largo a ancho; falla si hay combinaciones repetidas, y entonces se usa `pivot_table` con `aggfunc`.

## 3. Matplotlib, lo mínimo

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(x, y, label="datos")     # puntos
ax.plot(x, y_pred, label="modelo")  # línea
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.legend()
plt.show()
```

Nube de puntos (`scatter`) para relacionar dos variables, línea (`plot`) para evoluciones, histograma (`hist`) para una distribución y barras (`bar`) para comparar categorías.

## 4. scikit-learn

### 4.1 Una única interfaz

| Método | Lo tienen | Qué hace |
| --- | --- | --- |
| `fit(X, y)` | Todos | **Aprende** parámetros a partir de los datos |
| `transform(X)` | Transformadores (escaladores, PCA, codificadores) | Aplica lo aprendido |
| `fit_transform(X)` | Transformadores | Ambas cosas seguidas; solo con entrenamiento |
| `predict(X)` | Modelos | Predice la clase o el valor |
| `predict_proba(X)` | Clasificadores probabilísticos | Probabilidad de cada clase |
| `score(X, y)` | Modelos | Accuracy en clasificación, R² en regresión |

Los atributos aprendidos terminan en guion bajo: `mean_`, `coef_`, `best_params_`.

### 4.2 La secuencia de siempre

1. **Separar** entrenamiento y prueba con `train_test_split`.
2. **Preprocesar**: `fit` solo con entrenamiento, `transform` con ambos.
3. **Entrenar** el modelo con `fit`.
4. **Evaluar** en prueba con `score` u otra métrica.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

escalador = StandardScaler().fit(X_train)     # solo entrenamiento
Xn_train = escalador.transform(X_train)
Xn_test  = escalador.transform(X_test)        # misma media y desviación

modelo = LogisticRegression().fit(Xn_train, y_train)
print(modelo.score(Xn_test, y_test))
```

> **Fuga de información (data leakage).** Si el escalador se ajusta con todos los datos, la media y la desviación ya contienen información del conjunto de prueba, y la evaluación sale mejor de lo que debería.

### 4.3 Pipeline y ColumnTransformer

Un **Pipeline** encadena transformadores y, al final, un modelo. Se maneja como un único estimador, y dentro de una validación cruzada reajusta el preprocesado en cada pliegue, con lo que evita la fuga de información.

Un **ColumnTransformer** aplica transformaciones distintas a columnas distintas y concatena los resultados.

```python
numericas = Pipeline([("imputa", SimpleImputer(strategy="mean")),
                      ("escala", StandardScaler())])
categoricas = Pipeline([("imputa", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))])

prepro = ColumnTransformer([("num", numericas, ["edad", "renta"]),
                            ("cat", categoricas, ["ciudad"])])

modelo = Pipeline([("prepro", prepro), ("clf", LogisticRegression())])
```

### 4.4 Buscar hiperparámetros

`GridSearchCV` prueba todas las combinaciones con validación cruzada y, al terminar, **reentrena** la mejor con todo el conjunto de entrenamiento.

```python
rejilla = {"clf__C": [0.01, 0.1, 1, 10]}      # nombre_del_paso__parámetro
busqueda = GridSearchCV(modelo, rejilla, cv=5).fit(X_train, y_train)
busqueda.best_params_, busqueda.best_score_
busqueda.score(X_test, y_test)                # estimación final
```

`best_score_` es la media de validación cruzada del ganador y sirve para elegir. El rendimiento que se comunica es el del conjunto de prueba.

## 5. Repaso rápido antes del examen

- [ ] Sé decir la forma del resultado antes de calcularlo.
- [ ] Distingo `axis=0` (un resultado por columna) de `axis=1` (uno por fila).
- [ ] Sé que `loc` incluye el final y que `iloc` no.
- [ ] Recuerdo que la media de pandas ignora los NaN.
- [ ] Sé explicar por qué el escalador se ajusta solo con entrenamiento.
- [ ] Puedo escribir de memoria un Pipeline con ColumnTransformer y GridSearchCV.
