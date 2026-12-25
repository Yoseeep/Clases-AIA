La evaluación continua de mayo de 2024 (6,5 puntos) fue entera de este tema. Pide explicar conceptos, seguir el tamaño de una imagen por una CNN, **contar parámetros** y hacer una convolución a mano. El documento va en tres partes: redes densas, convolucionales y recurrentes.

## Parte I. Fundamentos y perceptrón multicapa

## 1. Qué cambia respecto al aprendizaje automático clásico

En el clásico, una persona diseña las características y el modelo aprende a combinarlas. En deep learning, la red **aprende también las características** (*representation learning*): las primeras capas detectan patrones simples y las siguientes los combinan en otros más abstractos.

|  | ML clásico | Deep learning |
| --- | --- | --- |
| Características | Manuales | Aprendidas |
| Datos necesarios | Pocos o medios | Muchos, salvo que se reutilice una red preentrenada |
| Cómputo | CPU | GPU casi siempre |
| Interpretación | Más fácil | Difícil |
| Dónde destaca | Datos tabulares | Imagen, audio y texto |

### Historia en cuatro ideas

- **McCulloch-Pitts (1943):** neurona que suma entradas y compara con un umbral. No aprende.
- **Perceptrón (Rosenblatt, 1958):** añade pesos y una regla de aprendizaje.
- **XOR (Minsky y Papert, 1969):** un solo perceptrón no puede resolver problemas que no sean linealmente separables. Comienza el primer invierno de la IA.
- **Resurgir:** retropropagación en los 80, y desde 2012 grandes conjuntos de datos, GPU y mejores técnicas de entrenamiento.

### XOR con una capa oculta

Con neuronas de umbral:

- h₁ = 1 si x₁ + x₂ ≥ 0,4 (al menos uno activo)
- h₂ = 1 si x₁ + x₂ ≥ 1,2 (los dos activos)
- salida = 1 si 0,6h₁ − 0,2h₂ ≥ 0,5

| x₁ | x₂ | h₁ | h₂ | 0,6h₁ − 0,2h₂ | Salida |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 0,6 | 1 |
| 1 | 0 | 1 | 0 | 0,6 | 1 |
| 1 | 1 | 1 | 1 | 0,4 | 0 |

La capa oculta crea una representación en la que el problema ya es separable. Esa es la idea central de todo el tema.

![XOR: las dos neuronas ocultas delimitan una franja que contiene los puntos de clase 1](./figuras/t5_xor.png)

## 2. El perceptrón multicapa (MLP)

Capa de entrada, una o más capas ocultas y capa de salida. Es **densa** si cada neurona recibe todas las salidas de la capa anterior.

$$
z^{[l]} = W^{[l]}a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g\big(z^{[l]}\big), \qquad a^{[0]} = x
$$

**Parámetros de una capa densa:** (entradas + 1) × neuronas. El 1 es el sesgo.

**Por qué hace falta una activación no lineal.** Sin ella, W₂(W₁x) = (W₂W₁)x: por muchas capas que haya, la red equivale a un único modelo lineal.

**Teorema de aproximación universal.** Una red con una capa oculta y suficientes neuronas puede aproximar cualquier función continua en un conjunto acotado, tanto como se quiera. Dice que existe esa red, no cuántas neuronas necesita ni que el entrenamiento la encuentre. En la práctica funciona mejor añadir profundidad que anchura.

### 2.1 Funciones de activación

| Función | Fórmula | Rango | Uso | Problema |
| --- | --- | --- | --- | --- |
| Sigmoide | 1/(1 + e<sup>−z</sup>) | (0, 1) | Salida binaria | Satura; derivada máxima 0,25 |
| Tanh | (e<sup>z</sup> − e<sup>−z</sup>)/(e<sup>z</sup> + e<sup>−z</sup>) | (−1, 1) | Redes recurrentes | Satura |
| ReLU | máx(0, z) | \[0, ∞) | Capas ocultas, por defecto | Neuronas muertas si z < 0 siempre |
| Leaky ReLU | z si z > 0; 0,01z si no | (−∞, ∞) | Evitar neuronas muertas | Un hiperparámetro más |
| Softmax | e<sup>zᵢ</sup>/Σ e<sup>zⱼ</sup> | (0, 1), suma 1 | Salida multiclase |  |

![Sigmoide, tanh y ReLU con sus derivadas](./figuras/t5_activaciones.png)

### 2.2 Capa de salida y pérdida según el problema

| Problema | Neuronas | Activación | Pérdida |
| --- | --- | --- | --- |
| Regresión | 1 por valor | Ninguna (lineal) | Error cuadrático medio |
| Clasificación binaria | 1 | Sigmoide | Entropía cruzada binaria |
| Multiclase, una clase por ejemplo | K | Softmax | Entropía cruzada categórica |
| Multietiqueta, varias a la vez | K | Sigmoide en cada una | Entropía cruzada binaria |

En Keras, `categorical_crossentropy` espera etiquetas one-hot y `sparse_categorical_crossentropy`, enteros.

## 3. Entrenamiento

### 3.1 El ciclo

1. Inicializar los pesos.
2. **Propagación hacia delante:** calcular la predicción.
3. Calcular la pérdida.
4. **Retropropagación:** obtener el gradiente de la pérdida respecto a cada peso.
5. Actualizar: w ← w − η · gradiente.
6. Repetir por mini-batches y épocas.

### 3.2 Retropropagación

Es la regla de la cadena aplicada de la salida hacia la entrada, reutilizando lo ya calculado. Con δ = ∂L/∂z:

$$
\delta^{[L]} = \hat{y}-y \ \ (\text{sigmoide o softmax con entropía cruzada}), \qquad \delta^{[l]} = \big(W^{[l+1]T}\delta^{[l+1]}\big)\odot g'\big(z^{[l]}\big)
$$

$$
\frac{\partial L}{\partial W^{[l]}} = \delta^{[l]}\,a^{[l-1]T}, \qquad \frac{\partial L}{\partial b^{[l]}} = \delta^{[l]}
$$

En palabras: **gradiente de un peso = error de la neurona de destino × activación de la neurona de origen**.

### 3.3 Gradientes que desaparecen o explotan

Al retroceder se multiplica un factor g′(z)·w por capa.

- Si los factores son menores que 1, el gradiente tiende a 0 y las primeras capas no aprenden (***vanishing***). Con sigmoide, la derivada es como mucho 0,25, y en 10 capas queda 0,25¹⁰ ≈ 0,000001.
- Si son mayores que 1, crece sin control (***exploding***).

| Solución | Contra |
| --- | --- |
| ReLU en capas ocultas | Vanishing |
| Inicialización adecuada (Glorot, He) | Ambos |
| Batch normalization | Ambos |
| Conexiones residuales (ResNet) | Vanishing |
| Recorte del gradiente (*gradient clipping*) | Exploding |
| LSTM y GRU en redes recurrentes | Vanishing |

> **Errata en las diapositivas.** Dicen que el gradiente desaparece cuando dσ/dz < 0. La derivada de la sigmoide nunca es negativa; la condición es que sea **menor que 1**.

### 3.4 Inicialización de pesos

**No** pueden ser todos iguales: las neuronas de una capa calcularían lo mismo, recibirían el mismo gradiente y nunca se diferenciarían. Se usan valores aleatorios pequeños, con varianza ajustada al tamaño de la capa. Los sesgos sí pueden empezar en 0.

| Método | Varianza | Activación |
| --- | --- | --- |
| Glorot (Xavier) | 2/(n\_ent + n\_sal) | Sigmoide, tanh, softmax |
| He | 2/n\_ent | ReLU y variantes |
| LeCun | 1/n\_ent | SELU |

Glorot es la opción por defecto en Keras. En su versión uniforme toma valores entre −L y L con L = √(6/(n\_ent + n\_sal)).

### 3.5 Optimizadores

| Optimizador | Idea |
| --- | --- |
| SGD | Paso proporcional al gradiente del mini-batch |
| Momentum | Acumula velocidad: v ← βv − ηg, w ← w + v. Suaviza oscilaciones |
| Nesterov | Momentum que mide el gradiente un poco por delante |
| AdaGrad | Tasa propia por peso, dividida por la raíz de los gradientes al cuadrado acumulados. Puede frenarse demasiado pronto |
| RMSProp | Como AdaGrad, pero olvida los gradientes antiguos |
| Adam | Momentum + RMSProp. Suele ser la primera opción |

**Tasa de aprendizaje.** Es el hiperparámetro más importante. Demasiado alta diverge y demasiado baja no avanza. Es habitual empezar alta y reducirla con el tiempo (*learning rate schedule*).

**Tamaño de batch.** Pequeño: más ruido y menos memoria. Grande: gradiente más estable y mejor uso de la GPU. Típicos: 32 a 256.

### 3.6 Preprocesado

Hay que **escalar las entradas**, por ejemplo dividiendo los píxeles por 255. Con entradas de escalas muy distintas, el descenso por el gradiente zigzaguea.

### 3.7 Combatir el sobreajuste

- **Más datos** o aumento de datos (*data augmentation*).
- **Dropout:** en cada paso de entrenamiento se apaga al azar una fracción de neuronas. Ninguna puede depender demasiado de otra. En predicción no se apaga nada.
- **Early stopping:** parar cuando la pérdida de validación deja de mejorar y quedarse con los mejores pesos.
- **Regularización L1 o L2** sobre los pesos.
- **Reducir la red.**
- **Transfer learning:** partir de una red entrenada con muchos datos y ajustar solo el final.

**Cómo leer las curvas.** Si la pérdida de entrenamiento baja y la de validación sube, hay sobreajuste. Si las dos son altas, subajuste.

### 3.8 En Keras

```python
from tensorflow import keras
from tensorflow.keras import layers

modelo = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),                                             # 784
    layers.Dense(300, activation="relu", kernel_initializer="he_normal"),
    layers.Dense(100, activation="relu", kernel_initializer="he_normal"),
    layers.Dense(10, activation="softmax"),
])
modelo.compile(optimizer="adam",
               loss="sparse_categorical_crossentropy",
               metrics=["accuracy"])
parada = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
modelo.fit(X_train / 255.0, y_train, epochs=50, batch_size=32,
           validation_split=0.1, callbacks=[parada])
```

La API `Sequential` sirve para capas en fila. La API funcional permite varias entradas, salidas o ramas.

## Parte II. Redes convolucionales (CNN)

## 4. Por qué no basta un MLP con imágenes

- **Demasiados parámetros:** una imagen de 200×200×3 con 1000 neuronas densas necesita 120 millones de pesos solo en la primera capa.
- **Se pierde la estructura:** al aplanar, dos píxeles vecinos dejan de serlo para la red.

Las CNN usan **conexiones locales** (cada neurona mira una zona pequeña) y **pesos compartidos** (el mismo filtro recorre toda la imagen). Un patrón se detecta igual esté donde esté.

## 5. La convolución

Un **kernel** o filtro se desliza por la imagen. En cada posición se multiplican los valores que coinciden y se suman:

$$
S(i,j) = \sum_{m}\sum_{n} I(i+m,\,j+n)\;K(m,n) + b
$$

(Estrictamente es una correlación cruzada, porque el kernel no se voltea. En deep learning se llama convolución.) El resultado es un **mapa de características**. Los valores del kernel **se aprenden**.

### 5.1 Padding y stride

- **Padding (p):** borde de ceros. `valid` es sin padding. `same` mantiene el tamaño si el stride es 1.
- **Stride (s):** cuántos píxeles avanza el kernel.

**Fórmula del tamaño de salida**, para entrada n y kernel f:

$$
n_{sal} = \left\lfloor\frac{n + 2p - f}{s}\right\rfloor + 1
$$

Ejemplos: n = 7, f = 3, p = 0, s = 2 da 3. Con p = 1 da 4. Para `same` con s = 1 hace falta p = (f − 1)/2.

### 5.2 Canales

Si la entrada tiene C canales, **cada filtro también tiene C canales**: es de f×f×C. Suma sobre todos ellos y produce **un solo** mapa. Con F filtros, la salida tiene F canales.

**Parámetros de una capa convolucional:**

$$
(f\cdot f\cdot C + 1)\cdot F
$$

No dependen del alto ni del ancho de la imagen.

### 5.3 Pooling

Resume cada zona, normalmente 2×2 con stride 2, por su máximo (*max pooling*) o su media (*average pooling*). Reduce alto y ancho a la mitad, **mantiene los canales** y **tiene 0 parámetros**. Aporta tolerancia a pequeños desplazamientos y abarata las capas siguientes.

## 6. Arquitectura típica

Dos bloques:

1. **Extracción de características:** repeticiones de Conv + ReLU + Pooling. El alto y el ancho disminuyen y el número de canales aumenta.
2. **Clasificación:** Flatten y capas densas, con sigmoide o softmax al final.

| Capa | Tamaño de salida | Parámetros |
| --- | --- | --- |
| Conv, F filtros f×f | Fórmula del tamaño, F canales | (f·f·C + 1)·F |
| Pooling 2×2, s = 2 | Mitad de alto y ancho, mismos canales | 0 |
| Flatten | alto·ancho·canales | 0 |
| Dropout | Igual | 0 |
| Densa, u neuronas | u | (entradas + 1)·u |

La mayoría de los parámetros suele estar en la **primera capa densa** tras el Flatten.

### 6.1 Aumento de datos

Se generan variantes de las imágenes de entrenamiento: volteos, giros, desplazamientos, zoom, brillo. La etiqueta no debe cambiar: voltear un perro en horizontal es correcto, pero un 6 volteado en vertical se parece a un 9. Solo se aplica al entrenamiento.

### 6.2 Arquitecturas históricas

| Red | Año | Aportación |
| --- | --- | --- |
| LeNet-5 | 1998 | Primera CNN con éxito: dígitos manuscritos |
| AlexNet | 2012 | ReLU, dropout, aumento de datos y GPU. Gana ImageNet con un 16 % de error |
| GoogLeNet | 2014 | Módulo *inception*: filtros de varios tamaños en paralelo. 22 capas y solo 6 M de parámetros |
| VGG | 2014 | Muy simple: bloques de kernels 3×3. Unos 140 M de parámetros |
| ResNet | 2015 | Conexiones residuales: la salida es F(x) + x. Permite 152 capas. Error 3,6 % |

## Parte III. Redes recurrentes (RNN)

## 7. Datos en secuencia

En texto, audio o series temporales **el orden importa** y la longitud varía. Una red densa tiene un tamaño de entrada fijo y no comparte lo aprendido entre posiciones.

Una RNN procesa un elemento por paso y mantiene un **estado oculto** h que resume lo visto:

$$
h^{\langle t\rangle} = \tanh\big(W_{hh}h^{\langle t-1\rangle} + W_{hx}x^{\langle t\rangle} + b_h\big), \qquad \hat{y}^{\langle t\rangle} = g\big(W_{yh}h^{\langle t\rangle} + b_y\big)
$$

![RNN desplegada en el tiempo: cada estado oculto recibe la entrada actual y el estado anterior](./figuras/t5_rnn.png)

**Los pesos son los mismos en todos los pasos**, por eso admite secuencias de cualquier longitud.

**Parámetros de una capa simple** con entrada de tamaño m y n unidades: n·(n + m) + n.

### 7.1 Tipos según entrada y salida

| Tipo | Ejemplo |
| --- | --- |
| One-to-many | Generar un texto a partir de un título; describir una imagen |
| Many-to-one | Análisis de sentimiento |
| Many-to-many, misma longitud | Etiquetar cada palabra (entidades, NER) |
| Encoder-decoder, longitudes distintas | Traducción |

En el encoder-decoder, una RNN lee toda la entrada y la resume en un vector, y otra genera la salida a partir de él.

### 7.2 El problema de la memoria larga

La red se entrena con retropropagación a través del tiempo (BPTT): se despliega y se aplica la regla de la cadena por todos los pasos. Como se multiplica muchas veces por los mismos pesos, en secuencias largas el gradiente **desaparece** y la red no aprende relaciones lejanas. También puede explotar, lo que se evita con recorte del gradiente.

## 8. LSTM y GRU

Añaden **puertas**: vectores entre 0 y 1 (sigmoides) que regulan cuánta información pasa.

### 8.1 LSTM

Tiene dos memorias: c, a largo plazo, y h, a corto plazo.

$$
\Gamma_f = \sigma(W_f[h^{\langle t-1\rangle},x^{\langle t\rangle}]+b_f),\quad \Gamma_u = \sigma(W_u[h^{\langle t-1\rangle},x^{\langle t\rangle}]+b_u),\quad \Gamma_o = \sigma(W_o[h^{\langle t-1\rangle},x^{\langle t\rangle}]+b_o)
$$

$$
\tilde{c}^{\langle t\rangle} = \tanh(W_c[h^{\langle t-1\rangle},x^{\langle t\rangle}]+b_c),\quad c^{\langle t\rangle} = \Gamma_f\odot c^{\langle t-1\rangle} + \Gamma_u\odot\tilde{c}^{\langle t\rangle},\quad h^{\langle t\rangle} = \Gamma_o\odot\tanh(c^{\langle t\rangle})
$$

| Puerta | Decide |
| --- | --- |
| Olvido (Γf) | Qué parte de la memoria anterior se conserva |
| Entrada (Γu) | Qué parte del candidato nuevo se guarda |
| Salida (Γo) | Qué parte de la memoria se muestra como h |

**Por qué funciona:** c se actualiza con una **suma**. Si Γf es cercana a 1, la información y el gradiente viajan muchos pasos casi sin alterarse.

Parámetros: 4·\[n·(n + m) + n\].

> **Errata en las diapositivas.** La puerta de salida aparece con la matriz Wf; debe ser su propia matriz, Wo.

### 8.2 GRU

Versión más sencilla: una sola memoria (c = h) y dos puertas, la de actualización Γu y la de reinicio Γr.

$$
\tilde{h}^{\langle t\rangle} = \tanh(W[\Gamma_r\odot h^{\langle t-1\rangle},x^{\langle t\rangle}]+b), \qquad h^{\langle t\rangle} = \Gamma_u\odot\tilde{h}^{\langle t\rangle} + (1-\Gamma_u)\odot h^{\langle t-1\rangle}
$$

Tiene menos parámetros, 3·\[n·(n + m) + n\], y entrena más rápido con resultados parecidos. Keras añade por defecto un sesgo más por puerta: 3·\[n·(n + m) + 2n\].

## 9. Variantes

- **Bidireccional:** una RNN lee de izquierda a derecha y otra al revés, y se combinan. En “El banco estaba cerrado” y “El banco de peces”, solo lo que viene después aclara qué es “banco”. Necesita la secuencia completa, así que no sirve para predecir en tiempo real.
- **Apilada (*stacking*):** varias capas recurrentes. Rara vez más de 2 o 3. En Keras, todas menos la última llevan `return_sequences=True`.

## 10. Texto como entrada

1. **Tokenizar:** dividir en palabras.
2. **Diccionario:** asignar un entero a las palabras más frecuentes. Las que no están reciben un código especial (`UNK`).
3. **Padding:** rellenar con ceros o recortar para que todas las secuencias de un batch midan igual. Con `mask_zero=True` la red ignora el relleno.
4. **Embedding:** convertir cada entero en un vector denso que se aprende.

**Por qué embedding y no one-hot.** Con 10.000 palabras, one-hot da vectores de 10.000 componentes casi todas cero, y todas las palabras quedan a la misma distancia. Un embedding de 8 a 300 dimensiones es compacto y coloca cerca las palabras de uso parecido. Parámetros: tamaño del vocabulario × dimensión.

```python
modelo = keras.Sequential([
    keras.Input(shape=(None,)),
    layers.Embedding(10001, 8, mask_zero=True),    # 80008 parámetros
    layers.Bidirectional(layers.LSTM(16)),
    layers.Dense(1, activation="sigmoid"),         # sentimiento positivo o negativo
])
```

## 11. Fórmulas de parámetros, juntas

| Capa | Parámetros |
| --- | --- |
| Densa | (entradas + 1)·neuronas |
| Conv2D | (f·f·canales + 1)·filtros |
| Pooling, Flatten, Dropout | 0 |
| Embedding | vocabulario·dimensión |
| RNN simple | n·(n + m) + n |
| GRU | 3 × la simple (Keras añade 3n) |
| LSTM | 4 × la simple |
| Bidireccional | El doble de la capa que envuelve |

## 12. Antes de dar el tema por sabido

- [ ] Elijo capa de salida y pérdida para regresión, binaria, multiclase y multietiqueta.
- [ ] Explico por qué hace falta una activación no lineal y por qué no se inicializa todo a cero.
- [ ] Explico el gradiente que desaparece y al menos tres soluciones.
- [ ] Sigo el tamaño de una imagen por una CNN y cuento parámetros sin mirar.
- [ ] Hago una convolución y un max pooling a mano.
- [ ] Clasifico un problema de secuencias en uno de los cuatro tipos.
- [ ] Explico las puertas de LSTM y qué aporta un embedding.
