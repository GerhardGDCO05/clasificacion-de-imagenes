# Proyecto 2 — Especificaciones Técnicas
## Red Neuronal Convolucional (CNN) para clasificación de imágenes en CIFAR-10

**Materia:** IA:AA (AI:ML) INFO-02020 — 202715
**Institución:** UCAB, Escuela de Ingeniería de Software
**Profesor:** Didi Ramsaran Chin
**Entrega:** 27 de noviembre de 2026, 23:59 (GMT-4)
**Archivo:** `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb`
**Equipo (6):** Castro, García, Gontardo, Cardozo, Chacour, Flores

> Este documento es la fuente de verdad técnica del proyecto. Sirve de contexto para que
> cada integrante entienda **qué** se construye, **por qué** y **cómo se conecta con las clases**.

---

## 1. Resumen del proyecto

Se construye una **CNN propia en PyTorch** que clasifica imágenes de **CIFAR-10** en sus
**10 clases**: avión, automóvil, pájaro, gato, venado, perro, rana, caballo, barco y camión.

Para justificar el uso de convoluciones, la CNN se compara contra dos referencias:

| Modelo | Qué es | Para qué sirve |
|--------|--------|----------------|
| **Azar** | Predicción uniforme (10 %) | Piso mínimo |
| **Baseline MLP** | Perceptrón multicapa sobre los píxeles aplanados (3072 → 512 → 10) | Muestra lo que se pierde al ignorar la estructura espacial (conecta con el P1) |
| **CNN propia** | Tres bloques convolucionales + Global Average Pooling | **Modelo principal** |

**Pregunta central de la extensión:** *¿Qué aprendió realmente la red y qué pasa cuando ve una foto real?*

---

## 2. Objetivos del enunciado y cómo los cubrimos

| Objetivo del PDF | Cómo se cumple |
|------------------|----------------|
| 1. Pipeline de ML completo | Datos → EDA → preprocesado → entrenamiento → validación → test → análisis |
| 2. Pensamiento crítico: encontrar fallas y resolverlas | Fuga de datos (*data leakage*), sobreajuste, exceso de confianza en imágenes ajenas a CIFAR-10 y cambio de dominio (sección 10) |
| 3. Aportar ideas y creatividad | Extensión "¿qué aprendió la red?" con fotos propias y Grad-CAM |
| Punto 3: reforzar la teoría **y** la implementación | Convolución implementada a mano en NumPy y verificada contra `nn.Conv2d` |
| Punto 5: comentar y concluir | Celdas Markdown por sección y conclusiones con cifras reales |

---

## 3. Alineación con el material del curso

> Completar los números de diapositiva de las semanas de CNN cuando se revisen las presentaciones.

| Semana / Diapositiva | Concepto de clase | Dónde se aplica |
|----------------------|-------------------|-----------------|
| **W1** (18–19) | Uso de IA en el curso | Reglas del equipo (sección 14) |
| **W1** (21–22) | Criterios de extensión (model / content / complexity) | Extensión (sección 10) |
| **W2** (16) | Generalización, sobre y subajuste, validación | Curvas de pérdida, early stopping |
| **W2** (17) | Pipeline: Preprocessing → Training → Optimization → Testing | Estructura del notebook |
| **W4** (9–16) | Backpropagation | Autograd en la CNN; discusión en la defensa |
| **W4** (17) | Mini-batch GD | `DataLoader` con lotes de 128 |
| **W4** (18) | Desvanecimiento del gradiente | Uso de ReLU y BatchNorm |
| **W4** (19–20) | Ajuste de hiperparámetros con validación | Sección 8 (búsqueda acotada) |
| **W? (CNN)** | Convolución, filtros, padding, stride, pooling | Secciones 5 y 7 |
| **W? (CNN)** | Mapas de activación, campo receptivo | Extensión, parte 1 |

---

## 4. Dataset: CIFAR-10

- **Fuente:** Krizhevsky (2009), descargado con `torchvision.datasets.CIFAR10`.
- **Tamaño:** 60.000 imágenes RGB de 32×32 (50.000 de entrenamiento y 10.000 de test), balanceadas (6.000 por clase).
- **Particiones:**

| Conjunto | Tamaño | Uso |
|----------|--------|-----|
| Train | 45.000 | Ajustar pesos |
| Validación | 5.000 (estratificado, sale del train oficial) | Elegir hiperparámetros, early stopping y umbral de "no lo sé" |
| Test | 10.000 (oficial) | **Una sola vez**, reporte final |

### 4.1 EDA
- Muestra de imágenes por clase y conteo por clase (confirmar el balance).
- Media y desviación estándar por canal RGB (calculadas **solo con train**).
- Comentario: a 32×32 hay poca resolución, lo que anticipa confusiones como gato↔perro o automóvil↔camión.

### 4.2 Preprocesado
- `ToTensor` lleva los píxeles a [0, 1] y `Normalize` usa la media y desviación de **train**, para evitar fuga de datos.
- **Data augmentation solo en train:** `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()`.
- Validación y test usan solo `ToTensor` + `Normalize`.

---

## 5. Teoría: convolución implementada a mano en NumPy

Objetivo: demostrar que se entiende qué hace una capa convolucional antes de usar la librería.

```
salida[c_out, i, j] = b[c_out] + Σ_c_in Σ_u Σ_v  W[c_out, c_in, u, v] · x[c_in, i·s + u, j·s + v]
Tamaño de salida:  H_out = (H + 2p − k) / s + 1
```

- Función `conv2d_numpy(x, W, b, stride, padding)` con bucles explícitos y `max_pool_numpy`.
- **Verificación:** los mismos pesos en `nn.Conv2d`, comparando con `np.allclose`, como la verificación con diferencias finitas del P1.
- Ejemplo visual: aplicar a mano un filtro de bordes (Sobel) a una imagen de CIFAR-10.
- Comparación de parámetros: con 32 filtros de 3×3, una capa convolucional tiene 896 pesos, mientras que una capa densa equivalente sobre 32×32×3 tiene millones.

---

## 6. Baseline: MLP sobre píxeles

```python
nn.Flatten() → nn.Linear(3072, 512) → nn.ReLU() → nn.Dropout(0.3) → nn.Linear(512, 10)
```
- Mismos datos, normalización y optimizador que la CNN, para que la comparación sea justa.
- Precisión esperada en la literatura: alrededor de 50–55 %.
- **Punto de defensa:** el MLP no comparte pesos ni conoce la vecindad de los píxeles, así que tiene más parámetros y generaliza peor.

---

## 7. CNN propia (modelo principal)

```
Entrada 3×32×32
Bloque 1: Conv3×3(3→32)   → BN → ReLU → Conv3×3(32→32)   → BN → ReLU → MaxPool2  → 32×16×16
Bloque 2: Conv3×3(32→64)  → BN → ReLU → Conv3×3(64→64)   → BN → ReLU → MaxPool2  → 64×8×8
Bloque 3: Conv3×3(64→128) → BN → ReLU → Conv3×3(128→128) → BN → ReLU             → 128×8×8  ← capa objetivo de Grad-CAM
Global Average Pooling → Dropout(0.3) → Linear(128→10)
```
- Alrededor de 290 mil parámetros (verificar con `sum(p.numel() ...)`).
- **Decisión de diseño:** el bloque 3 **no** reduce el tamaño, así el último mapa queda en 8×8 y Grad-CAM tiene resolución útil (con 4×4 saldría borroso).
- Padding = 1 en todas las convoluciones (conserva el tamaño); el pooling es lo único que reduce la resolución.
- La justificación de cada componente va en Markdown: BN (estabiliza y acelera), ReLU (atenúa el desvanecimiento del gradiente), GAP (menos parámetros que aplanar) y Dropout (regulariza).

---

## 8. Entrenamiento y ajuste de hiperparámetros (con poco gasto de GPU)

**Configuración base (fija, valores estándar):**

| Hiperparámetro | Valor |
|----------------|-------|
| Optimizador | Adam, lr = 1e-3, weight_decay = 5e-4 |
| Lote | 128 |
| Épocas máximas | 30, con **early stopping** (paciencia de 5) sobre la pérdida de validación |
| Scheduler | `ReduceLROnPlateau` sobre la validación |
| Pérdida | `CrossEntropyLoss` |

**Búsqueda acotada (3 corridas en total):** en vez de una rejilla grande, solo se compara lo que aporta insight:

| Corrida | Augmentation | Dropout | Pregunta que responde |
|---------|--------------|---------|-----------------------|
| C1 | No | 0.3 | ¿Cuánto sobreajusta sin augmentation? |
| C2 | Sí | 0.3 | Configuración principal esperada |
| C3 | Sí | 0.0 | ¿Aporta el Dropout cuando ya hay augmentation? |

- Se elige la corrida con **mejor precisión en validación**. El test no se toca.
- **Checkpoints:** se guardan los pesos del mejor modelo (`cnn_best.pt`). Una bandera `ENTRENAR = False` carga los pesos y se salta el entrenamiento, así el notebook se re-ejecuta rápido y la defensa no depende de reentrenar.
- El código no depende del hardware: `device = "cuda" if torch.cuda.is_available() else "cpu"`.
- Tiempo estimado en GPU: segundos por época, unos minutos por corrida. En CPU es bastante más lento, de ahí los checkpoints.

---

## 9. Evaluación final (test, una sola vez)

- Precisión global de: azar, MLP y CNN.
- **Matriz de confusión** de 10×10, con comentario de los pares más confundidos.
- Precisión, recall y F1 por clase (`classification_report`).
- Curvas de pérdida y precisión de train contra validación para las corridas C1–C3, para diagnosticar sobreajuste.
- Galería de errores: imágenes mal clasificadas con mucha confianza.

---

## 10. Extensión (5 puntos): "¿Qué aprendió la red?"

**Categoría (W1 slide 21):** basada en complejidad y análisis, con un componente de contenido (datos fuera de CIFAR-10).

### 10.1 Parte 1: qué aprendió por dentro
1. **Filtros de la primera capa:** visualizar los 32 filtros de 3×3×3 como imágenes y comparar con el filtro Sobel de la sección 5.
2. **Mapas de activación:** una imagen pasando por los bloques 1, 2 y 3, de lo concreto (bordes) a lo abstracto.
3. **Grad-CAM implementado a mano** con *hooks* de PyTorch sobre el bloque 3:
   ```
   α_k   = promedio_espacial( ∂y_clase / ∂A_k )        # importancia del mapa k
   CAM   = ReLU( Σ_k α_k · A_k )                         # 8×8 → se interpola a 32×32
   ```
   Se aplica sobre aciertos y errores para ver si la red mira el objeto o el fondo (por ejemplo, "barco" por el agua o "pájaro" por el cielo).
4. *(Opcional)* **t-SNE** de las 128 características previas a la capa final, para ver qué clases quedan cerca entre sí.

### 10.2 Parte 2: clasificar una foto propia
- Función `predecir_foto(ruta)`:
  1. Abrir la imagen con PIL y convertirla a RGB.
  2. Recorte central cuadrado y redimensión a **32×32** (igual que CIFAR-10).
  3. `Normalize` con la media y desviación de **train**.
  4. Mostrar: la foto original, **lo que la red ve** (la foto a 32×32), las 3 clases más probables en un gráfico de barras y el **Grad-CAM superpuesto**.
- Se prueba con **fotos sueltas** de la computadora: algunas de clases conocidas (perro, carro) y algunas ajenas (persona, taza, laptop).
- Las fotos van en una carpeta `fotos/` junto al notebook, cargadas por ruta.

### 10.3 Parte 3: el hallazgo crítico (conjunto cerrado y exceso de confianza)
- **Falla identificada:** la red **siempre** responde una de las 10 clases, aunque la foto no pertenezca a ninguna, y a menudo con alta confianza.
- **Evidencia cuantitativa** (sin necesidad de recolectar fotos):
  - Histograma de la confianza máxima (máximo del softmax) en aciertos y en errores del test.
  - **Imágenes ajenas sintéticas:** ruido aleatorio e imágenes de un solo color, para medir qué confianza asigna la red a algo que no es nada.
- **Mejora propuesta:** opción **"no lo sé"**. Si la confianza máxima < τ, la red no da respuesta.
  - τ se elige con **validación**, buscando un equilibrio entre cobertura (cuántas imágenes clasifica) y precisión sobre lo que sí clasifica.
  - Se reporta en test la curva de cobertura contra precisión y el porcentaje de imágenes sintéticas atrapadas.
  - Se vuelve a pasar por `predecir_foto` las fotos sueltas con el umbral activo.
- **Discusión:** límites del umbral y alternativas (calibración por temperatura, clase "otros"), mencionadas como trabajo futuro.

---

## 11. Visualizaciones

1. Muestra de imágenes por clase y conteo por clase.
2. Filtro Sobel aplicado a mano (NumPy).
3. Curvas de pérdida y precisión de C1, C2 y C3 (train contra validación).
4. Tabla comparativa: azar, MLP y CNN.
5. Matriz de confusión y galería de errores.
6. Filtros de la primera capa y mapas de activación.
7. Grad-CAM sobre aciertos y errores.
8. Fotos propias: original, versión de 32×32, top-3 y Grad-CAM.
9. Histograma de confianza y curva de cobertura contra precisión.

---

## 12. Estructura del notebook

| # | Sección |
|---|---------|
| 0 | Encabezado (nombres del equipo), librerías, semilla (`SEED = 42`), `device` |
| 1 | Planteamiento del problema y pipeline |
| 2 | Datos: carga, EDA, particiones, normalización y augmentation |
| 3 | Teoría: convolución y pooling a mano en NumPy, más la verificación |
| 4 | Baseline MLP |
| 5 | CNN propia: arquitectura y conteo de parámetros |
| 6 | Entrenamiento: corridas C1–C3, early stopping y checkpoints |
| 7 | Evaluación final en test |
| 8 | Extensión, parte 1: qué aprendió por dentro |
| 9 | Extensión, partes 2 y 3: foto propia, exceso de confianza y "no lo sé" |
| 10 | Resumen de resultados (tabla automática) |
| 11 | Conclusiones |
| 12 | Declaración de uso de IA (guía de W1D1) |

---

## 13. Entorno

- Agregar al `requirements.txt` del P1: **`torchvision`** (falta en el entorno actual).
- **Verificar CUDA:** `torch.cuda.is_available()`. En Windows, `pip install torch` instala por defecto la versión **solo CPU**; si da `False`, reinstalar `torch` y `torchvision` desde el índice de CUDA de pytorch.org.
- Mismo `.venv` del repositorio `Ejercicios`.
- No subir al repositorio los datos de CIFAR-10 (`data/`) ni los checkpoints pesados: agregarlos a `.gitignore`.

---

## 14. Uso de IA en el curso (W1 slides 18–19): reglas del equipo

- El PDF del P2 pide **limitar la IA al mínimo**.
- **No** usar prompts del tipo "resuelve el proyecto".
- Todos deben poder **explicar** el código, en especial la convolución a mano y Grad-CAM.
- Declarar el uso de IA al final del notebook según la guía de W1D1.

---

## 15. División del trabajo (6 integrantes)

| Rol | Responsabilidad | Secciones |
|-----|-----------------|-----------|
| 1. Datos | Carga, EDA, particiones, normalización y augmentation | 2 |
| 2. Teoría | Convolución y pooling en NumPy, verificación, ejemplo Sobel | 3 |
| 3. Baseline y evaluación | MLP, métricas, matriz de confusión y galería de errores | 4, 7 |
| 4. CNN y entrenamiento | Arquitectura, bucle de entrenamiento, C1–C3 y checkpoints | 5, 6 |
| 5. Extensión, parte 1 | Filtros, mapas de activación, Grad-CAM y t-SNE | 8 |
| 6. Extensión, partes 2 y 3 | `predecir_foto`, confianza, umbral "no lo sé" y conclusiones | 9, 10, 11 |

> El rol 6 depende del Grad-CAM del rol 5: acordar temprano la interfaz `gradcam(modelo, imagen, clase)`.
> Todos revisan y entienden el notebook completo para la defensa.

---

## 16. Cronograma (11 → 27 de noviembre)

| Fechas | Hito |
|--------|------|
| 11–13 nov | Entorno con CUDA y `torchvision`; sección de datos lista; esqueleto del notebook |
| 14–17 nov | Convolución en NumPy; MLP; CNN entrenando (corrida C2) |
| 18–20 nov | Corridas C1 y C3; evaluación final en test; checkpoint definitivo |
| 21–23 nov | Extensión completa (partes 1, 2 y 3) |
| 24–25 nov | Conclusiones con cifras reales; ejecución de punta a punta sin errores; declaración de IA |
| 26 nov | Revisión final, nombre del archivo confirmado y ensayo de la defensa |
| **27 nov** | **Entrega antes de las 23:59** |

---

## 17. Referencias

1. Ramsaran Chin, D. (2026). Presentaciones W1–W4 y semanas de CNN. INFO-02020, UCAB.
2. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Universidad de Toronto.
3. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
4. Hendrycks, D. & Gimpel, K. (2017). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*. ICLR.
5. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. O'Reilly.
