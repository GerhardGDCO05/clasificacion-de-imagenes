import nbformat as nbf
from pathlib import Path


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}


def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    nb.cells.append(nbf.v4.new_code_cell(text))


md(r"""# Proyecto 2 — CNN para clasificación de imágenes en CIFAR-10

**Integrantes:** Gerhard Castro · Lisa García · Sergio Gontardo · Andrés Cardozo · Zahed Chacour · José Flores  
**Materia:** IA:AA (AI:ML) INFO-02020 — 202715 · UCAB · Profesor Didi Ramsaran Chin  
**Entrega:** 27/11/2026, 23:59 (GMT-4)  
**Archivo final:** `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb`

Este proyecto implementa una red neuronal convolucional (CNN) en PyTorch para clasificar las 10 clases de **CIFAR-10**:
avión, automóvil, pájaro, gato, venado, perro, rana, caballo, barco y camión.

> **Fuente del dataset:** [CIFAR-10 — Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html).
> La descarga se realiza directamente desde torchvision mediante `torchvision.datasets.CIFAR10(...)`.
""")

md("## 0. Configuración")
code(r"""# Librerías
import copy
import random
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE

# Reproducibilidad
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASES = ["avión", "automóvil", "pájaro", "gato", "venado",
          "perro", "rana", "caballo", "barco", "camión"]
RUTA_DATOS = Path("./data")
RUTA_FOTOS = Path("./fotos")
RUTA_PESOS = Path("./pesos")
RUTA_FOTOS.mkdir(exist_ok=True)
RUTA_PESOS.mkdir(exist_ok=True)

# Cambiar a False solo para cargar los checkpoints y omitir el entrenamiento.
ENTRENAR = True

print(f"Dispositivo: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
""")

md(r"""## 1. Planteamiento del problema

El objetivo es resolver una **clasificación multiclase supervisada** con imágenes RGB de 32 × 32 píxeles.
El pipeline es: carga y exploración de datos → partición y preprocesado → entrenamiento →
optimización con validación → evaluación final en test → interpretación y análisis.

- Métrica principal: precisión (accuracy), apropiada porque CIFAR-10 está balanceado.
- Métricas complementarias: matriz de confusión, precisión, recall y F1 por clase.
- Referencias: predicción al azar (10 %) → MLP sobre píxeles → CNN propia.
- Extensión: explicar qué aprende la CNN y cómo responde ante contenido ajeno a CIFAR-10.

Cada decisión se evalúa con validación. El conjunto de test se reserva para una sola evaluación final.
""")

md("## 2. Datos: carga, exploración y preprocesado")
code(r"""# Descarga oficial de CIFAR-10 desde torchvision
cifar_train_crudo = datasets.CIFAR10(
    root=RUTA_DATOS, train=True, download=True, transform=None
)
cifar_test_crudo = datasets.CIFAR10(
    root=RUTA_DATOS, train=False, download=True, transform=None
)

print(f"Train oficial: {len(cifar_train_crudo):,}")
print(f"Test oficial: {len(cifar_test_crudo):,}")
ejemplo, etiqueta = cifar_train_crudo[0]
print(f"Forma de una imagen: {np.asarray(ejemplo).shape}")
print(f"Tipo/rango de píxeles: {np.asarray(ejemplo).dtype}, "
      f"{np.asarray(ejemplo).min()}–{np.asarray(ejemplo).max()}")

# Conteo y ejemplos por clase
conteos = np.bincount(np.asarray(cifar_train_crudo.targets), minlength=10)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(CLASES, conteos)
ax.set_title("Distribución de clases en el train oficial")
ax.set_ylabel("Cantidad de imágenes")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

fig, ejes = plt.subplots(10, 8, figsize=(10, 11))
for clase in range(10):
    indices = np.where(np.asarray(cifar_train_crudo.targets) == clase)[0][:8]
    for col, idx in enumerate(indices):
        ax = ejes[clase, col]
        ax.imshow(cifar_train_crudo[idx][0])
        ax.axis("off")
        if col == 0:
            ax.set_ylabel(CLASES[clase], fontsize=9)
plt.suptitle("Ejemplos por clase")
plt.tight_layout()
plt.show()
""")

md(r"""Las imágenes tienen poca resolución (32 × 32), por lo que la diferencia entre categorías visualmente similares
como gato/perro o automóvil/camión puede ser difícil. Los conteos confirman si el dataset está balanceado.
""")

md("### 2.1 Partición estratificada train / validación")
code(r"""# Partición estratificada manual: 500 imágenes por clase para validación.
objetivos = np.asarray(cifar_train_crudo.targets)
idx_train, idx_val = [], []

for clase in range(10):
    indices_clase = np.where(objetivos == clase)[0].copy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(indices_clase)
    idx_val.extend(indices_clase[:500].tolist())
    idx_train.extend(indices_clase[500:].tolist())

idx_train = np.asarray(idx_train)
idx_val = np.asarray(idx_val)

for nombre, indices in (("Train", idx_train), ("Validación", idx_val)):
    cuenta = np.bincount(objetivos[indices], minlength=10)
    print(nombre, "tamaño =", len(indices), "por clase =", cuenta.tolist())

print("El test oficial permanece intacto hasta la evaluación final.")
""")

md("### 2.2 Normalización y data augmentation")
code(r"""# La media y la desviación se calculan únicamente con las 45.000 imágenes de train.
suma = np.zeros(3, dtype=np.float64)
suma_cuadrados = np.zeros(3, dtype=np.float64)
cantidad = 0

for idx in idx_train:
    imagen = np.asarray(cifar_train_crudo[idx][0], dtype=np.float32) / 255.0
    suma += imagen.mean(axis=(0, 1))
    suma_cuadrados += (imagen ** 2).mean(axis=(0, 1))
    cantidad += 1

MEDIA = suma / cantidad
STD = np.sqrt(suma_cuadrados / cantidad - MEDIA ** 2)
MEDIA_TENSOR = tuple(MEDIA.tolist())
STD_TENSOR = tuple(STD.tolist())
print("Media RGB:", np.round(MEDIA, 4))
print("Desvío estándar RGB:", np.round(STD, 4))

transform_eval = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEDIA_TENSOR, STD_TENSOR),
])
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA_TENSOR, STD_TENSOR),
])

def crear_loaders(use_augmentation):
    transform_tr = transform_train if use_augmentation else transform_eval
    train_ds = datasets.CIFAR10(
        root=RUTA_DATOS, train=True, download=False, transform=transform_tr
    )
    val_ds = datasets.CIFAR10(
        root=RUTA_DATOS, train=True, download=False, transform=transform_eval
    )
    test_ds = datasets.CIFAR10(
        root=RUTA_DATOS, train=False, download=False, transform=transform_eval
    )
    train_subset = Subset(train_ds, idx_train)
    val_subset = Subset(val_ds, idx_val)
    generador = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True,
                              num_workers=2, pin_memory=(device.type == "cuda"),
                              generator=generador)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False,
                            num_workers=2, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False,
                             num_workers=2, pin_memory=(device.type == "cuda"))
    return train_loader, val_loader, test_loader

train_loader, val_loader, test_loader = crear_loaders(use_augmentation=True)

# Visualización del augmentation
fig, ejes = plt.subplots(2, 8, figsize=(12, 3))
for col in range(8):
    original, _ = cifar_train_crudo[idx_train[col]]
    aumentada = transform_train(original).permute(1, 2, 0).numpy()
    aumentada = STD * aumentada + MEDIA
    ejes[0, col].imshow(original)
    ejes[0, col].axis("off")
    ejes[1, col].imshow(np.clip(aumentada, 0, 1))
    ejes[1, col].axis("off")
ejes[0, 0].set_ylabel("Original")
ejes[1, 0].set_ylabel("Aumentada")
plt.suptitle("Ejemplos de recorte aleatorio y volteo horizontal")
plt.tight_layout()
plt.show()
""")

md(r"""## 3. Teoría: convolución implementada a mano

Para una entrada $x[C_{in},H,W]$, pesos $W[C_{out},C_{in},k,k]$ y sesgo $b$:

$$
y[c_{out},i,j] =
b[c_{out}] +
\sum_{c_{in}=0}^{C_{in}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}
W[c_{out},c_{in},u,v]\,
x[c_{in},i s+u,j s+v]
$$

El tamaño espacial de salida es
$H_{out}=\frac{H+2p-k}{s}+1$.
El padding conserva bordes y el stride controla el salto del filtro.
""")

code(r"""def conv2d_numpy(x, W, b, stride=1, padding=0):
    C_in, H, W_alto = x.shape
    C_out, C_in_peso, k_h, k_w = W.shape
    if C_in != C_in_peso or k_h != k_w:
        raise ValueError("Las dimensiones de entrada y pesos no son compatibles")

    x_pad = np.pad(
        x,
        ((0, 0), (padding, padding), (padding, padding)),
        mode="constant"
    )
    H_out = (H + 2 * padding - k_h) // stride + 1
    W_out = (W_alto + 2 * padding - k_w) // stride + 1
    salida = np.zeros((C_out, H_out, W_out), dtype=np.float32)

    for c_out in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                ventana = x_pad[
                    :,
                    i * stride:i * stride + k_h,
                    j * stride:j * stride + k_w
                ]
                salida[c_out, i, j] = np.sum(
                    ventana * W[c_out]
                ) + b[c_out]
    return salida


def max_pool_numpy(x, tamano=2):
    canales, alto, ancho = x.shape
    alto_salida = alto // tamano
    ancho_salida = ancho // tamano
    salida = np.zeros((canales, alto_salida, ancho_salida), dtype=np.float32)
    for canal in range(canales):
        for i in range(alto_salida):
            for j in range(ancho_salida):
                bloque = x[
                    canal,
                    i * tamano:(i + 1) * tamano,
                    j * tamano:(j + 1) * tamano
                ]
                salida[canal, i, j] = bloque.max()
    return salida

# Verificación contra nn.Conv2d
for stride, padding in [(1, 0), (2, 0), (1, 1)]:
    x = np.random.default_rng(SEED).random((3, 8, 8), dtype=np.float32)
    conv = nn.Conv2d(3, 4, kernel_size=3, stride=stride, padding=padding)
    conv.eval()
    with torch.no_grad():
        salida_torch = conv(torch.from_numpy(x)[None])[0].numpy()
    W = conv.weight.detach().numpy()
    b = conv.bias.detach().numpy()
    salida_numpy = conv2d_numpy(x, W, b, stride=stride, padding=padding)
    coincide = np.allclose(salida_numpy, salida_torch, atol=1e-5)
    print(f"stride={stride}, padding={padding}: "
          f"{'✅ coincide' if coincide else '❌ no coincide'}")

# Sobel
imagen_original, _ = cifar_train_crudo[idx_train[0]]
imagen_rgb = np.asarray(imagen_original, dtype=np.float32) / 255.0
imagen_gray = (0.299 * imagen_rgb[..., 0] +
               0.587 * imagen_rgb[..., 1] +
               0.114 * imagen_rgb[..., 2])
x_sobel = imagen_gray[None]
SOBEL_X = np.asarray([[[[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]]]], dtype=np.float32)
SOBEL_Y = np.asarray([[[[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]]]], dtype=np.float32)

borde_x = conv2d_numpy(x_sobel, SOBEL_X, np.zeros(1, dtype=np.float32), padding=1)[0]
borde_y = conv2d_numpy(x_sobel, SOBEL_Y, np.zeros(1, dtype=np.float32), padding=1)[0]

fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow(imagen_rgb)
ax[0].set_title("Original")
ax[1].imshow(np.abs(borde_x), cmap="gray")
ax[1].set_title("Bordes verticales")
ax[2].imshow(np.abs(borde_y), cmap="gray")
ax[2].set_title("Bordes horizontales")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.show()

pesos_conv = 32 * 3 * 3 * 3 + 32
pesos_densa = 3072 * (32 * 32 * 32) + (32 * 32 * 32)
print(f"Conv3x3 de 3→32 canales: {pesos_conv:,} pesos")
print(f"Densa equivalente: {pesos_densa:,} pesos")
""")

md("## 4. Baseline: MLP sobre los píxeles")
code(r"""class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.red(x)

def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)

mlp = MLP()
print(f"Parámetros del MLP: {contar_parametros(mlp):,}")
""")

md("### Funciones compartidas de entrenamiento")
code(r"""def una_epoca(modelo, loader, optimizador, criterio, entrenando):
    modelo.train(entrenando)
    perdida_acumulada = 0.0
    aciertos = 0
    total = 0

    contexto = torch.enable_grad() if entrenando else torch.no_grad()
    with contexto:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if entrenando:
                optimizador.zero_grad(set_to_none=True)

            logits = modelo(x)
            perdida = criterio(logits, y)

            if entrenando:
                perdida.backward()
                optimizador.step()

            perdida_acumulada += perdida.item() * x.size(0)
            aciertos += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)

    return perdida_acumulada / total, aciertos / total


def entrenar(modelo, train_loader, val_loader, epocas_max=30,
             paciencia=5, ruta_checkpoint=None):
    modelo = modelo.to(device)
    optimizador = torch.optim.Adam(
        modelo.parameters(), lr=1e-3, weight_decay=5e-4
    )
    criterio = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode="min", factor=0.5, patience=2
    )
    historial = {"epoca": [], "train_perdida": [], "val_perdida": [],
                 "train_acc": [], "val_acc": []}
    mejor_val_perdida = float("inf")
    epocas_sin_mejora = 0
    inicio = time.time()

    for epoca in range(1, epocas_max + 1):
        train_perdida, train_acc = una_epoca(
            modelo, train_loader, optimizador, criterio, entrenando=True
        )
        val_perdida, val_acc = una_epoca(
            modelo, val_loader, optimizador, criterio, entrenando=False
        )
        scheduler.step(val_perdida)
        historial["epoca"].append(epoca)
        historial["train_perdida"].append(train_perdida)
        historial["val_perdida"].append(val_perdida)
        historial["train_acc"].append(train_acc)
        historial["val_acc"].append(val_acc)

        print(f"Época {epoca:02d}: train acc={train_acc:.4f}, "
              f"val acc={val_acc:.4f}, val loss={val_perdida:.4f}")

        if val_perdida < mejor_val_perdida:
            mejor_val_perdida = val_perdida
            epocas_sin_mejora = 0
            if ruta_checkpoint:
                torch.save({
                    "estado": modelo.state_dict(),
                    "historial": historial,
                }, ruta_checkpoint)
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= paciencia:
                print(f"Early stopping en época {epoca}")
                break

    if ruta_checkpoint and ruta_checkpoint.exists():
        modelo.load_state_dict(torch.load(
            ruta_checkpoint, map_location=device, weights_only=True
        )["estado"])
    historial["tiempo_seg"] = time.time() - inicio
    return modelo, historial


def graficar_historial(historial, titulo):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(historial["epoca"], historial["train_perdida"], label="Train")
    ax[0].plot(historial["epoca"], historial["val_perdida"], label="Validación")
    ax[0].set_title("Pérdida")
    ax[0].set_xlabel("Época")
    ax[0].legend()
    ax[1].plot(historial["epoca"], historial["train_acc"], label="Train")
    ax[1].plot(historial["epoca"], historial["val_acc"], label="Validación")
    ax[1].set_title("Precisión")
    ax[1].set_xlabel("Época")
    ax[1].legend()
    fig.suptitle(titulo)
    plt.tight_layout()
    plt.show()

ruta_mlp = RUTA_PESOS / "mlp.pt"
if ENTRENAR:
    mlp, historial_mlp = entrenar(
        mlp, train_loader, val_loader,
        epocas_max=30, paciencia=5, ruta_checkpoint=ruta_mlp
    )
else:
    mlp.load_state_dict(torch.load(
        ruta_mlp, map_location=device, weights_only=True
    )["estado"])
    historial_mlp = torch.load(
        ruta_mlp, map_location=device, weights_only=True
    )["historial"]
graficar_historial(historial_mlp, "MLP")
""")

md("## 5. CNN propia")
code(r"""class CNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.bloque1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.bloque2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.bloque3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.cabeza = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.bloque1(x)
        x = self.bloque2(x)
        x = self.bloque3(x)
        return self.cabeza(x)

    def caracteristicas(self, x):
        x = self.bloque1(x)
        x = self.bloque2(x)
        x = self.bloque3(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)

cnn_prueba = CNN().to(device)
x_prueba = torch.zeros(1, 3, 32, 32, device=device)
for nombre, bloque in (
    ("Bloque 1", cnn_prueba.bloque1),
    ("Bloque 2", cnn_prueba.bloque2),
    ("Bloque 3", cnn_prueba.bloque3),
):
    x_prueba = bloque(x_prueba)
    print(nombre, "forma =", tuple(x_prueba.shape))
print(f"Parámetros del MLP: {contar_parametros(mlp):,}")
print(f"Parámetros de CNN: {contar_parametros(CNN()):,}")
""")

md(r"""El bloque 3 no utiliza pooling: mantiene el mapa en 8 × 8.
Así, Grad-CAM conserva suficiente resolución para localizar regiones y, al mismo tiempo,
la capa de pooling global reduce los parámetros frente a una cabeza completamente densa.
""")

md("## 6. Entrenamiento: tres corridas comparativas")
code(r"""CONFIGS = [
    {"nombre": "C1", "augmentation": False, "dropout": 0.3},
    {"nombre": "C2", "augmentation": True, "dropout": 0.3},
    {"nombre": "C3", "augmentation": True, "dropout": 0.0},
]

historiales = {}
modelos_corrida = {}

for config in CONFIGS:
    nombre = config["nombre"]
    train_loader_corrida, val_loader_corrida, _ = crear_loaders(
        use_augmentation=config["augmentation"]
    )
    ruta = RUTA_PESOS / f"cnn_{nombre}.pt"
    modelo = CNN(dropout=config["dropout"])

    if ENTRENAR:
        inicio = time.time()
        modelo, historial = entrenar(
            modelo, train_loader_corrida, val_loader_corrida,
            epocas_max=30, paciencia=5, ruta_checkpoint=ruta
        )
        historial["tiempo_seg"] = time.time() - inicio
    else:
        contenido = torch.load(ruta, map_location=device, weights_only=True)
        modelo.load_state_dict(contenido["estado"])
        modelo = modelo.to(device)
        historial = contenido["historial"]

    historiales[nombre] = historial
    modelos_corrida[nombre] = modelo

mejor_nombre = max(
    historiales,
    key=lambda nombre: max(historiales[nombre]["val_acc"])
)

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for col, nombre in enumerate(historiales):
    h = historiales[nombre]
    ax[0, col].plot(h["epoca"], h["train_perdida"], label="Train")
    ax[0, col].plot(h["epoca"], h["val_perdida"], label="Validación")
    ax[0, col].set_title(f"{nombre}: pérdida")
    ax[0, col].legend()
    ax[1, col].plot(h["epoca"], h["train_acc"], label="Train")
    ax[1, col].plot(h["epoca"], h["val_acc"], label="Validación")
    ax[1, col].set_title(f"{nombre}: precisión")
    ax[1, col].legend()
plt.tight_layout()
plt.show()

filas = []
for config in CONFIGS:
    nombre = config["nombre"]
    h = historiales[nombre]
    mejor_idx = int(np.argmax(h["val_acc"]))
    brecha = h["train_acc"][mejor_idx] - h["val_acc"][mejor_idx]
    filas.append([
        nombre, max(h["val_acc"]), h["epoca"][mejor_idx],
        brecha, h.get("tiempo_seg", float("nan"))
    ])

print("Corrida | Mejor precisión val | Época | Brecha train-val | Tiempo (s)")
for fila in filas:
    print(f"{fila[0]} | {fila[1]:.4f} | {fila[2]} | "
          f"{fila[3]:.4f} | {fila[4]:.1f}")
print("Mejor corrida:", mejor_nombre)

cnn = copy.deepcopy(modelos_corrida[mejor_nombre]).to(device)
torch.save({"estado": cnn.state_dict()}, RUTA_PESOS / "cnn_best.pt")
cnn.eval()
""")

md("## 7. Evaluación final en test")
code(r"""def predecir_loader(modelo, loader):
    modelo.eval()
    reales = []
    predichos = []
    probabilidades = []
    with torch.no_grad():
        for x, y in loader:
            logits = modelo(x.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            predichos.extend(probs.argmax(axis=1).tolist())
            reales.extend(y.numpy().tolist())
            probabilidades.append(probs)
    return (np.asarray(reales), np.asarray(predichos),
            np.concatenate(probabilidades, axis=0))

y_real_mlp, y_pred_mlp, probs_mlp = predecir_loader(mlp, test_loader)
y_real, y_pred, probs_test = predecir_loader(cnn, test_loader)
acc_mlp = (y_real_mlp == y_pred_mlp).mean()
acc_cnn = (y_real == y_pred).mean()
acc_azar = 1 / 10

print("Modelo | Precisión")
print(f"Azar | {acc_azar:.4f}")
print(f"MLP | {acc_mlp:.4f}")
print(f"CNN | {acc_cnn:.4f}")

matriz = confusion_matrix(y_real, y_pred)
matriz_normalizada = matriz.astype(float) / matriz.sum(axis=1, keepdims=True)
plt.figure(figsize=(9, 7))
sns.heatmap(matriz_normalizada, annot=True, fmt=".2f",
            xticklabels=CLASES, yticklabels=CLASES, cmap="Blues")
plt.xlabel("Predicción")
plt.ylabel("Clase real")
plt.title("Matriz de confusión normalizada — CNN")
plt.tight_layout()
plt.show()

print(classification_report(
    y_real, y_pred, target_names=CLASES, digits=4
))

# pares reales/predichos más confundidos, excluyendo aciertos
pares = []
for real in range(10):
    for pred in range(10):
        if real != pred:
            pares.append((matriz[real, pred], CLASES[real], CLASES[pred]))
pares.sort(reverse=True)
print("Tres pares más confundidos:")
for cantidad, real, pred in pares[:3]:
    print(f"{real} → {pred}: {cantidad}")

# Galería de los 12 errores con mayor confianza
confianza = probs_test.max(axis=1)
errores = np.where(y_real != y_pred)[0]
mejores_errores = errores[np.argsort(confianza[errores])[::-1][:12]]
test_ds_crudo = datasets.CIFAR10(root=RUTA_DATOS, train=False, download=False)

fig, ejes = plt.subplots(3, 4, figsize=(12, 9))
for ax, idx in zip(ejes.ravel(), mejores_errores):
    imagen, _ = test_ds_crudo[idx]
    real = CLASES[y_real[idx]]
    pred = CLASES[y_pred[idx]]
    ax.imshow(imagen)
    ax.set_title(f"{real} → {pred}\nconf. {confianza[idx]:.1%}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("## 8. Extensión, parte 1: qué aprendió la red")
md("### 8.1 Filtros de la primera capa")
code(r"""pesos = cnn.bloque1[0].weight.detach().cpu()
pesos_norm = pesos - pesos.amin(dim=(1, 2, 3), keepdim=True)
pesos_norm = pesos_norm / (pesos_norm.amax(dim=(1, 2, 3), keepdim=True) + 1e-8)

fig, ejes = plt.subplots(4, 8, figsize=(10, 5))
for filtro, ax in zip(pesos_norm, ejes.ravel()):
    ax.imshow(filtro.permute(1, 2, 0).numpy())
    ax.axis("off")
plt.suptitle("32 filtros RGB aprendidos por la primera convolución")
plt.tight_layout()
plt.show()
""")

md(r"""Los filtros pequeños pueden parecer detectores de bordes, zonas claras/oscuras o cambios de color.
En los primeros canales se pueden identificar patrones parecidos al Sobel, aunque la red aprende
estos filtros de forma autónoma y no porque se hayan impuesto manualmente.
""")

md("### 8.2 Mapas de activación")
code(r"""idx_mapa = mejores_errores[0] if len(mejores_errores) else 0
imagen_mapa, etiqueta_mapa = test_ds_crudo[idx_mapa]
tensor_mapa = transform_eval(imagen_mapa).unsqueeze(0).to(device)

activaciones = {}
def guardar_activacion(nombre):
    def gancho(modelo, entrada, salida):
        activaciones[nombre] = salida.detach()
    return gancho

hooks = [
    cnn.bloque1.register_forward_hook(guardar_activacion("bloque1")),
    cnn.bloque2.register_forward_hook(guardar_activacion("bloque2")),
    cnn.bloque3.register_forward_hook(guardar_activacion("bloque3")),
]
with torch.no_grad():
    salida = cnn(tensor_mapa)
for h in hooks:
    h.remove()

fig, ejes = plt.subplots(3, 8, figsize=(12, 5))
for fila, nombre in enumerate(("bloque1", "bloque2", "bloque3")):
    mapa = activaciones[nombre][0].cpu()
    indices = np.linspace(0, mapa.shape[0] - 1, 8, dtype=int)
    for col, indice in enumerate(indices):
        ejes[fila, col].imshow(mapa[indice], cmap="viridis")
        ejes[fila, col].axis("off")
    ejes[fila, 0].set_ylabel(nombre, rotation=90)
plt.suptitle(f"Mapas de activación — clase real: {CLASES[etiqueta_mapa]}")
plt.tight_layout()
plt.show()
""")

md("### 8.3 Grad-CAM implementado a mano")
code(r"""def gradcam(modelo, imagen_normalizada, clase=None):
    modelo.eval()
    activaciones = {}
    gradientes = {}

    def forward_hook(modulo, entrada, salida):
        activaciones["valor"] = salida

    def backward_hook(modulo, grad_entrada, grad_salida):
        gradientes["valor"] = grad_salida[0]

    handle_f = modelo.bloque3.register_forward_hook(forward_hook)
    handle_b = modelo.bloque3.register_full_backward_hook(backward_hook)

    tensor = imagen_normalizada.unsqueeze(0).to(device)
    modelo.zero_grad(set_to_none=True)
    logits = modelo(tensor)
    if clase is None:
        clase = logits.argmax(dim=1).item()

    logits[0, clase].backward()
    A = activaciones["valor"].detach()[0]
    dY_dA = gradientes["valor"].detach()[0]
    alfa = dY_dA.mean(dim=(1, 2))
    cam = torch.relu((alfa[:, None, None] * A).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(
        cam[None, None], size=(32, 32),
        mode="bilinear", align_corners=False
    )[0, 0]

    handle_f.remove()
    handle_b.remove()
    return cam.cpu().numpy()

def mostrar_gradcam(imagen_pil, tensor_normalizado, cam, titulo=""):
    imagen = np.asarray(imagen_pil)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    ax[0].imshow(imagen)
    ax[0].set_title("Original")
    ax[1].imshow(cam, cmap="jet")
    ax[1].set_title("Grad-CAM")
    ax[2].imshow(imagen)
    ax[2].imshow(cam, cmap="jet", alpha=0.45)
    ax[2].set_title("Superposición")
    for a in ax:
        a.axis("off")
    fig.suptitle(titulo)
    plt.tight_layout()
    plt.show()

test_indices = list(mejores_errores[:5])
aciertos = np.where(y_real == y_pred)[0]
rng = np.random.default_rng(SEED)
test_indices += rng.choice(aciertos, size=min(5, len(aciertos)), replace=False).tolist()

for idx in test_indices:
    imagen, real = test_ds_crudo[idx]
    tensor = transform_eval(imagen)
    cam = gradcam(cnn, tensor)
    pred = y_pred[idx]
    mostrar_gradcam(
        imagen, tensor, cam,
        f"Real: {CLASES[real]} | Predicción: {CLASES[pred]}"
    )
""")

md("### 8.4 Mapa t-SNE opcional")
code(r"""cnn.eval()
vectores = []
etiquetas = []
conteo_extraido = 0
for x, y in test_loader:
    x = x.to(device)
    with torch.no_grad():
        v = cnn.caracteristicas(x).cpu().numpy()
    vectores.append(v)
    etiquetas.append(y.numpy())
    conteo_extraido += len(y)
    if conteo_extraido >= 2000:
        break
X = np.concatenate(vectores, axis=0)[:2000]
Y = np.concatenate(etiquetas, axis=0)[:2000]

X_2d = TSNE(n_components=2, perplexity=30, random_state=SEED,
            init="pca", learning_rate="auto").fit_transform(X)
plt.figure(figsize=(9, 7))
for clase in range(10):
    mask = Y == clase
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                s=8, label=CLASES[clase], alpha=0.7)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.title("t-SNE de las características de 128 dimensiones")
plt.tight_layout()
plt.show()
""")

md("## 9. Extensión, partes 2 y 3: foto real y 'no lo sé'")
md("### 9.1 Clasificar una foto propia")
code(r"""def recortar_cuadrado(imagen):
    ancho, alto = imagen.size
    lado = min(ancho, alto)
    izquierda = (ancho - lado) // 2
    superior = (alto - lado) // 2
    return imagen.crop((izquierda, superior, izquierda + lado, superior + lado))


def predecir_foto(ruta, umbral=None):
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"No existe la foto: {ruta}")
        return

    original = Image.open(ruta).convert("RGB")
    cuadrada = recortar_cuadrado(original)
    reducida = cuadrada.resize((32, 32), Image.Resampling.BILINEAR)
    tensor = transform_eval(reducida).unsqueeze(0).to(device)

    cnn.eval()
    with torch.no_grad():
        logits = cnn(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    top3 = np.argsort(probs)[::-1][:3]
    max_prob = probs[top3[0]]
    etiqueta = ("NO LO SÉ" if umbral is not None and max_prob < umbral
                else CLASES[top3[0]])
    cam = gradcam(cnn, tensor[0])

    fig = plt.figure(figsize=(14, 3.5))
    gs = fig.add_gridspec(1, 4)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 3])
    ax0.imshow(original)
    ax0.set_title("Foto original")
    ax1.imshow(reducida)
    ax1.set_title("Lo que ve la red (32×32)")
    ax2.barh([CLASES[i] for i in top3[::-1]],
             probs[top3[::-1]], color="steelblue")
    ax2.set_xlim(0, 1)
    ax2.set_title("Top 3")
    ax3.imshow(reducida)
    ax3.imshow(cam, cmap="jet", alpha=0.45)
    ax3.set_title("Grad-CAM")
    for ax in (ax0, ax1, ax3):
        ax.axis("off")
    fig.suptitle(f"Resultado: {etiqueta} ({max_prob:.1%})")
    plt.tight_layout()
    plt.show()

# Agrega imágenes JPEG o PNG dentro de ./fotos y ejecuta, por ejemplo:
# predecir_foto("./fotos/perro.jpg")
""")

md("### 9.2 Evidencia cuantitativa del exceso de confianza")
code(r"""confianza_acierto = confianza[y_real == y_pred]
confianza_error = confianza[y_real != y_pred]

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(confianza_acierto, bins=30, range=(0, 1), alpha=0.7, label="Aciertos")
ax.hist(confianza_error, bins=30, range=(0, 1), alpha=0.7, label="Errores")
ax.set_xlabel("Confianza máxima")
ax.set_ylabel("Cantidad")
ax.set_title("Confianza del softmax en aciertos y errores")
ax.legend()
plt.tight_layout()
plt.show()

# Imágenes sintéticas fuera del conjunto cerrado
rng = np.random.default_rng(SEED)
ruido = torch.from_numpy(rng.integers(
    0, 256, size=(1000, 3, 32, 32), dtype=np.uint8
).astype(np.float32) / 255.0)

colores = torch.linspace(0, 1, 1000).view(-1, 1, 1, 1)
solidos = colores.expand(-1, 3, 32, 32)

def normalizar_sinteticas(tensor):
    media = torch.tensor(MEDIA, dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=tensor.dtype).view(1, 3, 1, 1)
    return (tensor - media) / std

def inferir_sinteticas(tensor):
    tensor = normalizar_sinteticas(tensor)
    cnn.eval()
    resultados = []
    with torch.no_grad():
        for inicio in range(0, len(tensor), 128):
            logits = cnn(tensor[inicio:inicio + 128].to(device))
            resultados.append(F.softmax(logits, dim=1).cpu())
    return torch.cat(resultados, dim=0).numpy()

probs_ruido = inferir_sinteticas(ruido)
probs_solidos = inferir_sinteticas(solidos)

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(confianza, bins=30, range=(0, 1), alpha=0.5, label="Test real")
ax.hist(probs_ruido.max(axis=1), bins=30, range=(0, 1), alpha=0.5, label="Ruido")
ax.hist(probs_solidos.max(axis=1), bins=30, range=(0, 1),
        alpha=0.5, label="Color sólido")
ax.set_xlabel("Confianza máxima")
ax.set_ylabel("Cantidad")
ax.set_title("Conjunto cerrado: test real frente a contenido ajeno")
ax.legend()
plt.tight_layout()
plt.show()

cuenta_clases, _ = np.histogram(
    probs_ruido.argmax(axis=1), bins=np.arange(11)
)
plt.figure(figsize=(10, 4))
plt.bar(CLASES, cuenta_clases)
plt.xticks(rotation=30, ha="right")
plt.title("A qué clases se envía el ruido sintético")
plt.ylabel("Cantidad")
plt.tight_layout()
plt.show()
""")

md("### 9.3 Umbral de confianza para responder 'no lo sé'")
code(r"""# Obtener probabilidades de validación
y_real_val, y_pred_val, probs_val = predecir_loader(cnn, val_loader)

umbrales = np.arange(0.0, 1.01, 0.05)
coberturas = []
precisiones = []
for umbral in umbrales:
    aceptados = probs_val.max(axis=1) >= umbral
    coberturas.append(aceptados.mean())
    precisiones.append(
        (y_real_val[aceptados] == y_pred_val[aceptados]).mean()
        if aceptados.any() else 0.0
    )

coberturas = np.asarray(coberturas)
precisiones = np.asarray(precisiones)
objetivo_precision = 0.75
candidatos = np.where(precisiones >= objetivo_precision)[0]
indice_tau = candidatos[np.argmax(coberturas[candidatos])] if len(candidatos) else int(np.argmax(precisiones))
TAU = float(umbrales[indice_tau])

plt.figure(figsize=(8, 5))
plt.plot(coberturas, precisiones, marker="o")
plt.scatter(coberturas[indice_tau], precisiones[indice_tau],
            color="red", s=80, label=f"τ={TAU:.2f}")
plt.xlabel("Cobertura")
plt.ylabel("Precisión sobre lo aceptado")
plt.title("Cobertura contra precisión (selección con validación)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

aceptados_test = confianza >= TAU
precision_test_tau = (y_real[aceptados_test] == y_pred[aceptados_test]).mean()
cobertura_test = aceptados_test.mean()
ruido_atrapado = (probs_ruido.max(axis=1) < TAU).mean()
solido_atrapado = (probs_solidos.max(axis=1) < TAU).mean()

print(f"Umbral elegido τ: {TAU:.2f}")
print(f"Test — cobertura: {cobertura_test:.2%}")
print(f"Test — precisión sobre lo aceptado: {precision_test_tau:.2%}")
print(f"Ruido rechazado: {ruido_atrapado:.2%}")
print(f"Colores sólidos rechazados: {solido_atrapado:.2%}")

for foto in sorted(RUTA_FOTOS.glob("*")):
    if foto.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        predecir_foto(foto, umbral=TAU)
""")

md("## 10. Resumen automático de resultados")
code(r"""matriz_sin_diagonal = matriz.copy()
np.fill_diagonal(matriz_sin_diagonal, 0)
real_mayor, pred_mayor = np.unravel_index(
    matriz_sin_diagonal.argmax(), matriz_sin_diagonal.shape
)

print("| Resultado | Valor |")
print("|---|---:|")
print(f"| Precisión azar | {acc_azar:.2%} |")
print(f"| Precisión MLP | {acc_mlp:.2%} |")
print(f"| Precisión CNN | {acc_cnn:.2%} |")
print(f"| Parámetros MLP | {contar_parametros(mlp):,} |")
print(f"| Parámetros CNN | {contar_parametros(cnn):,} |")
print(f"| Mejor corrida | {mejor_nombre} |")
print(f"| Par confundido | {CLASES[real_mayor]} → {CLASES[pred_mayor]} "
      f"({matriz_sin_diagonal.max()} casos) |")
print(f"| Umbral τ | {TAU:.2f} |")
print(f"| Cobertura test con τ | {cobertura_test:.2%} |")
print(f"| Precisión test con τ | {precision_test_tau:.2%} |")
print(f"| Ruido atrapado como 'NO LO SÉ' | {ruido_atrapado:.2%} |")
""")

md(r"""## 11. Conclusiones

Las conclusiones finales deben redactarse con las cifras reales obtenidas en las celdas anteriores.
Debe explicarse:

1. Si la CNN justifica su complejidad frente al MLP y por qué, considerando pesos compartidos y estructura espacial.
2. Qué aportaron la augmentación y el dropout al comparar C1, C2 y C3.
3. Qué aprendió la red según filtros, mapas de activación y Grad-CAM.
4. Si la red suele mirar el objeto o el fondo; qué pares se confunden más y por qué.
5. La principal limitación: problema de conjunto cerrado y exceso de confianza.
6. Cuánto ayuda el umbral de confianza y cuáles son sus límites.
7. Trabajo futuro: calibración por temperatura, detección de out-of-distribution o incorporación de una clase “otros”.
""")

md(r"""## 12. Declaración de uso de IA

En esta sección el equipo debe declarar cualquier uso de herramientas de inteligencia artificial,
indicar dónde se utilizó, qué se verificó de forma independiente y confirmar que todos los integrantes
pueden explicar el código y defender las decisiones técnicas.

Según la guía de W1D1, el uso de IA debe ser limitado al mínimo y no sustituir la comprensión del equipo.
""")

nb["metadata"]["colab"] = {"name": "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb"}
Path("Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb").write_text(
    nbf.writes(nb), encoding="utf-8"
)
