# TrafficVision AI

**Vehicle detection, tracking and traffic analysis with a custom PyTorch CNN.**

[English](#english) · [Español](#español)

TrafficVision AI is a personal computer vision project that takes a traffic video, detects vehicles, associates detections across frames and counts vehicles crossing a virtual line. Its main objective is to explore the full lifecycle of a deep learning system, from designing and training a neural network from scratch to evaluating it against a pretrained detector.

## English

### Motivation

Most object detection projects can get off to a good start by using a pretrained model such as YOLO. I wanted to take a different approach and understand what happens behind the scenes: how traffic images are represented, how the network learns to locate objects, how a detection loss is defined and how raw predictions become useful information.

For that reason, I developed **TrafficNet**, a lightweight convolutional neural network trained from randomly initialized weights. YOLO is used as a reference for comparison, rather than as the basis of TrafficNet.

The goal is not to outperform state-of-the-art detectors, but to build an end-to-end implementation, measure its strengths and limitations, and understand the trade-off between computational efficiency and detection accuracy.

### Project workflow

```mermaid
flowchart LR
    A["Traffic images + XML labels"] --> B["Data preparation"]
    B --> C["TrafficNet CNN"]
    C --> D["Training and validation"]
    D --> E["Trained weights"]
    E --> F["Video inference + NMS"]
    F --> G["Centroid tracking"]
    G --> H["Vehicle counting"]
    H --> I["CSV statistics + plots"]
    E --> J["Evaluation vs. YOLO"]
```

The detection stage works independently of the tracking stage. This makes it possible to improve the detector without having to redesign the entire traffic analysis pipeline.

### Dataset and preprocessing

The detector was trained using **UA-DETRAC**, a collection of traffic surveillance image sequences and vehicle annotations. The XML files contain the location and dimensions of each annotated vehicle.

The preprocessing pipeline reads the images and corresponding XML annotations, converts images from BGR to RGB, resizes them to 416 × 416 pixels, normalizes pixel values to the interval [0, 1] and converts them into PyTorch tensors.

For this experiment, one out of every ten annotated frames was selected, resulting in **8,229 available images from the training portion of the dataset**. All vehicle types are grouped into a single class. Each bounding box is converted into normalized center coordinates and dimensions and assigned to the grid cell containing its center.

The training and validation sets are split by complete video sequence, using approximately 80% of sequences for training and 20% for validation. This is important because neighboring frames from the same video can be almost identical. Splitting individual frames at random could therefore produce an overly optimistic evaluation. The official test sequences are kept separate for the final experimental comparison.

Dataset information: [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac).

### TrafficNet architecture

TrafficNet is a single-class, grid-based detector implemented in PyTorch. It takes an RGB image of shape `(3, 416, 416)` and produces a prediction grid of shape `(26, 26, 5)`.

| Layer | Output channels | Spatial resolution |
|---|---:|---:|
| Input | 3 | 416 × 416 |
| Convolution + BatchNorm + ReLU | 16 | 208 × 208 |
| Convolution + BatchNorm + ReLU | 32 | 104 × 104 |
| Convolution + BatchNorm + ReLU | 64 | 52 × 52 |
| Convolution + BatchNorm + ReLU | 128 | 26 × 26 |
| Convolution + BatchNorm + ReLU | 64 | 26 × 26 |
| Convolution + BatchNorm + ReLU | 64 | 26 × 26 |
| Convolution + BatchNorm + ReLU | 128 | 26 × 26 |
| Detection head (1 × 1 convolution) | 5 | 26 × 26 |

Each grid cell predicts five values: an objectness score, two offsets for the center of the bounding box within the cell, and its normalized width and height. The network produces raw logits; sigmoid activation is used to decode predictions.

The first version had four main convolutional layers and a theoretical receptive field of 31 × 31 pixels. Three additional convolutional layers were introduced in V2 to increase the receptive field to 127 × 127 pixels while preserving the output resolution. This gives the network more spatial context when detecting vehicles of different sizes.

A cell can represent only one object. If several annotated vehicle centers fall in the same cell, the training target retains the largest box. This is a deliberate simplification and an important architectural limitation.

### Training

The model uses a custom objective that combines objectness and localization errors:

$$
\mathcal{L} = \mathcal{L}_{obj} + 0.5\mathcal{L}_{noobj} + 5\mathcal{L}_{box}
$$

Objectness is evaluated using Binary Cross Entropy with logits. Positive and background cells are averaged separately so that the large number of empty cells does not dominate the objective. Bounding box regression uses Smooth L1 Loss and is evaluated only on cells containing an annotated vehicle.

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Input resolution | 416 × 416 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Batch size | 16 |
| Epochs | 20 |
| Training environment | Google Colab with CUDA GPU acceleration |
| Weight initialization | From scratch |
| Model selection | Lowest validation loss |

The final epoch reached a training loss of **0.0558** and a validation loss of **0.7191**. The gap indicates that generalization is still a challenge. The retained checkpoint is the one with the lowest validation loss, which is not necessarily the final epoch.

### Video analysis

During inference, TrafficNet predicts bounding boxes and objectness scores for each video frame. Low-confidence predictions are filtered out, and Non-Maximum Suppression (NMS) removes strongly overlapping detections, using Intersection over Union (IoU) to determine their overlap.

A simple **centroid-based tracker** associates detections between frames using Euclidean distance. Each tracked vehicle receives an identifier; tracks are temporarily retained when detections are missed and removed after repeated absence.

The counting stage checks whether the center of a tracked object crosses a horizontal virtual line. A small margin around the line reduces sensitivity to small changes in position. Vehicles can be counted in both directions, and a track is counted at most once.

The application exports the number of detections per frame, video time and cumulative vehicle counts to a CSV file. A separate analytics script reads these values with Pandas and generates traffic plots with Matplotlib.

### Experimental comparison with YOLO

Both detectors were evaluated on the same randomly selected sample of **200 annotated UA-DETRAC test images** using CPU inference at an input-size setting of 416 pixels. Precision, Recall and F1 were measured at a score threshold of 0.5 and an IoU matching threshold of 0.5. AP50 was calculated across confidence thresholds using a low initial score cutoff of 0.01 and 101-point interpolated precision.

| Metric | TrafficNet V2 | YOLO |
|---|---:|---:|
| Precision | 0.1631 | **0.9403** |
| Recall | **0.6345** | 0.3337 |
| F1-score | 0.2595 | **0.4926** |
| AP50 | 0.3037 | **0.7152** |
| FPS (CPU) | **70.21** | 23.98 |

TrafficNet was approximately **2.93 times faster** in this particular CPU benchmark. Its lightweight architecture comes at a cost: it produces more false positives and has considerably lower overall detection accuracy, as reflected by AP50.

The higher recall at the chosen confidence threshold does not establish that TrafficNet is a better detector. Confidence scores are not necessarily calibrated in the same way across the two models.

These results are an exploratory comparison, not an official UA-DETRAC benchmark. Ignored regions are not handled, vehicle categories are mapped approximately (YOLO car, bus and truck detections are compared with the single vehicle class), and only a sample of the test set was evaluated. The reported FPS includes prediction preprocessing and post-processing but excludes image loading, visualization and tracking. Performance depends on hardware and configuration. It is not a measurement of end-to-end video playback speed.

### Repository structure

```text
TrafficVision-AI/
├── src/
│   ├── model.py              # TrafficNet CNN
│   ├── dataset.py            # XML parsing and training targets
│   ├── loss.py               # Custom detection loss
│   ├── train.py              # Reduced local training test
│   ├── train_colab.py        # Full GPU training (Colab)
│   ├── predict.py            # Visual prediction comparison
│   ├── video.py              # Video inference and NMS
│   ├── traffic_analysis.py   # Tracking, counting and CSV export
│   ├── analytics.py          # Traffic statistics and plots
│   └── evaluate.py           # Experimental benchmark
├── models/
│   └── trafficnet_v2.pt      # Trained TrafficNet checkpoint
├── outputs/                 # Generated results
├── prepare_colab.py          # Package training data for Colab
├── main.py                   # Initial YOLO experiment
├── requirements.txt
└── README.md
```

The dataset is not included in the repository. Training and evaluation require the original data; video inference only requires the trained checkpoint and an input video.

### Getting started

Clone the repository and install dependencies:

```bash
git clone https://github.com/bruno12345636/TrafficVision-AI.git
cd TrafficVision-AI
python -m venv .venv
```

On Windows PowerShell, activate the environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run detection, tracking and counting with a local video:

```bash
python src/traffic_analysis.py "path/to/video.mp4"
```

Press `q` to stop the OpenCV video window. The application writes the accumulated statistics to `outputs/traffic_stats.csv`.

Visualize the generated statistics:

```bash
python src/analytics.py
```

The default confidence threshold, NMS threshold and counting line position can be adjusted in the traffic analysis script. The application uses CPU inference locally and requires a graphical desktop to display the video window.

### Reproducing training and evaluation

Download UA-DETRAC from its project website, following its applicable access and usage terms. Arrange the original images and XML annotations as follows:

```text
data/detrac/
├── DETRAC-Images/
├── DETRAC-Train-Annotations-XML/
└── DETRAC-Test-Annotations-XML/
```

Test the dataset, network and loss:

```bash
python src/dataset.py
python src/model.py
python src/loss.py
```

The local training script is a reduced smoke test. To reproduce the complete GPU training experiment, run `python prepare_colab.py`, upload the generated ZIP to Google Drive, extract it in a GPU-enabled Google Colab session, mount Drive and run `src/train_colab.py` from the extracted project root. The script saves the best checkpoint and training history to Drive. Copy the resulting checkpoint into `models/trafficnet_v2.pt` before local inference.

Run the evaluation, with the original test images and matching XML files available:

```bash
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
python src/evaluate.py
```

The evaluator uses Ultralytics YOLO weights (the checkpoint name can be adjusted in the script). If those weights are not already available locally, a download may be required. Results are saved to `outputs/model_comparison.csv`.

### Limitations and future work

The current version is a functional research and portfolio prototype, not a production-ready traffic monitoring solution. Potential improvements include data augmentation, better handling of small and overlapping vehicles, multiple predictions per grid cell, an IoU-based localization loss, more robust multi-object tracking, and evaluation using the official UA-DETRAC protocol. Counting accuracy also needs separate validation against manually counted vehicles.

The project has helped me connect the mathematical foundations of neural networks with practical computer vision engineering: data preparation, optimization, GPU training, model evaluation and the integration of a trained model into a working application.

## Español

### Motivación

TrafficVision AI nace con la idea de entender cómo funciona realmente un sistema de detección de objetos, en lugar de limitarme a utilizar una red neuronal preentrenada para reconocer vehículos.

Por eso desarrollé **TrafficNet**, una CNN ligera implementada en PyTorch y entrenada desde pesos inicializados aleatoriamente. El objetivo es recorrer todo el proceso de desarrollo de una solución de inteligencia artificial: preparar los datos, diseñar la arquitectura, definir la función de pérdida, entrenar el modelo, procesar vídeos y analizar los resultados obtenidos.

YOLO sirve como referencia para valorar de manera objetiva las ventajas y limitaciones de la arquitectura propia, no como punto de partida de sus pesos.

### Preparación de los datos

Se utiliza **UA-DETRAC**, un conjunto de secuencias de vídeo de tráfico con anotaciones de vehículos en formato XML.

El código extrae las coordenadas de las cajas anotadas, convierte las imágenes a RGB, cambia su resolución a 416 × 416 píxeles, normaliza sus valores y las transforma en tensores compatibles con PyTorch. Para reducir el coste computacional se selecciona uno de cada diez fotogramas anotados, obteniendo 8.229 imágenes disponibles del conjunto de entrenamiento original.

Todos los vehículos se agrupan en una única clase. Cada objeto se asigna a una celda de una cuadrícula de 26 × 26 según la posición de su centro.

La separación entre entrenamiento y validación se realiza por secuencias completas de vídeo, aproximadamente un 80 % y un 20 % de las secuencias, para evitar que imágenes casi idénticas aparezcan en ambos conjuntos. Las secuencias oficiales de test se mantienen independientes.

### Arquitectura y entrenamiento

TrafficNet V2 es una red neuronal convolucional que recibe imágenes de dimensiones `(3, 416, 416)` y genera una salida de dimensiones `(26, 26, 5)`.

Cuenta con siete capas convolucionales principales, normalización por lotes, activaciones ReLU y una cabeza de detección convolucional de 1 × 1. Cada celda predice cinco valores: una puntuación de presencia de objeto, dos desplazamientos para localizar el centro del vehículo y dos dimensiones normalizadas de la caja.

La primera versión tenía un campo receptivo teórico de 31 × 31 píxeles. En la segunda versión se amplió hasta 127 × 127 mediante tres convoluciones adicionales, manteniendo la resolución de la cuadrícula. De este modo, la red dispone de mayor contexto espacial para reconocer vehículos de distintos tamaños.

La función de pérdida se ha diseñado específicamente para el problema:

$$
\mathcal{L} = \mathcal{L}_{obj} + 0.5\mathcal{L}_{noobj} + 5\mathcal{L}_{box}
$$

Se utiliza Binary Cross Entropy para estimar la presencia de vehículos y Smooth L1 para la regresión de sus cajas. Las coordenadas solo contribuyen a la pérdida en las celdas que contienen un objeto anotado. Las contribuciones de las celdas con objeto y de fondo se promedian por separado.

El modelo se entrenó en Google Colab con aceleración GPU y CUDA durante 20 épocas, usando Adam, una tasa de aprendizaje inicial de 0,001 y lotes de 16 imágenes. Se conservó el checkpoint con menor pérdida de validación.

En la última época se obtuvo una pérdida de entrenamiento de 0,0558 y una pérdida de validación de 0,7191. Esta diferencia refleja la necesidad de mejorar la generalización del modelo y es uno de los puntos que deja abiertos el proyecto.

### Detección, seguimiento y análisis de tráfico

Una vez entrenada la red, se utiliza para detectar vehículos en cada fotograma de un vídeo. Las predicciones se transforman en cajas delimitadoras, se filtran por confianza y se aplica Non-Maximum Suppression (NMS) para reducir las detecciones duplicadas.

A continuación, un algoritmo sencillo de seguimiento por centroides utiliza la distancia euclídea para asociar detecciones de fotogramas sucesivos. Así, cada vehículo puede conservar un identificador mientras permanece en escena.

El sistema incorpora una línea virtual de conteo. Cuando el centro de un vehículo cruza esa línea, se actualiza el contador correspondiente a su sentido de desplazamiento. Un margen alrededor de la línea ayuda a reducir falsos cruces debidos a pequeñas oscilaciones de la caja.

Los resultados se exportan a `outputs/traffic_stats.csv`, que contiene el tiempo de vídeo, el número de detecciones por fotograma y los conteos acumulados en ambos sentidos. Posteriormente, Pandas y Matplotlib permiten explorar estos datos y representar gráficamente la evolución del tráfico.

Este enfoque convierte las predicciones de una red neuronal en información que puede utilizarse para analizar una escena de tráfico.

### Evaluación comparativa

Se realizó una evaluación experimental de TrafficNet V2 y YOLO sobre las mismas 200 imágenes seleccionadas del conjunto independiente de test. Las métricas se obtuvieron en CPU, utilizando un ajuste de tamaño de entrada de 416 píxeles.

| Métrica | TrafficNet V2 | YOLO |
|---|---:|---:|
| Precision | 16,31 % | **94,03 %** |
| Recall | **63,45 %** | 33,37 % |
| F1-score | 25,95 % | **49,26 %** |
| AP50 | 30,37 % | **71,52 %** |
| FPS (CPU) | **70,21** | 23,98 |

TrafficNet consiguió una velocidad de procesamiento aproximadamente 2,93 veces superior en este experimento. Sin embargo, YOLO presenta una capacidad de detección global considerablemente mejor, como muestran la precisión y AP50. TrafficNet genera un número elevado de falsos positivos.

Precision, Recall y F1 se calcularon con un umbral de confianza de 0,5 e IoU mínimo de 0,5; AP50 se calculó a través de distintos niveles de confianza. El mayor recall de TrafficNet a ese umbral no implica que sea globalmente superior: los niveles de confianza de ambos modelos pueden tener calibraciones diferentes.

Hay que interpretar estos valores como una comparativa exploratoria, no como un benchmark oficial de UA-DETRAC. No se gestionan las regiones ignoradas, existe una correspondencia aproximada entre las clases de vehículos de YOLO y la clase única del modelo propio, y se emplea una muestra de test. Los FPS se refieren a la detección en CPU, incluyendo preprocesamiento y posprocesamiento, pero no a la reproducción completa de vídeo con seguimiento y visualización.

### Tecnologías

| Tecnología | Aplicación |
|---|---|
| Python | Desarrollo del pipeline |
| PyTorch | Arquitectura, función de pérdida y entrenamiento |
| CUDA y Google Colab | Aceleración del entrenamiento |
| OpenCV | Procesamiento de imagen, vídeo y NMS |
| NumPy | Operaciones numéricas y seguimiento |
| Pandas y Matplotlib | Análisis y visualización del tráfico |
| Ultralytics YOLO | Modelo de referencia experimental |
| Git y GitHub | Control de versiones y documentación |

### Cómo ejecutar el proyecto

Consulta la estructura de archivos y las instrucciones detalladas de instalación, entrenamiento y evaluación de la sección en inglés.

Una vez instalado el entorno y disponibles los pesos de TrafficNet, ejecuta:

```bash
python src/traffic_analysis.py "ruta/al/video.mp4"
```

El programa mostrará las detecciones, los identificadores y el contador de vehículos. Pulsa `q` para finalizar.

Para visualizar las estadísticas exportadas:

```bash
python src/analytics.py
```

El entrenamiento completo y la evaluación requieren descargar UA-DETRAC por separado. Los datos originales no se distribuyen en este repositorio.

### Limitaciones y posibles mejoras

La versión actual es un prototipo orientado al aprendizaje y a la experimentación. La restricción de un vehículo por celda dificulta la detección en escenas densas, la red genera falsos positivos y el seguimiento por centroides puede perder o intercambiar identificadores cuando los objetos se ocultan o se cruzan. En consecuencia, el conteo tampoco debe considerarse exacto sin una validación independiente.

Entre las mejoras que me gustaría explorar están el aumento de datos, la detección a distintas escalas, funciones de pérdida basadas en IoU, modelos de seguimiento más robustos y una evaluación conforme al protocolo oficial del dataset.

Más allá del resultado final, lo que más me interesa de este proyecto es haber podido comprender y desarrollar cada una de las etapas que forman un sistema de visión artificial, desde el planteamiento matemático del problema hasta su aplicación sobre vídeos reales.

---

**Author / Autor**

Bruno Araguás Calvo — Mathematics Graduate | MSc in Data Science

[GitHub](https://github.com/bruno12345636) · [LinkedIn](https://www.linkedin.com/in/bruno-araguas-calvo/)
