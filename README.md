# ADV_YOLO_MX

Código experimental de tesis para generar parches adversariales naturalistas
contra detección de personas con YOLO. El repositorio contiene tres líneas de
trabajo activas:

- **SeedFlow:** inicialización visual congelada con capas orgánicas entrenables.
- **Gallo ExteriorFlow:** residual multiescala con cobertura automática que
  protege la figura principal del gallo y concentra cambios en el exterior.
- **Haar HyperFace:** patrón optimizado contra el clasificador Viola–Jones de
  OpenCV.

Los datasets, pesos, checkpoints y resultados no están incluidos.

## Instalación

Se recomienda Python 3.10 y un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ultralytics descarga `yolov8s.pt` automáticamente cuando no existe localmente.

## Dataset INRIA

Descarga INRIA Person por separado y organiza las imágenes y etiquetas YOLO:

```text
inria/
└── Train/
    └── pos/
        ├── imagenes...
        └── yolo-labels/
            └── etiquetas...
```

El dataset no debe añadirse al repositorio y está cubierto por `.gitignore`.

## SeedFlow

Ejemplo con los recursos incluidos:

```powershell
python train_patch_virgen_seedflow.py paper_obj `
  --init-image assets/bigga_gallo.jpeg `
  --virgen assets/gallos.png `
  --mask assets/mascaragallos.png
```

SeedFlow conserva la imagen inicial como búfer congelado. Se entrenan las capas
orgánicas, el flujo cromático y las transformaciones adversariales, no el vector
latente de BigGAN.

## Gallo ExteriorFlow

```powershell
python train_patch_gallo_exteriorflow.py paper_obj
```

La cobertura del gallo se calcula automáticamente. No requiere una máscara
manual y hereda EOT geométrico, fotométrico, de tela, cámara y JPEG.

## Haar HyperFace

```powershell
python haar/train_haar_hyperface.py --iters 5000 --seed 42
```

El XML de Haar se obtiene desde la instalación de `opencv-python`.

## Salidas

Los entrenamientos escriben en `saved_patches/` y TensorBoard en `runs/`.
Ambas carpetas están excluidas de Git.

## Licencia y procedencia

Este trabajo deriva del proyecto adversarial-yolo y conserva su archivo de
licencia. Revisa también las licencias de Ultralytics, INRIA, BigGAN y de cada
recurso visual antes de redistribuir modelos o datasets.
