"""
HyperFace — imagen única optimizada contra Viola-Jones
Autor del concepto: Adam Harvey (ahprojects.com/hyperface)

Uso:
    python hyperface_final.py
    python hyperface_final.py --iters 5000    # más iteraciones = mejor resultado
    python hyperface_final.py --seed 42        # resultado reproducible

Requiere: opencv-python Pillow numpy
    pip install opencv-python Pillow numpy
"""

import cv2
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
import random, time, argparse, os

# ── Argumentos ────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=5000,
                    help="Iteraciones de optimización (default: 5000)")
parser.add_argument("--seed",  type=int, default=None,
                    help="Seed fija para reproducir un resultado")
parser.add_argument("--size",  type=int, default=800,
                    help="Tamaño de la imagen en píxeles (default: 800)")
parser.add_argument("--cell",  type=int, default=80,
                    help="Tamaño de celda base en píxeles (default: 80)")
args = parser.parse_args()

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not os.path.exists(CASCADE_PATH):
    print("ERROR: OpenCV no incluye haarcascade_frontalface_default.xml")
    exit(1)

W = H      = args.size
N_ITERS    = args.iters
CELL       = args.cell
seed       = args.seed if args.seed else int(time.time())

np.random.seed(seed)
random.seed(seed)
print(f"Seed: {seed}  |  Iteraciones: {N_ITERS}  |  Imagen: {W}x{H}")

detector = cv2.CascadeClassifier(CASCADE_PATH)

# ── 1. Leer features Haar reales del XML ─────────────────────────────────
def parse_features(xml_path, n_stages=4):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    all_features = []
    for stage in root.findall(".//stages/_")[:n_stages]:
        for feat in stage.findall(".//feature"):
            rects = []
            for r in feat.findall("rects/_"):
                v = r.text.strip().split()
                rects.append((int(v[0]), int(v[1]), int(v[2]), int(v[3]), float(v[4])))
            if rects:
                all_features.append(rects)
    return all_features

features = parse_features(CASCADE_PATH, n_stages=4)
print(f"Features Haar cargadas: {len(features)}")

# ── 2. Construir celda base 24x24 desde el heatmap de features ───────────
heatmap = np.zeros((24, 24), dtype=np.float32)
for rects in features:
    for (x, y, w, h, weight) in rects:
        heatmap[y:y+h, x:x+w] += weight

# Positivo → blanco, negativo → negro (B&W puro)
cell_24 = np.where(heatmap > 0, 255, 0).astype(np.uint8)

# Escalar al tamaño de celda de impresión
cell_big = cv2.resize(cell_24, (CELL, CELL), interpolation=cv2.INTER_NEAREST)

# Guardar celda base amplificada para poder verla
cell_vis = cv2.resize(cell_24, (480, 480), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("celda_base.png", cell_vis)
print(f"celda_base.png guardada (480x480px, la firma visual del clasificador)")

# ── 3. Canvas inicial: tile de la celda + ruido aleatorio ────────────────
canvas = np.zeros((H, W), np.uint8)
for y in range(0, H, CELL):
    for x in range(0, W, CELL):
        ey = min(y+CELL, H)
        ex = min(x+CELL, W)
        canvas[y:ey, x:ex] = cell_big[:ey-y, :ex-x]

# Ruido inicial (varía con el seed → cada corrida da resultado diferente)
noise_pct = 0.15
flip_mask = np.random.rand(H, W) < noise_pct
canvas[flip_mask] = 255 - canvas[flip_mask]

# ── 4. Score: cuántas detecciones genera el patrón ───────────────────────
def score(img):
    faces = detector.detectMultiScale(
        img,
        scaleFactor = 1.05,
        minNeighbors = 1,
        minSize = (24, 24),
        maxSize = (200, 200)
    )
    return 0 if len(faces) == 0 else len(faces)

current_score = score(canvas)
best_score    = current_score
best_canvas   = canvas.copy()
print(f"Score inicial: {current_score}")
print(f"Optimizando... (puede tardar varios minutos según --iters)")
print(f"{'─'*50}")

# ── 5. Hill-climbing: mutar bloques, conservar si mejora ─────────────────
# Multi-escala: bloques pequeños refinan detalles, grandes cambian estructura
block_sizes = [4, 8, 16, 24, 32, 48]
t0 = time.time()

for i in range(N_ITERS):
    bs = random.choice(block_sizes)
    bx = random.randint(0, W - bs)
    by = random.randint(0, H - bs)

    # Flip bloque
    backup = canvas[by:by+bs, bx:bx+bs].copy()
    canvas[by:by+bs, bx:bx+bs] = 255 - canvas[by:by+bs, bx:bx+bs]

    s = score(canvas)

    if s >= current_score:
        current_score = s
        if s > best_score:
            best_score  = s
            best_canvas = canvas.copy()
            elapsed = time.time() - t0
            print(f"  iter {i:6d} | score {best_score:4d} | {elapsed:.0f}s")
    else:
        canvas[by:by+bs, bx:bx+bs] = backup

    # Progreso cada 500 iters
    if (i+1) % 500 == 0:
        elapsed = time.time() - t0
        print(f"  [{i+1:6d}/{N_ITERS}] score actual: {current_score} | {elapsed:.0f}s")

print(f"{'─'*50}")
print(f"Score final: {best_score} detecciones")

# ── 6. Guardar resultados ─────────────────────────────────────────────────
# Detección final
faces_final = detector.detectMultiScale(
    best_canvas, scaleFactor=1.05, minNeighbors=1,
    minSize=(24,24), maxSize=(200,200)
)

# Con cajas verdes para verificar
result_color = cv2.cvtColor(best_canvas, cv2.COLOR_GRAY2BGR)
for (fx, fy, fw, fh) in faces_final:
    cv2.rectangle(result_color, (fx,fy), (fx+fw,fy+fh), (0,220,50), 2)
cv2.putText(result_color, f"{len(faces_final)} detecciones  seed={seed}",
            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,220,50), 2)

# Nombre de archivo incluye seed para no sobreescribir entre corridas
cv2.imwrite(f"hyperface_detecciones_s{seed}.png", result_color)
Image.fromarray(best_canvas).save(
    f"hyperface_imprimir_s{seed}.png", dpi=(300,300))

print(f"\nGuardados:")
print(f"  celda_base.png                    — firma visual del clasificador")
print(f"  hyperface_imprimir_s{seed}.png     — B&W limpio para imprimir")
print(f"  hyperface_detecciones_s{seed}.png  — con cajas verdes para verificar")
