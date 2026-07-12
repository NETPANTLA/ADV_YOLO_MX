"""
train_patch_virgen_seedflow.py
==================================
Variante para tesis: parte de una imagen inicial tipo BigGAN / naturalistica
con tonos rosados y la optimiza contra YOLO conservando tu composicion:

  patch_final = fondo optimizable dentro de mascara.png + virgen_sin_fondo.png

No corre Stable Diffusion ni BigGAN durante entrenamiento. La imagen inicial se
usa como semilla estetica. Encima aprende una correccion adversarial suave y una
correccion adversarial continua y suavizada. Ademas activa cloth/TRACE dentro del EoT para ropa.

Uso:
    python train_patch_virgen_seedflow.py paper_obj --biggan-id 819 --biggan-seed 5 --biggan-truncation 0.75
    python train_patch_virgen_seedflow.py paper_obj --biggan-id 879 --biggan-seed 5 --biggan-truncation 0.75
    python train_patch_virgen_seedflow.py paper_obj --init-image mi_biggan.png
"""

import PIL
import load_data
from tqdm import tqdm
from load_data import *
import gc
import matplotlib.pyplot as plt
from torch import autograd
import torch.nn as nn
from torchvision import transforms
from tensorboardX import SummaryWriter

import patch_config
import sys
import time
import os
import numpy as np
from PIL import Image, ImageOps
from adv_extras import ClothTransformer
from eot_physical import PhysicalEoT

# -- Rutas --
VIRGEN_PATH = "virgen_sin_fondo.png"
MASK_PATH   = "mascara.png"
INIT_IMAGE_PATH = None
INIT_ID = 819  # stage: escena oscura con luces y figuras, buen punto de partida
BIGGAN_ID = None
BIGGAN_SEED = 5
BIGGAN_TRUNCATION = 0.75
BIGGAN_MODEL = "biggan-deep-256"
USE_PHYSICAL_EOT = True
PHYSICAL_EOT_P_APPLY = 0.75
PHYSICAL_EOT_JPEG = True
PHYSICAL_EOT_PERSPECTIVE = False

INIT_ID_PRESETS = {
    879: ("umbrella_scene", [
        (0.08, 0.12, 0.18), (0.18, 0.42, 0.72), (0.10, 0.70, 0.78),
        (0.92, 0.86, 0.18), (0.98, 0.20, 0.30), (0.95, 0.62, 0.78)
    ]),
    949: ("strawberry", [
        (0.78, 0.05, 0.16), (0.96, 0.16, 0.38), (0.98, 0.58, 0.72),
        (0.92, 0.44, 0.18), (0.18, 0.03, 0.10)
    ]),
    957: ("pomegranate", [
        (0.55, 0.02, 0.12), (0.86, 0.03, 0.24), (0.98, 0.22, 0.42),
        (0.92, 0.54, 0.24), (0.12, 0.02, 0.08)
    ]),
    107: ("jellyfish", [
        (0.92, 0.18, 0.56), (0.70, 0.10, 0.78), (0.96, 0.58, 0.86),
        (0.10, 0.28, 0.72), (0.04, 0.55, 0.78)
    ]),
    108: ("sea_anemone", [
        (0.95, 0.14, 0.52), (0.86, 0.05, 0.28), (0.94, 0.45, 0.16),
        (0.56, 0.10, 0.78), (0.04, 0.42, 0.74)
    ]),
    130: ("flamingo", [
        (0.98, 0.44, 0.62), (0.92, 0.20, 0.42), (0.98, 0.70, 0.78),
        (0.78, 0.18, 0.30), (0.08, 0.04, 0.12)
    ]),
    973: ("coral_reef", [
        (0.92, 0.18, 0.50), (0.96, 0.34, 0.22), (0.72, 0.12, 0.78),
        (0.04, 0.50, 0.76), (0.12, 0.03, 0.14)
    ]),
}

# === (1) PALETA ADV-ORGANICA SIN VERDE ===
# La paleta SOLO controla la zona adversarial (dentro de la mascara); la
# Virgen de abajo conserva sus colores reales via virgen_tensor*(1-mascara).
# Esta rampa toma tu referencia (rojo/naranja, magenta, azul profundo, cian
# de borde y crema) pero baja un poco la saturacion para evitar resultado
# raver/psicodelico. El cian queda como acento, no como color dominante.
PALETTE_GUADALUPE = [
    (0.02, 0.025, 0.10),  # 0 casi negro azulado
    (0.12, 0.04, 0.28),   # 1 purpura oscuro
    (0.68, 0.03, 0.18),   # 2 carmesi
    (0.92, 0.06, 0.02),   # 3 rojo-naranja
    (0.95, 0.34, 0.08),   # 4 naranja
    (0.95, 0.72, 0.38),   # 5 crema/ambar
    (0.94, 0.13, 0.55),   # 6 rosa-magenta
    (0.52, 0.18, 0.86),   # 7 violeta
    (0.08, 0.28, 0.72),   # 8 azul
    (0.05, 0.68, 0.86),   # 9 cian, no verde
]
PAL_TEMP = 0.55  # vivo, pero no tan duro como 0.3; evita poster/raver.
PALETTE_TARGET = [
    0.08,  # 0 negro/azul: sombras y agujeros
    0.06,  # 1 purpura
    0.14,  # 2 carmesi
    0.15,  # 3 rojo
    0.14,  # 4 naranja
    0.12,  # 5 crema/ambar
    0.13,  # 6 magenta
    0.07,  # 7 violeta
    0.06,  # 8 azul
    0.05,  # 9 cian acento
]

# === (2) FUGA DE COLOR CONTROLADA ===
# 0.0 = color estrictamente dentro del casco de la paleta (como v2).
# 0.30 = 30% de deriva RGB libre, con la paleta como ancla (mas color).
COLOR_FREEDOM = 0.0
# ProyecciÃ³n final estricta a la paleta.
# Evita verdes producidos por BigGAN, delta RGB y mezclas posteriores.
USE_FINAL_PALETTE_PROJECTION = True

# 1.0 = cada pÃ­xel termina exactamente en un color de la paleta.
# Valores menores conservan mÃ¡s degradado, pero pueden reintroducir verdes.
FINAL_PALETTE_STRENGTH = 1.0

# === (3) CAPA GABOR SOBRIA (frecuencia media sin color raver) ===
# La frecuencia media ayuda contra YOLO, pero en color produce estetica
# psicodelica. Aqui se activa poco y como luz/sombra monocroma sobre la paleta.
N_GABOR = 0
GAB_F_MIN,     GAB_F_MAX     = 4.0, 22.0    # frecuencia media util, no micro-rayado
GAB_SIG_MIN,   GAB_SIG_MAX   = 0.12, 0.30
GAB_GAMMA_MIN, GAB_GAMMA_MAX = 1.0, 2.0     # menos elongacion = menos franjas duras
GAB_AMP_MAX                  = 0.13
BLOB_ALPHA_MAX               = 0.72   # evita que un blob tardio tape todo

# -- Cantidad de primitivas de las otras dos capas --
# --- AJUSTE PAÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¹ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œUELO: menos primitivas, mas grandes y suaves = humo/marmol.
# Halos con POCOS lobulos y poca amplitud = glow suave, NO las cuÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±as/cuernos
# triangulares que saturaban a blanco sobre la cabeza de la Virgen.
# Valores v3 originales entre comentarios por si quieres volver.
# --- CONFIG AURA (referencia degradado difuso): SOLO blobs grandes.
# Halos OFF (eran la fuente de las puntas/triangulos) y Gabor OFF (era el
# rayado raver). La agresividad viene de contraste de paleta + vineta + area
# + cloth-aware, NO de frecuencia alta.
N_BLOBS = 0                                   # no se usa: manda la imagen BigGAN
N_HALOS = 0                                   # OFF (adios triangulos)
BLOB_SIG_MIN, BLOB_SIG_MAX = 0.12, 0.42       # menos niebla, mas variacion local
N_OBJECTS = 0                                  # OFF: las elipses rotadas terminaban sugiriendo celdas/abanicos
N_PEDESTRIANS = 18                             # siluetas suaves: formas utiles sin triangulos
OBJ_SIG_MIN, OBJ_SIG_MAX = 0.180, 0.340
OBJ_ASPECT_MIN, OBJ_ASPECT_MAX = 0.92, 1.08
OBJ_ALPHA_MAX = 0.08
OBJ_HOLE_MAX = 0.03
OBJ_SHINE_MAX = 0.03

LOW_DELTA_SIZE = 32                            # mas resolucion que notri; suficiente ataque sin celda gruesa
DELTA_SMOOTH_KERNEL = 13
ORGANIC_SMOOTH_KERNEL = 9
DELTA_MAX_GAIN = 0.115
PED_ALPHA_MAX = 0.34

# Vineta oscura (marco): estetica de tus referencias + rompe la silueta del
# cuerpo (utilidad adversarial). VIG_POS = que tan adentro llega; VIG_SOFT =
# suavidad del borde. La intensidad (vig_strength) es un parametro que aprende.
VIG_POS  = 0.10
VIG_SOFT = 0.045
HALO_W_MIN,   HALO_W_MAX   = 0.030, 0.120     # orig 0.010, 0.060 (anillos anchos = glow)
HALO_K_MIN,   HALO_K_MAX   = 1.0, 4.0         # orig 4.0, 28.0   (POCOS lobulos = sin puntas)
HALO_AMP_MAX               = 0.45             # orig 0.90        (no satura a blanco)
HALO_CA_MAX                = 0.010            # orig 0.020

# -- Pesos de loss --
W_TV         = 0.58   # deja optimizar mas que notri, todavia suaviza para tela
W_NPS        = 0.02
W_DIAGONAL   = 0.95   # penaliza resolver con rayos/triangulos
W_CELL       = 0.45   # penaliza fronteras tipo Voronoi sin matar manchas suaves
W_PAL_COMMIT = 0.0    # la paleta no debe dominar a BigGAN
W_PAL_BALANCE = 0.0
W_INIT_ANCHOR = 0.30  # menos rigido: busca eficacia pero conserva estructura BigGAN
BRIGHTNESS_LIMIT = 0.64
W_BRIGHTNESS     = 0.08
SATURATION_LIMIT = 0.95
W_SATURATION     = 0.06
W_GREEN          = 0.5

VIRGEN_BG_COLOR = (0, 0, 0)   # fondo sobre el que se compone la Virgen (linea).
HIRES_TARGET_CM = 30
HIRES_DPI       = 300

# === EXPORT PARA PAÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¹ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œUELO (sublimacion) ===
# virgen_sin_fondo.png y mascara.png son 3000x3000. El generador es
# resolucion-independiente, asi que render nativo a 3000px NO interpola la
# Virgen. 3000px @ 30cm = 254 dpi (de sobra para tela; el hilo no resuelve mas).
SOURCE_PX = 3000
PRINT_CM  = 30.0
# Perfil ICC CMYK de tu impresora/RIP de sublimacion. Si lo pones aqui, la
# conversion a CMYK es gestionada (color fiel). Si es None, se hace una
# conversion CMYK ingenua (sirve como archivo tecnico pero el color puede
# verse apagado; para sublimacion fiel casi siempre conviene exportar el TIFF
# RGB y dejar que el RIP convierta con su perfil).
CMYK_ICC_PROFILE = None       # p.ej. "perfiles/mi_sublimacion.icc"


def select_torch_device():
    if not torch.cuda.is_available():
        print("CUDA no disponible: entrenando en CPU.")
        return torch.device("cpu")
    try:
        device = torch.device("cuda")
        torch.empty(1, device=device).sum().item()
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"CUDA OK: {name} sm_{cap[0]}{cap[1]} | torch {torch.__version__}")
        return device
    except RuntimeError as e:
        name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else "GPU"
        print("\nAVISO CUDA: PyTorch no puede ejecutar kernels en esta GPU.")
        print(f"  GPU detectada: {name}")
        print(f"  torch={torch.__version__}, cuda_runtime={torch.version.cuda}")
        print(f"  Error: {str(e).splitlines()[0]}")
        print("  Fallback: CPU. Para entrenar rapido, instala PyTorch con CUDA compatible.\n")
        return torch.device("cpu")


DEVICE = select_torch_device()


def generate_biggan_init_image(class_id, seed=BIGGAN_SEED,
                               truncation=BIGGAN_TRUNCATION,
                               model_name=BIGGAN_MODEL):
    """
    Genera UNA imagen BigGAN real desde un id ImageNet y la guarda en disco.
    No participa en el entrenamiento; solo produce la semilla estetica.
    Requiere:
        pip install pytorch-pretrained-biggan
    """
    try:
        from pytorch_pretrained_biggan import (
            BigGAN, one_hot_from_int, truncated_noise_sample
        )
    except ImportError as e:
        raise ImportError(
            "Falta pytorch-pretrained-biggan. Instala con:\n"
            "  python -m pip install pytorch-pretrained-biggan\n"
            "Luego corre, por ejemplo:\n"
            "  python train_patch_virgen_seedflow.py paper_obj --biggan-id 819"
        ) from e

    os.makedirs("saved_patches/init_images", exist_ok=True)
    out_path = os.path.join(
        "saved_patches", "init_images",
        f"{model_name}_id{int(class_id):03d}_seed{int(seed)}_tr{truncation:.2f}.png"
    )
    if os.path.exists(out_path):
        print(f"BigGAN init cache: {out_path}")
        return out_path

    device = DEVICE
    print(f"Generando BigGAN real: model={model_name}, id={class_id}, "
          f"seed={seed}, truncation={truncation}, device={device}")
    model = BigGAN.from_pretrained(model_name).to(device).eval()
    noise = truncated_noise_sample(
        truncation=truncation, batch_size=1, seed=seed
    )
    class_vec = one_hot_from_int([int(class_id)], batch_size=1)
    noise = torch.from_numpy(noise).to(device)
    class_vec = torch.from_numpy(class_vec).to(device)
    with torch.no_grad():
        out = model(noise, class_vec, truncation)
    img = ((out[0].detach().cpu() + 1.0) / 2.0).clamp(0, 1)
    transforms.ToPILImage("RGB")(img).save(out_path)
    print(f"BigGAN init guardada: {out_path}")
    return out_path


# === GENERADOR IMAGE-INIT + TRACE ===
class HybridPatchGenerator(nn.Module):
    def __init__(self, palette, n_blobs=N_BLOBS, n_halos=N_HALOS, n_gabor=N_GABOR,
                 init_image_path=INIT_IMAGE_PATH, init_id=INIT_ID, init_size=300):
        super().__init__()
        self.n_blobs, self.n_halos, self.n_gabor = n_blobs, n_halos, n_gabor
        self.register_buffer('palette', torch.tensor(palette, dtype=torch.float32))
        self.register_buffer('palette_target', torch.tensor(PALETTE_TARGET, dtype=torch.float32))
        K = self.palette.shape[0]
        u = lambda *s, a=-2.5, b=2.5: torch.empty(*s).uniform_(a, b)

        init = self._load_or_make_init(init_image_path, init_id, init_size)
        init = init.clamp(1e-4, 1 - 1e-4)
        self.register_buffer('init_img', init)
        low = F.interpolate(init.unsqueeze(0), (LOW_DELTA_SIZE, LOW_DELTA_SIZE), mode='bicubic',
                            align_corners=True).squeeze(0).clamp(1e-4, 1 - 1e-4)
        self.low_logits = nn.Parameter(torch.logit(low), requires_grad=False)
        self.low_delta = nn.Parameter(torch.zeros(3, LOW_DELTA_SIZE, LOW_DELTA_SIZE))
        self.delta_gain = nn.Parameter(torch.tensor(-3.25))

        # Objectlets suaves encima de la imagen inicial: ayudan a parecerse a
        # los parches originales y dan bordes/centros oscuros utiles contra YOLO.
        self.obj_center = nn.Parameter(u(N_OBJECTS, 2))
        self.obj_logsig = nn.Parameter(u(N_OBJECTS))
        self.obj_aspect = nn.Parameter(u(N_OBJECTS))
        self.obj_theta  = nn.Parameter(torch.randn(N_OBJECTS) * 3.14159)
        self.obj_amp    = nn.Parameter(u(N_OBJECTS, a=-0.2, b=1.2))
        self.obj_pal    = nn.Parameter(torch.randn(N_OBJECTS, K) * 0.5)
        self.obj_free   = nn.Parameter(torch.randn(N_OBJECTS, 3) * 0.3)
        self.obj_hole_dx = nn.Parameter(u(N_OBJECTS, a=-1.0, b=1.0))
        self.obj_hole_dy = nn.Parameter(u(N_OBJECTS, a=-1.0, b=1.0))
        self.obj_hole_amp = nn.Parameter(u(N_OBJECTS, a=-0.5, b=1.0))
        self.obj_shine_dx = nn.Parameter(u(N_OBJECTS, a=-1.0, b=1.0))
        self.obj_shine_dy = nn.Parameter(u(N_OBJECTS, a=-1.0, b=1.0))
        self.obj_shine_amp = nn.Parameter(u(N_OBJECTS, a=-0.8, b=0.8))

        # Motivos figurativos tipo peaton: no buscan verse realistas, solo
        # dar siluetas blandas que YOLO lea como estructura de persona/ropa.
        self.ped_center = nn.Parameter(u(N_PEDESTRIANS, 2))
        self.ped_scale = nn.Parameter(u(N_PEDESTRIANS))
        self.ped_amp = nn.Parameter(u(N_PEDESTRIANS, a=-0.15, b=1.15))
        self.ped_pal = nn.Parameter(torch.randn(N_PEDESTRIANS, K) * 0.5)
        self.ped_free = nn.Parameter(torch.randn(N_PEDESTRIANS, 3) * 0.3)

        # Halos se mantienen apagados por defecto.
        self.halo_center = nn.Parameter(torch.randn(n_halos, 2) * 0.3)
        self.halo_r0     = nn.Parameter(u(n_halos, a=-1.1, b=0.4))
        self.halo_width  = nn.Parameter(u(n_halos))
        self.halo_k      = nn.Parameter(u(n_halos, a=-1.6, b=0.0))
        self.halo_phase  = nn.Parameter(torch.randn(n_halos) * 3.14159)
        self.halo_amp    = nn.Parameter(u(n_halos, a=-0.5, b=1.0))
        self.halo_ca     = nn.Parameter(u(n_halos, a=-1.0, b=0.5))
        self.halo_pal    = nn.Parameter(torch.randn(n_halos, K) * 0.5)
        self.halo_free   = nn.Parameter(torch.randn(n_halos, 3) * 0.3)

        # Gabor (solo si n_gabor > 0)
        if n_gabor > 0:
            self.gab_center = nn.Parameter(u(n_gabor, 2))
            self.gab_theta  = nn.Parameter(torch.randn(n_gabor) * 3.14159)
            self.gab_freq   = nn.Parameter(u(n_gabor))
            self.gab_phase  = nn.Parameter(torch.randn(n_gabor) * 3.14159)
            self.gab_sig    = nn.Parameter(u(n_gabor))
            self.gab_gamma  = nn.Parameter(u(n_gabor))
            self.gab_amp    = nn.Parameter(u(n_gabor, a=-0.5, b=1.0))
            self.gab_pal    = nn.Parameter(torch.randn(n_gabor, K) * 0.5)
            self.gab_free   = nn.Parameter(torch.randn(n_gabor, 3) * 0.3)

        # Vineta: intensidad aprendible del marco oscuro (sigmoid -> 0..1).
        self.vig_strength = nn.Parameter(torch.tensor(1.5))

        self._init_palette_spread()

    def _load_or_make_init(self, path, init_id, size):
        if path and os.path.exists(path):
            img = Image.open(path).convert('RGB').resize((size, size), Image.LANCZOS)
            arr = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

        preset_name, preset_cols = INIT_ID_PRESETS.get(init_id, INIT_ID_PRESETS[949])
        print(f"Semilla procedural init-id={init_id} ({preset_name})")
        gen = torch.Generator().manual_seed(int(init_id))
        ax = torch.linspace(0, 1, size)
        gy, gx = torch.meshgrid(ax, ax, indexing='ij')
        base = torch.zeros(3, size, size)
        base_color = torch.tensor(preset_cols[0])
        base[:] = base_color.view(3, 1, 1)
        centers = []
        for i in range(11):
            cx = float(torch.rand((), generator=gen) * 0.90 + 0.05)
            cy = float(torch.rand((), generator=gen) * 0.90 + 0.05)
            sig = float(torch.rand((), generator=gen) * 0.14 + 0.10)
            col = preset_cols[(i % (len(preset_cols) - 1)) + 1]
            centers.append((cx, cy, col, sig))
        for cx, cy, col, sig in centers:
            d2 = (gx - cx) ** 2 + (gy - cy) ** 2
            a = torch.exp(-d2 / (2 * sig ** 2)).unsqueeze(0)
            c = torch.tensor(col).view(3, 1, 1)
            base = base * (1 - 0.75 * a) + c * (0.75 * a)
        noise = torch.rand(base.shape, generator=gen) * 0.06
        return (base + noise).clamp(0, 1)

    def _init_palette_spread(self):
        obj_ids = torch.tensor([2, 3, 4, 5, 6, 2, 4, 8, 0, 3, 6, 5, 7, 2, 9])[:N_OBJECTS]
        ped_ids = torch.tensor([0, 2, 3, 4, 5, 6, 8, 0, 2, 3, 4, 5, 6, 8, 0, 2, 3, 4, 5, 6])[:N_PEDESTRIANS]
        with torch.no_grad():
            if N_OBJECTS > 0:
                self.obj_pal.fill_(-1.2)
                self.obj_pal[torch.arange(N_OBJECTS), obj_ids] = 1.8
                self.obj_amp.fill_(0.9)
                self.obj_hole_amp.fill_(0.6)
                self.obj_shine_amp.fill_(0.15)
            self.ped_pal.fill_(-1.25)
            self.ped_pal[torch.arange(N_PEDESTRIANS), ped_ids] = 1.9
            self.ped_amp.fill_(0.82)

    def _colors(self, logits, free):
        base = F.softmax(logits / PAL_TEMP, dim=-1) @ self.palette
        return (1 - COLOR_FREEDOM) * base + COLOR_FREEDOM * torch.sigmoid(free)

    def palette_commit_loss(self):
        mats = []
        if N_OBJECTS > 0:
            mats.append(self.obj_pal)
        if N_PEDESTRIANS > 0:
            mats.append(self.ped_pal)
        if self.n_halos > 0:
            mats.append(self.halo_pal)
        ent = 0.0
        for L in mats:
            p = F.softmax(L / PAL_TEMP, dim=-1)
            ent = ent + (-(p * (p + 1e-9).log()).sum(-1)).mean()
        return ent / len(mats)

    def palette_balance_loss(self):
        mats = []
        if N_OBJECTS > 0:
            mats.append(F.softmax(self.obj_pal / PAL_TEMP, dim=-1).mean(0))
        if N_PEDESTRIANS > 0:
            mats.append(F.softmax(self.ped_pal / PAL_TEMP, dim=-1).mean(0))
        p = torch.stack(mats, 0).mean(0)
        if self.n_halos > 0:
            p = 0.85 * p + 0.15 * F.softmax(self.halo_pal / PAL_TEMP, dim=-1).mean(0)
        target = self.palette_target / self.palette_target.sum()
        return F.kl_div((p + 1e-8).log(), target, reduction='sum')

    def palette_usage(self):
        with torch.no_grad():
            mats = []
            if N_OBJECTS > 0:
                mats.append(F.softmax(self.obj_pal / PAL_TEMP, dim=-1).mean(0))
            if N_PEDESTRIANS > 0:
                mats.append(F.softmax(self.ped_pal / PAL_TEMP, dim=-1).mean(0))
            return torch.stack(mats, 0).mean(0)

    def forward(self, size):
        dev = self.palette.device
        ax = torch.linspace(0, 1, size, device=dev)
        gy, gx = torch.meshgrid(ax, ax, indexing='ij')

        base = F.interpolate(self.init_img.unsqueeze(0), (size, size),
                             mode='bicubic', align_corners=True).squeeze(0)
        pix = torch.sigmoid(F.interpolate(self.low_logits.unsqueeze(0), (size, size),
                                          mode='bicubic', align_corners=True).squeeze(0))
        delta = torch.tanh(F.interpolate(self.low_delta.unsqueeze(0), (size, size),
                                         mode='bicubic', align_corners=True).squeeze(0))
        dk = DELTA_SMOOTH_KERNEL if DELTA_SMOOTH_KERNEL % 2 == 1 else DELTA_SMOOTH_KERNEL + 1
        delta = F.avg_pool2d(delta.unsqueeze(0), kernel_size=dk, stride=1, padding=dk // 2).squeeze(0)
        acc = (0.86 * base + 0.14 * pix + torch.sigmoid(self.delta_gain) * DELTA_MAX_GAIN * delta).clamp(0, 1)

        # Capa 1b: objectlets suaves tipo "fruta / peluche / escena borrosa".
        # Aporta bordes curvos, centros oscuros y brillos imprimibles, mucho mas
        # parecido a los parches originales que un simple fondo degradado.
        oc = torch.sigmoid(self.obj_center)
        osig = OBJ_SIG_MIN + torch.sigmoid(self.obj_logsig) * (OBJ_SIG_MAX - OBJ_SIG_MIN)
        oasp = OBJ_ASPECT_MIN + torch.sigmoid(self.obj_aspect) * (OBJ_ASPECT_MAX - OBJ_ASPECT_MIN)
        oamp = torch.sigmoid(self.obj_amp) * OBJ_ALPHA_MAX
        ocol = self._colors(self.obj_pal, self.obj_free)
        for o in range(N_OBJECTS):
            dx = gx - oc[o, 0]; dy = gy - oc[o, 1]
            ct = torch.cos(self.obj_theta[o]); st = torch.sin(self.obj_theta[o])
            xr = dx * ct + dy * st
            yr = -dx * st + dy * ct
            body = torch.exp(-(xr ** 2 / (2 * osig[o] ** 2) +
                               yr ** 2 / (2 * (osig[o] * oasp[o]) ** 2)))
            alpha = (oamp[o] * body).unsqueeze(0)
            acc = acc * (1 - alpha) + ocol[o].view(3, 1, 1) * alpha

            hdx = 0.45 * osig[o] * torch.tanh(self.obj_hole_dx[o])
            hdy = 0.45 * osig[o] * torch.tanh(self.obj_hole_dy[o])
            hole = torch.exp(-(((xr - hdx) ** 2 + (yr - hdy) ** 2) /
                               (2 * (osig[o] * 0.28) ** 2)))
            acc = acc * (1 - torch.sigmoid(self.obj_hole_amp[o]) * OBJ_HOLE_MAX * hole.unsqueeze(0))

            sdx = 0.55 * osig[o] * torch.tanh(self.obj_shine_dx[o])
            sdy = 0.55 * osig[o] * torch.tanh(self.obj_shine_dy[o])
            shine = torch.exp(-(((xr - sdx) ** 2 + (yr - sdy) ** 2) /
                                (2 * (osig[o] * 0.32) ** 2)))
            acc = acc + torch.sigmoid(self.obj_shine_amp[o]) * OBJ_SHINE_MAX * shine.unsqueeze(0)

        # Capa peatonal: cabeza, torso y piernas con gaussianas redondas.
        # Sin rotacion libre: evita que el optimizador convierta todo en abanicos.
        pc = torch.sigmoid(self.ped_center)
        ps = 0.065 + torch.sigmoid(self.ped_scale) * 0.105
        pamp = torch.sigmoid(self.ped_amp) * PED_ALPHA_MAX
        pcol = self._colors(self.ped_pal, self.ped_free)
        dark = torch.tensor([0.015, 0.018, 0.045], device=dev).view(3, 1, 1)
        for p in range(N_PEDESTRIANS):
            dx = gx - pc[p, 0]
            dy = gy - pc[p, 1]
            s = ps[p]

            head = torch.exp(-((dx ** 2 + (dy + 0.34 * s) ** 2) / (2 * (0.16 * s) ** 2)))
            torso = torch.exp(-((dx ** 2) / (2 * (0.22 * s) ** 2) +
                                ((dy + 0.02 * s) ** 2) / (2 * (0.30 * s) ** 2)))
            leg_l = torch.exp(-(((dx + 0.085 * s) ** 2) / (2 * (0.065 * s) ** 2) +
                                ((dy - 0.34 * s) ** 2) / (2 * (0.30 * s) ** 2)))
            leg_r = torch.exp(-(((dx - 0.085 * s) ** 2) / (2 * (0.065 * s) ** 2) +
                                ((dy - 0.34 * s) ** 2) / (2 * (0.30 * s) ** 2)))
            side_glow = torch.exp(-(((dx) ** 2) / (2 * (0.44 * s) ** 2) +
                                    ((dy - 0.02 * s) ** 2) / (2 * (0.38 * s) ** 2)))
            silhouette = torch.clamp(head + torso + 0.64 * (leg_l + leg_r), 0, 1)
            alpha = (pamp[p] * silhouette).unsqueeze(0)
            acc = acc * (1 - alpha) + pcol[p].view(3, 1, 1) * alpha

            soft_edge = torch.clamp(silhouette - F.avg_pool2d(
                silhouette.unsqueeze(0).unsqueeze(0), kernel_size=11, stride=1, padding=5
            ).squeeze(0).squeeze(0), min=0)
            acc = acc * (1 - 0.10 * soft_edge.unsqueeze(0)) + dark * (0.10 * soft_edge.unsqueeze(0))
            acc = (acc + 0.018 * side_glow.unsqueeze(0) * pcol[p].view(3, 1, 1)).clamp(0, 1)

        # Capa 2: halos opticos (aditivos, aberracion cromatica por canal)
        hc   = torch.sigmoid(self.halo_center)
        hr0  = torch.sigmoid(self.halo_r0)
        hw   = HALO_W_MIN + torch.sigmoid(self.halo_width) * (HALO_W_MAX - HALO_W_MIN)
        hk   = HALO_K_MIN + torch.sigmoid(self.halo_k) * (HALO_K_MAX - HALO_K_MIN)
        hamp = torch.sigmoid(self.halo_amp) * HALO_AMP_MAX
        hca  = torch.sigmoid(self.halo_ca) * HALO_CA_MAX
        hcol = self._colors(self.halo_pal, self.halo_free)
        off  = torch.tensor([-1., 0., 1.], device=dev)
        for h in range(self.n_halos):
            dx = gx - hc[h, 0]; dy = gy - hc[h, 1]
            r  = torch.sqrt(dx * dx + dy * dy + 1e-9)
            th = torch.atan2(dy, dx)
            # Piso alto (0.72) = modulacion angular SUAVE. El original
            # (0.5 + 0.5*cos) iba de 0 a 1 y creaba rayos/cuÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±as afiladas.
            ang = 0.72 + 0.28 * torch.cos(hk[h] * th + self.halo_phase[h])
            chans = []
            for c in range(3):
                r0c = hr0[h] + hca[h] * off[c]
                radial = torch.exp(-((r - r0c) ** 2) / (2 * hw[h] ** 2))
                chans.append(hcol[h, c] * hamp[h] * ang * radial)
            acc = acc + torch.stack(chans, 0)

        # Capa 3: textura adversarial sobria.
        # Se aplica como luz/sombra comun a RGB: conserva la paleta y evita
        # franjas multicolor, pero recupera frecuencia media util contra YOLO.
        if self.n_gabor > 0:
            gc   = torch.sigmoid(self.gab_center)
            gf   = GAB_F_MIN + torch.sigmoid(self.gab_freq) * (GAB_F_MAX - GAB_F_MIN)
            gs   = GAB_SIG_MIN + torch.sigmoid(self.gab_sig) * (GAB_SIG_MAX - GAB_SIG_MIN)
            gg   = GAB_GAMMA_MIN + torch.sigmoid(self.gab_gamma) * (GAB_GAMMA_MAX - GAB_GAMMA_MIN)
            gamp = torch.sigmoid(self.gab_amp) * GAB_AMP_MAX
            for i in range(self.n_gabor):
                dx = gx - gc[i, 0]; dy = gy - gc[i, 1]
                ct = torch.cos(self.gab_theta[i]); st = torch.sin(self.gab_theta[i])
                xr =  dx * ct + dy * st
                yr = -dx * st + dy * ct
                env = torch.exp(-(xr ** 2 + gg[i] ** 2 * yr ** 2) / (2 * gs[i] ** 2))
                car = torch.cos(2 * np.pi * gf[i] * xr + self.gab_phase[i])
                g = (gamp[i] * env * car).unsqueeze(0)
                acc = acc + g.expand(3, -1, -1)

      # VINETA solo ARRIBA y ABAJO (no a los lados)
        edge = torch.minimum(gy, 1 - gy)
        vin = 1 - torch.sigmoid(self.vig_strength) * (
            1 - torch.sigmoid((edge - VIG_POS) / VIG_SOFT))
        acc = acc * vin.unsqueeze(0)
        # Suavizado final:
        ok = ORGANIC_SMOOTH_KERNEL if ORGANIC_SMOOTH_KERNEL % 2 == 1 else ORGANIC_SMOOTH_KERNEL + 1
        acc_s = F.avg_pool2d(acc.unsqueeze(0), kernel_size=ok, stride=1, padding=ok // 2).squeeze(0)
        acc = 0.72 * acc + 0.28 * acc_s
        return acc.clamp(0, 1)
        
class PatchTrainer(object):
    def __init__(self, mode):
        self.config = patch_config.patch_configs[mode]()
        self.device = DEVICE

        self.yolo_model = YOLO(self.config.model_path)
        self.yolo_model.overrides['verbose'] = False
        self.net = self.yolo_model.model.to(self.device)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        self.patch_applier = PatchApplier().to(self.device)
        self.patch_transformer = PatchTransformer().to(self.device)
        self.patch_transformer.cloth = ClothTransformer(
            warp_grid=7, warp_strength=0.020,
            shade_grid=5, shade_strength=0.10,
            warp_mode="random"
        ).to(self.device)
        self.nps_calculator = NPSCalculator(self.config.printfile, self.config.patch_size).to(self.device)
        self.total_variation = TotalVariation().to(self.device)
        self.phys_eot = PhysicalEoT(
            brightness=USE_PHYSICAL_EOT,
            contrast=USE_PHYSICAL_EOT,
            gamma=USE_PHYSICAL_EOT,
            blur=USE_PHYSICAL_EOT,
            noise=USE_PHYSICAL_EOT,
            jpeg=(USE_PHYSICAL_EOT and PHYSICAL_EOT_JPEG),
            perspective=(USE_PHYSICAL_EOT and PHYSICAL_EOT_PERSPECTIVE),
            p_apply=PHYSICAL_EOT_P_APPLY,
        ).to(self.device)
        if USE_PHYSICAL_EOT:
            print("Physical EoT activo:", ", ".join(self.phys_eot.active_names()),
                  f"| p_apply={PHYSICAL_EOT_P_APPLY}")

        self.generator = HybridPatchGenerator(
            PALETTE_GUADALUPE,
            init_image_path=INIT_IMAGE_PATH,
            init_id=INIT_ID,
            init_size=self.config.patch_size,
        ).to(self.device)

        self.writer = self.init_tensorboard(mode)

    def init_tensorboard(self, name=None):
        if name is not None:
            time_str = time.strftime("%Y%m%d-%H%M%S")
            return SummaryWriter(f'runs/{time_str}_{name}')
        return SummaryWriter()

    def compute_det_loss(self, p_img_batch):
        with torch.enable_grad():
            output = self.net(p_img_batch)
        scores = output[1]['scores']
        person_scores = scores[:, 0, :]
        topk_vals, _ = torch.topk(person_scores, k=20, dim=1)
        return topk_vals.mean()

    def compute_brightness_loss(self, adv_patch, mascara):
        luminance = adv_patch.mean(dim=0)
        excess = torch.clamp(luminance - BRIGHTNESS_LIMIT, min=0)
        m = mascara.squeeze(0)
        return ((excess ** 2) * m).sum() / (m.sum() + 1e-6)

    def compute_saturation_loss(self, adv_patch, mascara):
        max_rgb = adv_patch.max(dim=0).values
        min_rgb = adv_patch.min(dim=0).values
        saturation = max_rgb - min_rgb
        excess = torch.clamp(saturation - SATURATION_LIMIT, min=0)
        m = mascara.squeeze(0)
        return ((excess ** 2) * m).sum() / (m.sum() + 1e-6)

    def compute_green_loss(self, adv_patch, mascara):
        """Penaliza pixeles verdosos: donde G supera a R y a B. No toca el cian
        (que tiene B alto tambien) ni los calidos. Mata verdes de transicion."""
        r, g, b = adv_patch[0], adv_patch[1], adv_patch[2]
        greenness = torch.clamp(g - torch.maximum(r, b), min=0)
        m = mascara.squeeze(0)
        return ((greenness ** 2) * m).sum() / (m.sum() + 1e-6)

    def compute_init_anchor_loss(self, adv_patch, mascara):
        init = F.interpolate(self.generator.init_img.unsqueeze(0),
                             adv_patch.shape[-2:], mode='bicubic',
                             align_corners=True).squeeze(0)
        m = mascara
        return (((adv_patch - init) ** 2) * m).sum() / (m.sum() * 3 + 1e-6)

    def compute_diagonal_loss(self, adv_patch, mascara):
        gray = adv_patch.mean(dim=0, keepdim=True).unsqueeze(0)
        m = mascara.unsqueeze(0)
        d1 = (gray[:, :, 2:, 2:] - gray[:, :, :-2, :-2]).abs()
        d2 = (gray[:, :, 2:, :-2] - gray[:, :, :-2, 2:]).abs()
        mh = m[:, :, 1:-1, 1:-1]
        return ((d1 ** 2 + d2 ** 2) * mh).sum() / (mh.sum() + 1e-6)

    def compute_cell_loss(self, adv_patch, mascara):
        # Detecta fronteras duras que sobreviven a un suavizado amplio: eso se
        # parece mucho a Voronoi/celdas. No castiga manchas suaves ni figuras.
        gray = adv_patch.mean(dim=0, keepdim=True).unsqueeze(0)
        blur = F.avg_pool2d(gray, kernel_size=17, stride=1, padding=8)
        residual = (gray - blur).abs()
        local = F.avg_pool2d(residual, kernel_size=9, stride=1, padding=4)
        m = mascara.unsqueeze(0)
        return ((local ** 2) * m).sum() / (m.sum() + 1e-6)

    def prepare_virgen_and_mask(self, virgen_path, mask_path, patch_size):
        virgen_raw = Image.open(virgen_path).convert('RGBA')
        virgen_bg = Image.new('RGB', virgen_raw.size, VIRGEN_BG_COLOR)
        virgen_bg.paste(virgen_raw, mask=virgen_raw.split()[3])
        virgen_img = virgen_bg.resize((patch_size, patch_size), Image.LANCZOS)
        virgen_arr = np.array(virgen_img).astype(np.float32) / 255.0
        virgen_tensor = torch.from_numpy(virgen_arr).permute(2, 0, 1)

        mask_raw = Image.open(mask_path).convert('RGBA')
        mask_bg = Image.new('RGB', mask_raw.size, (255, 255, 255))
        mask_bg.paste(mask_raw, mask=mask_raw.split()[3])
        mask_img = mask_bg.convert('L').resize((patch_size, patch_size), Image.LANCZOS)
        mask_arr = np.array(mask_img).astype(np.float32) / 255.0   # conserva grises (fusion organica)
        mascara_tensor = torch.from_numpy(mask_arr.astype(np.float32)).unsqueeze(0)

        zona_pct = mascara_tensor.mean().item() * 100
        print(f"  Imagen base y mascara cargadas a {patch_size}x{patch_size}px")
        print(f"  Zona optimizable (mascara blanca): {zona_pct:.1f}% del parche")
        return virgen_tensor, mascara_tensor

    def compose_patch(self, adv_patch, virgen_tensor, mascara):
        composed = adv_patch * mascara + virgen_tensor * (1 - mascara)
        return composed.clamp(0, 1)

    def export_for_print(self, virgen_path, mask_path,
                         px=SOURCE_PX, print_cm=PRINT_CM, icc_profile=CMYK_ICC_PROFILE):
        """
        Exporta el parche final para impresion en paÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±uelo (sublimacion):
          - TIFF RGB de alta calidad (para RIP que hace su propia conversion CMYK).
          - TIFF CMYK (para flujos que exigen CMYK ya convertido).
          - PNG RGB de preview.
        Render nativo a `px` (3000 = igual que la fuente, sin interpolar la Virgen).
        """
        from PIL import ImageCms
        dpi = px / (print_cm / 2.54)
        print(f"\nExport paÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±uelo: {px}x{px}px = {print_cm}cm @ {dpi:.0f}dpi")

        virgen_hi, mascara_hi = self.prepare_virgen_and_mask(virgen_path, mask_path, px)
        virgen_hi = virgen_hi.to(self.device); mascara_hi = mascara_hi.to(self.device)
        with torch.no_grad():
            adv_hi = self.generator(px)
            composed = self.compose_patch(adv_hi, virgen_hi, mascara_hi).cpu()
        rgb = transforms.ToPILImage('RGB')(composed.clamp(0, 1))

        os.makedirs('saved_patches/print', exist_ok=True)
        base = f'saved_patches/print/panuelo_seedflow_{int(print_cm)}cm'
        d = (round(dpi), round(dpi))

        # 1) RGB alta calidad (recomendado para sublimacion via RIP)
        rgb.save(base + '_RGB.tif', dpi=d, compression='tiff_lzw')
        rgb.save(base + '_RGB.png', dpi=d)
        print(f"  RGB  -> {base}_RGB.tif  (+ .png de preview)")

        # 2) CMYK TIFF
        if icc_profile and os.path.exists(icc_profile):
            srgb = ImageCms.createProfile('sRGB')
            cmyk = ImageCms.getOpenProfile(icc_profile)
            cmyk_img = ImageCms.profileToProfile(
                rgb, srgb, cmyk,
                renderingIntent=ImageCms.Intent.PERCEPTUAL, outputMode='CMYK')
            with open(icc_profile, 'rb') as f:
                prof_bytes = f.read()
            cmyk_img.save(base + '_CMYK.tif', dpi=d,
                          compression='tiff_lzw', icc_profile=prof_bytes)
            print(f"  CMYK -> {base}_CMYK.tif  (gestionado con {os.path.basename(icc_profile)})")
        else:
            rgb.convert('CMYK').save(base + '_CMYK.tif', dpi=d, compression='tiff_lzw')
            print(f"  CMYK -> {base}_CMYK.tif  (SIN gestion de color)")
            print("  AVISO: sin perfil ICC el CMYK puede verse apagado. Para sublimacion")
            print("  fiel, pon CMYK_ICC_PROFILE = ruta a tu perfil, o imprime el TIFF RGB")
            print("  y deja que el RIP haga la conversion con su perfil.")

    def export_hires_print(self, virgen_path, mask_path):
        px_target = int(HIRES_TARGET_CM * HIRES_DPI / 2.54)
        print(f"\nExportando impresion final: {HIRES_TARGET_CM}cm @ {HIRES_DPI}dpi "
              f"({px_target}x{px_target}px)...")

        virgen_hi, mascara_hi = self.prepare_virgen_and_mask(virgen_path, mask_path, px_target)
        virgen_hi = virgen_hi.to(self.device); mascara_hi = mascara_hi.to(self.device)

        with torch.no_grad():
            adv_hi = self.generator(px_target)
            composed_hi = self.compose_patch(adv_hi, virgen_hi, mascara_hi).cpu()

        img = transforms.ToPILImage('RGB')(composed_hi)
        os.makedirs('saved_patches/print', exist_ok=True)
        out_path = f'saved_patches/print/parche_seedflow_{HIRES_TARGET_CM}cm_{HIRES_DPI}dpi.png'
        img.save(out_path, dpi=(HIRES_DPI, HIRES_DPI))
        print(f"  Impresion HD guardada: {out_path}")

    def _render_composed(self, size, virgen_gpu, mascara_gpu):
        adv = self.generator(size)
        return self.compose_patch(adv, virgen_gpu, mascara_gpu)

    def train(self):
        img_size   = self.config.img_height
        batch_size = self.config.batch_size
        n_epochs   = self.config.max_epochs
        max_labels = self.config.max_labels
        patch_size = self.config.patch_size

        if not os.path.exists(VIRGEN_PATH):
            raise FileNotFoundError(f"No se encontro {VIRGEN_PATH}")
        if not os.path.exists(MASK_PATH):
            raise FileNotFoundError(f"No se encontro {MASK_PATH}")
        print(f"Preparando imagen base ({VIRGEN_PATH}) y mascara ({MASK_PATH})...")
        virgen_tensor, mascara_cpu = self.prepare_virgen_and_mask(VIRGEN_PATH, MASK_PATH, patch_size)
        virgen_tensor = virgen_tensor.to(self.device)
        mascara       = mascara_cpu.to(self.device)

        print(f"Generador SeedFlow: {N_OBJECTS} objectlets + {N_PEDESTRIANS} pedestrians + {N_HALOS} halos + {N_GABOR} gabor | "
              f"paleta={len(PALETTE_GUADALUPE)} colores | color_freedom={COLOR_FREEDOM}")

        if self.config.data_type == "INRIA":
            train_loader = torch.utils.data.DataLoader(
                InriaDataset(self.config.img_dir, self.config.lab_dir,
                             max_labels, img_size, shuffle=True),
                batch_size=batch_size, shuffle=True, num_workers=0)

        self.epoch_length = len(train_loader)
        print(f"One epoch is {len(train_loader)} batches")

        optimizer = optim.Adam((p for p in self.generator.parameters() if p.requires_grad),
                               lr=self.config.start_learning_rate, amsgrad=True)
        scheduler = self.config.scheduler_factory(optimizer)

        best_det = float('inf')
        et0 = time.time()

        for epoch in range(n_epochs):
            ep_det_loss = ep_nps_loss = ep_tv_loss = 0
            ep_pal_loss = ep_bal_loss = ep_anchor_loss = ep_diag_loss = ep_cell_loss = ep_bright_loss = ep_sat_loss = ep_green_loss = ep_loss = 0

            for i_batch, (img_batch, lab_batch) in tqdm(enumerate(train_loader),
                                                        desc=f'Epoch {epoch}',
                                                        total=self.epoch_length):
                img_batch = img_batch.to(self.device)
                lab_batch = lab_batch.to(self.device)

                adv_patch_hi = self.generator(patch_size)
                adv_patch = self.compose_patch(adv_patch_hi, virgen_tensor, mascara)

                adv_batch_t = self.patch_transformer(adv_patch, lab_batch, img_size,
                                                     do_rotate=True, rand_loc=False)
                p_img_batch = self.patch_applier(img_batch, adv_batch_t)
                p_img_batch = F.interpolate(p_img_batch,
                                            (self.config.img_height, self.config.img_width))
                p_img_batch = self.phys_eot(p_img_batch)

                img = p_img_batch[0, :, :, ]

                det_loss = self.compute_det_loss(p_img_batch)
                nps      = self.nps_calculator(adv_patch)
                tv       = self.total_variation(adv_patch)
                commit   = self.generator.palette_commit_loss()
                balance  = self.generator.palette_balance_loss()
                bright   = self.compute_brightness_loss(adv_patch_hi, mascara)
                sat      = self.compute_saturation_loss(adv_patch_hi, mascara)
                green    = self.compute_green_loss(adv_patch_hi, mascara)
                anchor   = self.compute_init_anchor_loss(adv_patch_hi, mascara)
                diagonal = self.compute_diagonal_loss(adv_patch_hi, mascara)
                cell     = self.compute_cell_loss(adv_patch_hi, mascara)

                nps_loss    = nps    * W_NPS
                tv_loss     = tv     * W_TV
                pal_loss    = commit * W_PAL_COMMIT
                bal_loss    = balance * W_PAL_BALANCE
                anchor_loss = anchor * W_INIT_ANCHOR
                diag_loss   = diagonal * W_DIAGONAL
                cell_loss   = cell * W_CELL
                bright_loss = bright * W_BRIGHTNESS
                sat_loss    = sat    * W_SATURATION
                green_loss  = green  * W_GREEN
                loss = det_loss + nps_loss + tv_loss + pal_loss + bal_loss + anchor_loss + diag_loss + cell_loss + bright_loss + sat_loss + green_loss

                ep_det_loss    += det_loss.detach().cpu().item()
                ep_nps_loss    += nps_loss.detach().cpu().item()
                ep_tv_loss     += tv_loss.detach().cpu().item()
                ep_pal_loss    += pal_loss.detach().cpu().item()
                ep_bal_loss    += bal_loss.detach().cpu().item()
                ep_anchor_loss += anchor_loss.detach().cpu().item()
                ep_diag_loss   += diag_loss.detach().cpu().item()
                ep_cell_loss   += cell_loss.detach().cpu().item()
                ep_bright_loss += bright_loss.detach().cpu().item()
                ep_sat_loss    += sat_loss.detach().cpu().item()
                ep_green_loss  += green_loss.detach().cpu().item()
                ep_loss        += loss.detach().cpu().item()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if i_batch % 5 == 0:
                    iteration = self.epoch_length * epoch + i_batch
                    self.writer.add_scalar('total_loss',       loss.detach().cpu().item(),        iteration)
                    self.writer.add_scalar('loss/det_loss',    det_loss.detach().cpu().item(),    iteration)
                    self.writer.add_scalar('loss/nps_loss',    nps_loss.detach().cpu().item(),    iteration)
                    self.writer.add_scalar('loss/tv_loss',     tv_loss.detach().cpu().item(),     iteration)
                    self.writer.add_scalar('loss/pal_commit',  pal_loss.detach().cpu().item(),    iteration)
                    self.writer.add_scalar('loss/pal_balance', bal_loss.detach().cpu().item(),    iteration)
                    self.writer.add_scalar('loss/init_anchor', anchor_loss.detach().cpu().item(), iteration)
                    self.writer.add_scalar('loss/diagonal_loss', diag_loss.detach().cpu().item(), iteration)
                    self.writer.add_scalar('loss/cell_loss',     cell_loss.detach().cpu().item(), iteration)
                    self.writer.add_scalar('loss/bright_loss', bright_loss.detach().cpu().item(), iteration)
                    self.writer.add_scalar('loss/sat_loss',    sat_loss.detach().cpu().item(),    iteration)
                    self.writer.add_scalar('loss/green_loss',  green_loss.detach().cpu().item(),  iteration)
                    usage = self.generator.palette_usage().detach().cpu()
                    for k, val in enumerate(usage):
                        self.writer.add_scalar(f'palette/use_{k:02d}', val.item(), iteration)
                    self.writer.add_scalar('misc/epoch',       epoch,                             iteration)
                    self.writer.add_scalar('misc/lr',          optimizer.param_groups[0]["lr"],   iteration)
                    with torch.no_grad():
                        composed = self._render_composed(patch_size, virgen_tensor, mascara)
                    self.writer.add_image('patch_final', composed, iteration)
                    self.writer.add_image('applied_patch', img, iteration)

                if i_batch + 1 < len(train_loader):
                    del adv_batch_t, p_img_batch, nps_loss, tv_loss, pal_loss, bal_loss, anchor_loss, diag_loss, cell_loss, bright_loss, sat_loss, green_loss, loss
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()

            et1 = time.time()
            ep_det_loss    /= len(train_loader)
            ep_nps_loss    /= len(train_loader)
            ep_tv_loss     /= len(train_loader)
            ep_pal_loss    /= len(train_loader)
            ep_bal_loss    /= len(train_loader)
            ep_anchor_loss /= len(train_loader)
            ep_diag_loss   /= len(train_loader)
            ep_cell_loss   /= len(train_loader)
            ep_bright_loss /= len(train_loader)
            ep_sat_loss    /= len(train_loader)
            ep_green_loss  /= len(train_loader)
            ep_loss        /= len(train_loader)

            scheduler.step(ep_loss)

            print(f"\n  EPOCH NR: {epoch}")
            print(f"   EPOCH LOSS: {ep_loss:.6f}")
            print(f"     DET LOSS: {ep_det_loss:.6f}")
            print(f"     NPS LOSS: {ep_nps_loss:.6f}")
            print(f"      TV LOSS: {ep_tv_loss:.6f}")
            print(f"  PAL COMMIT: {ep_pal_loss:.6f}")
            print(f" PAL BALANCE: {ep_bal_loss:.6f}")
            print(f"INIT ANCHOR: {ep_anchor_loss:.6f}")
            print(f"  DIAG LOSS: {ep_diag_loss:.6f}")
            print(f"  CELL LOSS: {ep_cell_loss:.6f}")
            print(f"  BRIGHT LOSS: {ep_bright_loss:.6f}")
            print(f"     SAT LOSS: {ep_sat_loss:.6f}")
            print(f"   GREEN LOSS: {ep_green_loss:.6f}")
            print(f"  EPOCH TIME: {et1 - et0:.1f}s")

            with torch.no_grad():
                composed = self._render_composed(patch_size, virgen_tensor, mascara).cpu()
            im = transforms.ToPILImage('RGB')(composed.clamp(0, 1))

            os.makedirs('saved_patches', exist_ok=True)
            im.save("saved_patches/patch_seedflow.jpg")

            os.makedirs('saved_patches/checkpoints', exist_ok=True)
            key_epochs = {0, 10, 25, 50, 100, 150, 200, 250, 300}
            if epoch in key_epochs or (epoch + 1) % 25 == 0:
                im.save(f"saved_patches/checkpoints/seedflow_e_{epoch:04d}.png")
                print(f"  Checkpoint guardado: seedflow_e_{epoch:04d}.png")

            if ep_det_loss < best_det:
                best_det = ep_det_loss
                os.makedirs('saved_patches/best', exist_ok=True)
                im.save(f"saved_patches/best/seedflow_best_e{epoch:04d}_det{ep_det_loss:.4f}.png")
                torch.save({
                    'state_dict': self.generator.state_dict(),
                    'n_blobs': N_BLOBS, 'n_halos': N_HALOS, 'n_gabor': N_GABOR,
                    'epoch': epoch, 'det': ep_det_loss,
                }, 'saved_patches/gen_seedflow_best.pt')
                print(f"  ** Nuevo MEJOR DET LOSS: {ep_det_loss:.4f} (e{epoch:04d}) **")

            del p_img_batch, nps_loss, tv_loss, pal_loss, bal_loss, anchor_loss, diag_loss, cell_loss, bright_loss, sat_loss, green_loss, loss
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            et0 = time.time()

        torch.save({
            'state_dict': self.generator.state_dict(),
            'n_blobs': N_BLOBS, 'n_halos': N_HALOS, 'n_gabor': N_GABOR,
        }, 'saved_patches/gen_seedflow_raw.pt')
        print("\nGenerador guardado en saved_patches/gen_seedflow_raw.pt")
        print(f"Mejor DET LOSS historico: {best_det:.4f} (saved_patches/gen_seedflow_best.pt)")

        self.export_for_print(VIRGEN_PATH, MASK_PATH)

    def load_generator(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.generator = HybridPatchGenerator(
            PALETTE_GUADALUPE,
            ckpt.get('n_blobs', N_BLOBS),
            ckpt.get('n_halos', N_HALOS),
            ckpt.get('n_gabor', N_GABOR),
            init_image_path=INIT_IMAGE_PATH,
            init_id=INIT_ID,
            init_size=self.config.patch_size,
        ).to(self.device)
        missing, unexpected = self.generator.load_state_dict(ckpt['state_dict'], strict=False)
        if missing or unexpected:
            print(f"  Aviso: state_dict no coincide del todo "
                  f"(faltan {len(missing)}, sobran {len(unexpected)}). "
                  f"Config de palancas distinta a la del checkpoint?")
        self.generator.eval()


def main():
    if len(sys.argv) < 2:
        print('Usage: python train_patch_virgen_seedflow.py <config> '
              '[--biggan-id 819] [--biggan-seed 5] [--biggan-truncation 0.75] '
              '[--init-id 879] [--init-image ruta.png] [--physical-eot] '
              '[--physical-eot-p 0.75] [--physical-eot-no-jpeg] '
              '[--physical-eot-perspective] [--export-only]')
        print('Configs:', list(patch_config.patch_configs.keys()))
        return

    global INIT_IMAGE_PATH, INIT_ID, BIGGAN_ID, BIGGAN_SEED, BIGGAN_TRUNCATION, BIGGAN_MODEL
    global VIRGEN_PATH, MASK_PATH
    global USE_PHYSICAL_EOT, PHYSICAL_EOT_P_APPLY, PHYSICAL_EOT_JPEG, PHYSICAL_EOT_PERSPECTIVE
    if '--physical-eot' in sys.argv:
        USE_PHYSICAL_EOT = True
        print("Usando Physical EoT fotografico/camara.")

    if '--physical-eot-p' in sys.argv:
        idx = sys.argv.index('--physical-eot-p')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el valor despues de --physical-eot-p")
        PHYSICAL_EOT_P_APPLY = float(sys.argv[idx + 1])
        print(f"Physical EoT p_apply={PHYSICAL_EOT_P_APPLY}")

    if '--physical-eot-no-jpeg' in sys.argv:
        PHYSICAL_EOT_JPEG = False
        print("Physical EoT: JPEG apagado.")

    if '--physical-eot-perspective' in sys.argv:
        PHYSICAL_EOT_PERSPECTIVE = True
        print("Physical EoT: perspectiva activada.")
    if '--biggan-seed' in sys.argv:
        idx = sys.argv.index('--biggan-seed')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el numero despues de --biggan-seed")
        BIGGAN_SEED = int(sys.argv[idx + 1])

    if '--biggan-truncation' in sys.argv:
        idx = sys.argv.index('--biggan-truncation')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el valor despues de --biggan-truncation")
        BIGGAN_TRUNCATION = float(sys.argv[idx + 1])

    if '--biggan-model' in sys.argv:
        idx = sys.argv.index('--biggan-model')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el nombre despues de --biggan-model")
        BIGGAN_MODEL = sys.argv[idx + 1]

    if '--biggan-id' in sys.argv:
        idx = sys.argv.index('--biggan-id')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el numero despues de --biggan-id")
        BIGGAN_ID = int(sys.argv[idx + 1])
        INIT_IMAGE_PATH = generate_biggan_init_image(
            BIGGAN_ID, seed=BIGGAN_SEED,
            truncation=BIGGAN_TRUNCATION,
            model_name=BIGGAN_MODEL,
        )
        print(f"Usando imagen BigGAN real como init-image: {INIT_IMAGE_PATH}")

    if '--init-id' in sys.argv:
        idx = sys.argv.index('--init-id')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta el numero despues de --init-id")
        INIT_ID = int(sys.argv[idx + 1])
        name = INIT_ID_PRESETS.get(INIT_ID, ("custom_seed",))[0]
        print(f"Usando init-id: {INIT_ID} ({name})")

    if '--init-image' in sys.argv:
        idx = sys.argv.index('--init-image')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta la ruta despues de --init-image")
        INIT_IMAGE_PATH = sys.argv[idx + 1]
        print(f"Usando imagen inicial: {INIT_IMAGE_PATH}")

    if '--virgen' in sys.argv:
        idx = sys.argv.index('--virgen')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta la ruta despues de --virgen")
        VIRGEN_PATH = sys.argv[idx + 1]
        print(f"Usando imagen (virgen): {VIRGEN_PATH}")

    if '--mask' in sys.argv:
        idx = sys.argv.index('--mask')
        if idx + 1 >= len(sys.argv):
            raise ValueError("Falta la ruta despues de --mask")
        MASK_PATH = sys.argv[idx + 1]
        print(f"Usando mascara: {MASK_PATH}")

    trainer = PatchTrainer(sys.argv[1])

    if '--export-only' in sys.argv:
        best_path = 'saved_patches/gen_seedflow_best.pt'
        raw_path  = 'saved_patches/gen_seedflow_raw.pt'
        path = best_path if os.path.exists(best_path) else raw_path
        if not os.path.exists(path):
            print("No se encontro generador guardado. Corre primero un entrenamiento.")
            return
        print(f"Cargando generador desde {path}...")
        trainer.load_generator(path)
        trainer.export_for_print(VIRGEN_PATH, MASK_PATH)
        return

    trainer.train()


if __name__ == '__main__':
    main()

