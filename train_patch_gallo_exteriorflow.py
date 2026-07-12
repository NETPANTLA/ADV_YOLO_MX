"""
ExteriorFlow para bigga_gallo.jpeg.

Variante de SeedFlow sin pedestrians, objectlets, halos ni Gabor. La
imagen inicial queda congelada y el optimizador solo controla un residual RGB
multiescala. Una mascara suave, calculada automaticamente, protege la figura
central del gallo y concentra la perturbacion en el exterior.

Uso:
    python train_patch_gallo_exteriorflow.py paper_obj
    python train_patch_gallo_exteriorflow.py paper_obj --export-only
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import train_patch_virgen_seedflow as base


INIT_IMAGE = os.path.join("assets", "bigga_gallo.jpeg")
MASK_PREVIEW = "saved_patches/gallo_exteriorflow_coverage.png"

# Cuanto se permite alterar la figura y el fondo, respectivamente.
ROOSTER_EDIT_FLOOR = 0.28
BACKGROUND_EDIT = 0.72
MAX_RGB_DELTA = 0.15


def _soft_auto_coverage(image_path, size):
    """Devuelve mascara editable [1,H,W]: blanco=fondo, oscuro=gallo.

    GrabCut aporta la separacion visual. Los priors anatomicos impiden que una
    segmentacion imperfecta deje sin proteger cabeza, cuerpo, cola o patas.
    Todo se suaviza para que no aparezca un borde artificial alrededor del ave.
    """
    import cv2

    rgb = np.asarray(Image.open(image_path).convert("RGB").resize((size, size), Image.LANCZOS))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gc = np.zeros((size, size), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    # Rectangulo amplio alrededor del sujeto de esta imagen.
    rect = (int(.08 * size), int(.035 * size), int(.76 * size), int(.93 * size))
    cv2.grabCut(bgr, gc, rect, bg_model, fg_model, 7, cv2.GC_INIT_WITH_RECT)
    foreground = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx /= max(size - 1, 1); yy /= max(size - 1, 1)

    def ellipse(cx, cy, sx, sy):
        return np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    # Cabeza/cresta, cuello-cuerpo, cola y patas de bigga_gallo.jpeg.
    anatomy = np.maximum.reduce([
        ellipse(.56, .24, .13, .16),
        ellipse(.52, .51, .17, .29),
        ellipse(.30, .40, .25, .22),
        ellipse(.53, .77, .09, .22),
    ]).astype(np.float32)
    # GrabCut manda en el contorno; el prior anatomico solo rellena huecos con
    # menor fuerza para evitar la silueta ovalada/recortada de la primera version.
    protection = np.maximum(foreground, 0.72 * anatomy)
    k = max(11, int(size * .13) | 1)
    protection = cv2.GaussianBlur(protection, (k, k), 0)

    # Conserva tambien la estructura del paisaje. Los bordes de ramas, pasto y
    # plumas reciben menos perturbacion; las zonas planas aceptan mas residual.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(sx * sx + sy * sy)
    edges /= edges.max() + 1e-6
    edges = cv2.GaussianBlur(edges, (9, 9), 0)
    protection = np.maximum(protection, 0.48 * edges)
    protection = np.clip(protection, 0.0, 1.0)
    editable = BACKGROUND_EDIT - (BACKGROUND_EDIT - ROOSTER_EDIT_FLOOR) * protection
    return torch.from_numpy(editable).unsqueeze(0), protection


class ExteriorFlowGenerator(nn.Module):
    """Residual multiescala fijo en posicion; cambia textura, no mueve blobs."""

    def __init__(self, palette=None, init_image_path=INIT_IMAGE, init_id=None, init_size=300, **_):
        super().__init__()
        path = init_image_path if init_image_path and os.path.exists(init_image_path) else INIT_IMAGE
        image = Image.open(path).convert("RGB").resize((init_size, init_size), Image.LANCZOS)
        init = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        self.register_buffer("init_img", init)

        gen = torch.Generator().manual_seed(184)
        self.coarse = nn.Parameter(torch.randn(3, 18, 18, generator=gen) * .08)
        self.medium = nn.Parameter(torch.randn(3, 42, 42, generator=gen) * .055)
        self.fine = nn.Parameter(torch.randn(3, 84, 84, generator=gen) * .025)
        self.mix_logits = nn.Parameter(torch.tensor([1.0, .45, -.20]))
        self.delta_gain = nn.Parameter(torch.tensor(-.35))

    @staticmethod
    def _render(field, size, blur_kernel):
        x = F.interpolate(field.unsqueeze(0), (size, size), mode="bicubic", align_corners=True)
        if blur_kernel > 1:
            x = F.avg_pool2d(x, blur_kernel, stride=1, padding=blur_kernel // 2)
        return x.squeeze(0)

    def forward(self, size):
        base_img = F.interpolate(self.init_img.unsqueeze(0), (size, size),
                                 mode="bicubic", align_corners=True).squeeze(0)
        weights = F.softmax(self.mix_logits, dim=0)
        residual = (
            weights[0] * self._render(self.coarse, size, 13) +
            weights[1] * self._render(self.medium, size, 7) +
            weights[2] * self._render(self.fine, size, 3)
        )
        # Modificacion aditiva acotada: conserva la estructura fotografica.
        gain = torch.sigmoid(self.delta_gain) * MAX_RGB_DELTA
        return (base_img + gain * torch.tanh(residual)).clamp(0, 1)

    def palette_commit_loss(self):
        return self.coarse.sum() * 0.0

    def palette_balance_loss(self):
        return self.coarse.sum() * 0.0

    def palette_usage(self):
        return torch.ones(len(base.PALETTE_GUADALUPE), device=self.coarse.device) / len(base.PALETTE_GUADALUPE)


class GalloExteriorTrainer(base.PatchTrainer):
    def prepare_virgen_and_mask(self, virgen_path, mask_path, patch_size):
        # No usa gallos.png ni mascaragallos.png: la base es el propio gallo.
        path = INIT_IMAGE
        img = Image.open(path).convert("RGB").resize((patch_size, patch_size), Image.LANCZOS)
        arr = np.asarray(img).astype(np.float32) / 255.0
        frozen = torch.from_numpy(arr).permute(2, 0, 1)
        editable, protection = _soft_auto_coverage(path, patch_size)

        if patch_size == self.config.patch_size:
            os.makedirs(os.path.dirname(MASK_PREVIEW), exist_ok=True)
            # Blanco: se modifica; negro: se protege.
            preview = (editable.squeeze(0).numpy() * 255).astype(np.uint8)
            Image.fromarray(preview, mode="L").save(MASK_PREVIEW)
            print(f"  Cobertura automatica guardada: {MASK_PREVIEW}")
            print(f"  Proteccion media del gallo: {protection.mean() * 100:.1f}%")
        return frozen, editable


def main():
    if len(sys.argv) < 2:
        print("Uso: python train_patch_gallo_exteriorflow.py <config> [--export-only]")
        return
    if not os.path.exists(INIT_IMAGE):
        raise FileNotFoundError(f"No se encontro {INIT_IMAGE}")

    # El entrenador original comprueba estas rutas, pero prepare_virgen_and_mask
    # las ignora y genera la cobertura automaticamente.
    base.VIRGEN_PATH = INIT_IMAGE
    base.MASK_PATH = INIT_IMAGE
    base.INIT_IMAGE_PATH = INIT_IMAGE
    base.HybridPatchGenerator = ExteriorFlowGenerator
    base.N_OBJECTS = 0
    base.N_PEDESTRIANS = 0
    base.N_HALOS = 0
    base.N_GABOR = 0

    trainer = GalloExteriorTrainer(sys.argv[1])
    if "--export-only" in sys.argv:
        checkpoint = "saved_patches/gen_seedflow_best.pt"
        if not os.path.exists(checkpoint):
            checkpoint = "saved_patches/gen_seedflow_raw.pt"
        state = torch.load(checkpoint, map_location=trainer.device)
        trainer.generator.load_state_dict(state["generator"])
        trainer.export_hires_print(INIT_IMAGE, INIT_IMAGE)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
