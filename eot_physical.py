"""
eot_physical.py
===============
Capa de EoT (Expectation over Transformation) FÃSICA para el pipeline del
paÃ±uelo adversarial. Simula, de forma diferenciable, las degradaciones que el
parche sufre en la cadena real:

    sublimaciÃ³n -> tela -> cuerpo -> luz -> sensor/cÃ¡mara -> JPEG

Se aplica sobre el batch de imagen YA compuesta con el parche (p_img_batch en
[0,1], shape [B,3,H,W]), JUSTO ANTES de pasarlo a YOLO. AsÃ­ el optimizador se
ve obligado a atacar bajo todas estas condiciones a la vez, y descarta las
soluciones frÃ¡giles (frecuencia alta que el JPEG borra, color que solo funciona
con una exposiciÃ³n exacta, etc.).

DiseÃ±o clave para la tesis:
  * Cada transformaciÃ³n es una PALANCA independiente (on/off + intensidad).
  * `active_names()` te dice quÃ© estÃ¡ activo -> lo registras en TensorBoard.
  * Para el ABLATION: instancia con una sola palanca en True y mide cuÃ¡nto
    cae el ASR. Eso te da la contribuciÃ³n aislada de cada degradaciÃ³n, que es
    justo un resultado reportable.

Ninguna de estas transformaciones es geomÃ©trica de colocaciÃ³n (eso ya lo hacen
tu PatchTransformer y ClothTransformer). Aquà va lo fotomÃ©trico + cÃ¡mara, mÃ¡s
una perspectiva opcional (por defecto OFF para no duplicar tu geometrÃ­a).

Uso tÃ­pico en train():
    from eot_physical import PhysicalEoT
    self.phys_eot = PhysicalEoT(
        brightness=True, contrast=True, gamma=True,
        blur=True, noise=True, jpeg=True, perspective=False,
    ).to(self.device)
    ...
    p_img_batch = self.patch_applier(img_batch, adv_batch_t)
    p_img_batch = F.interpolate(p_img_batch, (H, W))
    p_img_batch = self.phys_eot(p_img_batch)      # <-- AQUÃ, antes de YOLO
    det_loss = self.compute_det_loss(p_img_batch)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Utilidades de color
# -----------------------------------------------------------------------------
def _rgb_to_y(x):
    # Luminancia BT.601, para operaciones que deben respetar percepciÃ³n.
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _rand(b, device, lo, hi):
    # Un valor aleatorio por muestra del batch, shape [B,1,1,1] para broadcast.
    return torch.empty(b, 1, 1, 1, device=device).uniform_(lo, hi)


# -----------------------------------------------------------------------------
# JPEG diferenciable (aproximaciÃ³n compacta)
# -----------------------------------------------------------------------------
# Estrategia: RGB -> YCbCr -> DCT por bloques 8x8 -> cuantizaciÃ³n SUAVE
# (round con estimador straight-through) -> IDCT -> RGB. Captura lo esencial:
# el JPEG destruye frecuencia alta, que es de lo que dependen muchos ataques
# frÃ¡giles. No hace subsampling de croma (no hace falta para el objetivo).
#
# Tabla de cuantizaciÃ³n de luminancia estÃ¡ndar (Annex K de la norma JPEG).
_Q_LUMA = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=torch.float32)


def _dct_matrix(n=8):
    k = torch.arange(n).float()
    x = torch.arange(n).float()
    m = torch.cos((2 * x[None, :] + 1) * k[:, None] * torch.pi / (2 * n))
    m = m * torch.sqrt(torch.tensor(2.0 / n))
    m[0] = m[0] / torch.sqrt(torch.tensor(2.0))
    return m  # [n,n], DCT-II ortonormal


def _quality_to_scale(quality):
    quality = max(1, min(99, int(quality)))
    if quality < 50:
        return 5000.0 / quality
    return 200.0 - 2.0 * quality


class DiffJPEG(nn.Module):
    """JPEG diferenciable por bloques 8x8 sobre luminancia+croma (sin subsampling)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("D", _dct_matrix(8))
        self.register_buffer("Q", _Q_LUMA)

    def _blockify(self, c):
        # c: [B,1,H,W] -> bloques [B, nblocks, 8, 8]
        B, _, H, W = c.shape
        c = c.unfold(2, 8, 8).unfold(3, 8, 8)          # [B,1,H/8,W/8,8,8]
        c = c.contiguous().view(B, -1, 8, 8)
        return c, H, W

    def _unblockify(self, c, H, W):
        B = c.shape[0]
        c = c.view(B, 1, H // 8, W // 8, 8, 8)
        c = c.permute(0, 1, 2, 4, 3, 5).contiguous()
        return c.view(B, 1, H, W)

    def _compress_channel(self, c, q_scale):
        blocks, H, W = self._blockify(c * 255.0 - 128.0)
        D = self.D
        # DCT 2D:  D @ block @ D^T
        coef = torch.einsum("ij,bnjk,lk->bnil", D, blocks, D)
        q = (self.Q * q_scale / 100.0).clamp(min=1.0)
        # cuantizaciÃ³n con straight-through: redondea en forward, gradiente = 1
        coef_q = coef / q
        coef_r = coef_q + (torch.round(coef_q) - coef_q).detach()
        coef_dq = coef_r * q
        # IDCT 2D
        rec = torch.einsum("ji,bnjk,kl->bnil", D, coef_dq, D)
        out = self._unblockify(rec, H, W)
        return ((out + 128.0) / 255.0)

    def forward(self, x, quality=45):
        # padding a mÃºltiplo de 8
        B, C, H, W = x.shape
        ph = (8 - H % 8) % 8
        pw = (8 - W % 8) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        q_scale = _quality_to_scale(quality)
        chans = [self._compress_channel(x[:, i:i + 1], q_scale) for i in range(C)]
        out = torch.cat(chans, dim=1)
        if ph or pw:
            out = out[:, :, :H, :W]
        return out.clamp(0, 1)


# -----------------------------------------------------------------------------
# Perspectiva aleatoria (opcional)
# -----------------------------------------------------------------------------
def _random_perspective(x, strength):
    """HomografÃ­a leve por jitter de esquinas. strength ~ 0.02..0.08."""
    B, C, H, W = x.shape
    device = x.device
    base = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]],
                        dtype=torch.float32, device=device)
    jitter = (torch.rand(B, 4, 2, device=device) * 2 - 1) * strength
    dst = base.unsqueeze(0) + jitter
    # resolvemos la transformaciÃ³n que lleva la malla base -> dst vÃ­a grid_sample
    # (aproximaciÃ³n bilineal: interpolamos el desplazamiento de esquinas sobre la malla)
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    wx = (gx + 1) / 2
    wy = (gy + 1) / 2
    # pesos bilineales de las 4 esquinas
    w00 = (1 - wx) * (1 - wy)
    w10 = wx * (1 - wy)
    w11 = wx * wy
    w01 = (1 - wx) * wy
    d = dst - base.unsqueeze(0)  # desplazamiento de cada esquina [B,4,2]
    disp_x = (w00[None] * d[:, 0, 0, None, None] + w10[None] * d[:, 1, 0, None, None]
              + w11[None] * d[:, 2, 0, None, None] + w01[None] * d[:, 3, 0, None, None])
    disp_y = (w00[None] * d[:, 0, 1, None, None] + w10[None] * d[:, 1, 1, None, None]
              + w11[None] * d[:, 2, 1, None, None] + w01[None] * d[:, 3, 1, None, None])
    grid = torch.stack([gx[None].expand(B, -1, -1) + disp_x,
                        gy[None].expand(B, -1, -1) + disp_y], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                         align_corners=True)


# -----------------------------------------------------------------------------
# Blur gaussiano diferenciable con sigma aleatorio
# -----------------------------------------------------------------------------
def _gaussian_kernel(sigma, ksize, device):
    ax = torch.arange(ksize, device=device).float() - (ksize - 1) / 2
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return k


def _gaussian_blur(x, sigma, ksize=7):
    C = x.shape[1]
    k1 = _gaussian_kernel(sigma, ksize, x.device)
    kx = k1.view(1, 1, 1, ksize).expand(C, 1, 1, ksize)
    ky = k1.view(1, 1, ksize, 1).expand(C, 1, ksize, 1)
    pad = ksize // 2
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kx, groups=C)
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), ky, groups=C)
    return x


# -----------------------------------------------------------------------------
# MÃ³dulo principal
# -----------------------------------------------------------------------------
class PhysicalEoT(nn.Module):
    def __init__(self,
                 brightness=True, brightness_range=(0.80, 1.20),
                 contrast=True, contrast_range=(0.80, 1.20),
                 gamma=True, gamma_range=(0.80, 1.30),
                 blur=True, blur_sigma_range=(0.4, 1.4),
                 noise=True, noise_std=0.02,
                 jpeg=True, jpeg_quality_range=(30, 70),
                 perspective=False, perspective_strength=0.05,
                 p_apply=0.9):
        """
        Cada palanca: bool para activar + rango de intensidad.
        p_apply: prob. de aplicar CADA transformaciÃ³n activa en una iteraciÃ³n
                 (aporta variedad: no siempre se aplican todas a la vez).
                 Pon p_apply=1.0 si quieres el ablation determinista.
        """
        super().__init__()
        self.cfg = dict(
            brightness=brightness, brightness_range=brightness_range,
            contrast=contrast, contrast_range=contrast_range,
            gamma=gamma, gamma_range=gamma_range,
            blur=blur, blur_sigma_range=blur_sigma_range,
            noise=noise, noise_std=noise_std,
            jpeg=jpeg, jpeg_quality_range=jpeg_quality_range,
            perspective=perspective, perspective_strength=perspective_strength,
            p_apply=p_apply,
        )
        self.jpeg_mod = DiffJPEG()

    def active_names(self):
        keys = ["brightness", "contrast", "gamma", "blur", "noise", "jpeg", "perspective"]
        return [k for k in keys if self.cfg[k]]

    def _maybe(self):
        return torch.rand(()).item() < self.cfg["p_apply"]

    def forward(self, x):
        x = x.clamp(0, 1)
        B, C, H, W = x.shape
        dev = x.device
        c = self.cfg

        if c["perspective"] and self._maybe():
            x = _random_perspective(x, c["perspective_strength"])

        if c["brightness"] and self._maybe():
            lo, hi = c["brightness_range"]
            x = x * _rand(B, dev, lo, hi)

        if c["contrast"] and self._maybe():
            lo, hi = c["contrast_range"]
            f = _rand(B, dev, lo, hi)
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * f + mean

        if c["gamma"] and self._maybe():
            lo, hi = c["gamma_range"]
            g = _rand(B, dev, lo, hi)
            x = x.clamp(1e-4, 1).pow(g)

        if c["blur"] and self._maybe():
            lo, hi = c["blur_sigma_range"]
            sigma = float(torch.empty(()).uniform_(lo, hi))
            x = _gaussian_blur(x, sigma)

        if c["jpeg"] and self._maybe():
            lo, hi = c["jpeg_quality_range"]
            q = int(torch.empty(()).uniform_(lo, hi))
            x = self.jpeg_mod(x, quality=q)

        if c["noise"] and self._maybe():
            x = x + torch.randn_like(x) * c["noise_std"]

        return x.clamp(0, 1)
