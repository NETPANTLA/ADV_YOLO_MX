"""
adv_extras.py
=============
Dos piezas para adversarial-yolo-main adaptadas a YOLOv8 (Ultralytics) sobre
la RTX 5050:

1) MaxProbExtractorV8 -> la pérdida CORRECTA. Reemplaza el 'feat.mean()' que
   estaba produciendo la estética de triángulos/ruido. Extrae la confianza de
   la clase 'person' del tensor decodificado de YOLOv8 y la minimiza. Esta es
   la versión v8 del MaxProbExtractor original (que estaba escrito para el
   formato anchor-based de YOLOv2 y por eso no se podía reconectar).

2) ClothTransformer -> deformación cloth-aware diferenciable (idea de
   Adversarial T-shirt / TRACE, sin NeRF ni difusión). Warp elástico suave
   (pliegues) + sombreado de arrugas. Se aplica DENTRO del loop de EoT para
   que la loss premie parches que sobreviven a cómo la tela se dobla sobre un
   cuerpo, no parches que solo funcionan planos y clavados.

Ambas son PyTorch puro (grid_sample / interpolate), sin extensiones CUDA
compiladas: no repite el muro Blackwell que tumbó a BadPatch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. LA PÉRDIDA CORRECTA PARA YOLOv8
# ---------------------------------------------------------------------------
class MaxProbExtractorV8(nn.Module):
    """
    Extrae la máxima confianza de la clase objetivo (person=0) de la salida
    decodificada de YOLOv8.

    Cuando llamas al modelo crudo en eval:  output = self.net(x)
        output[0] -> tensor decodificado  [B, 4 + num_cls, num_anchors]
                     canales 0:4  = caja (xywh, ya decodificada)
                     canales 4:4+nc = scores de clase (YA pasados por sigmoid
                                      en el forward de inferencia de v8)
        output[1] -> lista de feature maps crudos (esto es lo que NO querías
                     usar como loss).

    person -> canal 4 (= 4 + cls_id con cls_id=0).
    La loss del training es simplemente  max_prob.mean().
    Minimizarla = "que el detector deje de estar seguro de que hay una
    persona", que es el objetivo de Thys et al. y el que produce los parches
    orgánicos/smeary.
    """

    def __init__(self, cls_id=0, num_cls=80):
        super().__init__()
        self.cls_id = cls_id
        self.num_cls = num_cls

    def forward(self, output):
        preds = output[0] if isinstance(output, (tuple, list)) else output

        # Orientación esperada: [B, 4+nc, A]. Si tu versión de Ultralytics
        # devuelve [B, A, 4+nc], lo corregimos.
        if preds.dim() == 2:
            preds = preds.unsqueeze(0)
        if preds.shape[1] != (4 + self.num_cls) and preds.shape[2] == (4 + self.num_cls):
            preds = preds.transpose(1, 2).contiguous()

        assert preds.shape[1] == (4 + self.num_cls), (
            f"Esperaba canal dim = {4 + self.num_cls} (4 caja + {self.num_cls} clases), "
            f"pero output[0] tiene forma {tuple(preds.shape)}. "
            f"Imprime output[0].shape una vez y ajusta num_cls / la orientación."
        )

        person = preds[:, 4 + self.cls_id, :]      # [B, A]
        max_conf, _ = torch.max(person, dim=1)     # [B]
        return max_conf                            # el training hace .mean()


# ---------------------------------------------------------------------------
# 2. DEFORMACIÓN CLOTH-AWARE (diferenciable, sin NeRF)
# ---------------------------------------------------------------------------
class ClothTransformer(nn.Module):
    """
    Aplica, sobre el parche YA compuesto, una deformación que imita tela:

      - warp elástico: campo de desplazamiento aleatorio de BAJA frecuencia
        (pliegues/curvatura al envolver un cuerpo).
      - sombreado de arrugas: mapa de luminancia suave (los dobleces meten
        sombra y matan señal de alta frecuencia).

    El gradiente fluye desde los píxeles de salida hasta los del parche a
    través de grid_sample, así que la loss aprende a ser ROBUSTA a la
    deformación (no solo a sufrirla). El campo aleatorio en sí no necesita
    gradiente.

    Efecto colateral útil para tu estética: entrenar bajo pliegues+sombra es
    un regularizador hacia formas continuas de baja frecuencia. El ruido
    facetado es lo primero que se destruye bajo un doblez, así que el
    optimizador se ve empujado hacia vetas/humo/mármol. Tu objetivo técnico
    (que funcione puesto) y el estético (orgánico) apuntan al mismo lugar.

    Parámetros:
      warp_grid     nº de puntos de control por lado del campo de pliegues.
      warp_strength amplitud del desplazamiento (en unidades de grid [-1,1]).
                    0.05-0.08 = pliegues suaves; sube para tela más arrugada.
      shade_grid    resolución del mapa de sombra.
      shade_strength profundidad de sombra/luz (0.25 = luminancia ~[0.75,1.25]).
      warp_mode     "random" (entrenamiento), "fixed" (prueba de humo
                    reproducible) u "off" (desactivado; comportamiento
                    idéntico al original).
    """

    def __init__(self, warp_grid=5, warp_strength=0.06,
                 shade_grid=4, shade_strength=0.25, warp_mode="random"):
        super().__init__()
        self.warp_grid = warp_grid
        self.warp_strength = warp_strength
        self.shade_grid = shade_grid
        self.shade_strength = shade_strength
        self.warp_mode = warp_mode
        self._fixed_flow = None  # cache para warp_mode="fixed"

    def _smooth_field(self, n, h, w, cells, amp, device, generator=None):
        """Campo [n,2,h,w] de baja frecuencia, suave, en [-amp, amp]."""
        coarse = torch.empty(n, 2, cells, cells, device=device)
        coarse.uniform_(-1.0, 1.0, generator=generator)
        coarse = coarse * amp
        field = F.interpolate(coarse, size=(h, w), mode="bicubic",
                              align_corners=True)
        return field

    def forward(self, patch, mask):
        # patch, mask: [N, 3, H, W]  (parche ya padded al tamaño de imagen)
        if self.warp_mode == "off":
            return patch, mask

        n, c, h, w = patch.shape
        dev = patch.device

        # --- 1. campo de pliegues ---
        if self.warp_mode == "fixed":
            if self._fixed_flow is None or self._fixed_flow.shape[0] != n:
                g = torch.Generator(device=dev).manual_seed(0)
                self._fixed_flow = self._smooth_field(
                    n, h, w, self.warp_grid, self.warp_strength, dev, generator=g)
            flow = self._fixed_flow
        else:
            flow = self._smooth_field(
                n, h, w, self.warp_grid, self.warp_strength, dev)

        # grid identidad + desplazamiento
        eye = torch.eye(2, 3, device=dev).unsqueeze(0).repeat(n, 1, 1)
        base = F.affine_grid(eye, (n, c, h, w), align_corners=True)  # [N,H,W,2]
        warp_grid = base + flow.permute(0, 2, 3, 1)                  # [N,H,W,2]

        patch = F.grid_sample(patch, warp_grid, align_corners=True,
                              padding_mode="zeros")
        mask = F.grid_sample(mask, warp_grid, align_corners=True,
                             padding_mode="zeros")

        # --- 2. sombreado de arrugas ---
        shade = self._smooth_field(n, h, w, self.shade_grid, 1.0, dev)[:, :1]
        shade = 1.0 + self.shade_strength * shade          # ~[0.75, 1.25]
        patch = torch.clamp(patch * shade, 0.0, 1.0)

        return patch, mask
