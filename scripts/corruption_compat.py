"""
Camada de compatibilidade para `imagecorruptions` (v1.1.2) com numpy 2.x,
scikit-image 0.26 e caminhos com acento no Windows (o repositorio esta em
"...\\Portfolio..." com "o" acentuado). Nao altera a biblioteca instalada;
aplica monkeypatches em tempo de import. Importe este modulo ANTES de usar
imagecorruptions.corrupt.

Corrige:
  - fog:        np.float_ foi removido no numpy 2.0        -> alias para np.float64
  - glass_blur: skimage.filters.gaussian nao aceita mais `multichannel`
                (agora `channel_axis`)                      -> wrapper de compatibilidade
  - frost:      cv2.imread falha em caminhos nao-ASCII no Windows
                                                            -> imread via np.fromfile + imdecode
"""
import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64

import cv2
import skimage.filters
import imagecorruptions
import imagecorruptions.corruptions as _C


def _imread_unicode(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)


cv2.imread = _imread_unicode


def _gaussian_compat(image, sigma=1, multichannel=None, **kwargs):
    if multichannel is not None and "channel_axis" not in kwargs:
        kwargs["channel_axis"] = -1 if multichannel else None
    return skimage.filters.gaussian(image, sigma=sigma, **kwargs)


_C.gaussian = _gaussian_compat

corrupt = imagecorruptions.corrupt
CORRUPTION_NAMES = list(imagecorruptions.get_corruption_names())
