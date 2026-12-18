"""Per-slide stain normalization, Macenko or Reinhard, fit once and applied to every tile.

Both methods are reimplemented here from their papers -- Macenko et al., ISBI 2009
("A method for normalizing histology slides for quantitative analysis") and Reinhard
et al., IEEE CG&A 2001 ("Color transfer between images") -- on numpy and torch
primitives. Only the *reference values* are taken from elsewhere, and both sources
are permissively licensed:

* Macenko: `HERef` / `maxCRef` from Mitko Veta's `normalizeStaining.m` (MIT, 2013),
  the defaults torchstain also ships. Defined for `Io = 240`, `beta = 0.15`,
  `alpha = 1`, which is why those are the values here. The image they were fitted
  to is undocumented.
* Reinhard: `reference_mu_lab` / `reference_std_lab`, HistomicsTK's defaults
  (Apache-2.0). They are in HistomicsTK's own lab space -- Ruderman's l-alpha-beta
  over raw 0-255 RGB, *natural* log, no gamma -- so the conversion below follows
  that convention exactly; the paper's log10 would put the targets off by a
  constant factor. The image they were fitted to is undocumented.

Neither reference comes from TCGA or CPTAC, which is the point: this exists to
study site bias, and a target fitted on one site's slides would pull everything
towards that site's look.

**Fit per slide, apply per tile.** Fitting on each 224 px tile separately is the
common shortcut and the wrong one here: a tile that is mostly stroma or mostly
nuclei has one stain, and Macenko's angle extremes then land on noise. It would
also erase real colour variation *within* a slide, when the variation worth
removing is the slide-wide (and lab-wide) shift. So the source statistics are
fitted once, on `FIT_TILES` tiles spread evenly over the slide's kept tile list,
and the same transform is applied to every tile of that slide.

**The fit reads 20x tiles, not the tissue-detection level.** The 64x level is
already in memory and would be free, but at ~16 um/px a nucleus is sub-pixel, so
averaging flattens exactly the statistics both methods scale by -- Macenko's
99th-percentile concentration and Reinhard's standard deviation -- and the
references were fitted at full resolution. The tiles are the very pixels the
model sees.

Both fits use the same pixels: those that are not transparent in any channel
(optical density >= `BETA` in all three), Macenko's own background rule. For
Reinhard that is a departure from the paper, which takes statistics over the
whole image -- background included, so the fraction of glass on a slide would
move its mean and shrink its variance. Neither reference says which pixels it
was fitted on, so the choice is ours to make consistently.

**Both transforms have the same shape.** Each maps a pixel into a log space, applies
an affine map there, and maps back::

    I' = clip(post @ exp(m @ log(max(pre @ I + offset, floor)) + bias), 0, 255)

Macenko works in optical density, where `m = HERef @ diag(maxCRef / maxC) @
pinv(HE)` -- unmix the slide's stains, rescale their concentrations, remix with
the reference stains. Reinhard works in log-LMS, where its per-channel affine in
l-alpha-beta is one more linear map conjugated by the lab rotation. So a slide's
whole transform is a handful of small arrays (`StainTransform`), and one code
path applies it on the GPU (`apply_torch`, for the tiles) and on the CPU
(`StainTransform.apply_numpy`, for the thumbnail).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

METHODS = ("none", "macenko", "reinhard")

# what the files record as the reference each method normalizes towards
REFERENCES = {
    "none": "none",
    "macenko": "veta-2013 normalizeStaining.m HERef/maxCRef",
    "reinhard": "histomicstk default reference_mu_lab/reference_std_lab",
}

# --------------------------------------------------------------- fit config

# tiles the source statistics are fitted on, spread evenly over the kept list.
# At ~50k px a tile that is ~3M candidate pixels, far more than a 3x3 covariance
# and three percentiles need; the read costs ~1 s on the prefetch thread, which
# is hidden behind the previous slide's GPU time
FIT_TILES = 64
# pixels kept for the fit after the transparency rule, subsampled by a fixed
# stride beyond this so the percentiles stay cheap
MAX_FIT_PIXELS = 1_000_000
# below this many non-transparent pixels a fit is not worth trusting: the slide
# is rejected rather than normalized off a few specks
MIN_FIT_PIXELS = 10_000

# Macenko's optical-density parameters, which the reference values assume
IO = 240.0  # transmitted light intensity
BETA = 0.15  # OD below this in any channel is transparent
ALPHA = 1.0  # percentile of the stain-angle distribution taken as each extreme
MAX_C_PERCENTILE = 99.0

# Veta 2013, normalizeStaining.m. Columns are hematoxylin and eosin OD vectors
MACENKO_HE_REF = np.array(
    [
        [0.5626, 0.2159],
        [0.7201, 0.8012],
        [0.4062, 0.5581],
    ]
)
MACENKO_MAX_C_REF = np.array([1.9705, 1.0308])

# HistomicsTK's defaults, in its l-alpha-beta (see module docstring)
REINHARD_MU_REF = np.array([8.63234435, -0.11501964, 0.03868433])
REINHARD_SIGMA_REF = np.array([0.57506023, 0.10403329, 0.01364062])

# Reinhard 2001, eq. 4: RGB -> LMS cone space
RGB_TO_LMS = np.array(
    [
        [0.3811, 0.5783, 0.0402],
        [0.1967, 0.7244, 0.0782],
        [0.0241, 0.1288, 0.8444],
    ]
)
# The exact inverse rather than the paper's printed one, which is rounded to four
# places: an identity fit should round-trip to identity, and with the rounded
# matrix it does not quite
LMS_TO_RGB = np.linalg.inv(RGB_TO_LMS)
# Reinhard 2001, eq. 6: log-LMS -> l-alpha-beta, a decorrelating rotation
LMS_TO_LAB = np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)]) @ np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -2.0],
        [1.0, -1.0, 0.0],
    ]
)
LAB_TO_LMS = np.linalg.inv(LMS_TO_LAB)
# LMS is floored before the log so a pure-black pixel -- in practice only the
# zero fill of a sparse TIFF segment -- has a finite log. Any pixel that is not
# black has LMS well above this on the raw 0-255 scale
LMS_FLOOR = 1e-3


class StainFitError(ValueError):
    """The slide's stain statistics could not be fitted; it is rejected, not embedded."""


@dataclass(frozen=True)
class StainTransform:
    """One slide's transform; see the module docstring for the formula.

    All arrays are float64 here and cast to float32 on the way to the GPU.
    `attrs` are the fitted source statistics, written to the slide's .h5 -- the
    stain matrix in particular is a site covariate worth having on its own.
    """

    method: str
    pre: np.ndarray  # (3, 3)
    offset: np.ndarray  # (3,)
    floor: float
    m: np.ndarray  # (3, 3)
    bias: np.ndarray  # (3,)
    post: np.ndarray  # (3, 3)
    attrs: dict[str, np.ndarray | int] = field(default_factory=dict)

    def apply_numpy(self, rgb: np.ndarray) -> np.ndarray:
        """(..., 3) RGB on the 0-255 scale -> normalized, as float32 in [0, 255]."""
        x = np.asarray(rgb, dtype=np.float64)
        u = np.log(np.maximum(x @ self.pre.T + self.offset, self.floor))
        out = np.exp(u @ self.m.T + self.bias) @ self.post.T
        return np.clip(out, 0.0, 255.0).astype(np.float32)

    def torch_params(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """The arrays `apply_torch` takes, as float32 on `device`."""
        return tuple(
            torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
            for a in (self.pre, self.offset, self.floor, self.m, self.bias, self.post)
        )


def _mix(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """`x @ a.T` over a trailing channel axis of 3, without a matmul.

    Written out as three broadcast multiply-adds because a matmul is the one op
    here that can silently run below float32 -- under autocast, or as TF32 when
    matmul precision is relaxed -- and at 10 mantissa bits the colour transform
    would carry errors of a few intensity levels. Elementwise ops are always
    exact float32, and at three channels there is nothing to gain from a GEMM.
    """
    return x[..., 0:1] * a[:, 0] + x[..., 1:2] * a[:, 1] + x[..., 2:3] * a[:, 2]


def apply_torch(x: torch.Tensor, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """(..., 3) float32 RGB on the 0-255 scale -> normalized, float32 in [0, 255].

    The caller disables autocast around this; `_mix` keeps it exact regardless.
    """
    pre, offset, floor, m, bias, post = params
    u = torch.log(torch.clamp_min(_mix(x, pre) + offset, floor))
    return torch.clamp(_mix(torch.exp(_mix(u, m) + bias), post), 0.0, 255.0)


# ------------------------------------------------------------------ fitting


def fit_indices(n_tiles: int, k: int = FIT_TILES) -> np.ndarray:
    """Indices of the tiles to fit on: `k` spread evenly over the kept list.

    The kept list is row-major, so even spacing in it is spatial coverage of the
    specimen. Deterministic, so every run -- and both normalized arms -- fits on
    exactly the same tiles. Ascending, which is the order the reader is fast in.
    """
    if n_tiles <= 0:
        raise ValueError("no tiles to fit on")
    return np.unique(np.linspace(0, n_tiles - 1, min(k, n_tiles)).round().astype(int))


def fit_pixels(tiles: np.ndarray) -> np.ndarray:
    """(P, 3) float64 RGB of the non-transparent pixels in `tiles` (..., 3) uint8."""
    rgb = np.asarray(tiles, dtype=np.float64).reshape(-1, 3)
    od = -np.log((rgb + 1.0) / IO)
    rgb = rgb[(od >= BETA).all(axis=1)]
    if len(rgb) > MAX_FIT_PIXELS:
        rgb = rgb[:: -(-len(rgb) // MAX_FIT_PIXELS)]
    return rgb


def fit_macenko(pixels: np.ndarray) -> StainTransform:
    """Macenko 2009 fit on non-transparent RGB pixels, normalizing to Veta's reference.

    The stain plane is spanned by the two leading eigenvectors of the OD
    covariance, and the two stains are the robust extremes (`ALPHA` / `100 -
    ALPHA` percentiles) of each pixel's angle in that plane. Hematoxylin is the
    one absorbing more red.

    The leading eigenvector's sign is fixed to point into positive OD. Its sign
    is otherwise arbitrary, and a flip puts the pixel cloud around an angle of pi,
    where arctan2 wraps -- splitting the cloud in two and turning the angle
    percentiles into garbage. The second eigenvector's sign does not matter: a
    flip only swaps which extreme is the minimum.
    """
    od = -np.log((pixels + 1.0) / IO)
    _, eigvecs = np.linalg.eigh(np.cov(od.T))  # ascending eigenvalues
    plane = eigvecs[:, [2, 1]]
    if plane[:, 0].sum() < 0:
        plane[:, 0] = -plane[:, 0]
    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    phi_lo, phi_hi = np.percentile(phi, [ALPHA, 100.0 - ALPHA])
    v_lo = plane @ np.array([np.cos(phi_lo), np.sin(phi_lo)])
    v_hi = plane @ np.array([np.cos(phi_hi), np.sin(phi_hi)])
    he = np.stack([v_lo, v_hi] if v_lo[0] > v_hi[0] else [v_hi, v_lo], axis=1)

    unmix = np.linalg.pinv(he)  # (2, 3), least-squares concentrations
    max_c = np.percentile(od @ unmix.T, MAX_C_PERCENTILE, axis=0)
    if not (np.isfinite(he).all() and np.isfinite(max_c).all() and (max_c > 0).all()):
        raise StainFitError(f"degenerate Macenko fit: HE={he.tolist()}, maxC={max_c}")

    # unmix, rescale each stain's concentration onto the reference's, remix
    m = MACENKO_HE_REF @ np.diag(MACENKO_MAX_C_REF / max_c) @ unmix
    return StainTransform(
        method="macenko",
        # log((I + 1) / Io) is -OD, and exp(m @ -OD) is exp(-OD'), so the
        # sign cancels and `m` maps log-intensity to log-intensity directly
        pre=np.eye(3) / IO,
        offset=np.full(3, 1.0 / IO),
        floor=1e-12,  # never active: the offset keeps the argument >= 1/Io
        m=m,
        bias=np.zeros(3),
        post=np.eye(3) * IO,
        attrs={
            "stain_he": he.astype(np.float32),
            "stain_max_c": max_c.astype(np.float32),
        },
    )


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) raw 0-255 RGB -> l-alpha-beta, in HistomicsTK's natural-log convention."""
    lms = np.maximum(np.asarray(rgb, dtype=np.float64) @ RGB_TO_LMS.T, LMS_FLOOR)
    return np.log(lms) @ LMS_TO_LAB.T


def fit_reinhard(pixels: np.ndarray) -> StainTransform:
    """Reinhard 2001 fit on non-transparent RGB pixels, normalizing to HistomicsTK's reference.

    Each l-alpha-beta channel is standardized with the slide's own mean and
    standard deviation and rescaled to the reference's. Pulled back through the
    lab rotation, that is `log_lms' = m @ log_lms + bias`.
    """
    lab = rgb_to_lab(pixels)
    mu, sigma = lab.mean(axis=0), lab.std(axis=0)
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and (sigma > 0).all()):
        raise StainFitError(f"degenerate Reinhard fit: mu={mu}, sigma={sigma}")

    scale = np.diag(REINHARD_SIGMA_REF / sigma)
    return StainTransform(
        method="reinhard",
        pre=RGB_TO_LMS,
        offset=np.zeros(3),
        floor=LMS_FLOOR,
        m=LAB_TO_LMS @ scale @ LMS_TO_LAB,
        bias=LAB_TO_LMS @ (REINHARD_MU_REF - scale @ mu),
        post=LMS_TO_RGB,
        attrs={
            "stain_mu": mu.astype(np.float32),
            "stain_sigma": sigma.astype(np.float32),
        },
    )


FITS = {"macenko": fit_macenko, "reinhard": fit_reinhard}


def fit_stain(method: str, tiles: np.ndarray) -> StainTransform:
    """Fit `method` on `tiles` -- (K, H, W, 3) uint8, the slide's `fit_indices` tiles."""
    pixels = fit_pixels(tiles)
    if len(pixels) < MIN_FIT_PIXELS:
        raise StainFitError(
            f"{len(pixels)} non-transparent pixels in {len(tiles)} tiles,"
            f" need {MIN_FIT_PIXELS}"
        )
    transform = FITS[method](pixels)
    transform.attrs.update(
        {"stain_fit_tiles": int(len(tiles)), "stain_fit_pixels": int(len(pixels))}
    )
    return transform
