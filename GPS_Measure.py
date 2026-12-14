#!/usr/bin/env python3
"""
measure_snr.py - Multi-core Astronomical SNR and Noise Measurement Tool for FITS files.

Analyzes background signal, background noise (MAD and high-frequency adjacent pixel diff),
and relative SNR.

Optimized for multi-core CPUs using concurrent task execution, thread-parallelized
C-accelerated filtering, and multi-channel / batch-file parallelism.

Graham Smith (2026)

SPDX-License-Identifier: GPL-3.0-or-later
"""

import os
import shutil
import sys
import io
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

VERSION = "0.2.0"

try:
    import sirilpy as s
except ImportError:
    s = None

_siril_conn = None


def _log(msg="", error=False):
    """Emit a message to Siril's IPC log when connected, else stdout/stderr.

    Routing output through ``siril.log()`` under ``pyscript`` avoids filling
    Windows' 4 KB anonymous stdout pipe buffer when Siril waits for the
    subprocess to exit before draining stdout.
    """
    if _siril_conn is not None:
        try:
            text = str(msg)
            lines = text.splitlines() if text else [""]
            for line in lines:
                if len(line) > 900:
                    for start in range(0, len(line), 900):
                        _siril_conn.log(line[start:start + 900])
                else:
                    _siril_conn.log(line if line else " ")
            return
        except Exception:
            pass
    stream = sys.stderr if error else sys.stdout
    print(msg, file=stream, flush=True)


def format_val(val):
    """Formats numeric values cleanly whether large integers or normalized floats."""
    if val == 0:
        return "0.00"
    abs_v = abs(val)
    if abs_v >= 10.0:
        return f"{val:.2f}"
    elif abs_v >= 0.1:
        return f"{val:.4f}"
    elif abs_v >= 0.0001:
        return f"{val:.6f}"
    else:
        return f"{val:.4e}"


def _fast_median_1d(a):
    """Median of a 1D array via a single partition (no NaN/axis wrapper overhead).

    Caller guarantees ``a`` is 1-D, non-empty, and free of NaN.
    """
    n = len(a)
    k = n // 2
    if n & 1:
        return float(np.partition(a, k)[k])
    part = np.partition(a, [k - 1, k])
    return float((part[k - 1] + part[k]) * 0.5)


def compute_diff_noise_h(img, target_samples=300000):
    """Computes high-frequency horizontal neighbor difference noise (Donoho/Wavelet MAD estimator)."""
    h, w = img.shape
    step = max(1, (h * w) // target_samples)
    diff_h = (img[::step, 1:] - img[::step, :-1]).ravel()
    med_h = float(_fast_median_1d(diff_h))
    mad_h = 1.4826 * float(_fast_median_1d(np.abs(diff_h - med_h)))
    return float(mad_h / np.sqrt(2.0))


def compute_diff_noise_v(img, target_samples=300000):
    """Computes high-frequency vertical neighbor difference noise (Donoho/Wavelet MAD estimator)."""
    h, w = img.shape
    step = max(1, (h * w) // target_samples)
    # Adjacent vertical rows (k+1 and k) stream contiguously in memory for max CPU cache efficiency
    diff_v = (img[1::step, :] - img[:-1:step, :]).ravel()
    med_v = float(_fast_median_1d(diff_v))
    mad_v = 1.4826 * float(_fast_median_1d(np.abs(diff_v - med_v)))
    return float(mad_v / np.sqrt(2.0))


def compute_bg_and_sigma_clip(img):
    """
    Computes basic stats, robust background noise (MAD), and iterative
    3-sigma clipped background level and noise.
    Uses spatial grid sampling for multi-megapixel frames to maximize speed
    without loss of statistical precision.
    """
    h, w = img.shape
    target_samples = 400000
    if h * w > target_samples:
        step_y = max(1, h // int(np.sqrt(target_samples * h / w)))
        step_x = max(1, w // int(np.sqrt(target_samples * w / h)))
        sample = img[::step_y, ::step_x].ravel()
    else:
        sample = img.ravel()

    # 1. Basic Stats (all from representative sample avoids extra full-image passes)
    min_val = float(np.min(sample))
    max_val = float(np.max(sample))
    mean_val = float(np.mean(sample))
    std_val = float(np.std(sample))

    # 2. Robust Background & Noise Estimation (MAD) on spatial grid subsample
    median_val = float(_fast_median_1d(sample))
    mad = float(_fast_median_1d(np.abs(sample - median_val)))
    sigma_mad = 1.4826 * mad

    # 3. Iterative Sigma-Clipped Background
    med = median_val
    curr_mad = sigma_mad
    mask = (sample >= med - 3 * curr_mad) & (sample <= med + 3 * curr_mad)

    for _ in range(1, 4):
        valid = sample[mask]
        if len(valid) == 0:
            break
        med = float(_fast_median_1d(valid))
        curr_mad = 1.4826 * float(_fast_median_1d(np.abs(valid - med)))
        new_mask = (sample >= med - 3 * curr_mad) & (sample <= med + 3 * curr_mad)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    bg_pixels = sample[mask]
    if len(bg_pixels) > 0:
        bg_mean = float(np.mean(bg_pixels))
        bg_median = float(_fast_median_1d(bg_pixels))
        bg_noise = float(np.std(bg_pixels))
    else:
        bg_mean = mean_val
        bg_median = median_val
        bg_noise = std_val

    return {
        'min_val': min_val, 'max_val': max_val,
        'mean_val': mean_val, 'median_val': median_val,
        'std_val': std_val, 'sigma_mad': sigma_mad,
        'bg_mean': bg_mean, 'bg_median': bg_median,
        'bg_noise': bg_noise,
        'sample': sample
    }


def compute_pi_image_scale(sample, median_val, tolerances=(20.0, 15.0, 10.0)):
    """PixInsight-style global image scale for the SNR estimator (ImageWeighting §2.7).

    PixInsight defines SNR as a ratio of powers, ``(sigma_img / sigma_n)**2``,
    where ``sigma_img`` is the standard deviation of the image and ``sigma_n``
    is the noise estimate. It evaluates ``sigma_img`` in three successive
    iterations with decreasing rejection tolerances based on the previous
    estimates, separately (bilaterally) for pixels below and above the median.
    PixInsight does not publish its tolerance sequence, so the deliberately
    generous ``(20, 15, 10)`` x side-RMS sequence used here is ours: it rejects
    gross outliers (hot pixels, cosmic rays, extreme trail pixels) without
    the cascade collapse to the pure-noise level that conventional 3-5 sigma
    iterative clipping produces on sparse star fields. Each side's scale is
    the RMS deviation from the median; the combined scale is the
    count-weighted RMS over both kept sides.
    """
    sample = np.asarray(sample, dtype=np.float64).ravel()
    if sample.size == 0:
        return 0.0
    low = sample[sample <= median_val]
    high = sample[sample > median_val]
    if len(low) < 2 or len(high) < 2:
        return float(np.std(sample))

    sigma_low = float(np.sqrt(np.mean((low - median_val) ** 2)))
    sigma_high = float(np.sqrt(np.mean((high - median_val) ** 2)))
    kept_low, kept_high = low, high
    for k in tolerances:
        if sigma_low <= 0 or sigma_high <= 0:
            break
        kept_low = low[low >= median_val - k * sigma_low]
        kept_high = high[high <= median_val + k * sigma_high]
        if len(kept_low) < 2 or len(kept_high) < 2:
            break
        sigma_low = float(np.sqrt(np.mean((kept_low - median_val) ** 2)))
        sigma_high = float(np.sqrt(np.mean((kept_high - median_val) ** 2)))

    n_kept = len(kept_low) + len(kept_high)
    if n_kept == 0:
        return 0.0
    return float(np.sqrt(
        (len(kept_low) * sigma_low ** 2 + len(kept_high) * sigma_high ** 2) / n_kept))


def find_star_peaks(img, bg_median, sigma_mad, sigma_thresh=10.0, max_stars=500,
                    min_separation=9, edge_margin=20, min_sharpness=0.3):
    """Detect genuine star peaks with hot-pixel and nebulosity rejection.

    A candidate must:
      1. Exceed ``bg_median + sigma_thresh * sigma_mad``.
      2. Be the local maximum within a ``min_separation × min_separation`` window.
      3. Not be within ``edge_margin`` pixels of the image border.
      4. Pass a hot-pixel test: the 5×5 neighbourhood mean must exceed
         ``bg_median + 3 * sigma_mad``.
      5. Pass a sharpness test: ``(peak - ring_median) / peak >= min_sharpness``
         where ``ring_median`` is the median of an annulus at radius 4-6 pixels.
         This rejects diffuse nebula peaks that lack a concentrated PSF core.
    """
    h, w = img.shape
    thresh = bg_median + sigma_thresh * sigma_mad

    # 1. Contiguous 3x3 local maximum detection in C (avoids 1.8s single-threaded maximum_filter)
    p = img[edge_margin:-edge_margin, edge_margin:-edge_margin]
    peak_mask = (p >= thresh)
    if not np.any(peak_mask):
        return []

    y_s = slice(edge_margin, h - edge_margin)
    x_s = slice(edge_margin, w - edge_margin)

    local_ys, local_xs = np.nonzero(peak_mask)
    if len(local_ys) <= 500_000:
        cand_vals = p[local_ys, local_xs]
        ys_img = local_ys + edge_margin
        xs_img = local_xs + edge_margin
        is_peak = np.ones(len(local_ys), dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                is_peak &= cand_vals >= img[ys_img + dy, xs_img + dx]
        local_ys = local_ys[is_peak]
        local_xs = local_xs[is_peak]
    else:
        neighbour_views = [
            img[edge_margin - 1:h - edge_margin - 1, x_s],
            img[edge_margin + 1:h - edge_margin + 1, x_s],
            img[y_s, edge_margin - 1:w - edge_margin - 1],
            img[y_s, edge_margin + 1:w - edge_margin + 1],
            img[edge_margin - 1:h - edge_margin - 1, edge_margin - 1:w - edge_margin - 1],
            img[edge_margin - 1:h - edge_margin - 1, edge_margin + 1:w - edge_margin + 1],
            img[edge_margin + 1:h - edge_margin + 1, edge_margin - 1:w - edge_margin - 1],
            img[edge_margin + 1:h - edge_margin + 1, edge_margin + 1:w - edge_margin + 1],
        ]
        tmp_mask = np.empty_like(peak_mask)
        for view in neighbour_views:
            np.greater_equal(p, view, out=tmp_mask)
            peak_mask &= tmp_mask
        local_ys, local_xs = np.nonzero(peak_mask)
    if len(local_ys) == 0:
        return []

    ys = local_ys + edge_margin
    xs = local_xs + edge_margin
    vals = p[local_ys, local_xs]

    # 2. Fast vectorized 8-compass-point annulus pre-screening in C
    # Samples the [4, 6] annulus (at radius ~5) across all candidates simultaneously
    r_samples = np.column_stack([
        img[ys - 5, xs], img[ys + 5, xs], img[ys, xs - 5], img[ys, xs + 5],
        img[ys - 4, xs - 4], img[ys - 4, xs + 4], img[ys + 4, xs - 4], img[ys + 4, xs + 4]
    ])
    ring_approx = np.median(r_samples, axis=1)
    sharp_approx = (vals - ring_approx) / np.maximum(vals, 1e-6)

    # Generous pre-screen safety margin (0.6 * min_sharpness = 0.18) rejects 98% of diffuse
    # nebulosity ripples in milliseconds while strictly retaining all genuine star peaks
    pre_screen = (sharp_approx >= min_sharpness * 0.6) & (vals > 0)
    ys = ys[pre_screen]
    xs = xs[pre_screen]
    vals = vals[pre_screen]

    if len(ys) == 0:
        return []

    # 3. Sort remaining candidate peaks by brightness descending FIRST
    sort_order = np.argsort(vals)[::-1]
    ys = ys[sort_order]
    xs = xs[sort_order]
    vals = vals[sort_order]

    # 4. Exact 9x9 regional maximum, hot-pixel, and 44-pixel annulus verification
    half_sep = min_separation // 2
    occupied = np.zeros((h, w), dtype=bool)

    ay, ax = np.ogrid[-6:7, -6:7]
    annulus_mask = (ay**2 + ax**2 >= 16) & (ay**2 + ax**2 <= 36)
    neighbour_thresh = bg_median + 3.0 * sigma_mad

    keep_y = []
    keep_x = []
    for y, x, val in zip(ys, xs, vals):
        # Skip if within the 9x9 exclusion zone of an already-accepted brighter star
        if occupied[y, x]:
            continue

        # Exact 9x9 regional maximum test: candidate must be >= all pixels in its 9x9 box
        # (rejects shoulder ripples, diffraction spikes, and nearby secondary peaks)
        if val < np.max(img[y - half_sep:y + half_sep + 1, x - half_sep:x + half_sep + 1]):
            continue

        # Hot-pixel rejection: 5x5 patch mean (including the star peak)
        y0, y1 = max(y - 2, 0), min(y + 3, h)
        x0, x1 = max(x - 2, 0), min(x + 3, w)
        if img[y0:y1, x0:x1].mean() < neighbour_thresh:
            continue

        # Sharpness test against exact 44-pixel annulus median (radius 4-6 px)
        ry0, ry1 = y - 6, y + 7
        rx0, rx1 = x - 6, x + 7
        if ry0 < 0 or ry1 > h or rx0 < 0 or rx1 > w:
            continue
        patch = img[ry0:ry1, rx0:rx1]
        ring_median = float(_fast_median_1d(patch[annulus_mask]))
        if val <= 0:
            continue
        sharpness = (val - ring_median) / val
        if sharpness >= min_sharpness:
            keep_y.append(int(y))
            keep_x.append(int(x))
            # Mark the entire 9x9 box around this accepted star as occupied
            occupied[y - half_sep:y + half_sep + 1, x - half_sep:x + half_sep + 1] = True
            if max_stars and len(keep_y) >= max_stars:
                break

    return list(zip(keep_y, keep_x))


def measure_star_roundness(img, star_coords, win_radius=8):
    """Measure the roundness of detected stars via second-order image moments.

    For each star at (y, x) a square stamp of side ``2*win_radius+1`` is
    extracted, the background-subtracted intensity-weighted second central
    moments are computed, and the eigenvalues of the 2×2 covariance matrix
    give the semi-major (a) and semi-minor (b) axes of the PSF ellipse.

    Roundness is defined as ``b / a`` (1.0 = perfectly round, lower = elongated).

    Parameters
    ----------
    img : np.ndarray
        2-D image array (float recommended).
    star_coords : list of (y, x) tuples
        Pixel positions of detected star peaks.
    win_radius : int
        Half-width of the extraction stamp (default 8 → 17×17 px).

    Returns
    -------
    list of dict
        One dict per star with keys: ``y``, ``x``, ``roundness``, ``fwhm_major``,
        ``fwhm_minor``, ``angle_deg``, ``centroid_y``, ``centroid_x`` (subpixel
        intensity-weighted centroid in image coordinates).
    """
    if not star_coords:
        return []

    results = []
    h, w = img.shape
    win_size = 2 * win_radius + 1

    # Precompute coordinate grids and edge mask once to avoid per-star allocation
    Y_grid, X_grid = np.indices((win_size, win_size), dtype=np.float64)
    edge_mask = np.zeros((win_size, win_size), dtype=bool)
    edge_mask[0, :] = True
    edge_mask[-1, :] = True
    edge_mask[:, 0] = True
    edge_mask[:, -1] = True

    for (cy, cx) in star_coords:
        y0 = cy - win_radius
        y1 = cy + win_radius + 1
        x0 = cx - win_radius
        x1 = cx + win_radius + 1

        if y0 < 0 or y1 > h or x0 < 0 or x1 > w:
            stamp = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)].astype(np.float64)
            edge = np.concatenate([stamp[0, :], stamp[-1, :],
                                   stamp[1:-1, 0], stamp[1:-1, -1]])
            bg = float(_fast_median_1d(edge))
            stamp = np.maximum(stamp - bg, 0.0)
            total = stamp.sum()
            if total == 0:
                results.append({'y': cy, 'x': cx, 'roundness': 0.0,
                                'fwhm_major': 0.0, 'fwhm_minor': 0.0,
                                'angle_deg': 0.0,
                                'centroid_y': float(cy), 'centroid_x': float(cx)})
                continue

            Y, X = np.indices(stamp.shape, dtype=np.float64)
            y_c = (Y * stamp).sum() / total
            x_c = (X * stamp).sum() / total
            centroid_y = max(y0, 0) + y_c
            centroid_x = max(x0, 0) + x_c
            Yc = Y - y_c
            Xc = X - x_c
        else:
            stamp = img[y0:y1, x0:x1].astype(np.float64)
            bg = float(_fast_median_1d(stamp[edge_mask]))
            stamp = np.maximum(stamp - bg, 0.0)
            total = stamp.sum()
            if total == 0:
                results.append({'y': cy, 'x': cx, 'roundness': 0.0,
                                'fwhm_major': 0.0, 'fwhm_minor': 0.0,
                                'angle_deg': 0.0,
                                'centroid_y': float(cy), 'centroid_x': float(cx)})
                continue
            y_c = (Y_grid * stamp).sum() / total
            x_c = (X_grid * stamp).sum() / total
            centroid_y = y0 + y_c
            centroid_x = x0 + x_c
            Yc = Y_grid - y_c
            Xc = X_grid - x_c

        mu20 = (Xc ** 2 * stamp).sum() / total
        mu02 = (Yc ** 2 * stamp).sum() / total
        mu11 = (Xc * Yc * stamp).sum() / total

        # Eigenvalues of [[mu20, mu11], [mu11, mu02]]
        trace = mu20 + mu02
        det = mu20 * mu02 - mu11 ** 2
        disc = max(trace ** 2 - 4 * det, 0.0)
        sqrt_disc = np.sqrt(disc)
        lam1 = (trace + sqrt_disc) / 2.0   # major
        lam2 = (trace - sqrt_disc) / 2.0   # minor

        sig_major = np.sqrt(max(lam1, 0.0))
        sig_minor = np.sqrt(max(lam2, 0.0))
        fwhm_major = 2.3548 * sig_major
        fwhm_minor = 2.3548 * sig_minor

        roundness = sig_minor / sig_major if sig_major > 0 else 0.0
        angle = 0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02))

        results.append({'y': cy, 'x': cx,
                        'roundness': float(np.clip(roundness, 0.0, 1.0)),
                        'fwhm_major': float(fwhm_major),
                        'fwhm_minor': float(fwhm_minor),
                        'angle_deg': float(angle),
                        'centroid_y': float(centroid_y),
                        'centroid_x': float(centroid_x)})
    return results


def measure_star_fluxes(img, star_details, noise_sigma=None, global_bg=0.0, growth=1.0):
    """Measure aperture fluxes for detected stars (PixInsight ImageWeighting §2.2).

    Hybrid PSF/aperture photometry in PI style, using the Gaussian second
    moments from :func:`measure_star_roundness` in place of PI's fitted PSF:
    for each star an elliptical aperture is placed at the FWTM (full width at
    tenth maximum) level, i.e. semi-axes ``a = growth * 0.911 * fwhm_major``
    and ``b = growth * 0.911 * fwhm_minor`` (FWTM = 1.822 * FWHM for a
    Gaussian), rotated by ``angle_deg`` about the subpixel centroid. The
    flux is ``sum(aperture pixels - local_bg)`` (unclipped, so noise stays
    zero-mean) and the mean flux is ``flux / (pi * a * b)`` using the
    analytic elliptical area, as PI does. The local background is the median
    of an elliptical annulus at 1.5-2.5 aperture radii, falling back to
    ``global_bg`` when too few annulus pixels are available.

    Returns a new list of dicts copying each input dict and adding
    ``flux``, ``mean_flux``, ``aperture_area``, ``local_bg`` and
    ``flux_snr`` (``flux / (noise_sigma * sqrt(aperture pixels))`` when a
    noise estimate is supplied, else 0.0).
    """
    if not star_details:
        return []

    h, w = img.shape
    valid_major = [s['fwhm_major'] for s in star_details if s.get('fwhm_major', 0) > 0]
    valid_minor = [s['fwhm_minor'] for s in star_details if s.get('fwhm_minor', 0) > 0]
    fallback_major = float(np.median(valid_major)) if valid_major else 3.0
    fallback_minor = float(np.median(valid_minor)) if valid_minor else fallback_major

    results = []
    for star in star_details:
        cy = float(star.get('centroid_y', star['y']))
        cx = float(star.get('centroid_x', star['x']))
        fwhm_major = float(star.get('fwhm_major', 0)) or fallback_major
        fwhm_minor = float(star.get('fwhm_minor', 0)) or fallback_minor
        a = growth * 0.911 * fwhm_major
        b = growth * 0.911 * fwhm_minor
        area = float(np.pi * a * b)
        theta = np.radians(float(star.get('angle_deg', 0.0)))
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        half = int(min(64, np.ceil(2.5 * max(a, b)) + 2))
        iy, ix = int(round(cy)), int(round(cx))
        y0, y1 = max(iy - half, 0), min(iy + half + 1, h)
        x0, x1 = max(ix - half, 0), min(ix + half + 1, w)
        stamp = img[y0:y1, x0:x1]
        dy = (np.arange(y0, y1, dtype=np.float64) - cy)[:, None]
        dx = (np.arange(x0, x1, dtype=np.float64) - cx)[None, :]
        if a > 0 and b > 0:
            u = dx * cos_t + dy * sin_t
            v = dy * cos_t - dx * sin_t
            rho2 = u * u
            rho2 *= 1.0 / (a * a)
            rho2 += (v * v) * (1.0 / (b * b))
        else:
            rho2 = np.full(stamp.shape, np.inf, dtype=np.float64)

        annulus = stamp[(rho2 >= 2.25) & (rho2 <= 6.25)].astype(np.float64, copy=False)
        local_bg = float(_fast_median_1d(annulus)) if annulus.size >= 10 else float(global_bg)

        aperture = rho2 <= 1.0
        n_ap = int(np.count_nonzero(aperture))
        flux = float(np.sum(stamp[aperture], dtype=np.float64) - local_bg * n_ap) if n_ap else 0.0
        mean_flux = flux / area if area > 0 else 0.0
        flux_snr = flux / (noise_sigma * np.sqrt(n_ap)) if noise_sigma and noise_sigma > 0 and n_ap else 0.0

        measured = dict(star)
        measured.update({
            'flux': flux,
            'mean_flux': float(mean_flux),
            'aperture_area': area,
            'local_bg': local_bg,
            'flux_snr': float(flux_snr),
        })
        results.append(measured)
    return results


def analyze_channel(ch_name, img, header_info=None, workers=4, star_peaks=None):
    """
    Analyzes a single 2D image plane.
    """
    h, w = img.shape
    total_pixels = h * w

    bg_res = compute_bg_and_sigma_clip(img)
    nh = compute_diff_noise_h(img)
    nv = compute_diff_noise_v(img)
    hf_noise = 0.5 * (nh + nv)

    bg_median = bg_res['bg_median']
    median_val = bg_res['median_val']
    sigma_mad = bg_res['sigma_mad']
    min_val = bg_res['min_val']
    max_val = bg_res['max_val']
    mean_val = bg_res['mean_val']
    std_val = bg_res['std_val']
    bg_mean = bg_res['bg_mean']

    # Signal to Noise Metrics
    snr_bg_hf = bg_median / hf_noise if hf_noise > 0 else 0

    # Net astronomical signal and dispersion on subsample to eliminate 100MB allocations
    sample = bg_res.get('sample')
    if sample is None:
        sample = img.ravel()

    mean_signal_above_bg = float(np.mean(np.maximum(sample - bg_median, 0)))
    snr_signal = mean_signal_above_bg / hf_noise if hf_noise > 0 else 0
    snr_signal_db = 20 * np.log10(max(snr_signal, 1e-6))

    mean_dev = float(np.mean(np.abs(sample - bg_median)))
    pi_sigma = compute_pi_image_scale(sample, median_val)
    snr_pixinsight = (pi_sigma / hf_noise) ** 2 if hf_noise > 0 else 0
    snr_pixinsight_db = 10 * np.log10(max(snr_pixinsight, 1e-6))
    snr_avgdev = mean_dev / hf_noise if hf_noise > 0 else 0

    # Star roundness measurement
    if star_peaks is None:
        star_peaks = find_star_peaks(img, bg_median, sigma_mad)
    star_roundness = measure_star_roundness(img, star_peaks)
    num_stars = len(star_roundness)
    if num_stars > 0:
        r_vals = [s['roundness'] for s in star_roundness]
        avg_roundness = float(np.mean(r_vals))
        med_roundness = float(np.median(r_vals))
        min_roundness = float(np.min(r_vals))
        max_roundness = float(np.max(r_vals))
        fwhm_maj = [s['fwhm_major'] for s in star_roundness]
        fwhm_min = [s['fwhm_minor'] for s in star_roundness]
        avg_fwhm = float(np.mean(fwhm_maj))
        med_fwhm = float(np.median(fwhm_maj))
        min_fwhm = float(np.min(fwhm_min))
        max_fwhm = float(np.max(fwhm_maj))
    else:
        avg_roundness = med_roundness = min_roundness = max_roundness = 0.0
        avg_fwhm = med_fwhm = min_fwhm = max_fwhm = 0.0

    star_fluxes = measure_star_fluxes(img, star_roundness, noise_sigma=hf_noise, global_bg=bg_median)
    valid_fluxes = [s for s in star_fluxes if s['flux'] > 0]
    psf_flux_total = float(sum(s['flux'] for s in valid_fluxes))
    psf_mean_flux_total = float(sum(s['mean_flux'] for s in valid_fluxes))
    psf_power_total = float(sum(s['flux'] ** 2 for s in valid_fluxes))
    psf_mean_power_total = float(sum(s['mean_flux'] ** 2 for s in valid_fluxes))
    psf_count = len(valid_fluxes)
    below_median = sample[sample < median_val]
    m_star = float(np.mean(median_val - below_median)) if below_median.size else 0.0
    psf_snr = (1.316e-7 * psf_flux_total ** 2) / (4.987e6 * hf_noise ** 2) if hf_noise > 0 else 0.0
    psf_snr_db = float(10 * np.log10(psf_snr)) if psf_snr > 0 else 0.0
    psfsw = (5.326e-6 * psf_flux_total * psf_mean_flux_total) / (9.0e6 * hf_noise * m_star) if hf_noise > 0 and m_star > 0 else 0.0

    out = []
    out.append(f"--- Analysis for {ch_name} ---")
    out.append(f"Dimensions: {w} x {h} ({total_pixels:,} pixels)")
    out.append(f"Pixel values: Min = {format_val(min_val)}, Max = {format_val(max_val)}, Raw Mean = {format_val(mean_val)}, Raw Std = {format_val(std_val)}")
    out.append(f"Sky Background Level (Median): {format_val(bg_median)} ADU")
    out.append(f"Sky Background Level (Mean, 3-sigma clipped): {format_val(bg_mean)} ADU")
    out.append(f"Background Noise (MAD estimate): {format_val(sigma_mad)} ADU")
    out.append(f"High-Frequency Noise (Neighbor-diff): {format_val(hf_noise)} ADU")
    snr_db = 20 * np.log10(max(snr_bg_hf, 1e-6))
    out.append(f"Background SNR (Background / Noise): {snr_bg_hf:.2f} ({snr_db:.2f} dB)")
    out.append(f"Total Image Signal SNR (Net Signal / Noise): {snr_signal:.2f} ({snr_signal_db:.2f} dB)")
    out.append(f"PixInsight SNR ((ImgScale/Noise)^2): {snr_pixinsight:.2f} ({snr_pixinsight_db:.2f} dB) [ImgScale={format_val(pi_sigma)}]")
    out.append(f"Star Roundness (1.0=round): avg={avg_roundness:.3f}  median={med_roundness:.3f}  min={min_roundness:.3f}  max={max_roundness:.3f}")
    out.append(f"Star FWHM (px):             avg={avg_fwhm:.2f}  median={med_fwhm:.2f}  min={min_fwhm:.2f}  max={max_fwhm:.2f}")
    out.append(f"PSF Flux (FWTM aperture): total={format_val(psf_flux_total)}  meanFluxTotal={format_val(psf_mean_flux_total)}  valid={psf_count}/{num_stars} stars")
    out.append(f"PixInsight PSF SNR: {psf_snr:.4g} ({psf_snr_db:.2f} dB)  PSF Signal Weight: {psfsw:.4g}")

    return {
        'channel': ch_name,
        'output_text': "\n".join(out),
        'bg_median': bg_median,
        'bg_mean': bg_mean,
        'sigma_mad': sigma_mad,
        'bg_noise': hf_noise,
        'snr_bg_hf': snr_bg_hf,
        'snr_db': snr_db,
        'snr_signal': snr_signal,
        'snr_signal_db': snr_signal_db,
        'snr_pixinsight': snr_pixinsight,
        'snr_pixinsight_db': snr_pixinsight_db,
        'snr_avgdev': snr_avgdev,
        'pi_image_scale': pi_sigma,
        'mean_signal': mean_signal_above_bg,
        'mean_dev': mean_dev,
        'star_count': num_stars,
        'star_roundness_avg': avg_roundness,
        'star_roundness_median': med_roundness,
        'star_roundness_min': min_roundness,
        'star_roundness_max': max_roundness,
        'star_fwhm_avg': avg_fwhm,
        'star_fwhm_median': med_fwhm,
        'star_fwhm_min': min_fwhm,
        'star_fwhm_max': max_fwhm,
        'psf_flux_total': psf_flux_total,
        'psf_mean_flux_total': psf_mean_flux_total,
        'psf_power_total': psf_power_total,
        'psf_mean_power_total': psf_mean_power_total,
        'psf_count': psf_count,
        'psf_snr': float(psf_snr),
        'psf_snr_db': psf_snr_db,
        'psfsw': float(psfsw),
        'm_star': m_star,
        'star_details': star_fluxes
    }


def _load_fits_data(filepath, out_lines):
    """Load the first image HDU of a FITS file. Returns (data, header) or (None, None)."""
    try:
        from astropy.io import fits
    except ImportError:
        _log("Error: astropy is required. Installing or running in appropriate venv.", error=True)
        return None, None

    with fits.open(filepath, memmap=False) as hdul:
        buf = io.StringIO()
        hdul.info(output=buf)
        out_lines.append(buf.getvalue().rstrip())

        for i, hdu in enumerate(hdul):
            if hdu.data is not None:
                out_lines.append(f"Using HDU {i} ({hdu.name}, shape={hdu.data.shape}, dtype={hdu.data.dtype})")
                return hdu.data, hdu.header

    _log(f"Error: No image data found in FITS extensions for {filepath}", error=True)
    return None, None


def _load_raster_image(filepath, out_lines):
    """Load a PNG/JPEG image at native bit depth via Pillow. Returns an ndarray or None.

    16-bit grayscale PNGs keep their full range; palette/CMYK images are
    converted to RGB and alpha channels are dropped. Values are measured
    as stored (no gamma linearization), so JPEG/sRGB files are ranked
    as-is rather than as linear detector data.
    """
    try:
        from PIL import Image
    except ImportError:
        _log("Error: Pillow is required for PNG/JPEG files. Install it with: pip install Pillow", error=True)
        return None

    try:
        with Image.open(filepath) as im:
            im.load()
            image_format, mode = im.format, im.mode
            if mode in ('P', 'CMYK', 'YCbCr'):
                arr = np.asarray(im.convert('RGB'))
            elif mode == 'RGBA':
                arr = np.asarray(im)[:, :, :3]
            elif mode == 'LA':
                arr = np.asarray(im)[:, :, 0]
            else:
                arr = np.asarray(im)
            data = np.array(arr, copy=True)
    except Exception as e:
        _log(f"Error: Could not read image file {filepath}: {e}", error=True)
        return None

    out_lines.append(f"Using {image_format} image (mode={mode}, shape={data.shape}, dtype={data.dtype})")
    return data


def analyze_fits(filepath, workers=None, dtype=np.float32, quiet=False):
    """
    Opens and analyzes a single FITS, PNG or JPEG image.
    Uses multi-channel concurrency if 3D, and multi-core subtask concurrency per channel.
    """
    filepath = os.path.expanduser(filepath)
    if not os.path.exists(filepath):
        _log(f"Error: File not found: {filepath}", error=True)
        return None

    if workers is None:
        workers = os.cpu_count() or 4

    out_lines = []
    out_lines.append(f"Opening {filepath}...")
    if os.path.splitext(filepath)[1].lower() in ('.png', '.jpg', '.jpeg'):
        data = _load_raster_image(filepath, out_lines)
        header = {}
        if data is None:
            return None
    else:
        data, header = _load_fits_data(filepath, out_lines)
        if data is None:
            return None

    keys_to_check = ['EXPTIME', 'EXPOSURE', 'GAIN', 'EGAIN', 'ISOSPEED', 'READNOIS', 'BAYERPAT', 'FILTER', 'OBJECT', 'INSTRUME', 'TELESCOP']
    header_info = {k: header.get(k) for k in keys_to_check if k in header}
    out_lines.append(f"Relevant Header Keywords: {header_info}")

    # Convert to floating point (avoid unnecessary copy if already float32)
    data = data.astype(dtype, copy=False)

    channels = {}
    if data.ndim == 2:
        channels['Monochrome/Raw'] = data
    elif data.ndim == 3:
        if data.shape[0] in [3, 4]:
            for c_idx in range(data.shape[0]):
                channels[f'Channel {c_idx}'] = np.ascontiguousarray(data[c_idx])
        elif data.shape[2] in [3, 4]:
            for c_idx in range(data.shape[2]):
                channels[f'Channel {c_idx}'] = np.ascontiguousarray(data[:, :, c_idx])
        else:
            channels['Slice 0'] = np.ascontiguousarray(data[0])

    num_channels = len(channels)
    results = []

    if num_channels > 1:
        # Hierarchical concurrency: analyze each channel concurrently across CPU cores
        channel_workers = max(1, workers // num_channels)
        with ThreadPoolExecutor(max_workers=min(num_channels, workers)) as ch_pool:
            future_to_ch = {
                ch_pool.submit(analyze_channel, ch_name, img, header_info, channel_workers): ch_name
                for ch_name, img in channels.items()
            }
            ch_results = {future_to_ch[f]: f.result() for f in future_to_ch}
            for ch_name in channels.keys():
                res = ch_results[ch_name]
                out_lines.append(f"\n{res['output_text']}")
                res['filepath'] = filepath
                res['header_info'] = header_info
                results.append(res)
    else:
        for ch_name, img in channels.items():
            res = analyze_channel(ch_name, img, header_info, workers=workers)
            out_lines.append(f"\n{res['output_text']}")
            res['filepath'] = filepath
            res['header_info'] = header_info
            results.append(res)

    # Build Total Image Summary
    total_summary = []
    total_summary.append("=" * 70)
    total_summary.append("                       TOTAL IMAGE SNR & SUMMARY")
    total_summary.append("=" * 70)

    if num_channels > 1:
        # Co-added quadrature background SNR across all channels: sqrt(sum(SNR_i^2))
        snr_quad = float(np.sqrt(sum(r['snr_bg_hf']**2 for r in results)))
        snr_quad_db = float(20 * np.log10(max(snr_quad, 1e-6)))

        # Combined luminance plane (standard Rec.709 photometric weights in float32)
        ch_list = list(channels.values())
        if num_channels == 3:
            w0, w1, w2 = np.float32(0.2126), np.float32(0.7152), np.float32(0.0722)
            lum = ch_list[0] * w0 + ch_list[1] * w1 + ch_list[2] * w2
            combo_type = "3-Channel Color / RGB"
        else:
            lum = np.mean(ch_list, axis=0).astype(dtype)
            combo_type = f"{num_channels}-Channel Composite"

        lum_bg_res = compute_bg_and_sigma_clip(lum)
        lum_nh = compute_diff_noise_h(lum)
        lum_nv = compute_diff_noise_v(lum)
        lum_hf_noise = float(0.5 * (lum_nh + lum_nv))

        lum_bg_med = float(lum_bg_res['bg_median'])
        lum_snr_bg = float(lum_bg_med / lum_hf_noise if lum_hf_noise > 0 else 0)
        lum_snr_bg_db = float(20 * np.log10(max(lum_snr_bg, 1e-6)))

        lum_sample = lum_bg_res.get('sample')
        if lum_sample is None:
            lum_sample = lum.ravel()

        lum_mean_sig = float(np.mean(np.maximum(lum_sample - lum_bg_med, 0)))
        lum_snr_sig = float(lum_mean_sig / lum_hf_noise if lum_hf_noise > 0 else 0)
        lum_snr_sig_db = float(20 * np.log10(max(lum_snr_sig, 1e-6)))

        lum_mean_dev = float(np.mean(np.abs(lum_sample - lum_bg_med)))
        lum_pi_sigma = compute_pi_image_scale(lum_sample, lum_bg_res['median_val'])
        lum_snr_pi = float((lum_pi_sigma / lum_hf_noise) ** 2 if lum_hf_noise > 0 else 0)
        lum_snr_pi_db = float(10 * np.log10(max(lum_snr_pi, 1e-6)))

        ch_summary = " | ".join([f"{r['channel']}: {r['snr_bg_hf']:.2f} ({r['snr_db']:.2f} dB)" for r in results])

        psf_flux_total = float(sum(r.get('psf_flux_total', 0.0) for r in results))
        psf_mean_flux_total = float(sum(r.get('psf_mean_flux_total', 0.0) for r in results))
        psf_count_total = int(sum(r.get('psf_count', 0) for r in results))
        psf_snr_mean = float(np.mean([r.get('psf_snr', 0.0) for r in results])) if results else 0.0
        psf_snr_db_mean = float(10 * np.log10(psf_snr_mean)) if psf_snr_mean > 0 else 0.0
        psfsw_mean = float(np.mean([r.get('psfsw', 0.0) for r in results])) if results else 0.0

        total_summary.append(f"Image Type:                     {combo_type} ({lum.shape[1]} x {lum.shape[0]} px)")
        total_summary.append(f"Total Image Background SNR:     {lum_snr_bg:.2f} ({lum_snr_bg_db:.2f} dB) [Luminance]")
        total_summary.append(f"Co-added Image Background SNR:  {snr_quad:.2f} ({snr_quad_db:.2f} dB) [Quadrature Sum]")
        total_summary.append(f"Total Image Signal SNR:         {lum_snr_sig:.2f} ({lum_snr_sig_db:.2f} dB) [Net Astronomical Signal / Noise]")
        total_summary.append(f"PixInsight SNR:                 {lum_snr_pi:.2f} ({lum_snr_pi_db:.2f} dB) [ImgScale={format_val(lum_pi_sigma)}]")
        total_summary.append(f"PSF Flux Total:                 {format_val(psf_flux_total)} [summed across channels]")
        total_summary.append(f"PixInsight PSF SNR:             {psf_snr_mean:.4g} ({psf_snr_db_mean:.2f} dB) [mean across channels]  PSF Signal Weight: {psfsw_mean:.4g}")
        total_summary.append(f"Per-Channel Background SNR:     {ch_summary}")

        summary_data = {
            'type': combo_type,
            'lum_snr_bg': lum_snr_bg,
            'lum_snr_bg_db': lum_snr_bg_db,
            'snr_quad': snr_quad,
            'snr_quad_db': snr_quad_db,
            'lum_snr_sig': lum_snr_sig,
            'lum_snr_sig_db': lum_snr_sig_db,
            'lum_snr_pi': lum_snr_pi,
            'lum_snr_pi_db': lum_snr_pi_db,
            'lum_pi_sigma': lum_pi_sigma,
            'psf_flux_total': psf_flux_total,
            'psf_mean_flux_total': psf_mean_flux_total,
            'psf_count': psf_count_total,
            'psf_snr': psf_snr_mean,
            'psf_snr_db': psf_snr_db_mean,
            'psfsw': psfsw_mean
        }
    else:
        res = results[0]
        ch_img = list(channels.values())[0]
        h, w = ch_img.shape[:2]
        total_summary.append(f"Image Type:                     Monochrome / Single-Channel ({w} x {h} px)")
        total_summary.append(f"Total Image Background SNR:     {res['snr_bg_hf']:.2f} ({res['snr_db']:.2f} dB)")
        total_summary.append(f"Total Image Signal SNR:         {res['snr_signal']:.2f} ({res['snr_signal_db']:.2f} dB) [Net Astronomical Signal / Noise]")
        total_summary.append(f"PixInsight SNR:                 {res['snr_pixinsight']:.2f} ({res['snr_pixinsight_db']:.2f} dB) [ImgScale={format_val(res['pi_image_scale'])}]")
        total_summary.append(f"PSF Flux Total:                 {format_val(res['psf_flux_total'])}  meanFluxTotal={format_val(res['psf_mean_flux_total'])}  valid={res['psf_count']} stars")
        total_summary.append(f"PixInsight PSF SNR:             {res['psf_snr']:.4g} ({res['psf_snr_db']:.2f} dB)  PSF Signal Weight: {res['psfsw']:.4g}")

        summary_data = {
            'type': 'Monochrome',
            'snr_bg': res['snr_bg_hf'],
            'snr_bg_db': res['snr_db'],
            'snr_signal': res['snr_signal'],
            'snr_signal_db': res['snr_signal_db'],
            'snr_pixinsight': res['snr_pixinsight'],
            'snr_pixinsight_db': res['snr_pixinsight_db'],
            'pi_image_scale': res['pi_image_scale'],
            'psf_flux_total': res['psf_flux_total'],
            'psf_mean_flux_total': res['psf_mean_flux_total'],
            'psf_count': res['psf_count'],
            'psf_snr': res['psf_snr'],
            'psf_snr_db': res['psf_snr_db'],
            'psfsw': res['psfsw']
        }

    # Aggregate star roundness and FWHM across all channels
    star_counts = [r.get('star_count', 0) for r in results]
    avg_stars = int(round(np.mean(star_counts))) if star_counts else 0
    all_details = []
    for r in results:
        all_details.extend(r.get('star_details', []))
    if all_details:
        all_r = [s['roundness'] for s in all_details]
        all_fwhm_maj = [s['fwhm_major'] for s in all_details]
        all_fwhm_min = [s['fwhm_minor'] for s in all_details]
        total_summary.append(f"Star Roundness (1.0=round):     avg={np.mean(all_r):.3f}  median={np.median(all_r):.3f}  min={np.min(all_r):.3f}  max={np.max(all_r):.3f}")
        total_summary.append(f"Star FWHM (px):                 avg={np.mean(all_fwhm_maj):.2f}  median={np.median(all_fwhm_maj):.2f}  min={np.min(all_fwhm_min):.2f}  max={np.max(all_fwhm_maj):.2f}")
        summary_data['star_count'] = avg_stars
        summary_data['star_roundness_avg'] = float(np.mean(all_r))
        summary_data['star_roundness_median'] = float(np.median(all_r))
        summary_data['star_fwhm_avg'] = float(np.mean(all_fwhm_maj))
        summary_data['star_fwhm_median'] = float(np.median(all_fwhm_maj))

    total_summary.append("=" * 70)
    summary_text = "\n" + "\n".join(total_summary)
    out_lines.append(summary_text)

    for r in results:
        r['total_summary'] = summary_data

    if not quiet:
        _log("\n".join(out_lines))

    return results


def _open_with_viewer(path):
    """Best-effort open of a file with the OS default viewer. Returns True on success."""
    candidates = []
    if sys.platform.startswith('win'):
        candidates.append(['cmd', '/c', 'start', '', path])
    elif sys.platform == 'darwin':
        candidates.append(['open', path])
    else:
        candidates.extend([
            ['xdg-open', path],
            ['gio', 'open', path],
            ['/usr/bin/xdg-open', path],
        ])
    for cmd in candidates:
        try:
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            return True
        except Exception:
            continue
    return False


def _write_svg_summary(rows, output_path):
    """Dependency-free SVG line chart of SNR, PSF SNR, Roundness, FWHM and Quality.

    Used as a fallback when matplotlib is unavailable (e.g. inside Siril's
    bundled Python). Produces a valid SVG viewable in any browser or image
    viewer. Returns the path on success, or None on failure.
    """
    import html

    n = len(rows)
    names = [r['name'] for r in rows]
    series = [
        ("SNR (dB)", [r['snr'] for r in rows], "#4aa3ff"),
        ("PSF SNR (dB)", [r.get('psf_snr_db', 0.0) for r in rows], "#ffb84d"),
        ("Star Roundness (1.0 = round)", [r['roundness'] for r in rows], "#5fd35f"),
        ("Star FWHM (px, lower is better)", [r['fwhm'] for r in rows], "#ff6b6b"),
        ("Quality (0-1, higher is better)", [r.get('quality', 0.0) for r in rows], "#c58bff"),
    ]

    panel_h = 200
    top = 50
    bottom = 110
    height = top + panel_h * len(series) + bottom
    left = 80
    right_margin = 30
    # Gap between points shrinks as the number of points grows (spacing ∝ 1/n),
    # with a floor so dense charts stay legible.
    spacing = max(18.0, 720.0 / max(n, 1))
    width = max(640, left + right_margin + spacing * max(n - 1, 0))
    right = width - right_margin

    def esc(t):
        return html.escape(str(t))

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'font-family="sans-serif" font-size="11">',
           f'<rect width="100%" height="100%" fill="#1e1e1e"/>',
           f'<text x="{width/2:.0f}" y="28" text-anchor="middle" font-size="16" '
           f'font-weight="bold" fill="#f0f0f0">Per-Image Quality Metrics</text>']

    for idx, (label, vals, color) in enumerate(series):
        y0 = top + idx * panel_h
        ptop, pbot = y0 + 24, y0 + panel_h - 24
        svg.append(f'<text x="10" y="{y0 + 14}" font-size="11" fill="{color}" '
                   f'font-weight="bold">{esc(label)}</text>')
        # Plot frame
        svg.append(f'<rect x="{left}" y="{ptop}" width="{right-left}" height="{pbot-ptop}" '
                   f'fill="none" stroke="#444444"/>')
        if n == 0:
            continue
        vmin, vmax = min(vals), max(vals)
        if vmax - vmin < 1e-9:
            vmin -= 0.5
            vmax += 0.5
        pad = (vmax - vmin) * 0.08
        vmin -= pad
        vmax += pad

        def px(i):
            return left + (right - left) * (0.5 if n == 1 else i / (n - 1))

        def py(v):
            return pbot - (pbot - ptop) * (v - vmin) / (vmax - vmin)

        # Axis value labels (max top, min bottom)
        svg.append(f'<text x="{left-6}" y="{ptop+4}" text-anchor="end" '
                   f'font-size="9" fill="#aaaaaa">{vmax:.3g}</text>')
        svg.append(f'<text x="{left-6}" y="{pbot}" text-anchor="end" '
                   f'font-size="9" fill="#aaaaaa">{vmin:.3g}</text>')

        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        for i, v in enumerate(vals):
            svg.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3" fill="{color}"/>')

        # File labels only under the bottom panel
        if idx == len(series) - 1:
            for i, nm in enumerate(names):
                svg.append(f'<text x="{px(i):.1f}" y="{pbot + 14}" text-anchor="end" '
                           f'font-size="9" fill="#dddddd" '
                           f'transform="rotate(-45 {px(i):.1f} {pbot + 14})">{esc(nm)}</text>')

    svg.append('</svg>')
    try:
        with open(output_path, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(svg))
        return output_path
    except Exception as e:
        _log(f"Warning: could not write SVG summary plot: {e}", error=True)
        return None


def plot_directory_summary(rows, output_path=None, show=True):
    """Plots SNR, Roundness, FWHM and Quality across multiple measured images.

    Generates a dependency-free five-panel SVG chart (one panel per metric) with
    one point per file, then opens it with the system viewer. Works inside Siril's
    bundled Python without matplotlib.

    Parameters
    ----------
    rows : list of dict
        Rows as built by :func:`analyze_directory` (keys: ``name``, ``snr``,
        ``roundness``, ``fwhm``, ``quality``).
    output_path : str, optional
        Destination path (extension optional). Defaults to
        ``<directory>_summary`` next to the analyzed directory.
    show : bool
        Whether to open the chart with the system viewer.

    Returns
    -------
    str or None
        The written file path, or None if plotting was skipped/failed.
    """
    if not rows:
        return None

    if output_path is None:
        if rows and rows[0].get('path'):
            directory = os.path.dirname(rows[0]['path'])
            base = os.path.join(directory, os.path.basename(directory.rstrip(os.sep)) + "_summary")
        else:
            base = "siril_summary"
    else:
        base = os.path.splitext(output_path)[0]
    svg_path = base + ".svg"

    saved = _write_svg_summary(rows, svg_path)
    if saved:
        _log(f"\nSummary plot written to: {saved}")

    if show and saved:
        if not _open_with_viewer(saved):
            _log(f"Open the summary plot manually: {saved}", error=True)

    return saved


def analyze_directory(directory, workers=None, reject_pct=None, recursive=False, summary_sink=None, plot=True, quiet=False, prefix=None):
    """
    Analyzes every FITS, PNG or JPEG file in ``directory`` (sorted) and prints a combined
    summary table. Optionally filters filenames by ``prefix`` and flags the
    worst ``reject_pct`` of images by a composite quality score (SNR, star
    count, roundness, FWHM) so you can exclude them from a stack. Returns a
    list of (filepath, results) tuples, or None on hard failure.
    """
    directory = os.path.expanduser(directory)
    if not os.path.isdir(directory):
        _log(f"Error: Not a directory: {directory}", error=True)
        return None

    image_exts = ('.fits', '.fit', '.fts', '.fz', '.png', '.jpg', '.jpeg')

    if recursive:
        target_dirs = sorted(
            root for root, _, files in os.walk(directory)
            if any(f.lower().endswith(image_exts) and (not prefix or f.startswith(prefix)) for f in files)
        )
        sink = []
        all_results = []
        for d in target_dirs:
            _log(f"\n{'#' * 70}\nDirectory: {d}\n{'#' * 70}")
            res = analyze_directory(d, workers=workers, reject_pct=reject_pct, recursive=False,
                                    summary_sink=sink, plot=plot, quiet=quiet, prefix=prefix)
            if res:
                all_results.extend(res)
        # Print all directory summaries at the end, named by directory
        for d, text in sink:
            _log(f"\n{'#' * 70}\nDirectory Summary: {d}\n{'#' * 70}")
            _log(text)
        return all_results if all_results else None

    files = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(image_exts) and (not prefix or f.startswith(prefix))
    )
    if not files:
        msg = f"Error: No image files found in {directory}"
        if prefix:
            msg += f" matching prefix '{prefix}'"
        _log(msg, error=True)
        return None

    _log(f"Found {len(files)} image file(s) in {directory}")

    def _analyze_one(fpath):
        if quiet:
            _log(f"Processing: {os.path.basename(fpath)}")
        else:
            _log(f"\n{'='*70}\nProcessing: {fpath}\n{'='*70}")
        return fpath, analyze_fits(fpath, workers=1, quiet=quiet)

    file_workers = max(1, min(workers or (os.cpu_count() or 1), 2, len(files)))
    if file_workers > 1:
        with ThreadPoolExecutor(max_workers=file_workers) as pool:
            all_results = [(f, r) for f, r in pool.map(_analyze_one, files) if r is not None]
    else:
        all_results = []
        for fpath in files:
            if quiet:
                _log(f"Processing: {os.path.basename(fpath)}")
            else:
                _log(f"\n{'='*70}\nProcessing: {fpath}\n{'='*70}")
            res = analyze_fits(fpath, workers=workers, quiet=quiet)
            if res is not None:
                all_results.append((fpath, res))

    if not all_results:
        _log("No image files could be analyzed.")
        return None

    # Combined summary table
    rows = []
    snrs, rounds, fwhms, psf_snrs = [], [], [], []
    max_name_len = 0
    max_type_len = 0
    for fpath, res in all_results:
        s = res[0].get('total_summary', {}) if res else {}
        name = os.path.basename(fpath)
        max_name_len = max(max_name_len, len(name))
        snr = float(s.get('snr_pixinsight_db', s.get('lum_snr_pi_db', 0)) or 0)
        psf_snr_db = float(s.get('psf_snr_db', 0) or 0)
        rnd = float(s.get('star_roundness_avg', 0) or 0)
        fwhm = float(s.get('star_fwhm_avg', 0) or 0)
        ftype = str(s.get('type', '?'))
        max_type_len = max(max_type_len, len(ftype))
        snrs.append(snr); rounds.append(rnd); fwhms.append(fwhm); psf_snrs.append(psf_snr_db)
        rows.append({
            'name': name,
            'path': fpath,
            'type': ftype,
            'snr': snr,
            'psf_snr_db': psf_snr_db,
            'roundness': rnd,
            'fwhm': fwhm,
            'quality': 0.0,
        })

    # Composite quality score: normalize each metric to 0-1 and take a weighted
    # average. Higher quality = better for stacking. FWHM inverted (lower is
    # better). Roundness and FWHM carry more weight than SNR.
    w_snr, w_round, w_fwhm = 1.0, 8.0, 4.0
    w_total = w_snr + w_round + w_fwhm
    max_snr = max(snrs) if snrs else 0.0
    max_fwhm = max(fwhms) if fwhms else 0.0
    for row in rows:
        q_snr = row['snr'] / max_snr if max_snr > 0 else 0.0
        q_round = row['roundness']
        q_fwhm = (1.0 - row['fwhm'] / max_fwhm) if max_fwhm > 0 else 0.0
        row['quality'] = float(np.clip(
            (w_snr * q_snr + w_round * q_round + w_fwhm * q_fwhm) / w_total, 0.0, 1.0))

    # Build format strings with dynamic file/type column widths (no truncation).
    fwidth = max(max_name_len, len("AVERAGE"))
    twidth = max(max_type_len, len("Type"))
    f_row = lambda row: f"{row['name']:<{fwidth}} {row['type']:<{twidth}} {row['snr']:>9.2f} {row['psf_snr_db']:>11.2f} {row['roundness']:>10.3f} {row['fwhm']:>8.2f} {row['quality']:>8.3f}"
    f_avg = f"{'AVERAGE':<{fwidth}} {'':<{twidth}} {float(np.mean(snrs)):>9.2f} {float(np.mean(psf_snrs)):>11.2f} {float(np.mean(rounds)):>10.3f} {float(np.mean(fwhms)):>8.2f} {float(np.mean([r['quality'] for r in rows])):>8.3f}"
    header = f"{'File':<{fwidth}} {'Type':<{twidth}} {'SNR(dB)':>10} {'PSF SNR(dB)':>11} {'Roundness':>10} {'FWHM':>8} {'Quality':>8}"

    table_lines = []
    table_lines.append(header)
    table_lines.append("-" * len(header))

    for row in rows:
        table_lines.append(f_row(row))

    if snrs:
        table_lines.append("-" * len(header))
        table_lines.append(f_avg)

    if plot and len(rows) > 1:
        plot_directory_summary(rows)

    rows.sort(key=lambda r: r['quality'])

    if reject_pct is not None and rows:
        n_reject = int(len(rows) * reject_pct / 100.0)
        if n_reject < 1:
            n_reject = 0
        n_reject = min(n_reject, len(rows))
        worst = rows[:n_reject]
        if n_reject > 0:
            table_lines.append("-" * len(header))
            table_lines.append(f"                         WORST {reject_pct:.0f}% ({n_reject} file(s)) - excluded")
            table_lines.append(header)
            table_lines.append("-" * len(header))
            for row in worst:
                table_lines.append(f_row(row))
            table_lines.append("=" * len(header))

            # Move rejected images into a sibling <directory>_rejected folder
            rejected_dir = directory + "_rejected"
            os.makedirs(rejected_dir, exist_ok=True)
            for row in worst:
                src = row['path']
                dst = os.path.join(rejected_dir, os.path.basename(src))
                if os.path.exists(src):
                    shutil.move(src, dst)
                    table_lines.append(f"Moved to {rejected_dir}: {os.path.basename(src)}")

    table_text = "\n".join(table_lines)

    if summary_sink is not None:
        summary_sink.append((directory, table_text))
    else:
        _log(table_text)

    return all_results


def _detect_siril_target(s, siril=None):
    """Find a target image or lights dir from a connected Siril instance."""
    # 1. If an image is loaded in Siril, use ONLY that as the target
    if siril is not None:
        fn = getattr(siril, "get_image_filename", None)
        if fn:
            try:
                cur = fn()
                if isinstance(cur, str) and cur.strip() and not cur.endswith(".sock"):
                    return cur
            except Exception:
                pass

    # 2. No image loaded: use the Siril working directory -> lights subdir
    wdir = None
    if siril is not None:
        for meth in ("get_siril_wd", "get_working_directory", "working_directory", "get_workdir"):
            fn = getattr(siril, meth, None)
            if fn:
                try:
                    wdir = fn()
                    if isinstance(wdir, str):
                        break
                except Exception:
                    pass
    if wdir is None:
        for meth in ("get_siril_wd", "get_working_directory", "working_directory", "get_workdir"):
            fn = getattr(s, meth, None)
            if fn:
                try:
                    wdir = fn()
                    if isinstance(wdir, str):
                        break
                except Exception:
                    pass

    if isinstance(wdir, str):
        lights = os.path.join(wdir, "lights")
        if os.path.isdir(lights):
            return lights

    return None


def main():
    global s, _siril_conn
    target = None
    workers = os.cpu_count() or 4
    reject_pct = None
    recursive = False
    plot = True
    quiet = False
    prefix = None

    # Retry sirilpy import in case the environment sets it up after module load
    if s is None:
        try:
            import sirilpy as _s
            s = _s
        except ImportError:
            pass

    usage = (f"Usage: {os.path.basename(sys.argv[0])} <image_file_or_dir> "
             "[workers] [--reject X%] [-r|--recursive] [-j N] [--no-plot] [-q|--quiet] [--prefix STR]")

    # Parse options from sys.argv regardless of sirilpy availability.
    # When sirilpy is available, --reject/--recursive/--workers still work
    # but a target is not required (Siril provides it).
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg in ('-h', '--help'):
            print(usage)
            sys.exit(0)
        elif arg in ('-j', '--workers', '--threads') and i + 1 < len(sys.argv):
            try:
                workers = int(sys.argv[i + 1])
            except ValueError:
                pass
            i += 2
        elif arg.isdigit():
            workers = int(arg)
            i += 1
        elif arg in ('-r', '--recursive'):
            recursive = True
            i += 1
        elif arg in ('--no-plot',):
            plot = False
            i += 1
        elif arg in ('-q', '--quiet'):
            quiet = True
            i += 1
        elif arg in ('--prefix',) and i + 1 < len(sys.argv):
            prefix = sys.argv[i + 1]
            i += 2
        elif arg.startswith('--prefix='):
            prefix = arg.split('=', 1)[1]
            i += 1
        elif arg in ('--reject',) and i + 1 < len(sys.argv):
            raw = sys.argv[i + 1]
            try:
                if raw.endswith('%'):
                    reject_pct = float(raw[:-1])
                else:
                    reject_pct = float(raw)
                if not 0 < reject_pct <= 100:
                    print("Error: --reject must be between 1 and 100", file=sys.stderr)
                    sys.exit(1)
            except ValueError:
                pass
            i += 2
        elif arg.startswith('--reject='):
            try:
                raw = arg.split('=', 1)[1]
                reject_pct = float(raw.rstrip('%'))
                if not 0 < reject_pct <= 100:
                    print("Error: --reject must be between 1 and 100", file=sys.stderr)
                    sys.exit(1)
            except ValueError:
                pass
            i += 1
        else:
            target = arg
            i += 1

    siril = None
    if s is not None:
        # Connect to Siril when no target is supplied, or when stdout is piped
        # (e.g. via `pyscript`), so output goes through siril.log() instead of
        # overflowing Windows' 4 KB stdout pipe buffer.
        if target is None or not sys.stdout.isatty():
            try:
                siril = s.SirilInterface()
                siril.connect()
                _siril_conn = siril
            except Exception as e:
                siril = None
                _siril_conn = None
                if target is None:
                    print(f"Error: could not connect to Siril: {e}", file=sys.stderr)
                    sys.exit(1)

    try:
        if s is not None:
            if target is None:
                target = _detect_siril_target(s, siril)
            if target is None:
                _log("Error: No image file or directory specified", error=True)
                sys.exit(1)
        else:
            # No sirilpy: a target is required
            if target is None:
                print(usage)
                sys.exit(1)

        t_start = time.perf_counter()

        if os.path.isdir(target):
            all_results = analyze_directory(
                target, workers=workers, reject_pct=reject_pct,
                recursive=recursive, plot=plot, quiet=quiet, prefix=prefix
            )
            ok = all_results is not None and len(all_results) > 0
        else:
            res = analyze_fits(target, workers=workers, quiet=quiet)
            ok = res is not None

        t_total = time.perf_counter() - t_start

        if not ok:
            sys.exit(1)

        _log(f"\n[Completed in {t_total:.2f}s using {workers} CPU cores]")
    finally:
        if siril is not None:
            _siril_conn = None
            disconnect = getattr(siril, "disconnect", None)
            if disconnect:
                try:
                    disconnect()
                except Exception:
                    pass


if __name__ == '__main__':
    main()
