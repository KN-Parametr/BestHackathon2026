"""Etap 1 detektora świateł: analiza fotometryczna (nasycenie S, jasność V i kolor H w HSV).

Wycina ROI pojazdu do kanonicznej siatki 128x96 (zachowuje ostre, małe diody LED bez rozmywania),
wyodrębnia jasne, silnie nasycone emitery LED (niebieskie/czerwone + kompaktowe białe jądro
w kolorowej aureoli), odrzucając pomarańczowe kierunkowskazy/pasy, lakier karoserii i światła tylne.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class PhotometryConfig:
    """Parametry progów HSV dla aktywnych emiterów LED, aureoli i filtracji lakieru."""

    roi_width: int = 128
    roi_height: int = 96
    pad_top_ratio: float = 0.08

    # OpenCV HSV: H in [0, 179], S in [0, 255], V in [0, 255]
    # Wysokie progi V i S odróżniają aktywną diodę LED od lakieru, naklejek i odbić nieba na szybach
    blue_h_min: int = 98
    blue_h_max: int = 135
    blue_s_min: int = 135
    blue_v_min: int = 232

    # Czerwony (H<=5 lub H>=166) wyklucza pomarańczowo-żółte kierunkowskazy i pomarańczowe pasy/szyldy
    red_h_low_max: int = 5
    red_h_high_min: int = 166
    red_s_min: int = 160
    red_v_min: int = 230

    # Prześwietlone białe jądro silnej diody LED w dzień: musi być KOMPAKTOWE (odrzuca białą karoserię!)
    # i przylegać bezpośrednio do kolorowej aureoli (V >= halo_v_min)
    white_v_min: int = 248
    white_s_max: int = 42
    halo_v_min: int = 220
    halo_kernel_size: int = 5
    compact_white_kernel: int = 11

    # Anti-paint: jeśli maska koloru pokrywa > max_paint_fraction ROI (np. niebieski/czerwony samochód),
    # zostawiamy wyłącznie ekstremalnie jasne punkty emisyjne (V >= emitter_v_override)
    max_paint_fraction: float = 0.10
    emitter_v_override: int = 245

    # Liczba najsilniejszych pikseli uśrednianych w siatce 128x96 (tłumi pojedyncze odblaski/szum)
    top_k_pixels: int = 16


@dataclass(frozen=True)
class PhotometrySample:
    """Wynik analizy fotometrycznej pojedynczego wycinka pojazdu w jednej klatce."""

    blue_energy: float
    red_energy: float
    total_energy: float
    # 4 strefy: (Global, Dach-Lewy, Dach-Prawy, Grill-Środek) -> (blue, red, total)
    zone_energies: tuple[tuple[float, float, float], ...]
    combined_map_small: np.ndarray  # float32 [24, 32] do szybkiej lokalizacji lightbar_box_2d
    blue_pixel_count: int
    red_pixel_count: int


_WEIGHT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_channel_weights(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Wagi przestrzenne (blue_w, red_w): dach 1.25x, koła 0.15x, brzegi 0.50x + tłumienie narożnych tylnych lamp dla Red."""
    key = (height, width)
    cached = _WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    blue_w = np.ones((height, width), dtype=np.float32)
    roof_end = int(round(height * 0.42))
    lower_start = int(round(height * 0.76))
    side_margin = max(1, int(round(width * 0.06)))
    blue_w[:roof_end, :] = 1.25
    blue_w[lower_start:, :] = 0.15
    blue_w[:, :side_margin] *= 0.50
    blue_w[:, width - side_margin :] *= 0.50

    # Dla kanału czerwonego dodatkowo tłumimy dolno-boczne narożniki (typowe tylne światła aut cywilnych z boku),
    # zachowując 100% wagi na dachu (belka) i centralnym grillu (wozy strażackie / radiowozy).
    red_w = blue_w.copy()
    tl_x = max(1, int(round(width * 0.18)))
    red_w[roof_end:, :tl_x] *= 0.35
    red_w[roof_end:, width - tl_x :] *= 0.35

    _WEIGHT_CACHE[key] = (blue_w, red_w)
    return blue_w, red_w


def padded_roi_bounds(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    pad_top_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    """Rozszerza box pojazdu lekko w górę (na kogut dachowy) i przycina do granic klatki."""
    x1, y1, x2, y2 = box
    box_h = max(1, y2 - y1)
    pad_top = int(round(box_h * pad_top_ratio))

    px1 = max(0, min(frame_width - 1, int(x1)))
    py1 = max(0, min(frame_height - 1, int(y1 - pad_top)))
    px2 = max(px1 + 1, min(frame_width, int(x2)))
    py2 = max(py1 + 1, min(frame_height, int(y2)))
    return px1, py1, px2, py2


def extract_canonical_roi(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    cfg: PhotometryConfig = PhotometryConfig(),
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Wycina pojazd (z marginesem górnym) i skaluje do kanonicznej siatki (roi_width x roi_height)."""
    frame_h, frame_w = frame_bgr.shape[:2]
    px1, py1, px2, py2 = padded_roi_bounds(box, frame_w, frame_h, cfg.pad_top_ratio)
    crop = frame_bgr[py1:py2, px1:px2]
    if crop.ndim == 3 and crop.shape[2] == 4:
        crop = crop[:, :, :3]
    resized = cv2.resize(crop, (cfg.roi_width, cfg.roi_height), interpolation=cv2.INTER_LINEAR)
    return resized, (px1, py1, px2, py2)


def _top_k_mean(arr: np.ndarray, k: int) -> float:
    flat = arr.ravel()
    if flat.size == 0:
        return 0.0
    k_eff = min(k, flat.size)
    if k_eff == flat.size:
        return float(flat.mean())
    top_vals = np.partition(flat, flat.size - k_eff)[-k_eff:]
    return float(top_vals.mean())


def analyze_roi_photometry(
    roi_bgr: np.ndarray,
    cfg: PhotometryConfig = PhotometryConfig(),
) -> PhotometrySample:
    """Liczy mapy jasnych emiterów LED (Blue/Red + kompaktowe białe jądro) i energie 4 stref."""
    if roi_bgr.ndim == 3 and roi_bgr.shape[2] == 4:
        roi_bgr = roi_bgr[:, :, :3]

    h, w = roi_bgr.shape[:2]
    total_px = max(1, h * w)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # 1. Maski jasnych, silnie nasyconych emiterów LED (odrzucają lakier, niebo i pomarańcz)
    blue_mask = (
        (hue >= cfg.blue_h_min)
        & (hue <= cfg.blue_h_max)
        & (sat >= cfg.blue_s_min)
        & (val >= cfg.blue_v_min)
    )
    red_mask = (
        ((hue <= cfg.red_h_low_max) | (hue >= cfg.red_h_high_min))
        & (sat >= cfg.red_s_min)
        & (val >= cfg.red_v_min)
    )

    # Anti-paint: jeśli dany kolor pokrywa duży obszar auta (karoseria), zostaw tylko ostre błyski
    if (blue_mask.sum() / total_px) > cfg.max_paint_fraction:
        blue_mask = blue_mask & (val >= cfg.emitter_v_override)
    if (red_mask.sum() / total_px) > cfg.max_paint_fraction:
        red_mask = red_mask & (val >= cfg.emitter_v_override)

    # 2. Kompaktowe prześwietlone białe jądro LED w dzień (odrzuca wielkie białe panele karoserii)
    white_raw = ((val >= cfg.white_v_min) & (sat <= cfg.white_s_max)).astype(np.uint8)
    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.compact_white_kernel, cfg.compact_white_kernel)
    )
    large_white = cv2.morphologyEx(white_raw, cv2.MORPH_OPEN, open_k)
    compact_white = (white_raw > 0) & (large_white == 0)

    b_halo_src = (
        (hue >= cfg.blue_h_min)
        & (hue <= cfg.blue_h_max)
        & (sat >= max(95, cfg.blue_s_min - 25))
        & (val >= cfg.halo_v_min)
    )
    r_halo_src = (
        ((hue <= cfg.red_h_low_max) | (hue >= cfg.red_h_high_min))
        & (sat >= max(115, cfg.red_s_min - 25))
        & (val >= cfg.halo_v_min)
    )
    halo_k = np.ones((cfg.halo_kernel_size, cfg.halo_kernel_size), dtype=np.uint8)
    blue_halo = cv2.dilate(b_halo_src.astype(np.uint8), halo_k, iterations=1) > 0
    red_halo = cv2.dilate(r_halo_src.astype(np.uint8), halo_k, iterations=1) > 0

    blue_white = compact_white & blue_halo
    red_white = compact_white & red_halo

    # 3. Ciągłe mapy siły świecenia ważone jasnością (V^2 * sqrt(S)) oraz strefą pojazdu
    sat_f = sat.astype(np.float32) / 255.0
    val_f = val.astype(np.float32) / 255.0
    emitter_strength = (val_f * val_f) * np.sqrt(sat_f)
    blue_w, red_w = _get_channel_weights(h, w)

    blue_map = np.where(blue_mask, emitter_strength, 0.0).astype(np.float32)
    blue_map = np.maximum(blue_map, np.where(blue_white, val_f * 0.82, 0.0).astype(np.float32))
    blue_map *= blue_w

    red_map = np.where(red_mask, emitter_strength, 0.0).astype(np.float32)
    red_map = np.maximum(red_map, np.where(red_white, val_f * 0.82, 0.0).astype(np.float32))
    red_map *= red_w

    combined_map = np.maximum(blue_map, red_map)

    # 4 strefy: Global, Dach-Lewy, Dach-Prawy, Grill-Środek (zapobiegają znoszeniu lewo<->prawo
    # naprzemiennych lamp wozu strażackiego i zachowują ciągłość przy zakręcie pojazdu o 90°)
    y_roof = int(round(h * 0.48))
    x_l = int(round(w * 0.53))
    x_r = int(round(w * 0.47))
    y_g1, y_g2 = int(round(h * 0.25)), int(round(h * 0.75))
    x_g1, x_g2 = int(round(w * 0.17)), int(round(w * 0.83))

    k_global = cfg.top_k_pixels
    k_zone = max(8, int(round(k_global * 0.75)))
    zone_slices = (
        (blue_map, red_map, combined_map, k_global),
        (blue_map[:y_roof, :x_l], red_map[:y_roof, :x_l], combined_map[:y_roof, :x_l], k_zone),
        (blue_map[:y_roof, x_r:], red_map[:y_roof, x_r:], combined_map[:y_roof, x_r:], k_zone),
        (
            blue_map[y_g1:y_g2, x_g1:x_g2],
            red_map[y_g1:y_g2, x_g1:x_g2],
            combined_map[y_g1:y_g2, x_g1:x_g2],
            k_zone,
        ),
    )
    zone_energies = tuple(
        (_top_k_mean(b, k), _top_k_mean(r, k), _top_k_mean(c, k)) for b, r, c, k in zone_slices
    )

    # Lekka mapa 32x24 do szybkiej czasowej lokalizacji lightbar_box_2d
    combined_small = cv2.resize(combined_map, (32, 24), interpolation=cv2.INTER_AREA)

    return PhotometrySample(
        blue_energy=zone_energies[0][0],
        red_energy=zone_energies[0][1],
        total_energy=zone_energies[0][2],
        zone_energies=zone_energies,
        combined_map_small=combined_small,
        blue_pixel_count=int(blue_mask.sum()),
        red_pixel_count=int(red_mask.sum()),
    )
