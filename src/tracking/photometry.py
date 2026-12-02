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
    """Parametry progów fotometrii wyłącznie dla górnej strefy (dachu) pojazdu."""

    roi_width: int = 128
    roi_height: int = 48
    pad_top_ratio: float = 0.10
    # Analizujemy wyłącznie samą górną linię dachu (górne 28% boxa + 10% zapasu nad dachem):
    # całkowicie odcina maskę, przednią szybę, światła tylne oraz tło w narożnikach nad maską.
    roof_height_ratio: float = 0.28

    # OpenCV HSV: H in [0, 179], S in [0, 255], V in [0, 255]
    blue_h_min: int = 98
    blue_h_max: int = 135
    blue_s_min: int = 135
    blue_v_min: int = 232

    # Czerwony (H<=5 lub H>=166) wyklucza pomarańczowo-żółte kierunkowskazy
    red_h_low_max: int = 5
    red_h_high_min: int = 166
    red_s_min: int = 160
    red_v_min: int = 230

    # Prześwietlone białe jądro silnej diody LED w trybie classic
    white_v_min: int = 248
    white_s_max: int = 42
    halo_v_min: int = 220
    halo_kernel_size: int = 5
    compact_white_kernel: int = 11

    # Anti-paint: jeśli maska koloru pokrywa > max_paint_fraction paska dachu (np. niebieski/czerwony lakier),
    # zostawiamy wyłącznie ekstremalnie jasne punkty emisyjne
    max_paint_fraction: float = 0.14
    emitter_v_override: int = 245

    # Liczba najsilniejszych pikseli uśrednianych w trybie classic
    top_k_pixels: int = 16


@dataclass(frozen=True)
class PhotometrySample:
    """Wynik analizy fotometrycznej górnego paska (dachu) pojazdu w jednej klatce."""

    blue_energy: float
    red_energy: float
    total_energy: float
    # 3 strefy dachu: (Dach-Cały, Dach-Lewy, Dach-Prawy) -> (blue, red, total)
    zone_energies: tuple[tuple[float, float, float], ...]
    combined_map_small: np.ndarray  # float32 [16, 32] do lokalizacji lightbar_box_2d na dachu
    blue_pixel_count: int
    red_pixel_count: int


_ROOF_WEIGHT_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_roof_weights(height: int, width: int) -> np.ndarray:
    """Wagi paska dachu: 1.0 na właściwym dachu, 0.0 na skrajnych 12% bokach (wycina znaki drogowe w tle)."""
    key = (height, width)
    cached = _ROOF_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    w_map = np.ones((height, width), dtype=np.float32)
    side_margin = max(1, int(round(width * 0.12)))
    w_map[:, :side_margin] = 0.0
    w_map[:, width - side_margin :] = 0.0
    _ROOF_WEIGHT_CACHE[key] = w_map
    return w_map


def padded_roi_bounds(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    pad_top_ratio: float = 0.10,
    roof_height_ratio: float = 0.28,
) -> tuple[int, int, int, int]:
    """Wycina wyłącznie górny pasek pojazdu (dach: od -pad_top_ratio do +roof_height_ratio wysokości boxa)."""
    x1, y1, x2, y2 = box
    box_h = max(1, y2 - y1)
    pad_top = int(round(box_h * pad_top_ratio))
    roof_h = max(2, int(round(box_h * roof_height_ratio)))

    px1 = max(0, min(frame_width - 1, int(x1)))
    py1 = max(0, min(frame_height - 1, int(y1 - pad_top)))
    px2 = max(px1 + 1, min(frame_width, int(x2)))
    py2 = max(py1 + 1, min(frame_height, int(y1 + roof_h)))
    return px1, py1, px2, py2


def extract_canonical_roi(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    cfg: PhotometryConfig = PhotometryConfig(),
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Wycina wyłącznie górną strefę (dach) pojazdu i skaluje do kanonicznej siatki (roi_width x roi_height)."""
    frame_h, frame_w = frame_bgr.shape[:2]
    px1, py1, px2, py2 = padded_roi_bounds(
        box, frame_w, frame_h, cfg.pad_top_ratio, cfg.roof_height_ratio
    )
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

    # 3. Ciągłe mapy siły świecenia ważone jasnością (V^2 * sqrt(S)) wyłącznie na pasku dachu
    sat_f = sat.astype(np.float32) / 255.0
    val_f = val.astype(np.float32) / 255.0
    emitter_strength = (val_f * val_f) * np.sqrt(sat_f)
    roof_w = _get_roof_weights(h, w)

    blue_map = np.where(blue_mask, emitter_strength, 0.0).astype(np.float32)
    blue_map = np.maximum(blue_map, np.where(blue_white, val_f * 0.82, 0.0).astype(np.float32))
    blue_map *= roof_w

    red_map = np.where(red_mask, emitter_strength, 0.0).astype(np.float32)
    red_map = np.maximum(red_map, np.where(red_white, val_f * 0.82, 0.0).astype(np.float32))
    red_map *= roof_w

    combined_map = np.maximum(blue_map, red_map)

    # 3 proste strefy dachu: Dach-Cały, Dach-Lewy, Dach-Prawy (bez środka i dołu pojazdu!)
    x_l = int(round(w * 0.53))
    x_r = int(round(w * 0.47))

    k_global = cfg.top_k_pixels
    k_zone = max(8, int(round(k_global * 0.75)))
    zone_slices = (
        (blue_map, red_map, combined_map, k_global),
        (blue_map[:, :x_l], red_map[:, :x_l], combined_map[:, :x_l], k_zone),
        (blue_map[:, x_r:], red_map[:, x_r:], combined_map[:, x_r:], k_zone),
    )
    zone_energies = tuple(
        (_top_k_mean(b, k), _top_k_mean(r, k), _top_k_mean(c, k)) for b, r, c, k in zone_slices
    )

    # Lekka mapa 32x16 do szybkiej czasowej lokalizacji lightbar_box_2d na dachu
    combined_small = cv2.resize(combined_map, (32, 16), interpolation=cv2.INTER_AREA)

    return PhotometrySample(
        blue_energy=zone_energies[0][0],
        red_energy=zone_energies[0][1],
        total_energy=zone_energies[0][2],
        zone_energies=zone_energies,
        combined_map_small=combined_small,
        blue_pixel_count=int(blue_mask.sum()),
        red_pixel_count=int(red_mask.sum()),
    )


@dataclass(frozen=True)
class DeltaPowerSample:
    """3 ciągłe mapy mocy dachu [16, 32] dla uproszczonego detektora Δ-power (bez środka/dołu i bez aureoli)."""

    blue_map_small: np.ndarray   # float32 [16, 32] — nadwyżka niebieskiego * V^1.35
    red_map_small: np.ndarray    # float32 [16, 32] — czysta czerwień (bez pomarańczu) * V^1.5
    white_map_small: np.ndarray  # float32 [16, 32] — jasność V na dachu (białe stroboskopy)


def extract_delta_power_maps(
    roi_bgr: np.ndarray,
    cfg: PhotometryConfig = PhotometryConfig(),
) -> DeltaPowerSample:
    """Liczy 3 ciągłe mapy mocy (Blue, Red, White) [16, 32] wyłącznie dla górnego paska (dachu) pojazdu."""
    if roi_bgr.ndim == 3 and roi_bgr.shape[2] == 4:
        roi_bgr = roi_bgr[:, :, :3]

    work = cv2.resize(roi_bgr, (64, 32), interpolation=cv2.INTER_LINEAR)
    h, w = work.shape[:2]

    b = work[:, :, 0].astype(np.float32)
    g = work[:, :, 1].astype(np.float32)
    r = work[:, :, 2].astype(np.float32)
    v = np.maximum(np.maximum(b, g), r) / 255.0

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    roof_w = _get_roof_weights(h, w)

    # 1. Ciągła moc niebieskiego na dachu:
    #    - standardowe LED (V>=200, S>=125, b>r+30)
    #    - prześwietlone dzienne LED (V>=235, S>=80, b>r+45 — gdy słońce wypiera saturację dachu karetki)
    #    - głębokie niebieskie LED w cieniu / pod światło (V>=120, S>=165, b>r+65 — np. wóz w cieniu drzew)
    #    Fałszywe znaki/auta odrzuca wymóg >=5 przejść ON<->OFF + test gaśnięcia 3x3 + wycięcie boków 12%.
    blue_excess = np.clip((b - (0.65 * g + 0.35 * r)) / 105.0, 0.0, 1.0)
    blue_valid = (b >= g) & (
        ((b > (r + 30.0)) & (v >= (200.0 / 255.0)) & (sat >= 125))
        | ((b > (r + 45.0)) & (v >= (235.0 / 255.0)) & (sat >= 80))
        | ((b > (r + 65.0)) & (v >= (120.0 / 255.0)) & (sat >= 165))
    )
    blue_map = np.where(blue_valid, blue_excess * np.power(v, 1.35), 0.0).astype(np.float32)
    if float((blue_map > 0.15).mean()) > 0.14:
        blue_map = np.where(v >= 0.90, blue_map, 0.0).astype(np.float32)
    blue_map *= roof_w

    # 2. Ciągła moc czystej czerwieni na dachu (tylko samoświecące LED V>=240, S>=155 — odrzuca czerwony lakier i asfalt)
    red_excess = np.clip((r - np.maximum(g, b)) / 110.0, 0.0, 1.0)
    red_valid = (
        ((hue <= max(5, cfg.red_h_low_max)) | (hue >= min(166, cfg.red_h_high_min)))
        & (r > (g + 40.0))
        & (v >= (240.0 / 255.0))
        & (sat >= 155)
    )
    red_map = np.where(red_valid, red_excess * np.power(v, 1.5), 0.0).astype(np.float32)
    if float((red_map > 0.15).mean()) > 0.14:
        red_map = np.where(v >= 0.94, red_map, 0.0).astype(np.float32)
    red_map *= roof_w

    # 3. Opcjonalna jasność dla czysto białych stroboskopów dachowych (bez skrajnych boków i pomarańczu)
    not_amber = ~((hue >= 10) & (hue <= 38) & (sat >= 90))
    white_raw = np.clip((v - 0.55) / 0.45, 0.0, 1.0)
    margin_x = max(2, int(round(w * 0.08)))
    white_map = np.where(not_amber, white_raw, 0.0).astype(np.float32)
    white_map[:, :margin_x] = 0.0
    white_map[:, w - margin_x :] = 0.0

    # Redukcja 64x32 -> 32x16 przez INTER_AREA (tłumi 1-px drgania krawędzi ramki YOLO dla wszystkich kanałów)
    blue_small = cv2.resize(blue_map, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    red_small = cv2.resize(red_map, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    white_small = cv2.resize(white_map, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)

    return DeltaPowerSample(
        blue_map_small=blue_small,
        red_map_small=red_small,
        white_map_small=white_small,
    )
