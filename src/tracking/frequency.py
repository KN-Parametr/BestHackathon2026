"""Etap 2 detektora świateł: analiza częstotliwości migania (Fast-Attack + FFT).

Odróżnia rzeczywiste miganie stroboskopów (1.8–12.0 Hz lub naprzemienność Red<->Blue)
od stałych świateł hamowania / reflektorów (0 Hz) oraz wolnych kierunkowskazów (~1.2 Hz).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FrequencyConfig:
    """Parametry analizy czasowej i widmowej FFT."""

    window_seconds: float = 1.0
    fast_window_seconds: float = 0.40
    min_strobe_hz: float = 1.8
    max_strobe_hz: float = 12.0
    min_samples_fast: int = 5
    min_samples_fft: int = 12


@dataclass(frozen=True)
class FrequencyMetrics:
    """Zestaw metryk czasowo-częstotliwościowych dla pojedynczego śledzonego pojazdu."""

    num_samples: int
    dominant_hz: float
    band_rms: float
    band_ratio: float
    peak_to_peak: float
    blue_peak_to_peak: float
    red_peak_to_peak: float
    full_blue_p2p: float
    full_red_p2p: float
    max_energy: float
    transitions: int
    blue_transitions: int
    red_transitions: int
    rb_alternation: float
    white_peak_to_peak: float = 0.0
    full_white_p2p: float = 0.0
    white_transitions: int = 0
    white_band_rms: float = 0.0
    white_band_ratio: float = 0.0
    white_dominant_hz: float = 0.0
    dominant_channel: str = "none"


def _count_transitions(series: np.ndarray, min_amp: float = 0.10) -> int:
    """Liczy wyraźne przejścia zboczy (ON<->OFF) z histerezą 15% amplitudy."""
    if series.size < 3:
        return 0
    lo = float(series.min())
    hi = float(series.max())
    amp = hi - lo
    if amp < min_amp:
        return 0

    mid = 0.5 * (lo + hi)
    deadband = 0.15 * amp
    high_thr = mid + deadband
    low_thr = mid - deadband

    state = 0  # -1 = low, +1 = high
    transitions = 0
    for v in series:
        if state <= 0 and v >= high_thr:
            if state == -1:
                transitions += 1
            state = 1
        elif state >= 0 and v <= low_thr:
            if state == 1:
                transitions += 1
            state = -1
    return transitions


def _compute_rb_alternation(blue: np.ndarray, red: np.ndarray) -> float:
    """Mierzy naprzemienność fazową Red<->Blue (ujemna korelacja znormalizowana do [0, 1])."""
    if blue.size < 5 or red.size < 5:
        return 0.0
    b_std = float(blue.std())
    r_std = float(red.std())
    if b_std < 0.03 or r_std < 0.03:
        return 0.0
    b_z = blue - blue.mean()
    r_z = red - red.mean()
    corr = float(np.dot(b_z, r_z) / (blue.size * b_std * r_std + 1e-9))
    return max(0.0, min(1.0, -corr))


def _fft_band_metrics(
    series: np.ndarray,
    fps: float,
    min_hz: float,
    max_hz: float,
) -> tuple[float, float, float]:
    """Wylicza (dominant_hz, band_rms, band_ratio) przez rFFT po odjęciu składowej DC."""
    n = series.size
    if n < 6 or fps <= 0.0:
        return 0.0, 0.0, 0.0

    centered = series - float(series.mean())
    ac_var = float(np.mean(centered * centered))
    if ac_var < 1e-7:
        return 0.0, 0.0, 0.0

    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(centered * window)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)

    total_ac_power = float(spec[1:].sum())
    if total_ac_power <= 1e-12:
        return 0.0, 0.0, 0.0

    upper_hz = min(max_hz, 0.48 * fps)
    band_mask = (freqs >= min_hz) & (freqs <= upper_hz)
    if not np.any(band_mask):
        return 0.0, 0.0, 0.0

    band_spec = spec[band_mask]
    band_freqs = freqs[band_mask]
    band_power = float(band_spec.sum())
    band_ratio = band_power / total_ac_power
    band_rms = float(np.sqrt(ac_var * band_ratio))
    dominant_hz = float(band_freqs[int(np.argmax(band_spec))])
    return dominant_hz, band_rms, band_ratio


def _fft_band_rms_map_2d(
    stack: np.ndarray,
    fps: float,
    min_hz: float,
    max_hz: float,
) -> np.ndarray:
    """Wektoryzowane 2D rFFT po osi czasu [T, H, W] -> mapa band_rms [H, W] w paśmie stroboskopu."""
    t_len, h, w = stack.shape
    if t_len < 6 or fps <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    mean_map = stack.mean(axis=0, keepdims=True)
    centered = stack - mean_map
    ac_var = np.mean(centered * centered, axis=0)

    window = np.hanning(t_len).astype(np.float32)[:, None, None]
    spec = np.abs(np.fft.rfft(centered * window, axis=0)) ** 2
    freqs = np.fft.rfftfreq(t_len, d=1.0 / fps)

    total_ac_power = spec[1:].sum(axis=0)
    upper_hz = min(max_hz, 0.48 * fps)
    band_mask = (freqs >= min_hz) & (freqs <= upper_hz)
    if not np.any(band_mask):
        return np.zeros((h, w), dtype=np.float32)

    band_power = spec[band_mask].sum(axis=0)
    valid = (ac_var > 1e-6) & (total_ac_power > 1e-10)
    band_ratio = np.zeros((h, w), dtype=np.float32)
    band_ratio[valid] = (band_power[valid] / total_ac_power[valid]).astype(np.float32)
    band_rms = np.sqrt(np.maximum(0.0, ac_var * band_ratio)).astype(np.float32)
    return band_rms


def _pick_top_hotspots(
    score_map: np.ndarray,
    max_peaks: int = 4,
    nms_radius: int = 3,
    min_score: float = 0.04,
) -> list[tuple[int, int]]:
    """Wybiera do max_peaks rozłącznych przestrzennie lokalnych maksimów w mapie 2D."""
    work = score_map.copy()
    h, w = work.shape
    peaks: list[tuple[int, int]] = []
    for _ in range(max_peaks):
        flat_idx = int(np.argmax(work))
        val = float(work.ravel()[flat_idx])
        if val < min_score:
            break
        py, px = divmod(flat_idx, w)
        peaks.append((py, px))
        y1 = max(0, py - nms_radius)
        y2 = min(h, py + nms_radius + 1)
        x1 = max(0, px - nms_radius)
        x2 = min(w, px + nms_radius + 1)
        work[y1:y2, x1:x2] = 0.0
    return peaks


def analyze_signal(
    blue_series: np.ndarray,
    red_series: np.ndarray,
    total_series: np.ndarray,
    fps: float,
    cfg: FrequencyConfig = FrequencyConfig(),
) -> FrequencyMetrics:
    """Łączy szybką analizę skoku (Fast-Attack) z pełnym widmem FFT dla pojedynczego punktu/pasma."""
    n = int(total_series.size)
    if n == 0:
        return FrequencyMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0)

    fast_n = max(cfg.min_samples_fast, int(round(cfg.fast_window_seconds * fps)))
    fast_total = total_series[-fast_n:]
    fast_blue = blue_series[-fast_n:]
    fast_red = red_series[-fast_n:]

    blue_p2p = float(fast_blue.max() - fast_blue.min())
    red_p2p = float(fast_red.max() - fast_red.min())
    total_p2p = float(fast_total.max() - fast_total.min())
    p2p = max(total_p2p, blue_p2p, red_p2p)

    full_blue_p2p = float(blue_series.max() - blue_series.min())
    full_red_p2p = float(red_series.max() - red_series.min())
    max_energy = float(max(fast_total.max(), fast_blue.max(), fast_red.max()))

    blue_tr = _count_transitions(blue_series)
    red_tr = _count_transitions(red_series)
    total_tr = _count_transitions(total_series)
    transitions = max(total_tr, blue_tr, red_tr)
    rb_alt = _compute_rb_alternation(blue_series, red_series)

    # Wybieramy najsilniejszy kanał do FFT (łączny, niebieski lub czerwony — przy Red<->Blue
    # naprzemiennym suma może się częściowo spłaszczać, więc bierzemy max band_rms!)
    dominant_hz, band_rms, band_ratio = 0.0, 0.0, 0.0
    if n >= cfg.min_samples_fft:
        for ch in (blue_series, red_series, total_series):
            ch_hz, ch_rms, ch_ratio = _fft_band_metrics(
                ch, fps, cfg.min_strobe_hz, cfg.max_strobe_hz
            )
            if ch_rms > band_rms:
                dominant_hz, band_rms, band_ratio = ch_hz, ch_rms, ch_ratio

    return FrequencyMetrics(
        num_samples=n,
        dominant_hz=dominant_hz,
        band_rms=band_rms,
        band_ratio=band_ratio,
        peak_to_peak=p2p,
        blue_peak_to_peak=blue_p2p,
        red_peak_to_peak=red_p2p,
        full_blue_p2p=full_blue_p2p,
        full_red_p2p=full_red_p2p,
        max_energy=max_energy,
        transitions=transitions,
        blue_transitions=blue_tr,
        red_transitions=red_tr,
        rb_alternation=rb_alt,
    )


def _rank_metrics(m: FrequencyMetrics) -> float:
    """Porządkuje lokalne punkty-kandydatów: preferuje punkty naprawdę migające w stałym miejscu."""
    tr_factor = (1.0 + 0.30 * min(m.transitions, 8)) if m.transitions >= 2 else 0.12
    rb_bonus = 1.0 + (0.65 * m.rb_alternation if min(m.blue_transitions, m.red_transitions) >= 2 else 0.0)
    if m.band_rms > 0.0:
        return m.band_rms * (0.5 + 0.5 * m.band_ratio) * tr_factor * rb_bonus
    return m.peak_to_peak * tr_factor * rb_bonus


def analyze_spatial_temporal(
    blue_stack: np.ndarray,
    red_stack: np.ndarray,
    fps: float,
    cfg: FrequencyConfig = FrequencyConfig(),
    white_stack: np.ndarray | None = None,
    white_min_hz: float = 2.5,
) -> tuple[FrequencyMetrics, np.ndarray]:
    """Spójna przestrzenno-czasowo analiza migania w stałym punkcie pojazdu [T, H, W].

    W przeciwieństwie do globalnej sumy po całym boxie:
    - nie znosi naprzemiennych lewych/prawych lamp wozów strażackich i karetek,
    - odrzuca mijane w tle szyldy / inne auta, bo w stałym pikselu (y, x) przechodzą tylko raz,
    - obsługuje osobno kanał niebieski (szybszy), czerwony oraz czysto biały błysk (bez aureoli),
    - zwraca jednocześnie 2D mapę widmowej aktywności stroboskopu do precyzyjnego lightbar_box_2d.
    """
    t_len, h, w = blue_stack.shape
    empty_map = np.zeros((h, w), dtype=np.float32)
    if t_len == 0:
        return FrequencyMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0), empty_map

    blue_pulse = blue_stack.max(axis=0) - blue_stack.min(axis=0)
    red_pulse = red_stack.max(axis=0) - red_stack.min(axis=0)
    pulse_any = np.maximum(blue_pulse, red_pulse)

    blue_min_hz = min(2.0, cfg.min_strobe_hz)
    w_min_hz = max(white_min_hz, cfg.min_strobe_hz)

    if t_len >= cfg.min_samples_fft:
        blue_rms_map = _fft_band_rms_map_2d(blue_stack, fps, blue_min_hz, cfg.max_strobe_hz)
        red_rms_map = _fft_band_rms_map_2d(red_stack, fps, cfg.min_strobe_hz, cfg.max_strobe_hz)
        strobe_map = np.where(pulse_any >= 0.14, np.maximum(blue_rms_map, red_rms_map), 0.0).astype(
            np.float32
        )
        blue_score_map = np.where(blue_pulse >= 0.14, blue_rms_map, 0.0).astype(np.float32)
        red_score_map = np.where(red_pulse >= 0.16, red_rms_map, 0.0).astype(np.float32)
        min_peak_score = 0.03
    else:
        strobe_map = pulse_any.astype(np.float32)
        blue_score_map = blue_pulse.astype(np.float32)
        red_score_map = red_pulse.astype(np.float32)
        min_peak_score = 0.14

    # 1. Kandydaci kolorowi: top-3 z niebieskiego, top-3 z czerwonego (deduplikowane)
    candidates: list[tuple[int, int]] = []
    for py, px in _pick_top_hotspots(blue_score_map, max_peaks=3, nms_radius=2, min_score=min_peak_score):
        candidates.append((py, px))
    for py, px in _pick_top_hotspots(red_score_map, max_peaks=3, nms_radius=2, min_score=min_peak_score):
        if (py, px) not in candidates:
            candidates.append((py, px))

    best_metrics = FrequencyMetrics(t_len, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0)
    best_rank = -1.0
    best_blue_series: np.ndarray | None = None
    best_blue_tr = 0
    best_blue_p2p = 0.0
    best_red_series: np.ndarray | None = None
    best_red_tr = 0
    best_red_p2p = 0.0

    for py, px in candidates:
        # Test „prawdziwego gaśnięcia” w otoczeniu 3x3 kafelków (±1 komórka):
        # drgająca krawędź statycznego obiektu nie gaśnie (min > 0.35 * max),
        # a okienko 3x3 nie skleja bliskich naprzemiennych lewych/prawych kogutów na dachu!
        ny1, ny2 = max(0, py - 1), min(h, py + 2)
        nx1, nx2 = max(0, px - 1), min(w, px + 2)
        b_s = blue_stack[:, ny1:ny2, nx1:nx2].max(axis=(1, 2))
        r_s = red_stack[:, ny1:ny2, nx1:nx2].max(axis=(1, 2))
        # Jeśli obiekt nigdy nie gaśnie wyraźnie (min > 0.35 * max), tłumimy fałszywe drganie krawędzi
        b_hi = float(b_s.max())
        if b_hi > 0.0 and float(b_s.min()) > 0.35 * b_hi:
            b_s = np.full_like(b_s, b_hi)
        r_hi = float(r_s.max())
        if r_hi > 0.0 and float(r_s.min()) > 0.35 * r_hi:
            r_s = np.full_like(r_s, r_hi)
        t_s = np.maximum(b_s, r_s)
        m = analyze_signal(b_s, r_s, t_s, fps, cfg)
        rank = _rank_metrics(m)
        if rank > best_rank:
            best_rank = rank
            best_metrics = m

        if m.blue_transitions > best_blue_tr or (
            m.blue_transitions == best_blue_tr and m.blue_peak_to_peak > best_blue_p2p
        ):
            best_blue_tr = m.blue_transitions
            best_blue_p2p = m.blue_peak_to_peak
            best_blue_series = b_s

        if m.red_transitions > best_red_tr or (
            m.red_transitions == best_red_tr and m.red_peak_to_peak > best_red_p2p
        ):
            best_red_tr = m.red_transitions
            best_red_p2p = m.red_peak_to_peak
            best_red_series = r_s

    # 2. Dzielone belki Red<->Blue (lewa niebieska <-> prawa czerwona)
    split_rb = best_metrics.rb_alternation
    if (
        best_blue_series is not None
        and best_red_series is not None
        and best_blue_tr >= 2
        and best_red_tr >= 2
    ):
        split_rb = max(split_rb, _compute_rb_alternation(best_blue_series, best_red_series))

    # 3. Opcjonalny kanał czysto białych błysków (bez aureoli, wyłącznie ścisłe 2D rFFT >= w_min_hz)
    w_p2p = 0.0
    w_full_p2p = 0.0
    w_tr = 0
    w_rms = 0.0
    w_ratio = 0.0
    w_hz = 0.0
    white_score_map = empty_map

    if white_stack is not None and t_len >= cfg.min_samples_fft:
        white_pulse = white_stack.max(axis=0) - white_stack.min(axis=0)
        white_rms_map = _fft_band_rms_map_2d(white_stack, fps, w_min_hz, cfg.max_strobe_hz)
        white_score_map = np.where(white_pulse >= 0.25, white_rms_map, 0.0).astype(np.float32)
        white_peaks = _pick_top_hotspots(white_score_map, max_peaks=2, nms_radius=2, min_score=0.06)
        fast_n = max(cfg.min_samples_fast, int(round(cfg.fast_window_seconds * fps)))
        best_w_score = -1.0
        for py, px in white_peaks:
            w_s = white_stack[:, py, px]
            c_hz, c_rms, c_ratio = _fft_band_metrics(w_s, fps, w_min_hz, cfg.max_strobe_hz)
            c_tr = _count_transitions(w_s, min_amp=0.18)
            c_full = float(w_s.max() - w_s.min())
            c_fast = float(w_s[-fast_n:].max() - w_s[-fast_n:].min())
            score = c_rms * c_ratio * (1.0 if c_tr >= 3 else 0.1)
            if score > best_w_score:
                best_w_score = score
                w_p2p = c_fast
                w_full_p2p = c_full
                w_tr = c_tr
                w_rms = c_rms
                w_ratio = c_ratio
                w_hz = c_hz

        # Jeśli brak silnego piku kolorowego, do lokalizacji lightbar_box_2d dopuszczamy biały stroboskop
        if float(strobe_map.max()) < 0.08 and float(white_score_map.max()) >= 0.10:
            strobe_map = np.maximum(strobe_map, white_score_map)

    # Ustalenie kanału dominującego (do diagnostyki i asymetrycznych progów)
    full_b = max(
        best_metrics.full_blue_p2p,
        float(best_blue_series.max() - best_blue_series.min()) if best_blue_series is not None else 0.0,
    )
    full_r = max(
        best_metrics.full_red_p2p,
        float(best_red_series.max() - best_red_series.min()) if best_red_series is not None else 0.0,
    )
    b_tr = max(best_metrics.blue_transitions, best_blue_tr)
    r_tr = max(best_metrics.red_transitions, best_red_tr)

    if split_rb >= 0.45 and min(b_tr, r_tr) >= 2 and min(full_b, full_r) >= 0.18:
        dom_ch = "rb_alt"
    elif full_b >= full_r and b_tr >= 2 and full_b >= 0.16:
        dom_ch = "blue"
    elif r_tr >= 2 and full_r >= 0.18:
        dom_ch = "red"
    elif w_tr >= 3 and w_rms >= 0.10:
        dom_ch = "white"
    else:
        dom_ch = "none"

    dom_hz = best_metrics.dominant_hz if best_metrics.dominant_hz > 0.0 else w_hz
    merged = FrequencyMetrics(
        num_samples=t_len,
        dominant_hz=dom_hz,
        band_rms=best_metrics.band_rms,
        band_ratio=best_metrics.band_ratio,
        peak_to_peak=max(best_metrics.peak_to_peak, best_blue_p2p, best_red_p2p),
        blue_peak_to_peak=max(best_metrics.blue_peak_to_peak, best_blue_p2p),
        red_peak_to_peak=max(best_metrics.red_peak_to_peak, best_red_p2p),
        full_blue_p2p=full_b,
        full_red_p2p=full_r,
        max_energy=max(best_metrics.max_energy, w_full_p2p),
        transitions=max(best_metrics.transitions, b_tr, r_tr),
        blue_transitions=b_tr,
        red_transitions=r_tr,
        rb_alternation=split_rb,
        white_peak_to_peak=w_p2p,
        full_white_p2p=w_full_p2p,
        white_transitions=w_tr,
        white_band_rms=w_rms,
        white_band_ratio=w_ratio,
        white_dominant_hz=w_hz,
        dominant_channel=dom_ch,
    )
    return merged, strobe_map
