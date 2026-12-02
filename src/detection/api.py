"""Generator analizy wideo dla backendu FastAPI nad istniejacym potokiem DL Streamer (strobe).

Potok NIE jest uruchamiany w procesie: tak jak w ``runner._run_via_gst_launch`` startuje osobny
proces ``gst-launch-1.0`` (konflikt gvapython <-> CPython). Wyniki wracaja przez dwa named pipes (FIFO)
w katalogu tymczasowym:

* ``frames.mjpeg`` - adnotowane klatki (z HUD) zakodowane przez ``jpegenc``, sklejone jedna za druga;
  dzielone po znacznikach SOI (FFD8) / EOI (FFD9),
* ``results.jsonl`` - jedna linia JSON na klatke zapisywana przez ``JsonFrameWriter`` w gvapython
  (``StrobePipelineNode.process_frame`` zapisuje i flushuje linie dla KAZDEJ klatki, takze pustej).

Pary (JPEG, JSON) sa laczone po kolejnosci: JSON klatki N powstaje w gvapython przed jpegenc klatki N.

Kontrakt ``result``: dokladnie obiekt challenge'u z ``tracking.json_contract.format_frame_result``
(``emergency_active``, ``vehicles[{confidence, box_2d, [lightbar_box_2d]}]``); w trybie nie-strict
vehicles zawieraja dodatkowo ``vehicle_type`` i ``flash_hz`` (backend je ignoruje).

``pipeline_fps`` jest dzis zawsze ``None``: gvapython liczy FPS tylko do HUD, a pelny tor
(decode ... delivery) mierzy backend w momencie wysylki.

Jak liczone jest ``confidence`` DZIS (OTWARTA DECYZJA #1, logika celowo NIE zmieniana):
``tracking/strobe_detector.py`` (~l. 785 i ~801) kopiuje ``obs.confidence`` do ``ActiveVehicle``,
a to jest SUROWA pewnosc YOLO (``roi.confidence()``) dla boxa auta. Nie jest to polaczona
pewnosc detekcji + sygnalu swietlnego + potwierdzenia czasowego, o ktora prosi AGENTS.md sekcja 5.
Sposob polaczenia (np. iloczyn/srednia wazona) nalezy uzgodnic i wdrozyc osobno.

Konfiguracja: ``config_path=None`` -> ``/app/configs/stage_strobe.yaml``; opcjonalne nadpisanie
urzadzenia YOLO przez zmienna srodowiskowa ``PIPELINE_DEVICE`` (CPU/GPU/NPU/AUTO).
"""

from __future__ import annotations

import collections
import json
import logging
import os
import queue
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from detection.errors import (
    InputUnreadableError,
    ModelMissingError,
    PipelineError,
    PipelineRuntimeError,
)

log = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("/app/configs/stage_strobe.yaml")

# Katalog src/ (w kontenerze /app). gvapython w procesie gst-launch-1.0 importuje
# ``detection.*`` i ``tracking.*``, wiec musi on byc w PYTHONPATH dziecka.
_SRC_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_env() -> dict[str, str]:
    """Srodowisko dla gst-launch-1.0: ``src/`` na poczatku PYTHONPATH, reszta (gi/gstgva) zachowana."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    return env
JPEG_QUALITY = 80
_SOI = b"\xff\xd8"
_EOI = b"\xff\xd9"
_STDERR_TAIL_LINES = 40
_POLL = 0.1

FrameOutput = tuple[int, bytes, dict, "float | None"]


class JpegSplitter:
    """Dzieli ciagly strumien bajtow (konkatenacja JPEG-ow) na pojedyncze obrazy po SOI/EOI.

    W danych entropijnych JPEG bajt 0xFF jest zawsze wypychany 0x00, wiec FFD9 poza EOI sie nie pojawia.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        out: list[bytes] = []
        while True:
            start = self._buf.find(_SOI)
            if start < 0:
                # zachowaj ostatni bajt (moze byc pierwszym bajtem SOI rozcietego na chunku)
                del self._buf[: max(0, len(self._buf) - 1)]
                return out
            if start > 0:
                del self._buf[:start]  # smieci przed SOI
            end = self._buf.find(_EOI, 2)
            if end < 0:
                return out
            out.append(bytes(self._buf[: end + 2]))
            del self._buf[: end + 2]

    @property
    def pending(self) -> int:
        """Liczba bajtow niedokonczonej (urwanej) klatki."""
        return len(self._buf)


class LineSplitter:
    """Dzieli strumien bajtow na kompletne linie JSON (bez konca linii)."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        *lines, rest = bytes(self._buf).split(b"\n")
        self._buf = bytearray(rest)
        return [ln for ln in lines if ln.strip()]

    @property
    def pending(self) -> int:
        return len(self._buf)


class FramePairer:
    """Parowanie po kolejnosci: n-ty JPEG + n-ta linia JSON -> (frame_id=n, jpeg, dict, None)."""

    def __init__(self) -> None:
        self._jpegs: collections.deque[bytes] = collections.deque()
        self._results: collections.deque[dict] = collections.deque()
        self._next_id = 0

    def add_jpeg(self, jpeg: bytes) -> None:
        self._jpegs.append(jpeg)

    def add_result(self, result: dict) -> None:
        self._results.append(result)

    def pop_ready(self) -> list[FrameOutput]:
        out: list[FrameOutput] = []
        while self._jpegs and self._results:
            out.append((self._next_id, self._jpegs.popleft(), self._results.popleft(), None))
            self._next_id += 1
        return out

    @property
    def unmatched(self) -> tuple[int, int]:
        """(JPEG-i bez JSON, JSON-y bez JPEG)."""
        return len(self._jpegs), len(self._results)


def parse_result_line(line: bytes) -> dict:
    try:
        obj = json.loads(line)
    except ValueError as exc:
        raise PipelineRuntimeError(f"Nieprawidlowa linia JSON z potoku: {line[:120]!r}") from exc
    if not isinstance(obj, dict) or "emergency_active" not in obj or "vehicles" not in obj:
        raise PipelineRuntimeError(f"Wynik klatki nie spelnia kontraktu: {line[:120]!r}")
    return obj


def _load_cfg(config_path: Path | None):
    from detection.config import load_config

    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    try:
        cfg = load_config(path)
    except FileNotFoundError as exc:
        raise PipelineError(f"Brak pliku konfiguracyjnego potoku: {path}") from exc
    except ValueError as exc:
        raise PipelineError(f"Nieprawidlowa konfiguracja potoku {path}: {exc}") from exc

    device = os.environ.get("PIPELINE_DEVICE", "").strip()
    if device:
        log.info("PIPELINE_DEVICE=%s nadpisuje vehicle_model.device (%s)", device, cfg.vehicle_model.device)
        cfg.vehicle_model.device = device.upper()

    clf_enabled = os.environ.get("PIPELINE_CLASSIFIER_ENABLED", "").strip().lower()
    if clf_enabled in ("1", "true", "yes", "on"):
        cfg.classifier.enabled = True
    elif clf_enabled in ("0", "false", "no", "off"):
        cfg.classifier.enabled = False

    clf_device = os.environ.get("PIPELINE_CLASSIFIER_DEVICE", "").strip()
    if clf_device:
        cfg.classifier.device = clf_device.upper()

    interval_raw = os.environ.get("PIPELINE_INFERENCE_INTERVAL", "").strip()
    if interval_raw:
        try:
            cfg.vehicle_model.inference_interval = max(1, int(interval_raw))
        except ValueError as exc:
            raise PipelineError(f"Nieprawidlowa wartosc PIPELINE_INFERENCE_INTERVAL={interval_raw!r}") from exc

    return cfg, (path if path.is_file() else None)


def _pump(
    fd: int,
    on_chunk: Callable[[bytes], None],
    proc_done: Callable[[], bool],
    stop: threading.Event,
) -> None:
    """Czyta nieblokujacy FIFO do konca. Koniec = proces zakonczony i FIFO oproznione."""
    while not stop.is_set():
        ready, _, _ = select.select([fd], [], [], _POLL)
        if ready:
            try:
                chunk = os.read(fd, 1 << 16)
            except BlockingIOError:
                continue
            if chunk:
                on_chunk(chunk)
            # chunk == b"" nie jest EOF: trzymamy wlasny deskryptor zapisu, wiec to tylko brak pisarza
            elif proc_done():
                return
            else:
                time.sleep(0.01)
        elif proc_done():
            return


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 2.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 5.0)):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def iter_analysis(
    mp4_path: Path,
    config_path: Path | None,
    cancel_event: threading.Event,
) -> Iterator[FrameOutput]:
    """Analizuje MP4 i yielduje ``(frame_id, jpeg_bytes, result_dict, pipeline_fps_or_None)`` w kolejnosci klatek.

    * ``jpeg_bytes`` - gotowy adnotowany JPEG (HUD z boxami i FPS), bez ponownego kodowania.
    * ``result_dict`` - obiekt challenge'u (patrz docstring modulu).
    * ``pipeline_fps`` - dzis ``None`` (mierzy backend).
    * ``cancel_event.set()`` konczy analize (generator konczy sie bez bledu); zamkniecie generatora
      (``.close()``) tez zatrzymuje proces i sprzata FIFO.

    Wyjatki (``detection.errors``): ``ModelMissingError``, ``InputUnreadableError``,
    ``PipelineRuntimeError`` (kod wyjscia != 0 + ogon stderr, lub niespojne strumienie),
    ``PipelineError`` (konfiguracja).
    """
    mp4 = Path(mp4_path).expanduser()
    if not mp4.is_file() or not os.access(mp4, os.R_OK):
        raise InputUnreadableError(f"Plik wideo nie istnieje lub jest nieczytelny: {mp4}")

    cfg, cfg_file = _load_cfg(config_path)
    try:
        cfg.validate_local(stage_override="strobe")
    except FileNotFoundError as exc:
        raise ModelMissingError(
            f"{exc}\nSkopiuj brakujace pliki modelu z dysku USB do src/models/ "
            "lub wyeksportuj .pt do OpenVINO IR (python scripts/export_to_openvino.py)."
        ) from exc
    except ValueError as exc:
        raise PipelineError(f"Nieprawidlowa konfiguracja potoku: {exc}") from exc

    from detection.builder import build_pipeline

    tmpdir = Path(tempfile.mkdtemp(prefix="evd-"))
    fifo_jpg = tmpdir / "frames.mjpeg"
    fifo_json = tmpdir / "results.jsonl"  # rozszerzenie .jsonl wlacza zapis strumieniowy w JsonFrameWriter
    fds: list[int] = []
    proc: subprocess.Popen | None = None
    stop = threading.Event()
    threads: list[threading.Thread] = []
    try:
        os.mkfifo(fifo_jpg)
        os.mkfifo(fifo_json)
        try:
            pipeline_str = build_pipeline(
                cfg=cfg,
                input_mp4=mp4,
                json_out=fifo_json,
                config_path=cfg_file,
                stage_override="strobe",
                jpeg_stream_out=fifo_jpg,
                jpeg_quality=JPEG_QUALITY,
            )
        except FileNotFoundError as exc:
            raise ModelMissingError(str(exc)) from exc

        # Czytniki otwierane nieblokujaco + wlasny deskryptor zapisu (brak EOF/blokady przy open).
        rd_jpg = os.open(fifo_jpg, os.O_RDONLY | os.O_NONBLOCK)
        fds.append(rd_jpg)
        wr_jpg = os.open(fifo_jpg, os.O_WRONLY | os.O_NONBLOCK)
        fds.append(wr_jpg)
        rd_json = os.open(fifo_json, os.O_RDONLY | os.O_NONBLOCK)
        fds.append(rd_json)
        wr_json = os.open(fifo_json, os.O_WRONLY | os.O_NONBLOCK)
        fds.append(wr_json)

        cmd = ["gst-launch-1.0", "-q", "-e", *shlex.split(pipeline_str)]
        log.info("Start potoku: %s", pipeline_str)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                env=_subprocess_env(),
                cwd=str(_SRC_ROOT),
            )
        except FileNotFoundError as exc:
            raise PipelineError("Nie znaleziono gst-launch-1.0 (DL Streamer nie jest zainstalowany).") from exc

        stderr_tail: collections.deque[str] = collections.deque(maxlen=_STDERR_TAIL_LINES)

        def drain_stderr() -> None:
            assert proc is not None and proc.stderr is not None
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                stderr_tail.append(line)
                log.debug("gst: %s", line)

        proc_done = lambda: proc is not None and proc.poll() is not None  # noqa: E731
        items: queue.Queue = queue.Queue(maxsize=64)

        def put(item: tuple[str, Any]) -> None:
            while not stop.is_set():
                try:
                    items.put(item, timeout=_POLL)
                    return
                except queue.Full:
                    continue

        def reader(kind: str, fd: int, splitter) -> None:
            try:
                def on_chunk(chunk: bytes) -> None:
                    for piece in splitter.feed(chunk):
                        put((kind, piece))

                _pump(fd, on_chunk, proc_done, stop)
                put((kind + "_end", splitter))
            except Exception as exc:  # noqa: BLE001
                put(("error", exc))

        threads = [
            threading.Thread(target=drain_stderr, name="evd-stderr", daemon=True),
            threading.Thread(target=reader, args=("jpeg", rd_jpg, JpegSplitter()), name="evd-jpeg", daemon=True),
            threading.Thread(target=reader, args=("json", rd_json, LineSplitter()), name="evd-json", daemon=True),
        ]
        for t in threads:
            t.start()

        pairer = FramePairer()
        ended: set[str] = set()
        while len(ended) < 2:
            if cancel_event.is_set():
                return
            try:
                kind, payload = items.get(timeout=_POLL)
            except queue.Empty:
                continue
            if kind == "jpeg":
                pairer.add_jpeg(payload)
            elif kind == "json":
                pairer.add_result(parse_result_line(payload))
            elif kind == "error":
                raise PipelineRuntimeError(f"Blad czytnika strumienia potoku: {payload}") from payload
            else:
                ended.add(kind)
                if payload.pending and not cancel_event.is_set():
                    log.warning("Strumien %s zakonczony z %d niedokonczonymi bajtami", kind, payload.pending)
            for frame in pairer.pop_ready():
                if cancel_event.is_set():
                    return
                yield frame

        assert proc is not None
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _stop_process(proc)
            rc = proc.returncode
        threads[0].join(timeout=2)
        tail = "\n".join(stderr_tail)
        if rc != 0 and not cancel_event.is_set():
            raise PipelineRuntimeError(
                f"gst-launch-1.0 zakonczyl sie kodem {rc}.\n--- stderr (ogon) ---\n{tail}",
                returncode=rc,
                stderr_tail=tail,
            )
        extra_jpeg, extra_json = pairer.unmatched
        if extra_jpeg:
            raise PipelineRuntimeError(
                f"Niespojne strumienie: {extra_jpeg} klatek JPEG bez wyniku JSON.", returncode=rc, stderr_tail=tail
            )
        if extra_json:
            log.warning("%d wynikow JSON bez klatki JPEG (potok przerwany?)", extra_json)
    finally:
        stop.set()
        if proc is not None:
            _stop_process(proc)
        for t in threads:
            t.join(timeout=2)
        if proc is not None and proc.stderr is not None:
            proc.stderr.close()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)
