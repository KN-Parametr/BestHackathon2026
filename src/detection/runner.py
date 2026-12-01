"""Uruchamianie potoku GStreamer + Intel DL Streamer z poprawną obsługą EOS i błędów."""

from __future__ import annotations

import signal
import sys
import time


def run_pipeline(pipeline_str: str) -> int:
    """Uruchamia potok z łańcucha Gst.parse_launch i zwraca kod wyjścia (0 = sukces)."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import GLib, Gst

    Gst.init(None)

    print("\n=== Uruchamiany potok Intel DL Streamer (Etap A) ===")
    print(pipeline_str)
    print("====================================================\n", flush=True)

    pipeline = Gst.parse_launch(pipeline_str)
    loop = GLib.MainLoop()
    exit_code = 0

    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_message(_bus, message):
        nonlocal exit_code
        msg_type = message.type
        if msg_type == Gst.MessageType.EOS:
            print("\n[INFO] Otrzymano EOS — potok zakończył przetwarzanie wideo.", flush=True)
            loop.quit()
        elif msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"\n[ERROR] Błąd potoku GStreamer: {err}", file=sys.stderr)
            if debug:
                print(f"[DEBUG] {debug}", file=sys.stderr)
            exit_code = 1
            loop.quit()
        elif msg_type == Gst.MessageType.WARNING:
            warn, _debug = message.parse_warning()
            print(f"[WARN] {warn}", file=sys.stderr)

    bus.connect("message", on_message)

    def handle_stop(_sig, _frame):
        print("\n[INFO] Zatrzymywanie — wysyłam EOS, aby poprawnie zamknąć plik MP4...", flush=True)
        pipeline.send_event(Gst.Event.new_eos())

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    start_ts = time.perf_counter()
    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        print("[ERROR] Nie udało się uruchomić potoku (StateChangeReturn.FAILURE).", file=sys.stderr)
        pipeline.set_state(Gst.State.NULL)
        return 1

    try:
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
        elapsed = time.perf_counter() - start_ts
        print(f"[INFO] Całkowity czas działania potoku: {elapsed:.2f} s", flush=True)

    return exit_code
