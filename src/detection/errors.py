"""Wyjatki publicznego API potoku (detection.api), przeznaczone do przechwytywania przez backend."""

from __future__ import annotations


class PipelineError(RuntimeError):
    """Bazowy blad potoku analizy. Komunikat jest czytelny dla uzytkownika/logow."""


class ModelMissingError(PipelineError):
    """Brakuje pliku modelu (IR .xml/.bin, labels, model-proc). Uzytkownik musi go skopiowac/wyeksportowac."""


class InputUnreadableError(PipelineError):
    """Plik MP4 nie istnieje, nie jest plikiem lub nie da sie go odczytac."""


class PipelineRuntimeError(PipelineError):
    """gst-launch-1.0 zakonczyl sie bledem albo strumienie wyjsciowe sa niespojne."""

    def __init__(self, message: str, returncode: int | None = None, stderr_tail: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_tail = stderr_tail
