"""Report training progress to the HTCondor access point through Chirp.

The HTCondor starter that runs a job also runs a small Chirp server for it, and names a file
holding "<host> <port> <cookie>" in $_CONDOR_CHIRP_CONFIG. The protocol is one text command per
line, each answered by an integer that is negative on error.
"""

import math
import os
import re
import socket
import time
import warnings
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch import Callback
from lightning.pytorch.trainer.states import TrainerFn

_ESCAPED = re.compile(r"([\\ \t\r\n])")
_MAX_RESPONSE_BYTES = 5120


class ChirpError(Exception):
    """The Chirp server could not be reached, or refused a command."""


def quote(text: str) -> str:
    """Escapes text as one Chirp command argument."""
    return _ESCAPED.sub(r"\\\1", text)


def classad_number(value: int | float) -> str:
    """Formats a number as a ClassAd expression; bare nan and inf would be attribute names."""
    if math.isfinite(value):
        return repr(value)
    return f'real("{value}")'


class ChirpClient:
    """One authenticated connection to the starter's Chirp server, used as a context manager.

    Every method raises ChirpError on failure.
    """

    def __init__(self, timeout: float = 5.0):
        self._timeout = timeout

    def __enter__(self) -> "ChirpClient":
        path = os.environ.get("_CONDOR_CHIRP_CONFIG")
        if not path:
            raise ChirpError("$_CONDOR_CHIRP_CONFIG is not set (not an HTCondor job?)")
        try:
            host, port, cookie = Path(path).read_text().split()
            address = (host, int(port))
        except (OSError, ValueError) as exc:
            raise ChirpError(f"cannot read the Chirp config {path}: {exc}") from exc
        try:
            self._sock = socket.create_connection(address, timeout=self._timeout)
        except OSError as exc:
            raise ChirpError(f"cannot connect to the Chirp server at {host}:{port}: {exc}") from exc
        try:
            self._command(f"cookie {cookie}")
        except ChirpError:
            self._sock.close()
            raise
        return self

    def __exit__(self, *exc_info) -> None:
        self._sock.close()

    def set_job_attr_delayed(self, name: str, value: int | float) -> None:
        """Sets a job attribute, sent with the starter's next periodic update.

        HTCondor's default configuration only accepts names starting with "Chirp".
        """
        self._command(f"set_job_attr_delayed {quote(name)} {quote(classad_number(value))}")

    def ulog(self, text: str) -> None:
        """Writes text to the job's event log."""
        self._command(f"ulog {quote(text)}")

    def _command(self, line: str) -> None:
        name = line.split(" ", 1)[0]
        try:
            self._sock.sendall(line.encode() + b"\n")
            response = self._read_line()
            code = int(response)
        except (OSError, ValueError) as exc:
            raise ChirpError(f"{name}: {exc}") from exc
        if code < 0:
            raise ChirpError(f"{name}: server returned error {code}")

    def _read_line(self) -> str:
        data = b""
        while not data.endswith(b"\n"):
            chunk = self._sock.recv(1)
            if not chunk:
                raise OSError("the server closed the connection")
            data += chunk
            if len(data) > _MAX_RESPONSE_BYTES:
                raise OSError("response too long")
        return data.decode(errors="replace").strip()


class ChirpProgressCallback(Callback):
    """Sends training progress to the access point as Chirp* job attributes.

    Reports from rank 0 at most every `interval` seconds during training, and after every
    validation. The start and end of training are also written to the job's event log. Each
    report uses its own connection, so reporting recovers from temporary failures. Failures
    never stop training; only the first one is warned about.
    """

    def __init__(self, interval: float):
        super().__init__()
        self.interval = interval
        self._last_report = -math.inf
        self._batch = 0
        self._losses: dict[str, float] = {}
        self._warned = False

    def on_train_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        self._log_event(trainer, "METL training started")

    def on_train_batch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs, batch, batch_idx
    ) -> None:
        self._batch = batch_idx + 1
        if time.monotonic() - self._last_report < self.interval:
            return
        # Lightning divides the returned loss by accumulate_grad_batches
        loss = outputs["loss"].item() * trainer.accumulate_grad_batches
        self._losses["ChirpTrainLoss"] = loss
        self._report(trainer)

    def on_validation_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        if trainer.sanity_checking or trainer.state.fn != TrainerFn.FITTING:
            return
        if "val_loss" in trainer.callback_metrics:
            self._losses["ChirpValLoss"] = trainer.callback_metrics["val_loss"].item()
        self._report(trainer)

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        self._log_event(trainer, "METL training ended")

    def _report(self, trainer: "pl.Trainer") -> None:
        self._last_report = time.monotonic()
        attributes = {
            "ChirpEpoch": trainer.current_epoch,
            "ChirpMaxEpochs": trainer.max_epochs,
            "ChirpBatch": self._batch,
            "ChirpBatchesPerEpoch": trainer.num_training_batches,
            **self._losses,
        }

        def send(chirp: ChirpClient) -> None:
            for name, value in attributes.items():
                chirp.set_job_attr_delayed(name, value)

        self._send(trainer, send)

    def _log_event(self, trainer: "pl.Trainer", text: str) -> None:
        self._send(trainer, lambda chirp: chirp.ulog(text))

    def _send(self, trainer: "pl.Trainer", send) -> None:
        if not trainer.is_global_zero:
            return
        try:
            with ChirpClient() as chirp:
                send(chirp)
        except ChirpError as exc:
            if not self._warned:
                warnings.warn(f"could not report progress through Chirp: {exc}", stacklevel=2)
                self._warned = True
