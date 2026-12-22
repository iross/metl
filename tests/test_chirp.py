import math
import re
import socketserver
import threading
import warnings

import lightning.pytorch as pl
import pytest
import torch
from chirp import ChirpClient, ChirpError, ChirpProgressCallback
from lightning.pytorch.demos.boring_classes import BoringModel

COOKIE = "s3cret"


class FakeChirpServer(socketserver.ThreadingTCPServer):
    """Records commands, unescaped, and answers "0" unless told otherwise."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), FakeChirpHandler)
        self.commands: list[list[str]] = []
        self.responses: dict[str, bytes] = {}

    @property
    def reports(self) -> list[dict[str, str]]:
        """The attributes of each report; every report starts with ChirpEpoch."""
        reports = []
        for command in self.commands:
            if command[0] != "set_job_attr_delayed":
                continue
            if command[1] == "ChirpEpoch":
                reports.append({})
            reports[-1][command[1]] = command[2]
        return reports

    @property
    def events(self) -> list[str]:
        return [command[1] for command in self.commands if command[0] == "ulog"]


class FakeChirpHandler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            args = [
                re.sub(r"\\(.)", r"\1", arg, flags=re.DOTALL)
                for arg in re.split(r"(?<!\\) ", line.decode().rstrip("\n"))
            ]
            if args[0] == "cookie":
                self.wfile.write(b"0\n" if args[1] == COOKIE else b"-1\n")
                continue
            self.server.commands.append(args)
            response = self.server.responses.get(args[0], b"0\n")
            if not response:
                return
            self.wfile.write(response)


@pytest.fixture
def write_config(tmp_path, monkeypatch):
    def write(text):
        path = tmp_path / ".chirp.config"
        path.write_text(text)
        monkeypatch.setenv("_CONDOR_CHIRP_CONFIG", str(path))

    return write


@pytest.fixture
def server(write_config):
    with FakeChirpServer() as chirp_server:
        threading.Thread(target=chirp_server.serve_forever, daemon=True).start()
        write_config(f"127.0.0.1 {chirp_server.server_address[1]} {COOKIE}\n")
        yield chirp_server
        chirp_server.shutdown()


class Model(BoringModel):
    def __init__(self, loss=None):
        super().__init__()
        self.fixed_loss = loss

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)["loss"]
        return loss if self.fixed_loss is None else loss * 0 + self.fixed_loss

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", torch.tensor(0.5))


def train(interval, model=None, **trainer_args):
    options = {"max_epochs": 2, "limit_train_batches": 4, "limit_val_batches": 1}
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ChirpProgressCallback(interval)],
        **(options | trainer_args),
    )
    trainer.fit(model or Model())
    return trainer


def chirp_warnings(caught):
    return [w for w in caught if "through Chirp" in str(w.message)]


def test_client_escapes_arguments(server):
    with ChirpClient() as chirp:
        chirp.ulog("two words\\and\ta tab")
    assert server.commands == [["ulog", "two words\\and\ta tab"]]


@pytest.mark.parametrize(
    "value, literal",
    [(3, "3"), (0.25, "0.25"), (math.nan, 'real("nan")'), (-math.inf, 'real("-inf")')],
)
def test_client_sends_classad_numbers(server, value, literal):
    with ChirpClient() as chirp:
        chirp.set_job_attr_delayed("ChirpX", value)
    assert server.commands == [["set_job_attr_delayed", "ChirpX", literal]]


@pytest.mark.parametrize("config", ["", "127.0.0.1 9000", "127.0.0.1 port cookie"])
def test_client_rejects_malformed_config(write_config, config):
    write_config(config)
    with pytest.raises(ChirpError, match="cannot read the Chirp config"), ChirpClient():
        pass


def test_client_rejects_wrong_cookie(server, write_config):
    write_config(f"127.0.0.1 {server.server_address[1]} wrong")
    with pytest.raises(ChirpError, match="cookie: server returned error -1"), ChirpClient():
        pass


@pytest.mark.parametrize("response", [b"-3\n", b"what\n", b""])
def test_client_raises_on_bad_response(server, response):
    server.responses["ulog"] = response
    with pytest.raises(ChirpError, match="ulog"), ChirpClient() as chirp:
        chirp.ulog("hello")


def test_reports_every_batch_and_validation(server):
    train(interval=0)
    progress = [(int(r["ChirpEpoch"]), int(r["ChirpBatch"])) for r in server.reports]
    # the last batch of each epoch is reported again with the new validation loss
    assert progress == [(e, b) for e in (0, 1) for b in (1, 2, 3, 4, 4)]
    first, last = server.reports[0], server.reports[-1]
    assert first["ChirpMaxEpochs"] == "2"
    assert first["ChirpBatchesPerEpoch"] == "4"
    assert "ChirpTrainLoss" in first
    assert "ChirpValLoss" not in first
    assert last["ChirpValLoss"] == "0.5"
    assert server.events == ["METL training started", "METL training ended"]


def test_interval_limits_reports(server):
    train(interval=3600)
    # the first batch, then one report per validation
    assert [int(r["ChirpBatch"]) for r in server.reports] == [1, 4, 4]


def test_train_loss_is_not_scaled_by_gradient_accumulation(server):
    train(interval=0, model=Model(loss=2.0), accumulate_grad_batches=2)
    assert {r["ChirpTrainLoss"] for r in server.reports} == {"2.0"}


def test_reports_diverged_loss(server):
    train(interval=0, model=Model(loss=math.nan))
    assert server.reports[0]["ChirpTrainLoss"] == 'real("nan")'


def test_standalone_validation_is_not_reported(server):
    trainer = pl.Trainer(
        accelerator="cpu", logger=False, callbacks=[ChirpProgressCallback(0)], fast_dev_run=True
    )
    trainer.validate(Model())
    assert server.commands == []


def test_training_finishes_without_chirp(monkeypatch):
    monkeypatch.delenv("_CONDOR_CHIRP_CONFIG", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert train(interval=0).current_epoch == 2
    assert len(chirp_warnings(caught)) == 1


def test_training_finishes_when_connection_is_refused(write_config):
    with FakeChirpServer() as unused:
        port = unused.server_address[1]
    write_config(f"127.0.0.1 {port} {COOKIE}")
    with pytest.warns(UserWarning, match="cannot connect to the Chirp server"):
        assert train(interval=0).current_epoch == 2


def test_reporting_resumes_after_a_failure(server):
    server.responses["ulog"] = b""
    with pytest.warns(UserWarning, match="through Chirp"):
        train(interval=0)
    assert len(server.reports) == 10
