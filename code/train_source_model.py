"""training source model to predict rosetta energies"""

import os
import sys
import warnings
from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import timedelta
from os.path import basename, isfile, join
from typing import Union

import lightning.pytorch as pl
import torch
import torch.distributed
import wandb
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    RichModelSummary,
)
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.plugins.environments import TorchElasticEnvironment
from lightning.pytorch.strategies import DDPStrategy

try:
    from . import models, tasks, utils
    from .chirp import ChirpProgressCallback
    from .datamodules import RosettaDataModule
    from .training_utils import (
        BestMetricLogger,
        CondorStopping,
        DistributedRunInfo,
        batch_limit,
        str_to_bool,
        create_log_dir,
        get_next_version,
        save_metrics_ptl,
    )
except ImportError:
    import models
    import tasks
    import utils
    from chirp import ChirpProgressCallback
    from datamodules import RosettaDataModule
    from training_utils import (
        BestMetricLogger,
        CondorStopping,
        DistributedRunInfo,
        batch_limit,
        str_to_bool,
        create_log_dir,
        get_next_version,
        save_metrics_ptl,
    )


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """this is a custom ModelCheckpoint that saves the best model paths as relative paths.
    this was necessary for loading checkpoints on HTCondor  where the abs path to the log directory changes.
    later versions of PyTorch Lightning might do this by default, so this class may not be necessary anymore.
    will need to check when updating to a newer version of PyTorch Lightning."""

    def __init__(self, dirpath, *args, **kwargs):
        super(ModelCheckpoint, self).__init__(dirpath, *args, **kwargs)

        # the default init function calls dirpath = os.path.realpath(dirpath)
        # we're just going to use the relative path...
        self.dirpath = os.path.relpath(dirpath)

    def to_rel(self, abs_path):
        if abs_path == "":
            return abs_path
        else:
            return join(self.dirpath, basename(abs_path))

    # for compatability with old checkpoints that used an absolute dirpath, need to modify
    # the checkpoint's state_dict to change it to relative when it gets loaded from disk
    def load_state_dict(self, state_dict):
        dirpath_from_ckpt = state_dict.get("dirpath", self.dirpath)
        if not os.path.isabs(dirpath_from_ckpt):
            # already have a relative path from checkpoint, just run standard load_state_dict
            super(ModelCheckpoint, self).load_state_dict(state_dict)
        else:
            # we have an absolute path from checkpoint, convert state to relative paths if suffixes match
            # essentially checking if the absolute path in the checkpoint ends with
            # the relative path from the new ModelCheckpoint object... if so, assume same dirpath
            suffix = os.path.commonprefix(
                [state_dict["dirpath"][::-1], self.dirpath[::-1]]
            )[::-1]
            if suffix != self.dirpath:
                warnings.warn(
                    f"The dirpath has changed from {dirpath_from_ckpt!r} to {self.dirpath!r},"
                    " therefore `best_model_score`, `kth_best_model_path`, `kth_value`, `last_model_path` and"
                    " `best_k_models` won't be reloaded. Only `best_model_path` will be reloaded."
                )
            else:
                state_dict["dirpath"] = self.dirpath
                self.best_model_score = state_dict["best_model_score"]
                self.kth_best_model_path = self.to_rel(
                    state_dict.get("kth_best_model_path", self.kth_best_model_path)
                )
                self.kth_value = state_dict.get("kth_value", self.kth_value)
                self.best_k_models = {
                    self.to_rel(k): v
                    for k, v in state_dict.get(
                        "best_k_models", self.best_k_models
                    ).items()
                }
                self.last_model_path = self.to_rel(
                    state_dict.get("last_model_path", self.last_model_path)
                )
                self.best_model_path = self.to_rel(state_dict["best_model_path"])


def create_log_dir_version(log_dir):
    # figure out version number for this run (in case we are resuming a check-pointed run)
    version = get_next_version(log_dir)
    print("This is version: {}".format(version))

    # the log directory for this version
    log_dir_version = join(log_dir, "version_{}".format(version))
    os.makedirs(log_dir_version, exist_ok=True)
    print("Version-specific logs will be saved to: {}".format(log_dir_version))

    return version, log_dir_version


def get_checkpoint_path(log_dir):
    import glob
    import re

    checkpoint_dir = join(log_dir, "checkpoints")

    # Look for versioned last-v*.ckpt files first
    pattern = join(checkpoint_dir, "last-v*.ckpt")
    versioned_ckpts = glob.glob(pattern)

    if versioned_ckpts:
        # Extract version numbers and find the highest
        version_pattern = re.compile(r"last-v(\d+)\.ckpt")
        max_version = -1
        max_ckpt = None

        for ckpt in versioned_ckpts:
            match = version_pattern.search(os.path.basename(ckpt))
            if match:
                version = int(match.group(1))
                if version > max_version:
                    max_version = version
                    max_ckpt = ckpt

        if max_ckpt:
            print("Found checkpoint, resuming training from: {}".format(max_ckpt))
            return max_ckpt

    # Fall back to last.ckpt
    last_ckpt = join(checkpoint_dir, "last.ckpt")
    if isfile(last_ckpt):
        print("Found checkpoint, resuming training from: {}".format(last_ckpt))
        return last_ckpt

    # No checkpoint found
    print("No checkpoint found, training from scratch")
    return None


def init_loggers(
    log_dir: str,
    my_uuid: str,
    use_wandb: bool,
    wandb_online: bool,
    wandb_project: str,
    version: Union[int, None],
) -> Union[tuple[WandbLogger, CSVLogger], CSVLogger]:
    # set up loggers for training
    csv_logger = CSVLogger(save_dir=log_dir, name="", version=version)

    if use_wandb:
        wandb_logger = WandbLogger(
            save_dir=log_dir,
            id=my_uuid,
            name=my_uuid,
            offline=not wandb_online,
            project=wandb_project,
            settings=wandb.Settings(symlink=False),
        )
        loggers = (wandb_logger, csv_logger)
        return loggers

    else:
        return csv_logger


def get_encoding(args):
    if args.encoding == "auto":
        # for backwards compatibility with old approach of choosing encoding based on model type
        # this can be removed in future versions
        if args.model_name in ["linear", "fully_connected", "cnn"]:
            encoding = "one_hot"
        elif args.model_name in ["transformer_encoder", "cnn2"]:
            encoding = "int_seqs"
        else:
            raise ValueError(
                "unknown encoding for model name: {}".format(args.model_name)
            )
    else:
        encoding = args.encoding
    return encoding


@dataclass(frozen=True)
class DistributedConfig:
    """Where this process sits in the run, before the Trainer exists.

    Attributes:
        global_rank: rank of this process across all nodes.
        world_size: total number of training processes across all nodes.
        devices: value for Trainer(devices=...).
        num_nodes: value for Trainer(num_nodes=...).
        torchrun: True when every process was started by torchrun, False when Lightning
            starts the local ranks > 0 itself.
    """

    global_rank: int
    world_size: int
    devices: Union[int, str]
    num_nodes: int
    torchrun: bool

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def requires_uuid(self) -> bool:
        # local rank 0 hands the run UUID to the ranks Lightning starts on the same node.
        # torchrun ranks and ranks on other nodes have no such handoff: they find the
        # log directory from --uuid on their own filesystem
        return self.is_distributed and (self.torchrun or self.num_nodes > 1)


def get_distributed_config(num_nodes: int, accelerator: str) -> DistributedConfig:
    """Determine rank and world size from torchrun's environment, or from num_nodes.

    Under torchrun, WORLD_SIZE and LOCAL_WORLD_SIZE define the run and num_nodes is
    ignored. Otherwise Lightning launches one process per local GPU on each of num_nodes.
    """
    if TorchElasticEnvironment.detect():
        world_size = int(os.environ["WORLD_SIZE"])
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        return DistributedConfig(
            global_rank=int(os.environ["RANK"]),
            world_size=world_size,
            devices=local_world_size,
            num_nodes=world_size // local_world_size,
            torchrun=True,
        )

    local_devices = torch.cuda.device_count() if accelerator == "gpu" else 1
    node_rank = int(os.getenv("NODE_RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    return DistributedConfig(
        global_rank=node_rank * local_devices + local_rank,
        world_size=num_nodes * local_devices,
        devices="auto",
        num_nodes=num_nodes,
        torchrun=False,
    )


def setup_log_dir(
    args, dist: DistributedConfig
) -> tuple[str, str, Union[int, None], Union[str, None]]:
    """Find or create this run's log directory.

    Global rank 0 creates the UUID, the version directory and args.txt. Ranks started by
    Lightning on rank 0's node read them from rank 0's environment. All other ranks derive
    the log directory from --uuid on their own filesystem and get no version directory,
    because only global rank 0 writes logs.

    Returns:
        (uuid, log_dir, version, log_dir_version); the last two are None on ranks that
        never write logs.
    """
    if dist.global_rank == 0:
        my_uuid, log_dir = create_log_dir(args.log_dir_base, args.uuid)
        # a new version is created every time this model UUID run is restarted
        version, log_dir_version = create_log_dir_version(log_dir)
        utils.save_args(
            vars(args), join(log_dir_version, "args.txt"), ignore=["cluster", "process"]
        )
        # Lightning's launcher re-runs this script for local ranks > 0 with this environment
        os.environ["PL_LOG_DIR"] = log_dir
        os.environ["PL_UUID"] = my_uuid
        os.environ["PL_VERSION"] = str(version)
        os.environ["PL_LOG_DIR_VERSION"] = log_dir_version
        return my_uuid, log_dir, version, log_dir_version

    if "PL_UUID" in os.environ:
        return (
            os.environ["PL_UUID"],
            os.environ["PL_LOG_DIR"],
            int(os.environ["PL_VERSION"]),
            os.environ["PL_LOG_DIR_VERSION"],
        )

    if args.uuid is None:
        raise ValueError(
            f"rank {dist.global_rank} has no run UUID: PL_LOG_DIR/PL_UUID are not set by "
            "rank 0 and --uuid was not given. Pass the same --uuid to every node."
        )
    my_uuid, log_dir = create_log_dir(args.log_dir_base, args.uuid)
    return my_uuid, log_dir, None, None


def main(args):
    # random seed
    pl.seed_everything(args.random_seed)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    dist = get_distributed_config(args.num_nodes, accelerator)
    if dist.requires_uuid and args.uuid is None:
        sys.exit(
            f"Multi-node runs need a run UUID shared by all nodes (world size {dist.world_size}, "
            f"{dist.num_nodes} node(s), torchrun={dist.torchrun}). Pass --uuid <id> with the "
            "same value on every node."
        )
    strategy = "ddp" if dist.is_distributed else None
    if strategy == "ddp":
        print(
            f"World size {dist.world_size} across {dist.num_nodes} node(s), using DDP",
            flush=True,
        )

    my_uuid, log_dir, version, log_dir_version = setup_log_dir(args, dist)

    # are we resuming from checkpoint, and if so, what is the checkpoint path
    # assumes the latest checkpoint is called last.ckpt saved in the checkpoints directory
    ckpt_path = get_checkpoint_path(log_dir)

    # set up loggers for training
    loggers = init_loggers(
        log_dir, my_uuid, args.use_wandb, args.wandb_online, args.wandb_project, version
    )

    # set up the datamodule
    encoding = get_encoding(args)
    dm = RosettaDataModule(
        ds_fn=args.ds_fn,
        encoding=encoding,
        target_group=args.target_group,
        target_names=args.target_names,
        target_names_exclude=args.target_names_exclude,
        split_dir=args.split_dir,
        train_name=args.train_name,
        val_name=args.val_name,
        test_name=args.test_name,
        batch_size=args.batch_size,
        enable_distributed_sampler=True if strategy == "ddp" else False,
        enable_pdb_sampler=True,
        use_padding_collate_fn=False,
        num_workers=args.num_cpus,
    )

    # set up the RosettaTask
    # pass in arguments from the datamodule that are important for model construction
    # other important args, like model_name, learning_rate, etc., are in the argparse args object
    task = tasks.RosettaTask(
        num_tasks=dm.num_tasks,
        num_tokens=dm.num_tokens,
        aa_seq_len=dm.aa_seq_len,
        aa_encoding_len=dm.aa_encoding_len,
        seq_encoding_len=dm.seq_encoding_len,
        pdb_fns=dm.unique_pdb_fns,
        example_input_array=dm.example_input_array,
        **vars(args),
    )

    # set up callbacks
    callbacks = [
        BestMetricLogger(metric="val_loss", mode="min"),
        RichModelSummary(max_depth=-1),
        LearningRateMonitor(),
        DistributedRunInfo(),
    ]

    if args.early_stopping:
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=args.es_min_delta,
            patience=args.es_patience,
            verbose=True,
            mode="min",
        )
        callbacks.append(early_stop_callback)

    if args.condor_checkpoint_every_n_epochs > 0:
        condor_stopping_callback = CondorStopping(
            every_n_epochs=args.condor_checkpoint_every_n_epochs
        )
        callbacks.append(condor_stopping_callback)

    if args.chirp_interval > 0:
        callbacks.append(ChirpProgressCallback(interval=args.chirp_interval))

    # checkpoints
    checkpoint_callback = ModelCheckpoint(
        dirpath=join(log_dir, "checkpoints"),
        filename="{epoch}-{step}-{val_loss:.2f}",
        monitor="val_loss",
        save_last=True,
        save_top_k=5,
        mode="min",
        auto_insert_metric_name=True,
        every_n_epochs=1,
    )
    callbacks.append(checkpoint_callback)

    # checkpoints at regular intervals (every 1 hour)
    checkpoint_callback_2 = ModelCheckpoint(
        dirpath=join(log_dir, "checkpoints", "time_checkpoints"),
        train_time_interval=timedelta(hours=1),
    )
    callbacks.append(checkpoint_callback_2)

    # set trainer strategy to find_unused_params false in case of DDP
    trainer_strategy = strategy
    if trainer_strategy == "ddp":
        trainer_strategy = DDPStrategy(find_unused_parameters=False)

    # set up wandb to log gradients, parameter histograms
    if args.use_wandb and args.wandb_log_grads:
        loggers[0].watch(task, log="all", log_freq=args.grad_log_freq)

    # set up the trainer
    trainer = pl.Trainer(
        default_root_dir=log_dir,
        callbacks=callbacks,
        logger=loggers,
        accelerator=accelerator,
        devices=dist.devices,
        strategy=trainer_strategy if trainer_strategy is not None else "auto",
        use_distributed_sampler=False,
        max_epochs=args.max_epochs,
        min_epochs=getattr(args, "min_epochs", None),
        gradient_clip_val=getattr(args, "gradient_clip_val", None),
        precision=getattr(args, "precision", "32-true"),
        accumulate_grad_batches=getattr(args, "accumulate_grad_batches", 1),
        fast_dev_run=getattr(args, "fast_dev_run", False),
        limit_train_batches=getattr(args, "limit_train_batches", 1.0),
        limit_val_batches=getattr(args, "limit_val_batches", 1.0),
        limit_test_batches=getattr(args, "limit_test_batches", 1.0),
        num_nodes=dist.num_nodes,
        num_sanity_val_steps=getattr(args, "num_sanity_val_steps", 2),
        log_every_n_steps=getattr(args, "log_every_n_steps", 50),
        val_check_interval=getattr(args, "val_check_interval", 1.0),
        enable_progress_bar=getattr(args, "enable_progress_bar", True),
    )

    # run training
    trainer.fit(task, datamodule=dm, ckpt_path=ckpt_path)

    # destroy the DDP process group after training -- everything from here should just run on 1 GPU
    if strategy == "ddp":
        torch.distributed.destroy_process_group()

    # did we stop due to condor checkpoint stopping?
    if (args.condor_checkpoint_every_n_epochs > 0) and condor_stopping_callback.stopped:
        # I believe this only happens on rank 0 because the process group is destroyed above after fit
        # exit with code 85
        sys.exit(85)

    # print out best checkpoint paths
    print(checkpoint_callback.best_model_path)
    print(checkpoint_callback.best_model_score)

    # run test set
    # https://github.com/PyTorchLightning/pytorch-lightning/issues/8375
    if strategy == "ddp":
        # torch.distributed.destroy_process_group()
        if trainer.is_global_zero:
            trainer = pl.Trainer(
                accelerator=accelerator,
                devices=1,
                strategy="auto",
                logger=loggers,
                default_root_dir=log_dir,
                limit_test_batches=args.limit_test_batches,
            )
            try:
                model = tasks.RosettaTask.load_from_checkpoint(
                    checkpoint_callback.best_model_path
                )
            except:
                print(
                    f"Couldn't find {checkpoint_callback.best_model_path}. Trying to load from {ckpt_path} instead."
                )
                model = tasks.RosettaTask.load_from_checkpoint(ckpt_path)
            test_metrics = trainer.test(model, datamodule=dm)

    else:
        try:
            test_metrics = trainer.test(ckpt_path="best", datamodule=dm)
        except:
            print(
                f"Couldn't find best model path. Trying to load from {ckpt_path} instead."
            )
            test_metrics = trainer.test(ckpt_path=ckpt_path, datamodule=dm)

    if trainer.is_global_zero:
        # save metrics and losses (*at the best epoch*) to csv
        save_metrics_ptl(
            checkpoint_callback.best_model_path,
            checkpoint_callback.best_model_score,
            test_metrics,
            log_dir_version,
        )


if __name__ == "__main__":
    parser = ArgumentParser(add_help=True)

    # Program args
    parser.add_argument("--random_seed", help="random seed", type=int, default=1)

    # early stopping
    parser.add_argument(
        "--early_stopping",
        help="set this flag to enable early stopping",
        action="store_true",
    )
    parser.add_argument(
        "--es_patience",
        help="number of epochs allowance for early stopping",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--es_min_delta",
        help="the min amount by which the loss must decrease. if the loss does not decrease by this "
        "amount for the given allowance of epochs, then training is considered complete",
        type=float,
        default=0.001,
    )

    # HTCondor args
    parser.add_argument(
        "--cluster",
        help="cluster (when running on HTCondor)",
        type=str,
        default="local",
    )
    parser.add_argument(
        "--process",
        help="process (when running on HTCondor)",
        type=str,
        default="local",
    )
    parser.add_argument(
        "--github_tag",
        help="github tag for current run",
        type=str,
        default="no_github_tag",
    )
    parser.add_argument(
        "--num_cpus",
        help="Number of CPUs requested when launching jobs on HTCondor",
        type=int,
        default=4,
    )

    # additional args
    parser.add_argument(
        "--log_dir_base",
        help="log directory base",
        type=str,
        default="output/training_logs",
    )
    parser.add_argument(
        "--uuid",
        help="model uuid to resume from or custom uuid to use from scratch",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--condor_checkpoint_every_n_epochs",
        help="how often to perform a condor checkpoint (exit with code 85)",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--chirp_interval",
        help="seconds between progress reports to the HTCondor access point (0 disables them)",
        type=float,
        default=0,
    )

    # wandb args
    parser.add_argument(
        "--use_wandb", action="store_true", help="use wandb for logging"
    )
    parser.add_argument("--no_use_wandb", dest="use_wandb", action="store_false")
    parser.set_defaults(use_wandb=True)
    parser.add_argument("--wandb_online", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="metl")
    parser.add_argument(
        "--wandb_log_grads",
        default=False,
        action="store_true",
        help="whether to log gradients and parameter histograms to weights&biases",
    )
    parser.add_argument(
        "--grad_log_freq", default=500, type=int, help="log frequency for gradients"
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="default",
        help="dummy arg to make wandb tracking and filtering easier",
    )

    # add data specific args
    parser = RosettaDataModule.add_data_specific_args(parser)

    # add task-specific specific args
    parser = tasks.RosettaTask.add_model_specific_args(parser)

    # trainer options
    parser.add_argument(
        "--max_epochs", type=int, default=100, help="max number of epochs to train"
    )
    parser.add_argument(
        "--min_epochs", type=int, default=None, help="min number of epochs to train"
    )
    parser.add_argument(
        "--gradient_clip_val", type=float, default=None, help="gradient clipping value"
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="32-true",
        help="floating point precision (e.g. 32-true, 16-mixed, bf16-mixed)",
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="accumulate gradients over N batches",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        default=False,
        help="run 1 train, val, test batch for debugging",
    )
    parser.add_argument(
        "--limit_train_batches",
        type=batch_limit,
        default=1.0,
        help="train batches to use: a fraction (float) or a count (int)",
    )
    parser.add_argument(
        "--limit_val_batches",
        type=batch_limit,
        default=1.0,
        help="val batches to use: a fraction (float) or a count (int)",
    )
    parser.add_argument(
        "--limit_test_batches",
        type=batch_limit,
        default=1.0,
        help="test batches to use: a fraction (float) or a count (int)",
    )
    parser.add_argument(
        "--num_nodes",
        type=int,
        default=1,
        help="number of nodes for distributed training (ignored under torchrun, which sets it)",
    )
    parser.add_argument(
        "--num_sanity_val_steps", type=int, default=2, help="number of sanity val steps"
    )
    parser.add_argument(
        "--log_every_n_steps", type=int, default=50, help="log every N steps"
    )
    parser.add_argument(
        "--val_check_interval",
        type=float,
        default=1.0,
        help="how often to run validation",
    )
    parser.add_argument(
        "--enable_progress_bar",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="enable the progress bar (pass false to disable)",
    )

    # figure out which model to use
    # need to have this additional argument parser line to add the fromfile_prefix_chars
    # this lets us specify the model_name in the file along with model specific args
    parser = ArgumentParser(parents=[parser], fromfile_prefix_chars="@", add_help=False)
    parser.add_argument(
        "--model_name", type=str, choices=[m.name for m in list(models.Model)]
    )

    # this line is key to pull the model name
    temp_args, _ = parser.parse_known_args()

    # add the model-specific arguments for the given model_name, if add_model_specific_args() exists
    add_args_op = getattr(
        models.Model[temp_args.model_name].cls, "add_model_specific_args", None
    )
    if callable(add_args_op):
        parser = add_args_op(parser)

    # finally, make sure we can use args from file (can't do this before because it gets overwritten)
    parser = ArgumentParser(parents=[parser], fromfile_prefix_chars="@", add_help=False)

    parsed_args = parser.parse_args()

    main(parsed_args)
