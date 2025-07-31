import graph_tool as gt
import logging
import os, sys
sys.path.append(os.path.abspath(os.getcwd()))
import pathlib
import warnings
import pytorch_lightning.loggers
import torch
import hydra
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.warnings import PossibleUserWarning
from src import utils

from diffusion.extra_features import DummyExtraFeatures
from src.gbd_utils.loader import load_model, load_model_from_ckpt, tune_model_from_ckpt
from src.gbd_utils.evaluate import EVAL_METRICS

from analysis.visualization import NonMolecularVisualization
from src.datasets.grids_dataset import GridsGraphDataModule, GridsDatasetInfos


warnings.filterwarnings("ignore", category=PossibleUserWarning)


def get_resume(cfg, model_kwargs):
    """ Resumes a run. It loads previous config without allowing to update keys (used for testing). """
    saved_cfg = cfg.copy()
    name = cfg.general.name + '_resume'
    resume = cfg.general.test_only

    model = load_model_from_ckpt(cfg, **model_kwargs)

    new_cfg = model.cfg

    for category in cfg:
        for arg in cfg[category]:
            if arg not in new_cfg[category]:
                continue
            else:
                new_cfg[category][arg] = cfg[category][arg]

    cfg.general.test_only = resume
    new_cfg.general.name = new_cfg.general.name + '_resume'

    new_cfg = utils.update_config_with_new_keys(new_cfg, saved_cfg)

    return new_cfg, model


@hydra.main(version_base='1.3', config_path='../configs/experiment/', config_name='grids.yaml')
def main(cfg: DictConfig):
    dataset_config = cfg["dataset"]
    if dataset_config["name"] in ['grids']:

        datamodule = GridsGraphDataModule(cfg)
        dataset_infos = GridsDatasetInfos(datamodule, dataset_config)

        extra_features = DummyExtraFeatures()
        domain_features = DummyExtraFeatures()

        dataset_infos.compute_input_output_dims(datamodule=datamodule, extra_features=extra_features,
                                                    domain_features=domain_features, cfg=cfg)

        model_kwargs = {'dataset_infos': dataset_infos}

    else:
        raise NotImplementedError("Unknown dataset {}".format(cfg["dataset"]))

    utils.create_folders(cfg)

    model = load_model(cfg=cfg, **model_kwargs)

    callbacks = []
    if cfg.train.save_model:
        checkpoint_callback = ModelCheckpoint(dirpath=f"checkpoints/{cfg.general.name}",
                                              filename='{epoch}',
                                              save_top_k=-1,
                                              every_n_epochs=20)
        last_ckpt_save = ModelCheckpoint(dirpath=f"checkpoints/{cfg.general.name}", filename='{epoch}', every_n_epochs=1)
        callbacks.append(last_ckpt_save)
        callbacks.append(checkpoint_callback)

    name = cfg.general.name
    if name == 'debug':
        print("[WARNING]: Run is called 'debug' -- it will run with fast_dev_run. ")

    trainer = Trainer(strategy="ddp_find_unused_parameters_true",  # Needed to load old checkpoints
                      accelerator='gpu',  # if use_gpu else 'cpu',
                      devices=cfg.general.gpus,  # if use_gpu else 1,
                      max_epochs=cfg.train.n_epochs,
                      check_val_every_n_epoch=cfg.general.check_val_every_n_epochs,
                      fast_dev_run=cfg.general.name == 'debug',
                      enable_progress_bar=False,
                      callbacks=callbacks,
                      log_every_n_steps=50 if name != 'debug' else 1,
                      logger = [])

    if not cfg.general.test_only:
        trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.general.resume)
        if cfg.general.name not in ['debug', 'test']:
            trainer.test(model, datamodule=datamodule)
    else:
        # Start by evaluating test_only_path
        trainer.test(model, datamodule=datamodule, ckpt_path=cfg.general.test_only)
        if cfg.general.evaluate_all_checkpoints:
            directory = pathlib.Path(cfg.general.test_only).parents[0]
            print("Directory:", directory)
            files_list = os.listdir(directory)
            for file in files_list:
                if '.ckpt' in file:
                    ckpt_path = os.path.join(directory, file)
                    if ckpt_path == cfg.general.test_only:
                        continue
                    print("Loading checkpoint", ckpt_path)
                    trainer.test(model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
