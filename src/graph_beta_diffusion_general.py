import math
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import time
import wandb
import os
from contextlib import contextmanager
from tqdm import tqdm
from src.models.transformer_model import GraphTransformer
from matplotlib.colors import LinearSegmentedColormap
from src.diffusion import diffusion_utils
from src.metrics.train_metrics import TrainLossBeta
from src import utils
import pickle
from random import sample

from src.gbd_utils.loader import build_ema, save_ema, load_ema, load_general_graph_list

# Import GDSS utils
from src.gdss_utils.utils.mol_utils import *
from src.gdss_utils.utils.graph_utils import *
from src.gdss_utils.utils.loader import *
from src.gdss_utils.evaluation.stats import *
import logging

# Import Beta utils
from src.gbd_utils.precondition import PreConditionMoudle
from src.gbd_utils.concentration import GeneralGraphConcentrationModule
from src.gbd_utils.graph_utils import *

from src.models.lstmAE import LSTM_AE


EPS = torch.finfo(torch.float32).eps
MIN = torch.finfo(torch.float32).tiny
MAX = torch.finfo(torch.float32).max

class myloggger(object):
    def __init__(self, file_path):
        self.file_path = file_path

    def info(self, messages):
        with open(self.file_path, 'a') as f:
            f.writelines(messages)


class GraphBetaDiffusion(pl.LightningModule):
    def __init__(self, cfg, dataset_infos, eval_metrics=None):
        super().__init__()

        input_dims = dataset_infos.input_dims
        output_dims = dataset_infos.output_dims
        nodes_dist = dataset_infos.nodes_dist
        self.degree_counts = dataset_infos.degree_counts

        self.cfg = cfg
        self.name = cfg.general.name
        self.model_dtype = torch.float32
        self.T = cfg.model.diffusion_steps

        self.max_feat_num = cfg.model.max_feat_num

        self.Xdim = input_dims['X']
        self.Edim = input_dims['E']
        self.ydim = input_dims['y']
        self.Xdim_output = output_dims['X']
        self.Edim_output = output_dims['E']
        self.ydim_output = output_dims['y']
        self.node_dist = nodes_dist

        self.dataset_info = dataset_infos

        self.train_loss = TrainLossBeta(self.cfg.model.lambda_train)

        output_dims_exst = output_dims.copy()
        output_dims_attr = output_dims.copy()
        output_dims_time = output_dims.copy()
        output_dims_exst["X"] = 1
        output_dims_exst["E"] = 1
        output_dims_attr["X"] = 1
        output_dims_attr["E"] = 2 if "14" not in cfg.dataset.name else 3
        output_dims_time["X"] = 32
        output_dims_time["E"] = 3 if "14" not in cfg.dataset.name else 4

        input_dims_exst = input_dims.copy()
        input_dims_attr = input_dims.copy()
        input_dims_time = input_dims.copy()
        input_dims_exst["X"] = 1
        input_dims_exst["E"] = 1
        input_dims_attr["X"] = 1
        input_dims_attr["E"] = 3 if "14" not in cfg.dataset.name else 4
        input_dims_time["X"] = 33
        input_dims_time["E"] = 3 if "14" not in cfg.dataset.name else 4

        self.model_exst = GraphTransformer(n_layers=cfg.model.n_layers,
                                      input_dims=input_dims_exst,
                                      hidden_mlp_dims=cfg.model.hidden_mlp_dims,
                                      hidden_dims=cfg.model.hidden_dims,
                                      output_dims=output_dims_exst,
                                      act_fn_in=nn.ReLU(),
                                      act_fn_out=nn.ReLU())

        self.model_attr = GraphTransformer(n_layers=cfg.model.n_layers,
                                      input_dims=input_dims_attr,
                                      hidden_mlp_dims=cfg.model.hidden_mlp_dims,
                                      hidden_dims=cfg.model.hidden_dims,
                                      output_dims=output_dims_attr,
                                      act_fn_in=nn.ReLU(),
                                      act_fn_out=nn.ReLU())

        self.model_time = GraphTransformer(n_layers=cfg.model.n_layers,
                                      input_dims=input_dims_time,
                                      hidden_mlp_dims=cfg.model.hidden_mlp_dims,
                                      hidden_dims=cfg.model.hidden_dims,
                                      output_dims=output_dims_time,
                                      act_fn_in=nn.ReLU(),
                                      act_fn_out=nn.ReLU())

        self.automatic_optimization = False
        
        self.lstm = LSTM_AE(hidden=256, dim=32)
        self.lstm.load_state_dict(torch.load(f'../../../../data/{cfg.dataset.name}/lstmAE_Grid.pt'))

        self.lstm_loss = torch.nn.MSELoss(reduction="sum")

        if self.cfg.train.ema_decay > 0:
            self.use_ema = True
        else:
            self.use_ema = False

        if self.use_ema:
            self.model_ema_exst = build_ema(self.model_exst, decay=cfg.train.ema_decay)
            self.model_ema_attr = build_ema(self.model_attr, decay=cfg.train.ema_decay)
            self.model_ema_time = build_ema(self.model_time, decay=cfg.train.ema_decay)

        self.save_hyperparameters(ignore=['train_metrics'])
        self.start_epoch_time = None
        self.train_iterations = None
        self.val_iterations = None
        self.log_every_steps = cfg.general.log_every_steps
        self.best_val_nll = 1e8
        self.val_counter = 0

        # Hyper-parameters for GraphBetaDIffusion
        self.sigmoid_start = cfg.model.sigmoid_start
        self.sigmoid_end = cfg.model.sigmoid_end
        self.sigmoid_power = cfg.model.sigmoid_power
        self.Scale = {'node': cfg.model.scale_shift.node[0], 'edge':cfg.model.scale_shift.edge[0]}
        self.Shift = {'node': cfg.model.scale_shift.node[1], 'edge':cfg.model.scale_shift.edge[1]}
        self.eta = {'node': torch.tensor(cfg.model.eta.node, dtype=torch.float32),
                    'edge':torch.tensor(cfg.model.eta.edge, dtype=torch.float32)}
        self.input_space = cfg.model.input_space
        self.eval_metrics = eval_metrics

        self.con_module = GeneralGraphConcentrationModule(self.eta, concentration_strategy=self.cfg.model.concentration_strategy)
        self.threshold_list = self.con_module.get_threshold_list(self.cfg.dataset.name)

        self.log2file = myloggger(os.path.join(os.getcwd(), f'res.txt'))

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema_exst.store(self.model_exst.parameters())
            self.model_ema_exst.copy_to(self.model_exst)
            self.model_ema_attr.store(self.model_attr.parameters())
            self.model_ema_attr.copy_to(self.model_attr)
            self.model_ema_time.store(self.model_time.parameters())
            self.model_ema_time.copy_to(self.model_time)
            if context is not None:
                self.print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema_exst.restore(self.model_exst.parameters())
                self.model_ema_attr.restore(self.model_attr.parameters())
                self.model_ema_time.restore(self.model_time.parameters())
                if context is not None:
                    self.print(f"{context}: Restored training weights")

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

    def calculate_coefs(self, t):
        t_norm = t
        s_norm = t_norm * 0.95

        logit_alpha_t = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (
                t_norm ** self.sigmoid_power)
        logit_alpha_s = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (
                s_norm ** self.sigmoid_power)

        alpha_t, alpha_s = torch.sigmoid(logit_alpha_t), torch.sigmoid(logit_alpha_s)
        delta = (logit_alpha_s.to(torch.float64).sigmoid() - logit_alpha_t.to(torch.float64).sigmoid()).to(
            torch.float32)

        coefs = {'alpha_t': alpha_t, 'alpha_s': alpha_s, 'delta': delta}

        return coefs

    def mask4train(self, X, E, pred_X, pred_E, node_mask):
        x_mask = node_mask.unsqueeze(-1)
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        e_mask = e_mask1 * e_mask2
        diag_mask = torch.eye(X.size(1)).unsqueeze(0).expand(X.size(0), -1, -1)

        # MASK
        X = X * x_mask
        E = E * e_mask
        E[diag_mask.bool()] = 0.
        pred_X = pred_X * x_mask
        pred_E = pred_E * e_mask
        pred_E[diag_mask.bool()] = 0.

        return X, E, pred_X, pred_E
    
    #TODO: simplify this function
    def get_eta4x(self, E, eta, deg=None):
        if deg is None:
            deg = E.sum((-1, -2))

        deg = deg.to(self.device)
        norm_deg = deg / torch.max(deg, dim=-1, keepdim=True)[0]
        x_eta = eta[-1] * torch.ones_like(deg)

        threshold_norm_deg = [1., 0.8, 0.4]  # torch.tensor([1., 0.8, 0.4])
        
        mask = (norm_deg >= threshold_norm_deg[1]) & (norm_deg <= threshold_norm_deg[0])
        x_eta[mask] = eta[0]
        
        mask = (norm_deg >= threshold_norm_deg[2]) & (norm_deg < threshold_norm_deg[1])
        x_eta[mask] = eta[1]
        
        mask = norm_deg < threshold_norm_deg[2]
        x_eta[mask] = eta[2]

        return x_eta

    def get_eta4e(self, E, X, eta, eta_x):
        e_eta = eta[-1] * torch.ones_like(eta_x.expand(-1, -1, X.size(1)))

        return e_eta

    def min_max_scaler(self, x, default_min_max=None):
        if default_min_max is None:
            min_ = torch.min(x, dim=1, keepdim=True)[0]
            max_ = torch.max(x, dim=1, keepdim=True)[0]
        else:
            min_, max_ = default_min_max
        norm_x = (x - min_) / (max_ - min_)
        return norm_x

    def training_step(self, data, i):
        opt_exst, opt_attr, opt_time, opt_lstm = self.optimizers()

        if data.edge_index.numel() == 0:
            self.print("Found a batch with no edges. Skipping.")
            return
        dense_data, node_mask = utils.to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        dense_data = dense_data.mask(node_mask)

        st_task = 0
        end_task = 4
        if end_task == 4 and self.global_step <= 400000: end_task = 3

        for j in range(st_task, end_task):
            '''
            j=0: generate edge existence without edge attributes
            j=1: generate edge attributes based on existence
            j=2: generate time-series node attributes
            j=3: finetune LSTM
            '''

            X, E = dense_data.X, dense_data.E[..., 1:]
            if j == 0: 
                X = X[..., :1]
                E = E[..., :1]
            elif j == 1:
                X = X[..., :1]
            E = E + E.transpose(1, 2)

            if j >= 2:
                if j == 3: X_clone = X.clone()
                X_type = X[:,:,:1]
                X_seq = X[:,:,1:].reshape((X.shape[0], X.shape[1], 2, 144)).transpose(2,3)
                with torch.no_grad():
                    X_in = self.lstm.encode(X_seq.reshape(-1, 144, 2))
                X = torch.cat([X_type, X_in.reshape((X.shape[0], X.shape[1], -1))], dim=2)

            # apply different eta on edge depends on ordered nodes
            concentration_value = self.con_module.get_value(self.cfg.dataset.name, node_feat=X, adj=E)
            eta_x = self.con_module.get_eta_x(self.eta['node'], value=concentration_value, threshold_list=self.threshold_list).unsqueeze(-1)
            eta_e = self.con_module.get_eta_e(X.size(1), self.eta['edge'], eta_x, follow_x=True).unsqueeze(-1)
            eta_pair = (eta_x, eta_e)

            if j == 0:
                X = self.scale_shift(X, type='node')
                E = self.scale_shift(E, type='edge')

                # Follow the steps in Beta Diffusion.
                # noisy_data in original/logit input_space
                noisy_data = self.apply_noise(X, E, data.y, node_mask, etas=eta_pair)
            elif j == 1:
                E[:,:,:,1:] = self.scale_shift(E[:,:,:,1:], type='edge')
                noisy_data = self.apply_noise(X, E, data.y, node_mask, etas=eta_pair)
                noisy_data['X_t'] = X
                noisy_data['E_t'][:,:,:,:1] = E[:,:,:,:1]
            elif j >= 2:
                X[:,:,1:] = self.scale_shift(X[:,:,1:], type='node')
                noisy_data = self.apply_noise(X, E, data.y, node_mask, etas=eta_pair)
                noisy_data['X_t'][:,:,1:] = X[:,:,1:]
                noisy_data['E_t'] = E
            
            assert torch.allclose(noisy_data['E_t'], torch.transpose(noisy_data['E_t'], 1, 2))
            pred = self.forward(noisy_data, node_mask, step=j)

            coefs = self.calculate_coefs(noisy_data['t'])

            pred_X = self.scale_shift(torch.sigmoid(pred.X), type='node')
            pred_E = self.scale_shift(torch.sigmoid(pred.E), type='edge')

            # MASK FOR TRAINING
            # groundtruth without scale-shift
            X, E, pred_X, pred_E = self.mask4train(X, E, pred_X, pred_E, node_mask)

            if j == 3:
                X_h = pred_X.reshape((-1, 32))
                X_out = self.lstm.decode(X_h).transpose(1,2).reshape((X_h.shape[0], 288))
                X_recon = X_out.reshape((X_clone.shape[0], X_clone.shape[1], -1))
                loss = self.lstm_loss(X_recon, X_clone[:,:,1:])
                opt_lstm.zero_grad()
                self.manual_backward(loss)
                opt_lstm.step()
                continue

            loss = self.train_loss(step=j, masked_pred_X=pred_X, masked_pred_E=pred_E, pred_y=pred.y,
                                true_X=X, true_E=E, true_y=data.y, coefs=coefs,
                                log=i % self.log_every_steps == 0)
            if j == 0:
                opt_exst.zero_grad()
                self.manual_backward(loss)
                opt_exst.step()
            elif j == 1:
                opt_attr.zero_grad()
                self.manual_backward(loss)
                opt_attr.step()
            elif j == 2:
                opt_time.zero_grad()
                self.manual_backward(loss)
                opt_time.step()

        return {'loss': loss}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model_exst.parameters(), lr=self.cfg.train.lr, amsgrad=True, 
                weight_decay=self.cfg.train.weight_decay) \
                    , torch.optim.AdamW(self.model_attr.parameters(), lr=self.cfg.train.lr, amsgrad=True, 
                    weight_decay=self.cfg.train.weight_decay) \
                        , torch.optim.AdamW(self.model_time.parameters(), lr=self.cfg.train.lr, amsgrad=True, 
                        weight_decay=self.cfg.train.weight_decay) \
                            , torch.optim.AdamW(self.lstm.parameters(), lr=self.cfg.train.lr, amsgrad=True, 
                            weight_decay=self.cfg.train.weight_decay)

    def on_fit_start(self) -> None:
        self.train_iterations = len(self.trainer.datamodule.train_dataloader())
        self.print("Size of the input features", self.Xdim, self.Edim, self.ydim)
        # Load graph list for test
        self.print('Load smiles or graph list...')
        self.train_graph_list, _ = load_general_graph_list(self.cfg.dataset.name)

    def on_train_epoch_start(self) -> None:
        self.print("Starting train epoch...")
        self.start_epoch_time = time.time()
        self.train_loss.reset()

    def on_train_epoch_end(self) -> None:
        to_log = self.train_loss.log_epoch_metrics()
        if 'train_epoch/E_KLUB_1' not in to_log:
            self.print(f"Epoch {self.current_epoch}: X_KLUB: {to_log['train_epoch/x_KLUB'] :.8f}"
                    f" -- E_KLUB: {to_log['train_epoch/E_KLUB'] :.8f} --"
                    f" y_CE: {to_log['train_epoch/y_CE'] :.8f}"
                    f" -- {time.time() - self.start_epoch_time:.1f}s ")
        else:
            self.print(f"Epoch {self.current_epoch}: X_KLUB: {to_log['train_epoch/x_KLUB'] :.8f}"
                    f" -- E_KLUB: {to_log['train_epoch/E_KLUB'] :.8f} --"
                    f" E_KLUB_0: {to_log['train_epoch/E_KLUB_0'] :.8f} --"
                    f" E_KLUB_1: {to_log['train_epoch/E_KLUB_1'] :.8f} --"
                    f" y_CE: {to_log['train_epoch/y_CE'] :.8f}"
                    f" -- {time.time() - self.start_epoch_time:.1f}s ")

        # Update EMA
        if self.use_ema:
            self.model_ema_exst(self.model_exst)
            self.model_ema_attr(self.model_attr)
            self.model_ema_time(self.model_time)

    def on_validation_epoch_start(self) -> None:
        pass

    def validation_step(self, data, i):
        return {'loss': None}

    def on_validation_epoch_end(self) -> None:
        self.print(f"Validation on Epoch {self.current_epoch}...")
        self.val_counter += 1

        if (self.val_counter != 1) and (self.val_counter % (self.cfg.general.sample_every_val)) == 0:
            self.log2file.info(f"Validation on Epoch {self.current_epoch}...\n")
            
            # Save model_ema model
            ckpt_dir = os.path.join(os.getcwd(), f'checkpoints/{self.cfg.general.name}')
            save_ema(self.model_ema_exst, f'{self.current_epoch}_exst', ckpt_dir)
            save_ema(self.model_ema_attr, f'{self.current_epoch}_attr', ckpt_dir)
            save_ema(self.model_ema_time, f'{self.current_epoch}_time', ckpt_dir)

            samples_left_to_generate = self.cfg.general.samples_to_generate
            samples_left_to_save = self.cfg.general.samples_to_save

            Xs, Es = [], []
            ident = 0
            while samples_left_to_generate > 0:
                bs = 200
                to_generate = min(samples_left_to_generate, bs)
                to_save = min(samples_left_to_save, bs)

                sample_deg, sample_extra_feat, nodes_num = None, None, None
                if self.cfg.model.eta_from == 'train':
                    sample_deg, nodes_num = self.sample_from_train(to_generate, re_deg=True, re_feat=False)

                with self.ema_scope('Validation Sampling'):
                    graph = self.sample_batch(batch_id=ident, 
                                              batch_size=to_generate, 
                                              num_nodes=nodes_num,
                                              save_final=to_save, 
                                              concentration_value=sample_deg,
                                              return_E=False)

                    import pickle
                    path = f'../../../../outputs/generated_graph/generated_epoch={self.current_epoch}.pkl'
                    print("Saving Graph to ", path)
                    pickle.dump(graph, open(path, 'wb'))

                ident += to_generate

                samples_left_to_save -= to_save
                samples_left_to_generate -= to_generate

            self.print("Generated graphs Saved.")

            self.log2file.info('=' * 100 + '\n\n')
            self.print("Validation epoch ends...")

    def on_test_epoch_start(self) -> None:
        self.print("Starting test...")
        if not hasattr(self, 'test_graph_list'):
            # Load graph list for test
            self.print('Load smiles or graph list...')
            self.train_graph_list, _ = load_general_graph_list(self.cfg.dataset.name)

            # Load EMA
            if self.use_ema:
                ckpt_dir = self.cfg.general.test_only.split('epoch')[0]
                ckpt_name = self.cfg.general.test_only.split('/')[-1].split('=')[-1].split('-')[0]
                ema_ckpt_path_exst = os.path.join(ckpt_dir, f'{ckpt_name}_exst_ema.pth')
                self.model_ema_exst = load_ema(ema_ckpt_path_exst)
                ema_ckpt_path_attr = os.path.join(ckpt_dir, f'{ckpt_name}_attr_ema.pth')
                self.model_ema_attr = load_ema(ema_ckpt_path_attr)
                ema_ckpt_path_attr = os.path.join(ckpt_dir, f'{ckpt_name}_time_ema.pth')
                self.model_ema_attr = load_ema(ema_ckpt_path_attr)

    def test_step(self, data, i):
        return {'loss': None}

    def on_test_epoch_end(self) -> None:

        self.print(f"Test on Epoch {self.current_epoch}...")

        samples_left_to_generate = self.cfg.general.final_model_samples_to_generate
        samples_left_to_save = self.cfg.general.final_model_samples_to_save

        Xs, Es = [], []
        ident = 0
        while samples_left_to_generate > 0:
            bs = 200  # 3096  # self.cfg.general.samples_to_generate // 5  # 2 * self.cfg.train.batch_size
            to_generate = min(samples_left_to_generate, bs)
            to_save = min(samples_left_to_save, bs)

            sample_deg, sample_extra_feat, nodes_num = None, None, None
            if self.cfg.model.eta_from == 'train':
                sample_deg, nodes_num = self.sample_from_train(to_generate, re_deg=True, re_feat=False)

            with self.ema_scope('Test Sampling'):
                graph = self.sample_batch(batch_id=ident,
                                        batch_size=to_generate, 
                                        num_nodes=nodes_num,
                                        save_final=to_save, 
                                        concentration_value=sample_deg,
                                        return_E=False)
                
                import pickle
                path = f'./outputs/generated_graph/generated.pkl'
                pickle.dump(graph, open(path, 'wb'))

            ident += to_generate

            samples_left_to_save -= to_save
            samples_left_to_generate -= to_generate

        self.print(f"Generated graphs Saved to {path}.")

        self.log2file.info('=' * 100 + '\n\n')
        self.print("Done testing")

    def log_gamma(self, alpha):
        return torch.log(torch._standard_gamma(alpha.to(torch.float32)).clamp(MIN))

    def gamma(self, alpha):
        return torch._standard_gamma(alpha.to(torch.float32)).clamp(MIN)

    def apply_noise(self, X, E, y, node_mask, given_t_split=None, etas=None):
        """ Sample noise and apply it to the data. """
        eta_x, eta_e = etas[0], etas[1]

        if given_t_split is None:
            t_float = torch.rand([X.size(0), 1], device=X.device).float() * (1e-5 - 1.) + 1
        else:  # for visualization # TODO: remove it
            t_float = torch.linspace(1e-5, 1, given_t_split).view(-1, 1)
            t_float = t_float.repeat(X.size(0), 1).reshape(-1, 1)  # [num_t * X.size(0), 1]
            X = torch.concat([x.repeat(given_t_split, 1, 1) for x in X], dim=0)
            E = torch.concat([e.repeat(given_t_split, 1, 1, 1) for e in E], dim=0)
            node_mask = torch.concat([nm.repeat(given_t_split, 1) for nm in node_mask], dim=0)
            etas = torch.concat([eta.repeat(given_t_split, 1) for eta in etas], dim=0)
            etas = etas.unsqueeze(-1)

        logit_alpha_t = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (t_float ** self.sigmoid_power)

        alpha_t = torch.sigmoid(logit_alpha_t).unsqueeze(2)

        if etas is None:
            eta_x = eta_e = self.eta

        log_u = self.log_gamma((eta_x * alpha_t * X).to(torch.float32))
        log_v = self.log_gamma((eta_x - eta_x * alpha_t * X).to(torch.float32))
        logit_x_t = log_u - log_v

        log_u = self.log_gamma(((eta_e * alpha_t.unsqueeze(-1)) * E).to(torch.float32))
        log_v = self.log_gamma((eta_e - (eta_e * alpha_t.unsqueeze(-1)) * E).to(torch.float32))
        logit_e_t = log_u - log_v

        if self.input_space == 'logit':
            X = logit_x_t
            E = logit_e_t
        else:
            # X and E (in original data input_space)
            X = logit_x_t.sigmoid()
            E = logit_e_t.sigmoid()

        X, E = self.mask_and_sym(X, E, node_mask)

        z_t = utils.PlaceHolder(X=X, E=E, y=y).type_as(X).mask(node_mask)

        noisy_data = {'t': t_float, 'alpha_t': alpha_t, 'X_t': z_t.X, 'E_t': z_t.E, 'y_t': z_t.y,
                      'node_mask': node_mask}

        return noisy_data

    def forward(self, noisy_data, node_mask, step):
        X = noisy_data['X_t']
        E = noisy_data['E_t']
        y = noisy_data['y_t']
        y = y.new_zeros((y.shape[0], 1)).float()

        if step == 0: pred = self.model_exst(X, E, y, node_mask, step)
        elif step == 1: pred = self.model_attr(X, E, y, node_mask, step)
        elif step >= 2: pred = self.model_time(X, E, y, node_mask, step)

        return pred

    def mask_and_sym(self, X, E, node_mask, mask=True, diag=True, sym=True):
        if mask:
            bs, n, _ = X.shape
            # Noise X
            # The masked rows should define probability distributions with zero
            X[~node_mask] = 0.

            # Noise E
            # The masked rows should define probability distributions as well
            inverse_edge_mask = ~(node_mask.unsqueeze(1) * node_mask.unsqueeze(2))
            diag_mask = torch.eye(n).unsqueeze(0).expand(bs, -1, -1)

            # The masked position should define probability distributions with zero
            E[inverse_edge_mask] = 0.
            if diag:
                E[diag_mask.bool()] = 0.

        if sym:
            upper_triangular_mask = torch.zeros_like(E)
            indices = torch.triu_indices(row=E.size(1), col=E.size(2), offset=1)
            upper_triangular_mask[:, indices[0], indices[1], :] = 1

            E = E * upper_triangular_mask
            E = (E + torch.transpose(E, 1, 2))

        return X, E

    def scale_shift(self, input, type='node'):
        new_input = self.Scale[type] * input + self.Shift[type]
        return new_input

    def shift_scale(self, input, type='node'):
        new_input = (input - self.Shift[type]) / self.Scale[type]
        return new_input

    @torch.no_grad()
    def sample_batch(self, batch_id: int = 0, batch_size: int = 32,
                     save_final: int = 10, alpha_T=None,
                     num_nodes=None, concentration_value=None, return_E=False, num_chain_step=None,
                     keep_chain=None):
        """
        :param batch_id: int
        :param batch_size: int
        :param num_nodes: int, <int>tensor (batch_size) (optional) for specifying number of nodes
        :param save_final: int: number of predictions to save to file
        :param keep_chain: int: number of chains to save to file
        :param keep_chain_steps: number of timesteps to save for each chain
        :return: molecule_list. Each element of this list is a tuple (atom_types, charges, positions)
        """
        if num_nodes is None:
            n_nodes = self.node_dist.sample_n(batch_size, self.device)
        elif type(num_nodes) == int:
            n_nodes = num_nodes * torch.ones(batch_size, device=self.device, dtype=torch.int)
        else:
            assert isinstance(num_nodes, torch.Tensor)
            n_nodes = num_nodes
        n_max = self.dataset_info.datamodule.test_dataset.max_node_num  # torch.max(n_nodes).item()
        
        # Build the masks
        arange = torch.arange(n_max, device=self.device).unsqueeze(0).expand(batch_size, -1)
        node_mask = arange < n_nodes.unsqueeze(1)

        # Build noise schedule
        sample_steps = 1 - torch.arange(self.T) / (self.T - 1) * (1. - 1e-5)
        sample_steps = torch.cat([sample_steps, torch.zeros(1)]).to(self.device)

        # # print('sample_steps', sample_steps)

        logit_alpha = self.sigmoid_start + (self.sigmoid_end - self.sigmoid_start) * (
                    sample_steps ** self.sigmoid_power)
        # print(logit_alpha.shape)
        alpha = torch.sigmoid(logit_alpha)

        alpha_T = alpha_T if alpha_T is not None else alpha[0]

        N = node_mask.size(1)
        y = torch.zeros((batch_size, 0)).to(self.device)

        st_task = 0
        end_task = 4
        if end_task == 4 and self.global_step <= 500000: end_task = 3

        e_dim = 2 if "14" not in self.cfg.dataset.name else 3

        for j in range(st_task, end_task):

            if j == 0: 
                X_s = 0.03 * torch.ones(batch_size, N, 1, device=self.device)
                E_s = torch.FloatTensor([[[[0.08]]]]).to(self.device) * torch.ones(batch_size, N, N, 1, device=self.device)
            elif j == 1:
                E_s = torch.cat([E, torch.FloatTensor([[[[0.5]*e_dim]]]).to(self.device) * torch.ones(batch_size, N, N, e_dim, device=self.device)], dim=-1)
                E = torch.cat([E, torch.FloatTensor([[[[0.5]*e_dim]]]).to(self.device) * torch.ones(batch_size, N, N, e_dim, device=self.device)], dim=-1)
            elif j == 2:
                X_s = torch.cat([X, 0.5 * torch.ones(batch_size, N, 32, device=self.device)], dim=-1)
                X = torch.cat([X, 0.5 * torch.ones(batch_size, N, 32, device=self.device)], dim=-1)

            eta_x = self.con_module.get_eta_x(self.eta['node'], value=concentration_value, threshold_list=self.threshold_list).unsqueeze(-1).to(self.device)
            eta_e = self.con_module.get_eta_e(X_s.size(1), self.eta['edge'], eta_x, follow_x=True).unsqueeze(-1)
            eta_pair = (eta_x, eta_e)

            X_s = self.scale_shift(X_s, type='node')
            E_s = self.scale_shift(E_s, type='edge')

            log_u_x = self.log_gamma((eta_x * alpha_T * X_s).to(torch.float32))
            log_v_x = self.log_gamma((eta_x - eta_x * alpha_T * X_s).to(torch.float32))
            logit_X_s = log_u_x - log_v_x

            log_u_e = self.log_gamma((eta_e * alpha_T * E_s).to(torch.float32))
            log_v_e = self.log_gamma((eta_e - eta_e * alpha_T * E_s).to(torch.float32))
            logit_E_s = log_u_e - log_v_e

            if self.input_space == 'logit':
                X_s = logit_X_s
                E_s = logit_E_s
            else:
                X_s = F.logsigmoid(-logit_X_s)
                E_s = F.logsigmoid(-logit_E_s)

            for i, (logit_alpha_t, logit_alpha_s) in enumerate(
                    tqdm(zip(logit_alpha[:-1], logit_alpha[1:]))):  # 0, ..., self.T - 1

                alpha_t, alpha_s = torch.sigmoid(logit_alpha_t), torch.sigmoid(logit_alpha_s)

                t = sample_steps[i].unsqueeze(-1).repeat(batch_size, 1)

                with torch.no_grad():

                    noisy_data = {'X_t': X_s, 'E_t': E_s, 'y_t': y, 't': t,
                                'alpha_t': alpha_t.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(batch_size, -1, -1),
                                'node_mask': node_mask}

                    if self.input_space == 'original':  # not in logit input space
                        noisy_data['X_t'] = - X_s.expm1()
                        noisy_data['E_t'] = - E_s.expm1()

                    if j == 1:
                        noisy_data['X_t'] = X
                        noisy_data['E_t'][:,:,:,:1] = E[:,:,:,:1]
                    elif j == 2:
                        noisy_data['X_t'][:,:,:1] = X[:,:,:1]
                        noisy_data['E_t'] = E
                    
                    pred = self.forward(noisy_data, node_mask, step=j)

                
                if j == 0:
                    X = self.scale_shift(torch.sigmoid(pred.X), type='node')
                    E = self.scale_shift(torch.sigmoid(pred.E), type='edge')
                elif j == 1:
                    E[:,:,:,1:] = self.scale_shift(torch.sigmoid(pred.E), type='edge')
                elif j == 2:
                    X[:,:,1:] = self.scale_shift(torch.sigmoid(pred.X), type='node')

                X, E = self.mask_and_sym(X, E, node_mask)

                if self.input_space == 'logit':
                    #  new logit_X and logit_E
                    if j == 0:
                        X_s = self.sample_new_logit_x(X_s, X, alpha_t, alpha_s, eta_x)
                        E_s = self.sample_new_logit_x(E_s, E, alpha_t, alpha_s, eta_e)
                    elif j == 1:
                        E_s[:,:,:,1:] = self.sample_new_logit_x(E_s[:,:,:,1:], E[:,:,:,1:], alpha_t, alpha_s, eta_e)
                    elif j == 2:
                        X_s[:,:,1:] = self.sample_new_logit_x(X_s[:,:,1:], X[:,:,1:], alpha_t, alpha_s, eta_x)
                else:
                    #  new X and E
                    X_s = self.sample_new_x(X_s, X, alpha_t, alpha_s, eta_e)
                    E_s = self.sample_new_x(E_s, E, alpha_t, alpha_s, eta_e)

            # Sample
            if j == 0:
                X = self.shift_scale(X, type='node')
                E = self.shift_scale(E, type='edge')
            elif j == 1:
                E[:,:,:,1:] = self.shift_scale(E[:,:,:,1:], type='edge')
            elif j == 2:
                X[:,:,1:] = self.shift_scale(X[:,:,1:], type='node')

            if j == 2:
                X_type = X[:,:,:1]
                X_h = X[:,:,1:].reshape((-1, 32))
                with torch.no_grad():
                    X_out = self.lstm.decode(X_h).transpose(1,2).reshape((X_h.shape[0], 288))
                    X = torch.cat([X_type, X_out.reshape((X.shape[0], X.shape[1], -1))], dim=2)
            X, E = self.mask_and_sym(X, E, node_mask)

        molecule_list = []
        for i in range(batch_size):
            n = n_nodes[i]
            atom_types = X[i, :n].cpu()
            edge_types = E[i, :n, :n].cpu()
            molecule_list.append([atom_types, edge_types])

        if return_E:
            return (E, n_nodes)
        return molecule_list

    def sample_new_x(self, x, x_hat, alpha_t, alpha_s, eta):
        alpha_t2s = eta * (alpha_s - alpha_t) * x_hat
        beta_t2s = eta - eta * alpha_s * x_hat
        log_u = self.log_gamma(alpha_t2s.to(torch.float32))
        log_v = self.log_gamma(beta_t2s.to(torch.float32))
        new_x = x + F.logsigmoid(log_v - log_u)

        return new_x

    def sample_new_logit_x(self, x, x_hat, alpha_t, alpha_s, eta):
        alpha_t2s = eta * (alpha_s - alpha_t) * x_hat
        beta_t2s = eta - eta * alpha_s * x_hat
        log_u = self.log_gamma(alpha_t2s.to(torch.float32))
        log_v = self.log_gamma(beta_t2s.to(torch.float32))
        log_delta = log_u - log_v

        concatenated = torch.cat([x.unsqueeze(-1), log_delta.unsqueeze(-1), (x + log_delta).unsqueeze(-1)], dim=-1)#!!!!!!
        new_x = torch.logsumexp(concatenated, dim=-1)

        return new_x

    def sample_from_train(self, sample_num, re_deg=False, re_feat=False, ):
        sample_idx = np.random.randint(0, len(self.train_graph_list), sample_num)
        sample_degree = self.degree_counts[sample_idx]
        sample_degree, _ = torch.sort(sample_degree, dim=-1, descending=True)
        feat = F.one_hot(sample_degree, num_classes=self.dataset_info.max_deg_num).to(torch.float32).to(self.device)
        assert sample_num == feat.shape[0]

        num_nodes = feat[..., :].sum(dim=(-1, -2)).to(torch.long).to(self.device)
        feat = feat[..., :]
        if re_deg and re_feat:
            return sample_degree, feat, num_nodes
        elif re_deg and not re_feat:
            sample_degree = sample_degree / torch.max(sample_degree, dim=-1, keepdim=True)[0]
            return sample_degree, num_nodes
        else:
            return feat, num_nodes

