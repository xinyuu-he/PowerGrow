import graph_tool as gt
import os, sys
import torch
import hydra
from omegaconf import DictConfig
from src import utils
from torch_geometric.loader import DataLoader
from src.models.lstmAE import LSTM_AE
import torch.nn.functional as F
from torch import nn

@hydra.main(version_base='1.3', config_path='../configs/experiment/', config_name='grids.yaml')
def main(cfg: DictConfig):
    gpu_id = cfg["general"].gpus[0]
    device = f"cuda:{gpu_id}"
    dataset_config = cfg["dataset"]

    from src.datasets.grids_dataset import GridsGraphDataModule

    datamodule = GridsGraphDataModule(cfg)
    dataset = datamodule.inner
    loader = DataLoader(dataset, batch_size=1)
    model = LSTM_AE(hidden=256, dim=32).to(device)
    model.load_state_dict(torch.load('./data/grids/lstmAE_Grid.pt'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00002)
    criterion = torch.nn.MSELoss(reduction="sum")
    best_loss = float("inf")

    model.train()
    for epoch in range(500):
        for i, data in enumerate(loader):
            optimizer.zero_grad()
            x_seq = data.x[:,1:].to(device)
            x_seq = x_seq.reshape(x_seq.shape[0], 2, 144).transpose(1,2)
            x_recon = model(x_seq)
            x_recon = x_recon
            loss = criterion(x_recon, x_seq)
            loss.backward()
            optimizer.step()
            print(f'Epoch {epoch+1} Batch {i} loss {loss.detach().cpu()}')
            if epoch > 100 and loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(), '/home/xhe34/GridSyn/data/grids14/lstmAE_Grid.pt')
                print("Model Saved!")
    

if __name__ == '__main__':
    main()
