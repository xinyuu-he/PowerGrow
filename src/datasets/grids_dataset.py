import os
import pathlib
import pickle
import torch
from torch.utils.data import random_split
import torch_geometric.utils
from torch_geometric.data import InMemoryDataset, download_url

from src.datasets.abstract_dataset import AbstractDataModule, AbstractDatasetInfos
from src.gdss_utils.utils.graph_utils import graphs_to_tensor, init_features

class GridsGraphDataset(InMemoryDataset):
    def __init__(self, dataset_name, split, root, transform=None, pre_transform=None, pre_filter=None, data_cfg=None):
        self.data_cfg = data_cfg

        self.dataset_name = dataset_name

        if dataset_name == "grids":
            self.max_node_num = 36
            self.max_deg_num = 36

        self.split = split

        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ['trainNorm.pt', 'valNorm.pt', 'testNorm.pt']

    @property
    def processed_file_names(self):
            return [self.split + '_norm_all.pt'] #we: with edge attributes, norm: with normalized edge attributes


    def download(self):
        if not os.path.isdir(self.raw_dir):
            os.makedirs(self.raw_dir)
        if not (os.path.exists(self.raw_paths[0]) and os.path.exists(self.raw_paths[2])):
            print(self.raw_paths[0], self.raw_paths[2])
            raise ValueError(f"Missing Grids Raw Data.")


    def process(self):
        file_idx = {'train': 0, 'val': 1, 'test': 2}
        raw_dataset = torch.load(self.raw_paths[file_idx[self.split]])
        raw_x, edge_index, edge_attr = raw_dataset['x'], raw_dataset['edge_index'], raw_dataset['edge_attr']

        data_list = []
        for (x, index, attr) in zip(raw_x, edge_index, edge_attr):
            y = torch.zeros([1, 0]).float()
            data = torch_geometric.data.Data(x=x, edge_index=index, edge_attr=(torch.cat((torch.ones(attr.shape[0],1), attr), dim=1))
                                             , y=y, n_nodes=x.shape[0])

            data_list.append(data)
        torch.save(self.collate(data_list), self.processed_paths[0])



class GridsGraphDataModule(AbstractDataModule):
    def __init__(self, cfg, n_graphs=200):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.datadir)


        datasets = {'train': GridsGraphDataset(dataset_name=self.cfg.dataset.name,
                                                 split='train', root=root_path, data_cfg=cfg.dataset),
                    'val': GridsGraphDataset(dataset_name=self.cfg.dataset.name,
                                        split='test', root=root_path, data_cfg=cfg.dataset),
                    'test': GridsGraphDataset(dataset_name=self.cfg.dataset.name,
                                        split='test', root=root_path, data_cfg=cfg.dataset)}
        # print(f'Dataset sizes: train {train_len}, val {val_len}, test {test_len}')

        super().__init__(cfg, datasets)
        self.inner = self.train_dataset

    def __getitem__(self, item):
        return self.inner[item]


class GridsDatasetInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, dataset_config):
        self.datamodule = datamodule
        self.name = 'nx_graphs'
        self.n_nodes = self.datamodule.node_counts()
        self.node_types = torch.tensor([0.9722, 0.0278])
        self.degree_counts = self.datamodule.degree_counts()
        # self.node_sparsity = self.datamodule.node_sparsity()
        # self.edge_sparsity = self.datamodule.edge_sparsity()
        self.max_deg_num = self.datamodule.train_dataset.max_deg_num
        super().complete_infos(self.n_nodes, self.node_types)
