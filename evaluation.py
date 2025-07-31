import numpy as np
import reward
import scipy.sparse as sp
import networkx as nx
import torch
import pickle
import random
from src.gdss_utils.evaluation.mmd import compute_mmd, gaussian_emd, gaussian_tv, gaussian
from src.gdss_utils.evaluation.stats import eval_graph_list
import time
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--name', type=str, default="generated.pkl", help="Filename of generated graphs.")
args = parser.parse_args()
name = args.name

grid = reward.Grid()

def get_reward(X, E):
    X[X < 0] = 0
    X[X > 1] = 1
    E[E < 0] = 0
    E[E > 1] = 1
    gen_id = X[:, 0].argmax()
    tmp = X[35]
    X[35] = X[gen_id]
    X[gen_id] = tmp
    tmp = E[35]
    E[35] = E[gen_id]
    E[gen_id] = tmp
    tmp = E[:, 35]
    E[:, 35] = E[:, gen_id]
    E[:, gen_id] = tmp
    bus = np.ones((36, 2))
    bus[35, 1] = 3
    bus_id = np.arange(1, 37)
    bus[:, 0] = bus_id
    P_vec = X[:, 1:145] * 10
    Q_vec = X[:, 145:289] * 10
    edge_idx = (E[:, :, 0] >= 0.5).nonzero()
    branch_attr = E[:, :, 1:][edge_idx]
    branch_attr[:, 0] = (branch_attr[:, 0] - 0.5) / 7 + 0.02
    branch_attr[:, 1] = (branch_attr[:, 1] - 0.5) / 11 + 0.01
    branch = np.concatenate([np.stack(edge_idx, axis=1), branch_attr], axis=1)
    branch[:, :2] = branch[:, :2] + 1
    reward, feasible = grid.reward_evaluation(bus, branch, P_vec, Q_vec)
    return reward, feasible

def evaluation(X, E, groundtruth=False):
    adj = (E[:,:,0]+E[:,:,0].T)/2
    adj = (adj >= 0.5)

    try:
        adj = sp.csc_matrix(adj)
    except:
        pass

    G = nx.from_scipy_sparse_array(adj)
    if groundtruth: return G
    reward, feasible = get_reward(X, E)
    return G, {'r': reward, 'feas': feasible}

def get_mean(result):
    reward = sum([res['r'] for res in result]) / len(result)
    feasible = sum([res['feas'] for res in result]) / len(result)
    print(f"Convergence Rate {feasible} \tFeasibility score {reward}")
    return reward, feasible

def get_time_mmd(X_ref, X_pred):
    mmd = 0.0
    for X1 in X_ref:
        for X2 in X_pred:
            ts1 = X1[:, 1:] * 10
            ts2 = X2[:, 1:] * 10
            mmd += compute_mmd(ts1, ts2, kernel=gaussian_tv, is_hist=False)
    return mmd / len(X_pred) / len(X_ref)

def get_attr_mmd(attr_ref, attr_pred):
    mmd = 0.0
    for X1 in attr_ref:
        for X2 in attr_pred:
            ts1 = X1 / 10
            ts2 = X2 / 10
            mmd += compute_mmd(ts1, ts2, kernel=gaussian_tv, is_hist=False)
    return mmd / len(attr_pred) / len(attr_ref)

def eval_graph_metrics(test_graph_list, gen_graph_list):
    kernel = "tv"
    methods = ['degree', 'cluster', 'orbit', 'spectral', 'connected']
    kernels = {'degree': kernel,
               'cluster': kernel,
               'orbit': kernel,
               'spectral': kernel}
    metrics = eval_graph_list(test_graph_list, gen_graph_list, methods=methods, kernels=kernels)
    print(metrics)

# test dataset
raw_dataset = torch.load('./data/grids/raw/testNorm.pt')
raw_x, edge_index, edge_attr = raw_dataset['x'], raw_dataset['edge_index'], raw_dataset['edge_attr']

nx_groundtruth = []
X_ref = []
attr_ref = []
for (x, index, attr) in zip(raw_x, edge_index, edge_attr):
    X = x.numpy()
    E = torch.sparse_coo_tensor(index, torch.cat((torch.ones(attr.shape[0],1), attr), dim=1), [36, 36, 3]).to_dense().numpy()
    nx_groundtruth.append(evaluation(X, E, groundtruth=True))
    X_ref.append(X)
    edge_idx = (E[:, :, 0] >= 0.5).nonzero()
    branch_attr = E[:, :, 1:][edge_idx]
    attr_ref.append(branch_attr)

if len(X_ref) > 100:
    X_ref = random.sample(X_ref, 40)

def run_evaluate(gen_path):
    graphs = pickle.load(open(gen_path, 'rb'))

    if len(graphs) > 100:
        graphs = random.sample(graphs, 40)

    generated = []
    nx_generated = []
    X_pred = []
    attr_pred = []
    for graph in graphs:
        X, E = graph
        try:
            X, E = X.numpy(), E.numpy()
        except:
            pass
        X[X < 0] = 0
        X[X > 1] = 1
        E[E < 0] = 0
        E[E > 1] = 1
        X_pred.append(X)
        if E.shape[0] == 3 or E.shape[0] == 4:
            E = E.transpose(1, 2, 0)
        G, results = evaluation(X, E)
        generated.append(results)
        nx_generated.append(G)
        edge_idx = (E[:, :, 0] >= 0.5).nonzero()
        branch_attr = E[:, :, 1:][edge_idx]
        if branch_attr.shape[0] == 0: continue
        attr_pred.append(branch_attr)
    print("Time MMD:", get_time_mmd(X_ref, X_pred))
    print("Attr MMD:", get_attr_mmd(attr_ref, attr_pred))
    print('generated case count:', len(generated))
    eval_graph_metrics(nx_groundtruth, nx_generated)
    reward, feasible = get_mean(generated)

gen_path = f'./data/outputs/generated_graph/{name}'
run_evaluate(gen_path)

