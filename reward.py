import numpy as np
import matplotlib.pyplot as plt
from pypower.api import runopf
from pypower.ppoption import ppoption

import os
import random
import networkx as nx


class Grid:
    def __init__(self):
        # Load benchmark system
        self.ppc = np.load('./IEEE36.npy', allow_pickle=True).item()

        # Overwrite the graph attributes
        # self.ppc["bus"] = bus
        # self.ppc["gen"] = gen
        # self.ppc["branch"] = branch
        self.branch_feature = self.ppc["branch"][0, 4:]

        # Same load for all systems
        self.load_profile = np.load('./load_profile.npy') / 20

        # Set a few options
        self.ppopt = ppoption(
            PF_ALG=1,  # AC Newton-Raphson (standard)
            OPF_ALG=560,  # Interior point method for OPF (very reliable)
            VERBOSE=0,  # not Print intermediate results
            OUT_ALL=0,  # not Show full output
            ENFORCE_Q_LIMS=1,  # Enforce reactive power (Q) limits on generators
            RETURN_RAW_DER=1
        )

        # For 7*24 time-steps
        self.ppc["P_vec"] = np.zeros((144, 36))
        self.ppc["Q_vec"] = np.zeros((144, 36))

        #
        self.output_success_folder = "success"
        self.output_fail_folder = "failed"

    def plotLoad(self):
        # Plot all buses on the same figure
        plt.figure(figsize=(12, 6))

        for bus in range(self.load_profile.shape[1]):  # 36 buses
            plt.plot(self.load_profile[:, bus], label=f'Bus {bus + 1}', alpha=0.6)

        plt.xlabel("Time Step")
        plt.ylabel("Load")
        plt.legend(loc='upper right')
        plt.show()

    def visualizeGraph(self, node_size=300, edge_width=1.5):
        # Build graph
        G = nx.Graph()

        for row in self.ppc["branch"]:
            fbus = int(row[0]) - 1  # convert 1-based to 0-based
            tbus = int(row[1]) - 1
            status = int(row[10])  # branch status (1=closed, 0=open)
            if status == 1:
                G.add_edge(fbus, tbus)

        # Layout
        pos = nx.spring_layout(G, seed=42)  # fixed random seed for consistent layout

        # Plot
        plt.figure(figsize=(8, 6))
        nx.draw_networkx_nodes(G, pos, node_color='skyblue', node_size=node_size)
        nx.draw_networkx_edges(G, pos, width=edge_width)
        nx.draw_networkx_labels(G, pos, font_size=10)
        plt.axis('off')
        plt.show()

    def runpf(self, save=False, filename=None):
        success = True
        for t in range(144):

            # load as Pd
            loads_t = self.load_profile[t]  # shape: (35,)

            # Random power flow
            pf_random = np.random.uniform(low=0.95, high=1.0, size=35)
            qd = loads_t * np.tan(np.arccos(pf_random))

            # Update Pd and Qd values
            for bus_index in range(35):
                self.ppc["bus"][bus_index, 2] = loads_t[bus_index]
                self.ppc["bus"][bus_index, 3] = qd[bus_index]

            # Run OPF
            results = runopf(self.ppc, self.ppopt)

            if not results["success"]:
                success = False

            self.ppc["P_vec"][t, :35] = results["bus"][:35, 2]  # Pd at buses 1 to 35
            self.ppc["P_vec"][t, 35] = results["gen"][0, 1]  # Pg at bus 36
            self.ppc["Q_vec"][t, :35] = results["bus"][:35, 3]  # Qd at buses 1 to 35
            self.ppc["Q_vec"][t, 35] = results["gen"][0, 2]  # Qg at bus 36

        if save:
            if success:
                save_path = os.path.join(self.output_success_folder, f"{filename}.npy")
            else:
                save_path = os.path.join(self.output_fail_folder, f"{filename}.npy")
            np.save(save_path, self.ppc)

        return success

    def reward(self, bus, branch, P_vec, Q_vec, tolerance=1e-6, alpha=1e5):

        self.ppc["bus"][:, 0:2] = bus
        if branch.shape[0] == 0: return 0.0
        self.ppc["branch"] = np.concatenate([branch, np.stack([self.branch_feature] * branch.shape[0], axis=0)], axis=1)
        self.ppc["P_vec"] = P_vec
        self.ppc["Q_vec"] = Q_vec

        # only use one time-step load to save inference time
        loads_t = self.load_profile[17]  # shape: (35,) # time-step 17 is the largerst load

        # Random power flow
        pf_random = np.random.uniform(low=0.95, high=1.0, size=35)
        qd = loads_t * np.tan(np.arccos(pf_random))

        # Update Pd and Qd values
        for bus_index in range(35):
            self.ppc["bus"][bus_index, 2] = loads_t[bus_index]
            self.ppc["bus"][bus_index, 3] = qd[bus_index]

        # Run OPF and return score
        results = runopf(self.ppc, self.ppopt)

        if not results["success"]:
            return 0
        else:
            g = results["raw"]["g"]
            g = g[g > tolerance]
            violation_sum = np.sum(g)

            return np.exp(-alpha * violation_sum)

    def reward_evaluation(self, bus, branch, P_vec, Q_vec, tolerance=1e-6, alpha=1e3):
        self.ppc["bus"][:, 0:2] = bus
        if branch.shape[0] == 0: return 0, 0
        self.ppc["branch"] = np.concatenate([branch, np.stack([self.branch_feature] * branch.shape[0], axis=0)], axis=1)
        self.ppc["P_vec"] = P_vec
        self.ppc["Q_vec"] = Q_vec

        # only use one time-step load to save inference time
        loads_t = self.load_profile[17]  # shape: (35,) # time-step 17 is the largerst load

        # Random power flow
        pf_random = np.random.uniform(low=1.0, high=1.0, size=35)
        qd = loads_t * np.tan(np.arccos(pf_random))

        # Update Pd and Qd values
        for bus_index in range(35):
            self.ppc["bus"][bus_index, 2] = loads_t[bus_index]
            self.ppc["bus"][bus_index, 3] = qd[bus_index]

        # Run OPF and return score
        results = runopf(self.ppc, self.ppopt)

        if not results["success"]:
            return 0, 0
        else:
            g = results["raw"]["g"]
            g = g[g > tolerance]
            violation_sum = np.sum(g)

            return np.exp(-alpha * violation_sum), 1


class GraphPerturbator:
    def __init__(self, input_file, output_dir="perturbed_graphs",
                 num_graphs=1000, num_swaps=20, num_random_walks=5, walk_length=10):
        self.input_file = input_file
        self.output_dir = output_dir
        self.num_graphs = num_graphs
        self.num_swaps = num_swaps
        self.num_random_walks = num_random_walks
        self.walk_length = walk_length

        # Load ppc dict
        self.ppc = np.load(self.input_file, allow_pickle=True).item()
        self.bus = self.ppc["bus"]
        self.branch = self.ppc["branch"]
        self.gen = self.ppc.get("gen", None)
        self.gencost = self.ppc.get("gencost", None)

        # Build base graph from branch data
        self.G_base = self.build_graph_from_branch(self.branch)
        self.n_buses = self.bus.shape[0]

        os.makedirs(self.output_dir, exist_ok=True)

        print(f"Loaded PPC from '{self.input_file}' with {self.n_buses} buses.")

    def build_graph_from_branch(self, branch_data):
        G = nx.Graph()
        for row in branch_data:
            fbus = int(row[0]) - 1  # MATLAB/Matpower 1-based to Python 0-based
            tbus = int(row[1]) - 1
            r = row[2]
            x = row[3]
            G.add_edge(fbus, tbus, resistance=r, reactance=x)
        return G

    def degree_preserving_swap(self, G, num_swaps):
        G = G.copy()
        edges = list(G.edges(data=True))
        for _ in range(num_swaps):
            if len(edges) < 2:
                break
            e1, e2 = random.sample(edges, 2)
            u, v = e1[0], e1[1]
            x, y = e2[0], e2[1]
            if len({u, v, x, y}) < 4:
                continue
            if G.has_edge(u, y) or G.has_edge(x, v):
                continue
            G.remove_edge(u, v)
            G.remove_edge(x, y)
            G.add_edge(u, y, **e1[2])
            G.add_edge(x, v, **e2[2])
            if not nx.is_connected(G):
                G.remove_edge(u, y)
                G.remove_edge(x, v)
                G.add_edge(u, v, **e1[2])
                G.add_edge(x, y, **e2[2])
            else:
                edges = list(G.edges(data=True))
        return G

    def random_walk_subgraphs(self, G, walk_length, num_walks):
        walks = []
        for _ in range(num_walks):
            node = random.choice(list(G.nodes))
            walk = [node]
            for _ in range(walk_length - 1):
                neighbors = list(G.neighbors(walk[-1]))
                if not neighbors:
                    break
                walk.append(random.choice(neighbors))
            walks.append(G.subgraph(walk).copy())
        return walks

    def perturb_graph(self, G):
        G_perturbed = self.degree_preserving_swap(G, self.num_swaps)
        walk_subgraphs = self.random_walk_subgraphs(G_perturbed, self.walk_length, self.num_random_walks)
        G_final = G_perturbed.copy()
        for sg in walk_subgraphs:
            G_final = nx.compose(G_final, sg)
        return G_final

    def graph_to_branch_matrix(self, G):
        branch_list = []
        for u, v, d in G.edges(data=True):
            # Random slight perturbation on resistance/reactance if desired
            r = max(0.0001, min(0.1, abs(d.get('resistance', 0.01)) + random.uniform(-0.005, 0.005)))
            x = max(0.0001, min(0.5, abs(d.get('reactance', 0.05)) + random.uniform(-0.01, 0.01)))
            # Matpower branch format: fbus, tbus, r, x, b, rateA, rateB, rateC, ratio, angle, status, angmin, angmax
            branch_row = [
                int(u + 1), int(v + 1), r, x, 0, 10.3923, 10.3923, 10.3923, 0, 0, 1, -360, 360
            ]
            branch_list.append(branch_row)
        return np.array(branch_list)

    def save_perturbed_ppc(self, branch_data, idx):
        new_ppc = {
            "bus": self.bus,
            "gen": self.gen,
            "branch": branch_data
        }
        out_path = os.path.join(self.output_dir, f"IEEE36_{idx + 1}.npy")
        np.save(out_path, new_ppc)

    def generate_graphs(self):
        for i in range(self.num_graphs):
            G_new = self.perturb_graph(self.G_base)
            branch_new = self.graph_to_branch_matrix(G_new)
            self.save_perturbed_ppc(branch_new, i)

            if i % 100 == 0:
                print(f"Generated {i} perturbed graphs...")

        print(f"Finished generating {self.num_graphs} perturbed PPC .npy files in '{self.output_dir}'")


class GridBatchSimulator:
    def __init__(self):
        self.output_success_folder = "success"
        self.output_fail_folder = "failed"
        os.makedirs(self.output_success_folder, exist_ok=True)
        os.makedirs(self.output_fail_folder, exist_ok=True)

    def process_one_grid(self, grid_file, idx):
        # Load one perturbed ppc
        perturbed_ppc = np.load(os.path.join("perturbed_graphs", grid_file), allow_pickle=True).item()

        # Create a Grid object
        grid = Grid(
            bus=perturbed_ppc["bus"],
            gen=perturbed_ppc["gen"],
            branch=perturbed_ppc["branch"]
        )

        # Run PF
        return grid.runpf(save=True, filename=f"IEEE36_{idx}")

    def run_batch(self):
        self.grid_files = [
            f for f in os.listdir("perturbed_graphs")
            if f.endswith('.npy')
        ]

        for idx in range(14, 1000 + 1):
            success = self.process_one_grid(f"IEEE36_{idx}.npy", idx)
            print(f"Simulating Grid {idx}/{len(self.grid_files)}. Converge: {success}")
