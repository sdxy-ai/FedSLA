import torch
from openfgl.flcore.base import BaseServer
from dtaidistance import dtw
import networkx as nx
from openfgl.flcore.gcfl_plus.gcfl_plus_config import config
import numpy as np
from openfgl.flcore.gcfl_plus.models import CrossDomainGIN
import json
import os


class GCFLPlusServer(BaseServer):
    """
    GCFLPlusServer implements the server-side functionality for the Federated Graph Classification framework (GCFL+).
    This server manages client updates, performs clustering of clients based on their gradient sequences, and 
    updates the global model. The server also handles the distribution of model updates to clients based on 
    their cluster assignments.

    Attributes:
        task (object): The task object containing the model and data configurations.
        W (dict): A dictionary containing the current global model parameters.
        cluster_indices (list): A list of lists, where each inner list contains the client indices that belong to a cluster.
        seqs_grads (dict): A dictionary that stores the sequence of gradient norms for each client.
        EPS_1 (float): A threshold for the mean update norm to determine if clustering should occur.
        EPS_2 (float): A threshold for the maximum update norm to determine if clustering should occur.
        seq_length (int): The length of the gradient sequence to be considered for DTW-based clustering.
        standardize (bool): A flag indicating whether to standardize the gradient sequences before computing DTW distances.
        num_clients (int): The number of clients in the federated learning setup.
        cluster_weights (list): A list of lists, where each inner list contains the model weights for each client in a cluster.
    """
    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        """
        Initializes the GCFLPlusServer with the provided arguments, data, and device.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): The global dataset available to the server (if any).
            data_dir (str): Directory containing the data.
            message_pool (dict): Pool for managing messages between the server and clients.
            device (torch.device): Device on which computations will be performed (e.g., CPU or GPU).
        """
        # GCFL_SERVER_NO_GLOBAL_TASK_V1
        # GCFL+ is personalized and is evaluated on each client's
        # local split. The server only maintains shared graph-
        # convolution parameters, so it must not load glb_train_0.pkl.
        self.args = args
        self.message_pool = message_pool
        self.device = device
        self.personalized = True
        self.task = None

        self._shared_model = CrossDomainGIN(
            nhid=self.args.hid_dim,
            nlayer=self.args.num_layers,
        ).to(self.device)
        self.W = {
            key: value
            for key, value in
            self._shared_model.named_parameters()
        }

        self.cluster_indices = [[i for i in range(args.num_clients)]]
        self.seqs_grads = {i:[] for i in range(args.num_clients)}
        self.EPS_1 = float(
            getattr(args, "gcfl_eps1", config["eps1"])
        )
        self.EPS_2 = float(
            getattr(args, "gcfl_eps2", config["eps2"])
        )
        self.seq_length = int(
            getattr(
                args,
                "gcfl_seq_length",
                config["seq_length"],
            )
        )
        self.standardize = bool(
            getattr(
                args,
                "gcfl_standardize",
                config["standardize"],
            )
        )
        self.num_clients = args.num_clients
        self.cluster_weights = [[self.W for i in range(self.num_clients)]]
        # GCFL_SEED_LOG_PATCH_V1
        cluster_exp_name = str(self.args.exp_name)
        seed = getattr(self.args, "seed", None)
        if seed is not None:
            seed_suffix = f"_seed_{seed}"
            if not cluster_exp_name.endswith(seed_suffix):
                cluster_exp_name += seed_suffix

        self.cluster_log_path = os.path.join(
            self.args.result_root,
            cluster_exp_name,
            "gcfl_clusters.jsonl",
        )

        os.makedirs(
            os.path.dirname(self.cluster_log_path),
            exist_ok=True,
        )

        with open(
            self.cluster_log_path,
            "w",
            encoding="utf-8",
        ):
            pass



    def execute(self):
        for client_id in self.message_pool[
            "sampled_clients"
        ]:
            self.seqs_grads[client_id].append(
                self.message_pool[
                    f"client_{client_id}"
                ]["convGradsNorm"]
            )

        old_num_clusters = len(self.cluster_indices)
        cluster_indices_new = []
        cluster_stats = []

        for cluster in self.cluster_indices:
            max_norm = self.compute_max_update_norm(
                cluster
            )
            mean_norm = self.compute_mean_update_norm(
                cluster
            )

            enough_sequence = all(
                len(self.seqs_grads[client_id])
                >= self.seq_length
                for client_id in cluster
            )

            should_split = (
                mean_norm < self.EPS_1
                and max_norm > self.EPS_2
                and len(cluster) > 2
                and self.message_pool["round"] > 20
                and enough_sequence
            )

            cluster_stats.append(
                {
                    "clients": [
                        int(x) for x in cluster
                    ],
                    "mean_norm": float(mean_norm),
                    "max_norm": float(max_norm),
                    "enough_sequence": bool(
                        enough_sequence
                    ),
                    "should_split": bool(
                        should_split
                    ),
                }
            )

            if should_split:
                sequences = [
                    self.seqs_grads[client_id][
                        -self.seq_length:
                    ]
                    for client_id in cluster
                ]

                dtw_distances = (
                    self.compute_pairwise_distances(
                        sequences,
                        self.standardize,
                    )
                )

                cluster_1, cluster_2 = self.min_cut(
                    np.max(dtw_distances)
                    - dtw_distances,
                    cluster,
                )

                cluster_indices_new.extend(
                    [cluster_1, cluster_2]
                )

                for client_id in cluster:
                    self.seqs_grads[client_id] = []
            else:
                cluster_indices_new.append(cluster)

        self.cluster_indices = cluster_indices_new
        self.cluster_weights = (
            self.get_cluster_weights()
        )

        record = {
            "round": int(
                self.message_pool["round"]
            ),
            "eps1": float(self.EPS_1),
            "eps2": float(self.EPS_2),
            "seq_length": int(self.seq_length),
            "standardize": bool(self.standardize),
            "split_happened": (
                len(self.cluster_indices)
                > old_num_clusters
            ),
            "cluster_indices": [
                [int(x) for x in cluster]
                for cluster in self.cluster_indices
            ],
            "cluster_stats": cluster_stats,
        }

        with open(
            self.cluster_log_path,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(record) + "\n"
            )



    def send_message(self):
        model_numel = sum(
            int(value.numel())
            for value in self.W.values()
        )

        self.message_pool["server"] = {
            "cluster_indices": self.cluster_indices,
            "cluster_weights": self.cluster_weights,

            # Conceptually each client receives only its assigned
            # personalized cluster model, not every model in the
            # in-process message pool.
            "num_download_params_per_client": (
                model_numel
            ),
        }

    def get_cluster_weights(self):
        """
        Aggregates the model weights for each cluster of clients based on their gradient updates.

        Returns:
            list: A list of model weights for each cluster.
        """
        weights = []
        for cluster in self.cluster_indices:
            targs = []
            sours = []
            total_size = 0
            for client_id in cluster:
                W = {}
                dW = {}
                for k in self.W.keys():
                    W[k] = self.message_pool[f"client_{client_id}"]["W"][k].data.clone()
                    dW[k] = self.message_pool[f"client_{client_id}"]["dW"][k].data.clone()
                targs.append(W)
                sours.append((dW, self.message_pool[f"client_{client_id}"]["num_samples"]))
                total_size += self.message_pool[f"client_{client_id}"]["num_samples"]

            for target in targs:
                for name in target:
                    tmp = torch.div(
                        torch.sum(torch.stack([torch.mul(source[0][name].data, source[1]) for source in sours]),
                                  dim=0), total_size).clone()
                    target[name].data += tmp

            weights.append(targs)
        return weights



    def compute_max_update_norm(self, cluster):
        """
        Computes the maximum norm of gradient updates for a given cluster of clients.

        Args:
            cluster (list): A list of client IDs in the cluster.

        Returns:
            float: The maximum gradient update norm within the cluster.
        """
        max_dW = -np.inf
        for client_id in cluster:
            dW = {}
            for k in self.W.keys():
                dW[k] = self.message_pool[f"client_{client_id}"]["dW"][k]
            update_norm = torch.norm(flatten(dW)).item()
            if update_norm > max_dW:
                max_dW = update_norm
        return max_dW

    def compute_mean_update_norm(self, cluster):
        """
        Computes the mean norm of gradient updates for a given cluster of clients.

        Args:
            cluster (list): A list of client IDs in the cluster.

        Returns:
            float: The mean gradient update norm within the cluster.
        """
        cluster_dWs = []
        for client_id in cluster:
            dW = {}
            for k in self.W.keys():
                dW[k] = self.message_pool[f"client_{client_id}"]["dW"][k]
            cluster_dWs.append(flatten(dW))

        return torch.norm(torch.mean(torch.stack(cluster_dWs), dim=0)).item()



    def compute_pairwise_distances(self, seqs, standardize=False):
        """
        Computes the pairwise DTW (Dynamic Time Warping) distances between sequences of gradient norms.

        Args:
            seqs (list): A list of sequences of gradient norms.
            standardize (bool): Whether to standardize the sequences before computing DTW distances.

        Returns:
            np.array: A matrix of pairwise DTW distances.
        """
        """ computes DTW distances """
        if standardize:
            # standardize to only focus on the trends
            seqs = np.array(seqs)
            seqs = seqs / seqs.std(axis=1).reshape(-1, 1)
            distances = dtw.distance_matrix(seqs)
        else:
            distances = dtw.distance_matrix(seqs)
        return distances



    def min_cut(self, similarity, idc):
        """
        Performs a min-cut on a similarity graph to split clients into two clusters.

        Args:
            similarity (np.array): A matrix of similarities between clients.
            idc (list): A list of client IDs corresponding to the similarity matrix.

        Returns:
            tuple: Two lists of client IDs representing the two new clusters.
        """
        g = nx.Graph()
        for i in range(len(similarity)):
            for j in range(len(similarity)):
                g.add_edge(i, j, weight=similarity[i][j])
        cut, partition = nx.stoer_wagner(g)
        # c1 = np.array([idc[x] for x in partition[0]])
        # c2 = np.array([idc[x] for x in partition[1]])
        c1 = [idc[x] for x in partition[0]]
        c2 = [idc[x] for x in partition[1]]
        return c1, c2



def flatten(w):
    """
    Flattens a dictionary of tensors into a single tensor.

    Args:
        w (dict): A dictionary where the values are tensors.

    Returns:
        torch.Tensor: A flattened tensor containing all elements from the input tensors.
    """
    return torch.cat([v.flatten() for v in w.values()])
