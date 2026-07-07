# import torch
# import random
# from openfgl.data.distributed_dataset_loader import FGLDataset
# from openfgl.utils.basic_utils import load_client, load_server
# from openfgl.utils.logger import Logger


# class FGLTrainer:
#     """
#     Federated Graph Learning Trainer class to manage the training and evaluation process.

#     Attributes:
#         args (Namespace): Arguments containing model and training configurations.
#         message_pool (dict): Dictionary to manage messages between clients and server.
#         device (torch.device): Device to run the computations on.
#         clients (list): List of client instances.
#         server (object): Server instance.
#         evaluation_result (dict): Dictionary to store the best evaluation results.
#         logger (Logger): Logger instance to log training and evaluation metrics.
#     """
    
    
#     def __init__(self, args):
#         """
#         Initialize the FGLTrainer with provided arguments and dataset.

#         Args:
#             args (Namespace): Arguments containing model and training configurations.
#         """
#         self.args = args
#         self.message_pool = {}
#         fgl_dataset = FGLDataset(args)
#         self.device = torch.device(f"cuda:{args.gpuid}" if (torch.cuda.is_available() and args.use_cuda) else "cpu")
#         self.clients = [load_client(args, client_id, fgl_dataset.local_data[client_id], fgl_dataset.processed_dir, self.message_pool, self.device) for client_id in range(self.args.num_clients)]
#         self.server = load_server(args, fgl_dataset.global_data, fgl_dataset.processed_dir, self.message_pool, self.device)
        
#         self.evaluation_result = {"best_round":0}
#         if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
#             for metric in self.args.metrics:
#                 self.evaluation_result[f"best_val_{metric}"] = 0
#                 self.evaluation_result[f"best_test_{metric}"] = 0
#         elif self.args.task in ["node_clust"]:
#             for metric in self.args.metrics:
#                 self.evaluation_result[f"best_{metric}"] = 0
        

#         self.logger = Logger(args, self.message_pool, fgl_dataset.processed_dir, self.server.personalized)
        
  
#     def train(self):
#         """
#         Train the model over a specified number of rounds, performing federated learning with the clients.
#         """
#         for round_id in range(self.args.num_rounds):
#             sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
#             print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
#             self.message_pool["round"] = round_id
#             self.message_pool["sampled_clients"] = sampled_clients
#             self.server.send_message()
#             for client_id in sampled_clients:
#                 self.clients[client_id].execute()
#                 self.clients[client_id].send_message()
#             self.server.execute()
            
#             self.evaluate()
#             print("-"*50)
            
#         self.logger.save()
        
        
        
#     def evaluate(self):
#         """
#         Evaluate the model based on the specified evaluation mode and task.

#         Raises:
#             ValueError: If the evaluation mode is not supported by the personalized algorithm.
#         """
#         # download -> local-train -> evaluate on local data
#         evaluation_result = {"current_round": self.message_pool["round"]}
        
#         if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
#             for metric in self.args.metrics:
#                 evaluation_result[f"current_val_{metric}"] = 0
#                 evaluation_result[f"current_test_{metric}"] = 0
#         elif self.args.task in ["node_clust"]:
#             for metric in self.args.metrics:
#                 evaluation_result[f"current_{metric}"] = 0

#         tot_samples = 0
#         one_time_infer = False
        
        
#         for client_id in range(self.args.num_clients):
#             if self.args.evaluation_mode == "local_model_on_local_data":
#                 num_samples = self.clients[client_id].task.num_samples
#                 result = self.clients[client_id].task.evaluate()
#             elif self.args.evaluation_mode == "local_model_on_global_data":
#                 num_samples = self.server.task.num_samples
#                 result = self.clients[client_id].task.evaluate(self.server.task.splitted_data)
#             elif self.args.evaluation_mode == "global_model_on_local_data":
#                 num_samples = self.clients[client_id].task.num_samples
#                 if self.server.personalized:
#                     raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
#                 result = self.server.task.evaluate(self.clients[client_id].task.splitted_data)
#             elif self.args.evaluation_mode == "global_model_on_global_data":
#                 num_samples = self.server.task.num_samples
#                 if self.server.personalized:
#                     raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
#                 # only one-time infer
#                 one_time_infer = True
#                 result = self.server.task.evaluate()
            
#             if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
#                 for metric in self.args.metrics:
#                     val_metric, test_metric = result[f"{metric}_val"], result[f"{metric}_test"]
#                     evaluation_result[f"current_val_{metric}"] += val_metric * num_samples
#                     evaluation_result[f"current_test_{metric}"] += test_metric * num_samples
#             elif self.args.task in ["node_clust"]:
#                 for metric in self.args.metrics:
#                     metric_value = result[f"{metric}"]
#                     evaluation_result[f"current_{metric}"] += metric_value * num_samples
                
#             if one_time_infer:
#                 tot_samples = num_samples
#                 break
#             else:
#                 tot_samples += num_samples
        
        
        
#         if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
#             for metric in self.args.metrics:
#                 evaluation_result[f"current_val_{metric}"] /= tot_samples
#                 evaluation_result[f"current_test_{metric}"] /= tot_samples
                
#             if evaluation_result[f"current_val_{self.args.metrics[0]}"] > self.evaluation_result[f"best_val_{self.args.metrics[0]}"]:
#                 for metric in self.args.metrics:
#                     self.evaluation_result[f"best_val_{metric}"] = evaluation_result[f"current_val_{metric}"]
#                     self.evaluation_result[f"best_test_{metric}"] = evaluation_result[f"current_test_{metric}"]
#                 self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
            
#             current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
#                 "\t".join([f"curr_val_{metric}: {evaluation_result[f'current_val_{metric}']:.4f}\tcurr_test_{metric}: {evaluation_result[f'current_test_{metric}']:.4f}" for metric in self.args.metrics])
        
#             best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
#                 "\t".join([f"best_val_{metric}: {self.evaluation_result[f'best_val_{metric}']:.4f}\tbest_test_{metric}: {self.evaluation_result[f'best_test_{metric}']:.4f}" for metric in self.args.metrics])
    
#             print(current_output)
#             print(best_output)
#         else:
#             for metric in self.args.metrics:
#                 evaluation_result[f"current_{metric}"] /= tot_samples
        
#             if evaluation_result[f"current_{self.args.metrics[0]}"] > self.evaluation_result[f"best_{self.args.metrics[0]}"]:
#                 for metric in self.args.metrics:
#                     self.evaluation_result[f"best_{metric}"] = evaluation_result[f"current_{metric}"]
#                 self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
            
#             current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
#                 "\t".join([f"curr_{metric}: {evaluation_result[f'current_{metric}']:.4f}" for metric in self.args.metrics])
        
#             best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
#                 "\t".join([f"best_{metric}: {self.evaluation_result[f'best_{metric}']:.4f}" for metric in self.args.metrics])
        
#             print(current_output)
#             print(best_output)
            
#         self.logger.add_log(evaluation_result)
            
import os
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from openfgl.data.distributed_dataset_loader import FGLDataset
from openfgl.utils.basic_utils import load_client, load_server
from openfgl.utils.logger import Logger
from openfgl.utils.result_utils import (
    append_csv,
    write_rows_csv,
    state_dict_numel,
    model_adapter_numel,
)
from openfgl.utils.spectral_utils import compute_clients_spectral_report


class FGLTrainer:
    """
    Federated Graph Learning Trainer.

    This enhanced version keeps the original OpenFGL training flow and adds:
    1. client-level metrics;
    2. weighted mean / worst-client / std metrics;
    3. upload/download parameter counting;
    4. optional CSV logging;
    5. optional FedSLA spectral mismatch logging.

    Required original interfaces:
    - load_client(...)
    - load_server(...)
    - client.task.evaluate(...)
    - server.send_message()
    - server.execute()
    - Logger.add_log(...)
    """

    def __init__(self, args):
        """
        Initialize FGLTrainer.

        Args:
            args: argparse.Namespace-like object.
        """
        self.args = args
        self.message_pool = {}

        fgl_dataset = FGLDataset(args)
        self.processed_dir = fgl_dataset.processed_dir

        self.device = torch.device(
            f"cuda:{args.gpuid}"
            if (torch.cuda.is_available() and args.use_cuda)
            else "cpu"
        )

        self.clients = [
            load_client(
                args,
                client_id,
                fgl_dataset.local_data[client_id],
                fgl_dataset.processed_dir,
                self.message_pool,
                self.device,
            )
            for client_id in range(self.args.num_clients)
        ]

        self.server = load_server(
            args,
            fgl_dataset.global_data,
            fgl_dataset.processed_dir,
            self.message_pool,
            self.device,
        )

        self.result_dir = self._build_result_dir()

        self.evaluation_result = {"best_round": 0}

        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_val_{metric}"] = 0.0
                self.evaluation_result[f"best_test_{metric}"] = 0.0
                self.evaluation_result[f"best_worst_val_{metric}"] = 0.0
                self.evaluation_result[f"best_worst_test_{metric}"] = 0.0
                self.evaluation_result[f"best_std_val_{metric}"] = 0.0
                self.evaluation_result[f"best_std_test_{metric}"] = 0.0

        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = 0.0
                self.evaluation_result[f"best_worst_{metric}"] = 0.0
                self.evaluation_result[f"best_std_{metric}"] = 0.0

        self.logger = Logger(
            args,
            self.message_pool,
            fgl_dataset.processed_dir,
            self.server.personalized,
        )

    def _build_result_dir(self) -> str:
        """
        Build result directory.

        Priority:
        1. args.result_root
        2. args.log_root/results
        3. processed_dir/results
        """
        result_root = getattr(self.args, "result_root", None)

        if result_root is None:
            log_root = getattr(self.args, "log_root", None)
            if log_root is not None:
                result_root = os.path.join(log_root, "results")
            else:
                result_root = os.path.join(self.processed_dir, "results")

        exp_name = getattr(self.args, "exp_name", None)
        if exp_name is None:
            dataset_name = "_".join(self.args.dataset) if isinstance(self.args.dataset, list) else str(self.args.dataset)
            exp_name = f"{self.args.fl_algorithm}_{self.args.task}_{dataset_name}"

        seed = getattr(self.args, "seed", None)
        if seed is not None:
            exp_name = f"{exp_name}_seed_{seed}"

        return os.path.join(result_root, exp_name)

    def train(self):
        """
        Train for args.num_rounds communication rounds.
        """
        for round_id in range(self.args.num_rounds):
            num_sampled_clients = max(
                1,
                int(self.args.num_clients * self.args.client_frac),
            )

            sampled_clients = sorted(
                random.sample(
                    list(range(self.args.num_clients)),
                    num_sampled_clients,
                )
            )

            print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")

            self.message_pool["round"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients

            self.server.send_message()

            for client_id in sampled_clients:
                self.clients[client_id].execute()
                self.clients[client_id].send_message()

            self.server.execute()

            self.evaluate()
            print("-" * 50)

        self.logger.save()

    def evaluate(self):
        """
        Evaluate current round.

        Supported evaluation modes:
        - local_model_on_local_data
        - local_model_on_global_data
        - global_model_on_local_data
        - global_model_on_global_data
        """
        current_round = self.message_pool["round"]

        evaluation_result: Dict[str, Any] = {
            "current_round": current_round,
        }

        client_metric_rows: List[Dict[str, Any]] = []
        client_metric_cache: Dict[str, Dict[str, List[float]]] = {}
        client_sample_list: List[int] = []

        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] = 0.0
                evaluation_result[f"current_test_{metric}"] = 0.0
                evaluation_result[f"current_worst_val_{metric}"] = 0.0
                evaluation_result[f"current_worst_test_{metric}"] = 0.0
                evaluation_result[f"current_std_val_{metric}"] = 0.0
                evaluation_result[f"current_std_test_{metric}"] = 0.0

                client_metric_cache[metric] = {
                    "val": [],
                    "test": [],
                }

        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] = 0.0
                evaluation_result[f"current_worst_{metric}"] = 0.0
                evaluation_result[f"current_std_{metric}"] = 0.0

                client_metric_cache[metric] = {
                    "value": [],
                }

        tot_samples = 0
        one_time_infer = False

        for client_id in range(self.args.num_clients):
            num_samples, result = self._evaluate_one_client(client_id)

            if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
                row = {
                    "round": current_round,
                    "client_id": client_id,
                    "num_samples": num_samples,
                }

                for metric in self.args.metrics:
                    val_metric = self._to_float(result[f"{metric}_val"])
                    test_metric = self._to_float(result[f"{metric}_test"])

                    evaluation_result[f"current_val_{metric}"] += val_metric * num_samples
                    evaluation_result[f"current_test_{metric}"] += test_metric * num_samples

                    client_metric_cache[metric]["val"].append(val_metric)
                    client_metric_cache[metric]["test"].append(test_metric)

                    row[f"val_{metric}"] = val_metric
                    row[f"test_{metric}"] = test_metric

                client_metric_rows.append(row)

            elif self.args.task in ["node_clust"]:
                row = {
                    "round": current_round,
                    "client_id": client_id,
                    "num_samples": num_samples,
                }

                for metric in self.args.metrics:
                    metric_value = self._to_float(result[f"{metric}"])

                    evaluation_result[f"current_{metric}"] += metric_value * num_samples
                    client_metric_cache[metric]["value"].append(metric_value)

                    row[metric] = metric_value

                client_metric_rows.append(row)

            client_sample_list.append(num_samples)

            if self.args.evaluation_mode == "global_model_on_global_data":
                one_time_infer = True

            if one_time_infer:
                tot_samples = num_samples
                break
            else:
                tot_samples += num_samples

        if tot_samples <= 0:
            raise RuntimeError("No samples were evaluated. Please check dataset split and evaluation mode.")

        self._finalize_metric_aggregation(
            evaluation_result=evaluation_result,
            client_metric_cache=client_metric_cache,
            client_sample_list=client_sample_list,
            tot_samples=tot_samples,
        )

        self._add_communication_stats(evaluation_result)
        self._add_parameter_stats(evaluation_result)
        self._maybe_add_spectral_stats(evaluation_result)

        self._print_evaluation(evaluation_result)
        self._save_round_outputs(evaluation_result, client_metric_rows)

        self.logger.add_log(evaluation_result)

    def _evaluate_one_client(self, client_id: int) -> Tuple[int, Dict[str, Any]]:
        """
        Evaluate one client according to args.evaluation_mode.
        """
        if self.args.evaluation_mode == "local_model_on_local_data":
            num_samples = self.clients[client_id].task.num_samples
            result = self.clients[client_id].task.evaluate()

        elif self.args.evaluation_mode == "local_model_on_global_data":
            num_samples = self.server.task.num_samples
            result = self.clients[client_id].task.evaluate(
                self.server.task.splitted_data
            )

        elif self.args.evaluation_mode == "global_model_on_local_data":
            num_samples = self.clients[client_id].task.num_samples

            if self.server.personalized:
                raise ValueError(
                    f"personalized algorithm {self.args.fl_algorithm} "
                    f"doesn't support global model evaluation."
                )

            result = self.server.task.evaluate(
                self.clients[client_id].task.splitted_data
            )

        elif self.args.evaluation_mode == "global_model_on_global_data":
            num_samples = self.server.task.num_samples

            if self.server.personalized:
                raise ValueError(
                    f"personalized algorithm {self.args.fl_algorithm} "
                    f"doesn't support global model evaluation."
                )

            result = self.server.task.evaluate()

        else:
            raise ValueError(
                f"Unsupported evaluation_mode: {self.args.evaluation_mode}"
            )

        return num_samples, result

    def _finalize_metric_aggregation(
        self,
        evaluation_result: Dict[str, Any],
        client_metric_cache: Dict[str, Dict[str, List[float]]],
        client_sample_list: List[int],
        tot_samples: int,
    ):
        """
        Finalize weighted mean, worst-client, and std metrics.
        """
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] /= tot_samples
                evaluation_result[f"current_test_{metric}"] /= tot_samples

                val_list = client_metric_cache[metric]["val"]
                test_list = client_metric_cache[metric]["test"]

                evaluation_result[f"current_worst_val_{metric}"] = float(np.min(val_list))
                evaluation_result[f"current_worst_test_{metric}"] = float(np.min(test_list))
                evaluation_result[f"current_std_val_{metric}"] = float(np.std(val_list))
                evaluation_result[f"current_std_test_{metric}"] = float(np.std(test_list))
                evaluation_result[f"current_unweighted_val_{metric}"] = float(np.mean(val_list))
                evaluation_result[f"current_unweighted_test_{metric}"] = float(np.mean(test_list))

            main_metric = self.args.metrics[0]

            if (
                evaluation_result[f"current_val_{main_metric}"]
                > self.evaluation_result[f"best_val_{main_metric}"]
            ):
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_val_{metric}"] = evaluation_result[f"current_val_{metric}"]
                    self.evaluation_result[f"best_test_{metric}"] = evaluation_result[f"current_test_{metric}"]
                    self.evaluation_result[f"best_worst_val_{metric}"] = evaluation_result[f"current_worst_val_{metric}"]
                    self.evaluation_result[f"best_worst_test_{metric}"] = evaluation_result[f"current_worst_test_{metric}"]
                    self.evaluation_result[f"best_std_val_{metric}"] = evaluation_result[f"current_std_val_{metric}"]
                    self.evaluation_result[f"best_std_test_{metric}"] = evaluation_result[f"current_std_test_{metric}"]

                self.evaluation_result["best_round"] = evaluation_result["current_round"]

        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] /= tot_samples

                value_list = client_metric_cache[metric]["value"]
                evaluation_result[f"current_worst_{metric}"] = float(np.min(value_list))
                evaluation_result[f"current_std_{metric}"] = float(np.std(value_list))
                evaluation_result[f"current_unweighted_{metric}"] = float(np.mean(value_list))

            main_metric = self.args.metrics[0]

            if (
                evaluation_result[f"current_{main_metric}"]
                > self.evaluation_result[f"best_{main_metric}"]
            ):
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_{metric}"] = evaluation_result[f"current_{metric}"]
                    self.evaluation_result[f"best_worst_{metric}"] = evaluation_result[f"current_worst_{metric}"]
                    self.evaluation_result[f"best_std_{metric}"] = evaluation_result[f"current_std_{metric}"]

                self.evaluation_result["best_round"] = evaluation_result["current_round"]

    def _add_communication_stats(self, evaluation_result: Dict[str, Any]):
        """
        Add upload/download parameter statistics.

        This is parameter-count based, not byte-size based.
        """
        upload_params = 0

        for client_id in self.message_pool.get("sampled_clients", []):
            client_msg = self.message_pool.get(f"client_{client_id}", {})

            if "num_upload_params" in client_msg:
                upload_params += int(client_msg["num_upload_params"])
            elif "global_state" in client_msg:
                upload_params += state_dict_numel(client_msg["global_state"])
            elif "weight" in client_msg:
                upload_params += state_dict_numel(client_msg["weight"])

        server_msg = self.message_pool.get("server", {})
        server_params = 0

        if "global_state" in server_msg:
            server_params = state_dict_numel(server_msg["global_state"])
        elif "weight" in server_msg:
            server_params = state_dict_numel(server_msg["weight"])

        download_params = server_params * len(self.message_pool.get("sampled_clients", []))

        evaluation_result["current_upload_params"] = int(upload_params)
        evaluation_result["current_download_params"] = int(download_params)
        evaluation_result["current_total_comm_params"] = int(upload_params + download_params)

    def _add_parameter_stats(self, evaluation_result: Dict[str, Any]):
        """
        Add local adapter parameter statistics.

        For FedSLA, adapter params usually include parameters named:
        - *.A
        - *.B
        - *.Delta
        """
        adapter_params = []

        for client in self.clients:
            if hasattr(client.task, "model"):
                adapter_params.append(model_adapter_numel(client.task.model))

        if len(adapter_params) > 0:
            evaluation_result["current_adapter_params_avg"] = float(np.mean(adapter_params))
            evaluation_result["current_adapter_params_total"] = int(np.sum(adapter_params))
        else:
            evaluation_result["current_adapter_params_avg"] = 0.0
            evaluation_result["current_adapter_params_total"] = 0

    def _maybe_add_spectral_stats(self, evaluation_result: Dict[str, Any]):
        """
        Optionally compute FedSLA spectral mismatch.

        Enable by setting:
            args.log_spectral_every = 10
        or:
            args.save_spectral = True
        """
        if self.args.task != "graph_cls":
            return

        if self.args.fl_algorithm.lower() != "fedsla":
            return

        log_spectral_every = int(getattr(self.args, "log_spectral_every", 0))
        save_spectral = bool(getattr(self.args, "save_spectral", False))

        if log_spectral_every <= 0 and not save_spectral:
            return

        current_round = evaluation_result["current_round"]

        if log_spectral_every > 0 and current_round % log_spectral_every != 0:
            return

        bins = int(getattr(self.args, "spectral_bins", 20))
        max_graphs = getattr(self.args, "spectral_max_graphs", None)
        reduce = getattr(self.args, "spectral_reduce", "fro")
        layer_names = getattr(self.args, "spectral_layers", None)

        try:
            summary, summary_rows, response_rows = compute_clients_spectral_report(
                clients=self.clients,
                round_id=current_round,
                bins=bins,
                max_graphs=max_graphs,
                layer_names=layer_names,
                reduce=reduce,
            )
        except Exception as exc:
            print(f"[warning] spectral analysis failed at round {current_round}: {exc}")
            return

        for key, value in summary.items():
            evaluation_result[f"current_{key}"] = value

        if save_spectral or bool(getattr(self.args, "save_metrics_csv", False)):
            spectral_summary_path = os.path.join(self.result_dir, "spectral_summary.csv")
            spectral_response_path = os.path.join(
                self.result_dir,
                f"spectral_response_round_{current_round}.csv",
            )

            if len(summary_rows) > 0:
                write_rows_csv(spectral_summary_path, summary_rows, append=True)

            if len(response_rows) > 0:
                write_rows_csv(spectral_response_path, response_rows, append=False)

    def _print_evaluation(self, evaluation_result: Dict[str, Any]):
        """
        Print current and best metrics.
        """
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            current_parts = [f"curr_round: {evaluation_result['current_round']}"]

            for metric in self.args.metrics:
                current_parts.append(
                    f"curr_val_{metric}: {evaluation_result[f'current_val_{metric}']:.4f}"
                )
                current_parts.append(
                    f"curr_test_{metric}: {evaluation_result[f'current_test_{metric}']:.4f}"
                )
                current_parts.append(
                    f"worst_test_{metric}: {evaluation_result[f'current_worst_test_{metric}']:.4f}"
                )
                current_parts.append(
                    f"std_test_{metric}: {evaluation_result[f'current_std_test_{metric}']:.4f}"
                )

            best_parts = [f"best_round: {self.evaluation_result['best_round']}"]

            for metric in self.args.metrics:
                best_parts.append(
                    f"best_val_{metric}: {self.evaluation_result[f'best_val_{metric}']:.4f}"
                )
                best_parts.append(
                    f"best_test_{metric}: {self.evaluation_result[f'best_test_{metric}']:.4f}"
                )
                best_parts.append(
                    f"best_worst_test_{metric}: {self.evaluation_result[f'best_worst_test_{metric}']:.4f}"
                )

            print("\t".join(current_parts))
            print("\t".join(best_parts))

        elif self.args.task in ["node_clust"]:
            current_parts = [f"curr_round: {evaluation_result['current_round']}"]

            for metric in self.args.metrics:
                current_parts.append(
                    f"curr_{metric}: {evaluation_result[f'current_{metric}']:.4f}"
                )
                current_parts.append(
                    f"worst_{metric}: {evaluation_result[f'current_worst_{metric}']:.4f}"
                )
                current_parts.append(
                    f"std_{metric}: {evaluation_result[f'current_std_{metric}']:.4f}"
                )

            best_parts = [f"best_round: {self.evaluation_result['best_round']}"]

            for metric in self.args.metrics:
                best_parts.append(
                    f"best_{metric}: {self.evaluation_result[f'best_{metric}']:.4f}"
                )
                best_parts.append(
                    f"best_worst_{metric}: {self.evaluation_result[f'best_worst_{metric}']:.4f}"
                )

            print("\t".join(current_parts))
            print("\t".join(best_parts))

        print(
            f"upload_params: {evaluation_result.get('current_upload_params', 0)}\t"
            f"download_params: {evaluation_result.get('current_download_params', 0)}\t"
            f"total_comm_params: {evaluation_result.get('current_total_comm_params', 0)}\t"
            f"adapter_params_avg: {evaluation_result.get('current_adapter_params_avg', 0):.0f}"
        )

        if "current_spectral_delta_mean" in evaluation_result:
            print(
                f"spectral_delta_mean: {evaluation_result['current_spectral_delta_mean']:.6e}\t"
                f"spectral_delta_max: {evaluation_result['current_spectral_delta_max']:.6e}"
            )

    def _save_round_outputs(
        self,
        evaluation_result: Dict[str, Any],
        client_metric_rows: List[Dict[str, Any]],
    ):
        """
        Save per-round results to CSV if enabled.

        Enable by:
            args.save_metrics_csv = True
            args.save_client_metrics = True
        """
        save_metrics_csv = bool(getattr(self.args, "save_metrics_csv", False))
        save_client_metrics = bool(getattr(self.args, "save_client_metrics", False))

        if save_metrics_csv:
            metrics_path = os.path.join(self.result_dir, "metrics.csv")
            append_csv(metrics_path, evaluation_result)

        if save_client_metrics and len(client_metric_rows) > 0:
            client_metrics_path = os.path.join(self.result_dir, "client_metrics.csv")
            write_rows_csv(client_metrics_path, client_metric_rows, append=True)

    @staticmethod
    def _to_float(value: Any) -> float:
        """
        Convert torch / numpy / python scalar to float.
        """
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())

        if isinstance(value, np.ndarray):
            return float(value.item())

        return float(value)
        
        
        
     