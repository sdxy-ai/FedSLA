from torch_geometric.nn.pool import *


def load_graph_cls_default_model(args, input_dim, output_dim, client_id=None):
    """
    Load the default model for graph classification tasks.

    Args:
        args (Namespace): Arguments containing model configurations.
        input_dim (int): Dimension of the input features.
        output_dim (int): Dimension of the output features.
        client_id (int, optional): ID of the client in federated learning. Defaults to None.

    Returns:
        torch.nn.Module: The initialized model.
    """
    if client_id is None:  # server
        model_name = args.model[0]
    else:  # client
        if len(args.model) > 1:
            model_id = int(len(args.model) * client_id / args.num_clients)
            model_name = args.model[model_id]
        else:
            model_name = args.model[0]

    if model_name == "gin":
        from openfgl.model.gin import GIN

        return GIN(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "global_edge":
        from openfgl.model.global_edge import GlobalEdge

        return GlobalEdge(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "global_pan":
        from openfgl.model.global_pan import GlobalPAN

        return GlobalPAN(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "global_sag":
        from openfgl.model.global_sag import GlobalSAG

        return GlobalSAG(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "fedsla_cheb":
        from openfgl.model.fedsla_cheb import FedSLAGNN

        return FedSLAGNN(
            in_channels=input_dim,
            hidden_channels=args.hid_dim,
            num_classes=output_dim,
            K=getattr(args, "cheb_k", 5),
            r=getattr(args, "adapter_rank", 4),
            alpha=getattr(args, "adapter_alpha", 1.0),
            dropout=getattr(args, "dropout", 0.5),
            local_head=getattr(args, "local_head", False),
        )
    
    elif model_name == "global_cheb":
        from openfgl.model.global_cheb import GlobalChebGNN

        return GlobalChebGNN(
            in_channels=input_dim,
            hidden_channels=args.hid_dim,
            num_classes=output_dim,
            K=getattr(args, "cheb_k", 5),
            dropout=getattr(args, "dropout", 0.5),
            local_head=getattr(args, "local_head", False),
        )


    elif model_name == "spatial_lora_gin":
        from openfgl.model.spatial_lora_gin import SpatialLoRAGIN

        return SpatialLoRAGIN(
            in_channels=input_dim,
            hidden_channels=args.hid_dim,
            num_classes=output_dim,
            r=getattr(args, "adapter_rank", 4),
            alpha=getattr(args, "adapter_alpha", 1.0),
            dropout=getattr(args, "dropout", 0.5),
            num_layers=getattr(args, "num_layers", 2),
            private_input_layer=getattr(args, "private_input_layer", False),
            local_head=getattr(args, "local_head", False),
        )

    elif model_name == "full_spectral_cheb":
        from openfgl.model.full_spectral_cheb import FullSpectralGNN

        return FullSpectralGNN(
            in_channels=input_dim,
            hidden_channels=args.hid_dim,
            num_classes=output_dim,
            K=getattr(args, "cheb_k", 5),
            alpha=getattr(args, "adapter_alpha", 1.0),
            dropout=getattr(args, "dropout", 0.5),
            num_layers=getattr(args, "num_layers", 2),
            private_input_layer=getattr(args, "private_input_layer", False),
        )

    elif model_name == "fedssp_pyg":
        from openfgl.model.fedssp_pyg import FedSSPPyGGNN

        return FedSSPPyGGNN(
            in_channels=input_dim,
            hidden_channels=args.hid_dim,
            num_classes=output_dim,
            nheads=getattr(args, "fedssp_heads", 4),
            num_layers=getattr(args, "num_layers", 3),
            dropout=getattr(args, "dropout", 0.5),
            pref_alpha=getattr(args, "pref_alpha", 1.0),
            pgpa_tau=getattr(args, "pgpa_tau", 1.0),
            share_mode=getattr(args, "fedssp_share_mode", "official"),
            use_cache=getattr(args, "fedssp_use_cache", True),
        )
    

    else:
        raise ValueError(
            f"Unsupported graph classification model: {model_name}. "
            f"Please check args.model and openfgl/utils/task_utils.py."
        )


def load_node_edge_level_default_model(args, input_dim, output_dim, client_id=None):
    """
    Load the default model for node and edge level tasks.

    Args:
        args (Namespace): Arguments containing model configurations.
        input_dim (int): Dimension of the input features.
        output_dim (int): Dimension of the output features.
        client_id (int, optional): ID of the client in federated learning. Defaults to None.

    Returns:
        torch.nn.Module: The initialized model.
    """
    if client_id is None:  # server
        model_name = args.model[0]
    else:  # client
        if len(args.model) > 1:
            model_id = int(len(args.model) * client_id / args.num_clients)
            model_name = args.model[model_id]
        else:
            model_name = args.model[0]

    if model_name == "mlp":
        from openfgl.model.mlp import MLP

        return MLP(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "gcn":
        from openfgl.model.gcn import GCN

        return GCN(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "gat":
        from openfgl.model.gat import GAT

        return GAT(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "graphsage":
        from openfgl.model.graphsage import GraphSAGE

        return GraphSAGE(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "sgc":
        from openfgl.model.sgc import SGC

        return SGC(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    elif model_name == "gcn2":
        from openfgl.model.gcn2 import GCN2

        return GCN2(
            input_dim=input_dim,
            hid_dim=args.hid_dim,
            output_dim=output_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )

    else:
        raise ValueError(
            f"Unsupported node/edge-level model: {model_name}. "
            f"Please check args.model and openfgl/utils/task_utils.py."
        )