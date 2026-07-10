from torch.optim import Adam


class BaseTask:
    """
    Base class for OpenFGL tasks.

    For graph classification, the raw PyG dataset can be kept on CPU and
    GraphClsTask moves complete batches to the target device.

    In graph_fl_cross_domain, the server may receive global_data=None.
    In that case the task intentionally has no data/model/optimizer.
    """

    def __init__(self, args, client_id, data, data_dir, device):
        self.client_id = client_id
        self.data_dir = data_dir
        self.args = args
        self.device = device

        # These hooks must exist even for a data-less cross-domain server.
        self.override_evaluate = None
        self.step_preprocess = None

        # Cross-domain server may not own global graph data.
        # Do not construct a model because default_model requires self.data.
        if data is None:
            return

        self.data = data

        # Preserve the original OpenFGL/PyG memory behavior.
        if hasattr(self.data, "_data_list"):
            self.data._data_list = None

        keep_graph_data_on_cpu = (
            getattr(self.args, "task", None) == "graph_cls"
            and bool(
                getattr(
                    self.args,
                    "graph_data_on_cpu",
                    True,
                )
            )
        )

        if not keep_graph_data_on_cpu:
            self.data = self.data.to(device)

        # Construct split/loaders before training.
        self.load_train_val_test_split()

        self.model = self.default_model.to(device)

        self.optim = Adam(
            self.model.parameters(),
            lr=self._get_learning_rate(),
            weight_decay=self.args.weight_decay,
        )

    def _get_learning_rate(self):
        """
        Return the effective local learning rate.

        run_exp.py sets both args.local_lr and args.lr, but this fallback
        also keeps compatibility with older OpenFGL entry points.
        """
        return float(
            getattr(
                self.args,
                "local_lr",
                getattr(self.args, "lr", 1e-2),
            )
        )

    def train(self):
        raise NotImplementedError

    def evaluate(self):
        raise NotImplementedError

    @property
    def num_samples(self):
        raise NotImplementedError

    @property
    def default_model(self):
        raise NotImplementedError

    @property
    def default_optim(self):
        raise NotImplementedError

    @property
    def default_loss_fn(self):
        raise NotImplementedError

    @property
    def train_val_test_path(self):
        raise NotImplementedError

    @property
    def default_train_val_test_split(self):
        raise NotImplementedError

    def load_train_val_test_split(self):
        raise NotImplementedError

    def load_custom_model(self, custom_model):
        """
        Load a custom model and recreate its optimizer.
        """
        self.model = custom_model.to(self.device)

        self.optim = Adam(
            self.model.parameters(),
            lr=self._get_learning_rate(),
            weight_decay=self.args.weight_decay,
        )