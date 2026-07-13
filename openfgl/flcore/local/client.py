from openfgl.flcore.base import BaseClient


class LocalClient(BaseClient):
    """
    Local-only baseline.

    Each client trains an independent model on its own local dataset.
    No trainable model parameters are uploaded to or downloaded from
    the server.
    """

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ):
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
            personalized=True,
        )

    def execute(self):
        # Use the same GraphClsTask training path as other baselines.
        # The optimizer state is retained across communication rounds.
        self.task.train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "num_upload_params": 0,
        }