from openfgl.flcore.base import BaseServer


class LocalServer(BaseServer):
    """
    Dummy server for Local baseline.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

        self.task.model = None
        self.personalized = True
        self.round = 0

    def send_message(self):
        self.message_pool["server"] = {
            "round": self.round,
        }

    def execute(self):
        self.round += 1
        self.message_pool["server"] = {
            "round": self.round,
        }