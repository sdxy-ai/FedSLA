from openfgl.utils.basic_utils import seed_everything
from openfgl.config import args
from openfgl.data.distributed_dataset_loader import FGLDataset
from openfgl.flcore.trainer import FGLTrainer
import os


def main():
    seed_everything(2024)

    # --- configure experiment (edit as needed) ---
    args.root = "dataset"
    args.dataset = ["Cora"]
    args.simulation_mode = "subgraph_fl_louvain"
    args.num_clients = 10
    args.fl_algorithm = "fedavg"
    args.model = ["gcn"]
    args.metrics = ["accuracy"]
    args.num_rounds = 2
    args.use_cuda = False

    # --- ensure processed distributed data exists (will create if missing) ---
    ds = FGLDataset(args)
    processed_dir = ds.processed_dir
    if not os.path.exists(processed_dir):
        print(f"Processed data not found at {processed_dir}, running processing()...")
        ds.process()
    else:
        print(f"Found processed data: {processed_dir}")

    # --- run training ---
    trainer = FGLTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
