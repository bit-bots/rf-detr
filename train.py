import wandb
from rfdetr import RFDETRNano

# Initialize the wandb run with the entity
project = "RF-DETR-nano-TORSO21"
wandb.init(
    project=project,
    entity="bitbots",
)

model = RFDETRNano()

model.train(
    dataset_dir="/homes/17gutsche/git/bitbots/TORSO_21_dataset/data/reality_rfdetr",
    epochs=100,
    batch_size=32,
    grad_accum_steps=4,
    lr=1e-4,
    early_stopping=True,
    early_stopping_patience=5,
    output_dir="output",
    wandb=True,
    project=project,
)
