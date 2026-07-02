from rfdetr import RFDETRNano

# Initialize the wandb run with the entity
project = "RF-DETR-nano-TORSO21"
#wandb.init(
#    project=project,
#    entity="bitbots",
#)

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

model = RFDETRNano(line_segmentation_head=True)

model.train(
    dataset_dir="/homes/17vahl/yoeo-detr/TORSO_21_dataset/data/reality_rfdetr",
    epochs=100,
    batch_size=32,
    grad_accum_steps=4,
    lr=1e-4,
    early_stopping=True,
    early_stopping_patience=5,
    output_dir="output",
    wandb=False,
    project=project,
    line_segmentation_head=True,
    line_seg_dataset_dir="/homes/17vahl/yoeo-detr/TORSO_21_dataset/data/reality",
    line_seg_loss_coef=2.0,
)
