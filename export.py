from rfdetr import RFDETRNano

model = RFDETRNano(
    line_segmentation_head=True,
    pretrain_weights="output/checkpoint_best_ema.pth",
)

model.export(simplify=True, fp16=True)
