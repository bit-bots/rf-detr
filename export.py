from rfdetr import RFDETRNano

model = RFDETRNano(pretrain_weights="/home/jan/git/bitbots/rf-detr/output/checkpoint_best_total.pth")

model.export(simplify=True)
