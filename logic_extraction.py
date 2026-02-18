import torch

from utils import create_custom_classif_pc, get_logic

from options import MIN_PROB, OUT_CHANNELS

model = create_custom_classif_pc(10, OUT_CHANNELS)
model.load_state_dict(torch.load("./model.pt"))

with open("formulas0.txt", "w") as f:
    f.write(get_logic(model, min_prob=MIN_PROB, channel=0)[0] + "\n")

with open("formulas1.txt", "w") as f:
    f.write(get_logic(model, min_prob=MIN_PROB, channel=1)[0] + "\n")
