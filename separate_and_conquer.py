import numpy as np
import pandas as pd
import torch
import sympy as sp
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from spflow.learn import train_gradient_descent
from utils import create_custom_classif_pc, get_accuracy, get_logic

from options import OUT_CHANNELS, MIN_PROB, DS_ID, COVERED_EXAMPLES_MIN

torch.manual_seed(1)

train_np = pd.read_csv(f"./{DS_ID}_train.csv").iloc[:, 1:].to_numpy()
train_ts = torch.Tensor(train_np)
train_ds = torch.utils.data.TensorDataset(train_ts[:, :-1], train_ts[:, -1].to(torch.long))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=1024, shuffle=True)

test_np = pd.read_csv(f"./{DS_ID}_test.csv").iloc[:, 1:].to_numpy()
test_ts = torch.Tensor(test_np)
test_ds = torch.utils.data.TensorDataset(test_ts)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=True)

# TODO does not yet work with SPFlow for training
val_np = pd.read_csv(f"./{DS_ID}_val.csv").iloc[:, 1:].to_numpy()
val_ts = torch.Tensor(val_np)
# targets = val_ts[:, -1].to(torch.long)
# one_hot_matrix = F.one_hot(targets, num_classes=2)
# print(one_hot_matrix.shape)
val_ds = torch.utils.data.TensorDataset(val_ts[:, :-1], val_ts[:, -1].to(torch.long))
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=True)

model = create_custom_classif_pc(train_np.shape[1] - 1, OUT_CHANNELS)

formulas0 = []
formulas1 = []
train_idx:np.ndarray = pd.read_csv(f"./{DS_ID}_train.csv").iloc[:, 0].to_numpy()
# run until there is no more change
while True:
    # we create a new train set with the covered examples removed
    train_pd = pd.read_csv(f"./{DS_ID}_train.csv")
    train_np = train_pd.query("idx in @train_idx").to_numpy(dtype=np.float32)[:,1:]
    train_ts = torch.Tensor(train_np)
    train_ds = torch.utils.data.TensorDataset(train_ts[:, :-1], train_ts[:, -1].to(torch.long))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=1024, shuffle=True)

    # we train the probabilistic model on this set
    train_gradient_descent(model, train_loader, epochs=2300, lr=0.5, verbose=True,
                           is_classification=True)  # , validation_dataloader=val_loader)

    # we extract a negative and a positive formula
    formula_neg = get_logic(model, min_prob=MIN_PROB, channel=0)[0]
    formula_pos = get_logic(model, min_prob=MIN_PROB, channel=1)[0]

    formulas0.append(formula_neg)
    formulas1.append(formula_pos)
    # we apply the formulas on the training examples and remove the ones that have the sampes
    # output for both formulas

    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = sp.symbols('x0:11')
    expr0 = eval(formula_neg)
    expr1 = eval(formula_pos)

    train_idx_new = []
    examples = train_pd.query("idx in @train_idx")
    classified_neg_pd = examples.apply(lambda XX:  expr0.subs(
        {x0: XX[1], x1: XX[2], x2: XX[3], x3: XX[4], x4: XX[5], x5: XX[6], x6: XX[7], x7: XX[8], x8: XX[9],
         x9: XX[10]}) == XX[11], axis=1)

    classified_pos_pd = examples.apply(lambda XX:  expr1.subs(
        {x0: XX[1], x1: XX[2], x2: XX[3], x3: XX[4], x4: XX[5], x5: XX[6], x6: XX[7], x7: XX[8], x8: XX[9],
         x9: XX[10]}) == XX[11], axis=1)


    same_classificaiton = np.array(classified_neg_pd == classified_pos_pd)

    examples = examples.iloc[same_classificaiton]

    train_idx_new = np.array(examples.iloc[:, 0])

    if len(train_idx) <= len(train_idx_new) + COVERED_EXAMPLES_MIN:
        break

    train_idx = train_idx_new
    print("#remaining examples:", len(train_idx))

for i, form in enumerate(formulas0):
    with open(f"saq_formula0_{i}.txt", "w") as f:
        f.write(formulas0[i])

for i, form in enumerate(formulas1):
    with open(f"saq_formula1_{i}.txt", "w") as f:
        f.write(formulas1[i])

# print("test accuracy:", get_accuracy(model, test_ts))
#
# torch.save(model.state_dict(), "./model.pt")