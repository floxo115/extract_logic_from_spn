import pandas as pd
import sympy as sp
import torch

from options import OUT_CHANNELS
from utils import create_custom_classif_pc, get_logic
from glob import glob
from options import DS_ID
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
# model = create_custom_classif_pc(10, OUT_CHANNELS)
# model.load_state_dict(torch.load("./model.pt"))

x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = sp.symbols('x0:11')
expr0 = []

# todo alphabetical sort here this breaks after 9
for i, fn in enumerate(sorted(glob("./saq_formula0_*.txt"))):
    with open(fn, "r") as f:
        expr0.append( f.read())
        expr0[i] = eval(expr0[i])

expr1 = []
for i, fn in enumerate(sorted(glob("./saq_formula1_*.txt"))):
    with open(fn, "r") as f:
        expr1.append(f.read())
        expr1[i] = eval(expr1[i])

if len(expr0) != len(expr1):
    raise ValueError("len(expr0) != len(expr1)")

ruleset_len = len(expr0)

data = pd.read_csv(f'{DS_ID}_test.csv')
data2 = pd.read_csv(f'{DS_ID}_val.csv')

data = pd.concat([data, data2])

X = data.iloc[:, 1:]
y = data.iloc[:, -1]

res = 0
n_preds = 0
for XX in data.iloc[:, 1:].iterrows():
    XX = XX[1]
    for i in range(ruleset_len):
        new_expr0 = expr0[i].subs(
            {x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})
        new_expr1 = expr1[i].subs(
            {x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})

        if  new_expr0 == new_expr1:
            continue # no prediction, since both formulas are evaluating to the same


        else:
            res += (new_expr1 == XX[10])
            n_preds += 1
            break

print("accuracy for test data", res / n_preds, "with", n_preds, "predictions")

# test_np = pd.read_csv("./68_train.csv").iloc[:, 1:].to_numpy()
# test_ts = torch.Tensor(test_np)
# test_ds = torch.utils.data.TensorDataset(test_ts)
# test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=True)
#
# res = 0
# preds = model.predict(test_ts[:, :-1])
# for XX, pred in zip(data.iloc[:, 1:].iterrows(), preds):
#     XX = XX[1]
#     new_expr = expr.subs(
#         {x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})
#     res += (new_expr == bool(pred.item()))
#
# print("acc. for predictions", res / data.shape[0])
