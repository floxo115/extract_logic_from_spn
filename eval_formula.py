import pandas as pd
import sympy as sp
import torch

from options import OUT_CHANNELS
from utils import create_custom_classif_pc, get_logic

model = create_custom_classif_pc(10, OUT_CHANNELS)
model.load_state_dict(torch.load("./model.pt"))

x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = sp.symbols('x0:11')
with open("formulas0.txt", "r") as f:
    expr0 = f.read()
    expr0 = eval(expr0)

with open("formulas1.txt", "r") as f:
    expr1 = f.read()
    expr1 = eval(expr1)

data = pd.read_csv('68_test.csv')

X = data.iloc[:, 1:]
y = data.iloc[:, -1]

res = 0
n_preds = 0
for XX in data.iloc[:, 1:].iterrows():
    XX = XX[1]
    new_expr0 = expr0.subs(
        {x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})
    new_expr1 = expr1.subs(
        {x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})

    if  new_expr0 == new_expr1:
        continue # no prediction, since both formulas are evaluating to the same

    res += (new_expr1 == XX[10])
    n_preds += 1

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
