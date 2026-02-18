import sympy as sp
import pandas as pd

x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = sp.symbols('x0:11')
with open("formulas.txt", "r") as f:
    expr = f.read()
    expr = eval(expr)

data = pd.read_csv('68_test.csv')

X = data.iloc[:, 1:]
y = data.iloc[:, -1]

res = 0
for XX in data.iloc[:, 1:].iterrows():
    XX = XX[1]
    new_expr = expr.subs({x0: XX[0], x1: XX[1], x2: XX[2], x3: XX[3], x4: XX[4], x5: XX[5], x6: XX[6], x7: XX[7], x8: XX[8], x9: XX[9]})
    res += (new_expr == XX[10])

print(res/data.shape[0])

# res = sp.simplify_logic(expr.subs({x10:True}),force=True )
# print(res)