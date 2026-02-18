import pandas as pd
import torch

from spflow.learn import train_gradient_descent
from utils import create_custom_classif_pc, get_accuracy

from options import OUT_CHANNELS

torch.manual_seed(1)

train_np = pd.read_csv("./68_train.csv").iloc[:, 1:].to_numpy()
train_ts = torch.Tensor(train_np)
train_ds = torch.utils.data.TensorDataset(train_ts[:, :-1], train_ts[:, -1].to(torch.long))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=1024, shuffle=True)

test_np = pd.read_csv("./68_test.csv").iloc[:, 1:].to_numpy()
test_ts = torch.Tensor(test_np)
test_ds = torch.utils.data.TensorDataset(test_ts)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=True)

# TODO does not yet work with SPFlow for training
val_np = pd.read_csv("./68_val.csv").iloc[:, 1:].to_numpy()
val_ts = torch.Tensor(val_np)
# targets = val_ts[:, -1].to(torch.long)
# one_hot_matrix = F.one_hot(targets, num_classes=2)
# print(one_hot_matrix.shape)
val_ds = torch.utils.data.TensorDataset(val_ts[:, :-1], val_ts[:, -1].to(torch.long))
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=True)

model = create_custom_classif_pc(train_np.shape[1] - 1, OUT_CHANNELS)

train_gradient_descent(model, train_loader, epochs=2200, lr=0.5, verbose=True,
                       is_classification=True)  # , validation_dataloader=val_loader)

print("test accuracy:", get_accuracy(model, test_ts))

torch.save(model.state_dict(), "./model.pt")
