import sys

sys.path.append("../python")
import needle as ndl
import needle.nn as nn
import numpy as np
import time
import os

np.random.seed(0)
# MY_DEVICE = ndl.backend_selection.cuda()


def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    ### BEGIN YOUR SOLUTION
    return nn.Sequential(nn.Residual(nn.Sequential(
        nn.Linear(dim, hidden_dim), norm(hidden_dim), nn.ReLU(),
        nn.Dropout(drop_prob), nn.Linear(hidden_dim, dim), norm(dim))), nn.ReLU())
    ### END YOUR SOLUTION


def MLPResNet(
    dim,
    hidden_dim=100,
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
):
    ### BEGIN YOUR SOLUTION
    modules = [nn.Linear(dim, hidden_dim), nn.ReLU()]
    modules.extend(ResidualBlock(hidden_dim, hidden_dim // 2, norm, drop_prob)
                   for _ in range(num_blocks))
    modules.append(nn.Linear(hidden_dim, num_classes))
    return nn.Sequential(*modules)
    ### END YOUR SOLUTION


def epoch(dataloader, model, opt=None):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    if opt is None:
        model.eval()
    else:
        model.train()
    loss_fn = nn.SoftmaxLoss()
    total, errors, loss_sum = 0, 0, 0.0
    for X, y in dataloader:
        if len(X.shape) > 2:
            X = X.reshape((X.shape[0], int(np.prod(X.shape[1:]))))
        if opt is not None:
            opt.reset_grad()
        logits = model(X)
        loss = loss_fn(logits, y)
        count = y.shape[0]
        errors += int(np.sum(logits.numpy().argmax(axis=1) != y.numpy()))
        loss_sum += float(loss.numpy()) * count
        total += count
        if opt is not None:
            loss.backward()
            opt.step()
    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return errors / total, loss_sum / total
    ### END YOUR SOLUTION


def train_mnist(
    batch_size=100,
    epochs=10,
    optimizer=ndl.optim.Adam,
    lr=0.001,
    weight_decay=0.001,
    hidden_dim=100,
    data_dir="data",
):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    train = ndl.data.MNISTDataset(os.path.join(data_dir, "train-images-idx3-ubyte.gz"),
                                  os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    test = ndl.data.MNISTDataset(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"),
                                 os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    train_loader = ndl.data.DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = ndl.data.DataLoader(test, batch_size=batch_size, shuffle=False)
    model = MLPResNet(784, hidden_dim=hidden_dim)
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)
    for index in range(epochs):
        train_error, train_loss = epoch(train_loader, model, opt)
        test_error, test_loss = epoch(test_loader, model)
        print(f"epoch={index} train_error={train_error:.6f} train_loss={train_loss:.6f} "
              f"test_error={test_error:.6f} test_loss={test_loss:.6f}", flush=True)
    return train_error, train_loss, test_error, test_loss
    ### END YOUR SOLUTION


if __name__ == "__main__":
    train_mnist(data_dir="../data")
