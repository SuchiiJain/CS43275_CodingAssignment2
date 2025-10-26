import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
import numpy as np

cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if cuda else "cpu")
seed = 1008
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def quadratic_data_generator(data_size):
    x = torch.randn(data_size, 1) - 2
    x = x.to(device)
    y = x**2 + 4*x - 3
    y = y.to(device)
    return x, y

def cubic_data_generator(data_size=100):
    x = torch.randn(data_size, 1) - 2
    x = x.to(device)
    y = x**3 + 4*(x**2) - 3
    y = y.to(device)
    return x, y

class Linear_0H(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(1, 1)
    def forward(self, x):
        return self.classifier(x)

class Linear_1H(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(1, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
    def forward(self, x):
        return self.classifier(x)

class Linear_2H(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(1, 5),
            nn.ReLU(),
            nn.Linear(5, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
    def forward(self, x):
        return self.classifier(x)

def train(model, epochs, x, y, lr=0.01):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for epoch in range(epochs):
        y_pred = model(x)
        loss = criterion(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")
    return y_pred.detach()

if __name__ == "__main__":
    x, y = quadratic_data_generator(128)
    model = Linear_2H().to(device)
    y_pred = train(model, epochs=1000, x=x, y=y)
    plt.scatter(x.cpu(), y.cpu(), label="true")
    plt.scatter(x.cpu(), y_pred.cpu(), label="pred")
    plt.legend()
    plt.title("Quadratic: Linear_2H")
    plt.show()
