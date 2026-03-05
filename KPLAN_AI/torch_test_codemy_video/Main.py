

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


class Model(nn.Module):
    def __init__(self, in_features = 4, h1 = 8, h2 = 12, out_features = 3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, h1) #in features --> h1; fc = fully connected
        self.fc2 = nn.Linear(h1, h2) #h1 --> h2
        self.out  = nn.Linear(h2, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)

        return x

torch.manual_seed(39)
model = Model()

url = "https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/0e7a9b0a5d22642a06d3d5b9bcbad9890c8ee534/iris.csv"
my_df = pd.read_csv(url)

my_df['species'] = my_df['species'].replace('setosa', 0.0)
my_df['species'] = my_df['species'].replace('versicolor', 1.0)
my_df['species'] = my_df['species'].replace('virginica', 2.0)

X = my_df.drop('species', axis = 1)
y = my_df['species']

X = X.values
y = y.values

#print(X)
#print(y)

X_train, X_test, y_train, y_test = (
train_test_split(X, y, test_size = 0.2, random_state = 39))

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)

epochs = 200
losses = []

for i in range(epochs):
    y_pred  = model.forward(X_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.detach().numpy())
    if i % 10 == 0:
        print(f"Epoch: {i}")
        print(f"Loss: {loss}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
'''

for i in range(epochs):
    y_pred  = model.forward(X_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.detach().numpy())
    if i % 10000 == 0:
        print(f"Epoch: {i}")
        print(f"Loss: {loss}")
    if i < 400:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
    elif i < 20000:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    elif i < 50000:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    elif i < 70000:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    elif i < 80000:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
    elif i < 90000:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()'''


plt.plot(range(epochs), losses)
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.show()
