'''
import kagglehub

# Download latest version
path = kagglehub.dataset_download("crawford/emnist")

print("Path to dataset files:", path)
'''
'''

from emnist import extract_training_samples
from emnist import list_datasets
list_datasets()
images, labels = extract_training_samples('digits')
print(images.shape)
print(labels.shape)
'''

#-------------------------------------
#-------------------------------------

#IMPORTING AI LIBRARIES
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt


#-------------------------------------
#-------------------------------------

#CONVERT DATA TO RANK 4 TENSORS
transforms = transforms.ToTensor()
print('JO: transforms set')

#-------------------------------------
#-------------------------------------

#ASSIGNING DATA SETS
train_data = datasets.EMNIST(root='/data', split='letters', train=True, download=True, transform=transforms)
print('JO: training data set')

#-------------------------------------
#-------------------------------------

test_data = datasets.EMNIST(root='/data', split='letters', train=False, download=True, transform=transforms)
print('JO: test data set')

#-------------------------------------
#-------------------------------------

#CREATING SMALL BATCH
train_loader = DataLoader(train_data, batch_size=10, shuffle=True)
test_loader = DataLoader(test_data, batch_size=10, shuffle=False)
print('JO: data loaders made with batch size 10')

#-------------------------------------
#-------------------------------------

#ACTUAL CNN MODEL
class ConvolutionalNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        #Convolution layers
        self.conv1 = nn.Conv2d(1, 6, 3, 1)
        self.conv2 = nn.Conv2d(6, 16, 3, 1)
        #Fully Connected Layers (to flatten at the end)
        self.fc1 = nn.Linear(5*5*16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 27)

    def forward(self, X):
        #Convolutions
        X = F.relu(self.conv1(X))
        X = F.max_pool2d(X, 2, 2)
        X = F.relu(self.conv2(X))
        X = F.max_pool2d(X, 2, 2)
        #Re-view to flatten
        X = X.view(-1, 16*5*5) #-1 so we can vary the batch size
        #Fully connected
        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)
        return F.log_softmax(X, dim=1)#???

torch.manual_seed(41)
model = ConvolutionalNetwork()
print(model)

#Loss function optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
print('JO: Loss Function optimizer defined')

#-------------------------------------
#-------------------------------------

#TRAINING

import time
start_time = time.time()


#Creating variables to track progress
epochs = 5
train_losses = []
test_losses = []
train_correct = []
test_correct = []

#Epoch for loops
for i in range(epochs):
    trn_corr = 0
    tst_corr = 0


    #Actual Training
    for b,(X_train, y_train) in enumerate(train_loader):
        y_train = y_train - 1
        b+=1 #start batches at 1
        y_pred = model(X_train)#2d, not flat. Getting predicted values
        loss = criterion(y_pred, y_train)#compares predictions to actual labels

        predicted = torch.max(y_pred.data, 1)[1] #add up correct predictions. Indexed off first point(???)
        batch_corr = (predicted == y_train).sum()#how many correct from specific batch. true/false = 1/0
        trn_corr += batch_corr

        #Update parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #Print results
        if b%600 == 0:
            print(f'Epoch: {i}; Batch: {b}; Loss: {loss.item()}')

    #updating training data
    train_losses.append(loss)
    train_correct.append(trn_corr)

    #Testing
    with torch.no_grad(): #no gradient so weights don't update while testing
        for b,(X_test, y_test) in enumerate(test_loader):
            y_val = model(X_test)
            predicted = torch.max(y_val.data, 1)[1]
            tst_corr += (predicted == y_test).sum()

    loss = criterion(y_val, y_test)
    test_losses.append(loss)
    test_correct.append(tst_corr)

#Keeping track of training time
current_time = time.time()
total = current_time - start_time
print(f'Training Lasted: {total/60} minutes')







