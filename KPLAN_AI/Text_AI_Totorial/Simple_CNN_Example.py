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

#-----------------------------------------------

#Convert MNIST images to rank 4 tensors
transforms = transforms.ToTensor()
print('JO: Transforms set')

#Training Data
train_data = datasets.MNIST(root='/cnn_data', train=True, download=True, transform=transforms)
print('JO: train data set')

#Testing Data
test_data = datasets.MNIST(root='/cnn_data', train=False, download=True, transform=transforms)
print('JO: test data set')

#Creating small batch for images
train_loader = DataLoader(train_data, batch_size=10, shuffle=True)
test_loader = DataLoader(test_data, batch_size=10, shuffle=False)
print('JO: data loaders created')

#EXAMPLE, NOT MODEL
conv1 = nn.Conv2d(1, 6, 3, 1)
conv2 = nn.Conv2d(6, 16, 3, 1)

#Get one MNIST image
for i, (X_Train, y_Train) in enumerate(train_data):
    break
#print(X_Train)
print(X_Train.shape) # 28x28 image

x = X_Train.view(1,1,28,28) #4d batch
print('JO: image converted to 4D')

#First convolution
x = F.relu(conv1(x))
print('JO: first convolution(plus relu)')

print(x.shape) #1x6x26x26, lost image borders from convolution (unpadded). 6 feature maps created (outputs)

#Pooling pass
x = F.max_pool2d(x, 2, 2) #kernel 2x2, stride 2
print(x.shape) #half the size (1x6x13x13)

#Second convolution
x = F.relu(conv2(x))
print(x.shape)

#Pool again
x = F.max_pool2d(x, 2, 2)
print(x.shape) #rounds down from 5.5 to 5 (can't invent data)




