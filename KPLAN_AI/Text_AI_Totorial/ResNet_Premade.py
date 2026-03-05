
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
class ResNet18(nn.Module):
    def __init__(self, n_classes):
        super(ResNet18, self).__init__()

        self.dropout_percentage = 0.5
        self.relu = nn.ReLU()

        # BLOCK-1 (starting block) input=(224x224) output=(56x56)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.batchnorm1 = nn.BatchNorm2d(6)
        self.maxpool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(1, 1), padding=(1, 1))

        # BLOCK-2 (1) input=(56x56) output = (56x56)
        self.conv2_1_1 = nn.Conv2d(in_channels=6, out_channels=6, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm2_1_1 = nn.BatchNorm2d(6)
        self.conv2_1_2 = nn.Conv2d(in_channels=6, out_channels=6, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm2_1_2 = nn.BatchNorm2d(6)
        self.dropout2_1 = nn.Dropout(p=self.dropout_percentage)
        # BLOCK-2 (2)
        self.conv2_2_1 = nn.Conv2d(in_channels=6, out_channels=6, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm2_2_1 = nn.BatchNorm2d(6)
        self.conv2_2_2 = nn.Conv2d(in_channels=6, out_channels=6, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm2_2_2 = nn.BatchNorm2d(6)
        self.dropout2_2 = nn.Dropout(p=self.dropout_percentage)

        # BLOCK-3 (1) input=(56x56) output = (28x28)
        self.conv3_1_1 = nn.Conv2d(in_channels=6, out_channels=12, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.batchnorm3_1_1 = nn.BatchNorm2d(12)
        self.conv3_1_2 = nn.Conv2d(in_channels=12, out_channels=12, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm3_1_2 = nn.BatchNorm2d(12)
        self.concat_adjust_3 = nn.Conv2d(in_channels=6, out_channels=12, kernel_size=(1, 1), stride=(2, 2),
                                         padding=(0, 0))
        self.dropout3_1 = nn.Dropout(p=self.dropout_percentage)
        # BLOCK-3 (2)
        self.conv3_2_1 = nn.Conv2d(in_channels=12, out_channels=12, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm3_2_1 = nn.BatchNorm2d(12)
        self.conv3_2_2 = nn.Conv2d(in_channels=12, out_channels=12, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm3_2_2 = nn.BatchNorm2d(12)
        self.dropout3_2 = nn.Dropout(p=self.dropout_percentage)

        # BLOCK-4 (1) input=(28x28) output = (14x14)
        self.conv4_1_1 = nn.Conv2d(in_channels=12, out_channels=24, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.batchnorm4_1_1 = nn.BatchNorm2d(24)
        self.conv4_1_2 = nn.Conv2d(in_channels=24, out_channels=24, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm4_1_2 = nn.BatchNorm2d(24)
        self.concat_adjust_4 = nn.Conv2d(in_channels=12, out_channels=24, kernel_size=(1, 1), stride=(2, 2),
                                         padding=(0, 0))
        self.dropout4_1 = nn.Dropout(p=self.dropout_percentage)
        # BLOCK-4 (2)
        self.conv4_2_1 = nn.Conv2d(in_channels=24, out_channels=24, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm4_2_1 = nn.BatchNorm2d(24)
        self.conv4_2_2 = nn.Conv2d(in_channels=24, out_channels=24, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm4_2_2 = nn.BatchNorm2d(24)
        self.dropout4_2 = nn.Dropout(p=self.dropout_percentage)

        # BLOCK-5 (1) input=(14x14) output = (7x7)
        self.conv5_1_1 = nn.Conv2d(in_channels=24, out_channels=48, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.batchnorm5_1_1 = nn.BatchNorm2d(48)
        self.conv5_1_2 = nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm5_1_2 = nn.BatchNorm2d(48)
        self.concat_adjust_5 = nn.Conv2d(in_channels=24, out_channels=48, kernel_size=(1, 1), stride=(2, 2),
                                         padding=(0, 0))
        self.dropout5_1 = nn.Dropout(p=self.dropout_percentage)
        # BLOCK-5 (2)
        self.conv5_2_1 = nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.batchnorm5_2_1 = nn.BatchNorm2d(48)
        self.conv5_2_2 = nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1), padding=(0, 0))
        self.batchnorm5_2_2 = nn.BatchNorm2d(48)
        self.dropout5_2 = nn.Dropout(p=self.dropout_percentage)

        # Final Block input=(7x7)
        self.avgpool = nn.AvgPool2d(kernel_size=(2, 2), stride=(1, 1))
        #self.fc = nn.Linear(in_features=1 * 1 * 48, out_features=100)
        self.out = nn.Linear(in_features=48, out_features=n_classes)
        # END

    def forward(self, x):
        # block 1 --> Starting block
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        op1 = self.maxpool1(x)

        # block2 - 1
        x = self.relu(self.batchnorm2_1_1(self.conv2_1_1(op1)))  # conv2_1
        x = self.batchnorm2_1_2(self.conv2_1_2(x))  # conv2_1
        x = self.dropout2_1(x)
        # block2 - Adjust - No adjust in this layer as dimensions are already same
        # block2 - Concatenate 1
        op2_1 = self.relu(x + op1)
        # block2 - 2
        x = self.relu(self.batchnorm2_2_1(self.conv2_2_1(op2_1)))  # conv2_2
        x = self.batchnorm2_2_2(self.conv2_2_2(x))  # conv2_2
        x = self.dropout2_2(x)
        # op - block2
        op2 = self.relu(x + op2_1)

        # block3 - 1[Convolution block]
        x = self.relu(self.batchnorm3_1_1(self.conv3_1_1(op2)))  # conv3_1
        x = self.batchnorm3_1_2(self.conv3_1_2(x))  # conv3_1
        x = self.dropout3_1(x)
        # block3 - Adjust
        op2 = self.concat_adjust_3(op2)  # SKIP CONNECTION
        # block3 - Concatenate 1
        op3_1 = self.relu(x + op2)
        # block3 - 2[Identity Block]
        x = self.relu(self.batchnorm3_2_1(self.conv3_2_1(op3_1)))  # conv3_2
        x = self.batchnorm3_2_2(self.conv3_2_2(x))  # conv3_2
        x = self.dropout3_2(x)
        # op - block3
        op3 = self.relu(x + op3_1)

        # block4 - 1[Convolition block]
        x = self.relu(self.batchnorm4_1_1(self.conv4_1_1(op3)))  # conv4_1
        x = self.batchnorm4_1_2(self.conv4_1_2(x))  # conv4_1
        x = self.dropout4_1(x)
        # block4 - Adjust
        op3 = self.concat_adjust_4(op3)  # SKIP CONNECTION
        # block4 - Concatenate 1
        op4_1 = self.relu(x + op3)
        # block4 - 2[Identity Block]
        x = self.relu(self.batchnorm4_2_1(self.conv4_2_1(op4_1)))  # conv4_2
        x = self.batchnorm4_2_2(self.conv4_2_2(x))  # conv4_2
        x = self.dropout4_2(x)
        # op - block4
        op4 = self.relu(x + op4_1)

        # block5 - 1[Convolution Block]
        x = self.conv5_1_1(op4)
        x = self.batchnorm5_1_1(x)#!!! 48, should be 24
        x = self.relu(x)  # conv5_1
        x = self.batchnorm5_1_2(self.conv5_1_2(x))  # conv5_1
        x = self.dropout5_1(x)
        # block5 - Adjust
        op4 = self.concat_adjust_5(op4)  # SKIP CONNECTION
        # block5 - Concatenate 1
        op5_1 = self.relu(x + op4)
        # block5 - 2[Identity Block]
        x = self.relu(self.batchnorm5_2_1(self.conv5_2_1(op5_1)))  # conv5_2
        x = self.batchnorm5_2_1(self.conv5_2_1(x))  # conv5_2
        x = self.dropout5_2(x)
        # op - block5
        op5 = self.relu(x + op5_1)

        # FINAL BLOCK - classifier
        x = self.avgpool(op5)
        x = x.reshape(x.shape[0], -1)
        #x = self.fc(x)
        x = self.out(x)#ERRORRRRRRR!!!!!!

        return x


torch.manual_seed(41)
model = ResNet18(27)
#print(model)

#Loss function optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)#change to rmsprop or vanilla or sgt torch optim sgt
print('JO: Loss Function optimizer defined')

#-------------------------------------
#-------------------------------------


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
model.to(device)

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
        inputs, labels = X_train.to(device), y_train.to(device)  # Move tensors to cpu or gpu
        #y_train = y_train - 1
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

#VISUALIZE TRAINING
plt.figure(figsize=(10, 5))
plt.plot(train_losses)
plt.title('Training Loss')
plt.xlabel('Training Steps (x100)')
plt.ylabel('Loss')
plt.grid(True)
plt.show()


#EVALUATION

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for X_test, y_test in test_loader:
        X_test, y_test = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Accuracy on Test Set: {accuracy:.2f}%")

