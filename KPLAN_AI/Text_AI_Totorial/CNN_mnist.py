import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

#############################################################################

#TRANFORMS
transform = transforms.Compose([
    transforms.ToTensor(), #Converting images to PyTorch tensors
    transforms.Normalize((0.1307,),(0.3081,)) #Normalize (mean and std)
])
print("Data Transformed to Tensors")
print("Data Normalized by mean and std")
#############################################################################

#LOADING TRAINING DATA
train_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = True,
    download = True,
    transform = transform
)
print("Training Data Loaded")
#############################################################################

#LOADING TEST DATA
test_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = False,
    download = True,
    transform = transform
)
print("Test Data Loaded")
#############################################################################

#CREATING DATA LOADERS (I HAVE NO CLUE WHAT THESE ARE)
train_loader = DataLoader(
    train_dataset,
    batch_size = 64,
    shuffle = True
)
test_loader = DataLoader(
    test_dataset,
    batch_size = 64,
    shuffle = False
)
#############################################################################

#############################################################################

#GET RANDOM IMAGES (TRAINING)
dataiter = iter(train_loader)
images, labels = next(dataiter)

#SHOW IMAGES
#show_images(images[:10], labels[:10])

#############################################################################
#############################################################################
#############################################################################

class CNN(nn.Module):
    def __init__(self):
        super(CNN,self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding = 1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2,)
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, stride = 1, padding = 1)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(-1, 64 * 7 * 7)
        x = self.fc1
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = CNN()
print(f'model = {model}')
##############################################################################

#TRAINING THE MODEL

#DEFINING LOSS FUNCTION AND OPTIMIZER (LEARNING RATE)
criterion = nn.CrossEntropyLoss() #Loss
optimizer = optim.SGD(model.parameters(), lr = 0.01, #lr = learning rate
momentum = 0.9) #???



#CHECK GPU AVAILABILITY
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
model.to(device)


#TRAINING LOOP
num_epochs = 5
train_losses = []

for b, (images, labels) in enumerate(train_loader):
    b+=1
    outputs = model(images)
    loss = criterion(outputs, labels)
'''
for epoch in range(num_epochs):
    running_loss = 0.0

    for i,(inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device) #Move tensors to cpu or gpu

        optimizer.zero_grad()

        #Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        #Backward pass
        loss.backward()
        optimizer.step()

        #Print statistics
        running_loss += loss.item()
        if (i+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/100:.4f}')
            train_losses.append(running_loss/100)
            running_loss = 0.0

print('Training Complete!')
'''






