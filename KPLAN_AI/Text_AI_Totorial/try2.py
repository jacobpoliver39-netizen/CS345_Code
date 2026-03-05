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
#############################################################################

#LOADING TRAINING DATA
train_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = True,
    download = True,
    transform = transform
)
#############################################################################

#LOADING TEST DATA
test_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = False,
    download = True,
    transform = transform
)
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

#FUNCTION TO DISPLAY SOME DATA
def show_images(images, labels):
    fig, axes = plt.subplots(2,5, figsize = (10,4))
    axes = axes.flatten()

    for i in range(10):
        axes[i].imshow(images[i].reshape(28,28), cmap='gray')
        axes[i].set_title(f"Label: {labels[i]}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()
#############################################################################

#GET RANDOM IMAGES (TRAINING)
dataiter = iter(train_loader)
images, labels = next(dataiter)

#SHOW IMAGES
#show_images(images[:10], labels[:10])

#############################################################################
#############################################################################
#############################################################################
#CREATING NEURAL NETWORK

#THE ACTUAL NETWORK
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.flatten = nn.Flatten() #Convert 2D images to 1D vectors
        self.fc1 = nn.Linear(28*28, 128) #Fully connected 1 (inputs)
        self.relu = nn.ReLU() #Activation function
        self.fc2 = nn.Linear(128, 64) #Fully connected 2
        self.fc3 = nn.Linear(64, 10) #Fully connected 3 (outputs)
    #MOVES X THROUGH EACH FILTER AND LAYER
    def forward(self, x):
            x = self.flatten(x)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.fc2(x)
            x = self.relu(x)
            x = self.fc3(x)
            return x

#######################################################################################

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

#######################################################################################

#INITIALIZING THE MODEL
model = SimpleNN()
print(model)

#model = CNN()
#print(model)
#######################################################################################
#######################################################################################
#######################################################################################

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

for epoch in range(num_epochs):
    running_loss = 0.0

    for i,(inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device) #Move tensors to cpu or gpu

        optimizer.zero_grad() #???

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

#VISUALIZE TRAINING
plt.figure(figsize=(10, 5))
plt.plot(train_losses)
plt.title('Training Loss')
plt.xlabel('Training Steps (x100)')
plt.ylabel('Loss')
plt.grid(True)
plt.show()


#######################################################################################
#######################################################################################
#######################################################################################

#EVALUATION

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Accuracy on Test Set: {accuracy:.2f}%")

#VISUALIZING PREDICTIONS?


#FUNCTION TO SHOW PREDICTIONS
def show_predictions(images, labels, preds):
    fig, axes = plt.subplots(2,5, figsize = (10,4))
    axes = axes.flatten()

    for i in range(10):
        axes[i].imshow(images[i].cpu().reshape(28,28), cmap='gray')
        color = 'green' if preds[i] == labels[i] else 'red'
        axes[i].set_title(f"Pred: {preds[i]}, True: {labels[i]}", color=color)
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

#GETTING PREDICTIONS FOR SOME TEST IMAGES
dataiter = iter(test_loader)
images, labels = next(dataiter)
images, labels = images.to(device), labels.to(device)

outputs = model(images)
_, preds = torch.max(outputs, 1)

#Show predictions
show_predictions(images[:10], labels[:10], preds[:10])

##############################################################################
##############################################################################
##############################################################################

#SAVE AND LOAD MODEL

#SAVINE
torch.save(model.state_dict(),'mnist_model.pth')
print("Model Saved!")

#LOADING
loaded_model = SimpleNN()
loaded_model.load_state_dict(torch.load('mnist_model.pth'))
loaded_model.to(device)
loaded_model.eval()
print("Model Loaded!")

#NEXT TASK: LEARN HOW TO TRAIN A CNN













