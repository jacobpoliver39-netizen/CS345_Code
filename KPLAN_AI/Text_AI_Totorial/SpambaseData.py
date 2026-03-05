'''
import csv
import numpy as np
import os

print(os.getcwd())

file_name = "spambase.data"
with open(file_name, 'r') as f:
    data = list(csv.reader(f, delimiter = ","))
data = np.array(data)

print(data.shape)
'''
#pip install ucimlrepo

from ucimlrepo import fetch_ucirepo

# fetch dataset
spambase = fetch_ucirepo(id=94)

# data (as pandas dataframes)
X = spambase.data.features
y = spambase.data.targets

# metadata
print(spambase.metadata)

# variable information
print(spambase.variables)