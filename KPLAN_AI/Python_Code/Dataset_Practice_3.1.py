import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from radnn import mlsys
from radnn_lib.sample_set import SampleSet


class RandomBinaryClassDataset:

    def __init__(self, random_sample_count = 2000
, keep_sample_count=200, random_seed = 2022, features = 2):

        self.all_samples = None
        self.all_labels = None
        self.all_sample_count = keep_sample_count

        self.ts: SampleSet | None = None

        self.vs: SampleSet | None = None

        mlsys.random_seed_all(random_seed)
        self.all_samples, self.all_labels = datasets.make_classification(
            n_features = features,
            n_classes = 2,
            n_samples = random_sample_count,
            n_redundant = 0,
            n_clusters_per_class = 2,
            class_sep = 1.5
        )

        idx = np.random.choice(len(self.all_samples),size = self.all_sample_count, replace = False)

        self.all_samples = self.all_samples[idx]
        self.all_labels = self.all_labels[idx]

        def print(self):
            print("/shape of sample matrix", self.all_samples.shape)
            print('.' * 80)

            print("Datatype of sample matrix before convertion: %s" % str(self.all_samples.dtype))

            self.all_samples = np.asarray(self.all_samples, dtype = np.float32)

            print('.' * 80)

            print("Class labels")
            print(self.all_labels)
            print('.' * 80)


        def split(self)
