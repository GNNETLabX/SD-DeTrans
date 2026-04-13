import pickle
import sys
from scipy.sparse import csr_matrix
import torch
import numpy as np
import scipy
import scipy.sparse as sp





def load_data(prefix):
    from data_loader import data_loader
    if prefix == 'DBLP':

        prefix = r"E:\code\dataset\DBLP_processed"
        adjM = sp.load_npz(prefix + "/adjM.npz")
        features_0 = sp.load_npz(prefix + "/features_0.npz").toarray()
        features_1 = sp.load_npz(prefix + "/features_1.npz")
        features_2 = np.load(prefix + "/features_2.npy")
        features_2 = csr_matrix(features_2)
        features_3 = np.eye(20, dtype=np.float32)
        features = [features_0, features_1, features_2, features_3]

        labels = np.load(prefix + "/labels.npy")

        train_val_test_idx = np.load(prefix + "/train_val_test_idx.npz")

    if prefix == 'ACM':

        prefix = r"E:\code\dataset\ACM"
        adjM = sp.load_npz(prefix + "/adjM.npz")
        features_0 = sp.load_npz(prefix + "/features_0.npz").toarray()
        features_1 = sp.load_npz(prefix + "/features_1.npz")
        features_2 = sp.load_npz(prefix + "/features_2.npz")
        # features_3 = np.eye(20, dtype=np.float32)
        features = [features_0, features_1, features_2]

        labels = np.load(prefix + "/labels.npy")

        train_val_test_idx = np.load(prefix + "/train_val_test_idx.npz")

    if prefix == 'YELP':
        dl = data_loader("E:\code\dataset\YELP")
        prefix = r"E:\code\dataset\YELP"
        adjM = sp.load_npz(prefix + "/adjM.npz")
        features_0 = sp.load_npz(prefix + "/features_0_b.npz").toarray()
        features_1 = sp.load_npz(prefix + "/features_1_u.npz")
        features_2 = sp.load_npz(prefix + "/features_2_s.npz")
        features_3 = sp.load_npz(prefix + "/features_3_l.npz")
        features = [features_0, features_1, features_2, features_3]
        labels = np.load(prefix + "/labels.npy")
        # train_val_test_idx = np.load(prefix + "/train_val_test_idx.npz")
        train_val_test_idx = np.load(prefix + '/train_val_test_idx.npy', allow_pickle=True)
        train_val_test_idx = train_val_test_idx.item()
        # train_idx = train_val_test_idx['train_idx']
        # val_idx = train_val_test_idx['val_idx']
        # test_idx = train_val_test_idx['test_idx']

    if prefix == 'IMDB':

        prefix = r"E:\code\dataset\IMDB"
        adjM = sp.load_npz(prefix + "/adjM.npz")
        features_0 = sp.load_npz(prefix + "/features_0.npz").toarray()
        features_1 = sp.load_npz(prefix + "/features_1.npz")
        features_2 = sp.load_npz(prefix + "/features_2.npz")
        # features_3 = np.eye(20, dtype=np.float32)
        features = [features_0, features_1, features_2]
        labels = np.load(prefix + "/labels.npy")
        train_val_test_idx = np.load(prefix + "/train_val_test_idx.npz")

    # 处理
    if prefix == 'Aminer':
        prefix = r'data/Aminer'
        features_0 = np.eye(6564)
        features_1 = np.eye(55783 - 6564)
        features = [features_0, features_1]

        labels = np.load(prefix + '/labels.npy')

        adjM = scipy.sparse.load_npz(prefix + '/adjM.npz')

        labels = torch.LongTensor(labels)
        num_classes = 4

        train_idx = np.load(prefix + '/train_idx.npy', allow_pickle=True)
        test_idx = np.load(prefix + '/test_idx.npy', allow_pickle=True)
        val_idx = np.load(prefix + '/test_idx.npy', allow_pickle=True)

        train_val_test_idx = {}
        train_val_test_idx['train_idx'] = train_idx
        train_val_test_idx['val_idx'] = val_idx
        train_val_test_idx['test_idx'] = test_idx
        labels = torch.nn.functional.one_hot(labels, num_classes=num_classes)
        labels = labels.type(torch.FloatTensor)


    return features, adjM, labels, train_val_test_idx





