
import torch
import numpy as np
import scipy.io as sio
import scipy.sparse as ss
from torch_sparse import SparseTensor
from utils import *
import torch.nn.functional as F
import os, gc
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
import random
from sklearn.decomposition import PCA

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def normalize_adj(adj, mode='DA'):
    deg = adj.sum(dim=1).to(torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    if mode == 'DA':
        return deg_inv_sqrt.view(-1, 1) * deg_inv_sqrt.view(-1, 1) * adj
    if mode == 'DAD':
        return deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
    return adj


def construct_adjacency_matrix(features, k_nearest_neighbors,
                               prunning_one: bool,
                               prunning_two: bool,
                               common_neighbors: int):
    nbrs = NearestNeighbors(
        n_neighbors=k_nearest_neighbors + 1,
        algorithm='brute',
        metric='cosine',
        n_jobs=-1
    ).fit(features)

    A = nbrs.kneighbors_graph(features, mode='connectivity')

    A.setdiag(0)
    A.eliminate_zeros()

    A = A.maximum(A.T)

    if prunning_one:
        A = A.minimum(A.T)

    if prunning_two and common_neighbors > 0:
        CN = (A @ A).tocsr()

        A = A.tocoo()
        rows, cols = A.row, A.col

        cn_vals = CN[rows, cols].A1

        mask = cn_vals >= common_neighbors
        A = ss.coo_matrix((A.data[mask], (rows[mask], cols[mask])), shape=A.shape)

    A.eliminate_zeros()

    return A.tocoo()


def construct_adj_hat(adj: ss.spmatrix):
    if not ss.isspmatrix_csr(adj):
        adj = adj.tocsr()

    n = adj.shape[0]
    I = ss.eye(n, format='csr', dtype=np.float32)
    A_tilde = (adj.astype(np.float32) + I)

    rowsum = np.asarray(A_tilde.sum(axis=1)).ravel()
    rowsum[rowsum == 0.0] = 1.0

    d_inv_sqrt = 1.0 / np.sqrt(rowsum, dtype=np.float32)
    D_inv_sqrt = ss.diags(d_inv_sqrt, format='csr')

    adj_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt
    return adj_hat.tocsr()

def scipy_coo_to_torch_sparse(coo: ss.coo_matrix, device):
    coo = coo.tocoo()
    row = torch.from_numpy(coo.row).long()
    col = torch.from_numpy(coo.col).long()
    data = torch.from_numpy(coo.data).float()
    indices = torch.stack([row, col], dim=0)
    return torch.sparse_coo_tensor(indices, data, size=coo.shape, device=device)


def load_graph_data(args):
    data = sio.loadmat(os.path.join(args.path, args.dataset + '.mat'))
    if args.dataset == "imdb_":
        labels = data['label'].flatten()
        features = data['feature']
    else:
        features = data['X']
        labels = data['Y'].flatten()

    labels = labels - min(set(labels))
    train_mask, valid_mask, test_mask = generate_partition_hete(labels, args)
    labels = torch.from_numpy(labels).long()
    num_classes = len(np.unique(labels))
    adj_t = []
    fea_list = []

    adjs = data['adj']
    for i in range(adjs.shape[1]):
        adj = adjs[0][i]
        adj = ss.coo_matrix(adj)
        adj_s = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        adj_s_hat = construct_adj_hat(adj_s)

        sp_t = SparseTensor.from_scipy(adj_s_hat.tocoo()).to(args.device)
        adj_t.append(sp_t)



    feature = torch.from_numpy(features).float().to(args.device)
    fea_list.append(feature)
    return adj_t, fea_list, labels.to(args.device), train_mask, valid_mask, test_mask, num_classes

def load_multi_data(args, num):
    data = sio.loadmat(os.path.join(args.path, args.dataset + '.mat'))

    if args.dataset == "imdb_":
        labels = data['label'].flatten()
        features = data['feature']
    elif args.dataset == "HW":
        labels = data['truth'].flatten()
        features = data['X']
    elif args.dataset == "NoisyMNIST-15000":
        features = np.empty((1, 2), dtype=object)
        features[0][0] = data['X1']
        features[0][1] = data['X2']
        labels = data['Y'].flatten()
    elif args.dataset == "NoisyMNIST-70000":
        features = data['data']
        labels = data['Y'].flatten()
    else:
        features = data['X']
        if args.dataset == 'scene15':
            for i in range(features.shape[1]):
                features[0][i] =features[0][i].T
        labels = data['Y'].flatten()
    labels = labels - min(set(labels))
    train_mask, test_mask = generate_partition(labels, args.train_ratio, args.seed, num)
    labels = torch.from_numpy(labels).long()
    num_classes = len(np.unique(labels))
    adj_t = []
    fea_list = []
    for i in range(features.shape[1]):
        features[0][i] = normalize(features[0][i])
        feature = features[0][i]
        if ss.isspmatrix(feature):
            feature = feature.todense()
        direction_judge = os.path.join(_PROJECT_DIR, 'adj_matrix', args.dataset, f'v{i}', f'{args.knns}_adj.npz')
        if os.path.exists(direction_judge):
            print("Loading laplacian matrix from " + str(i) + "th view of " + args.dataset)
            adj_s_hat = ss.load_npz(direction_judge).tocoo()
        else:
            print("Constructing the adjacency matrix of "+ 'v' + str(i) + args.dataset)
            raw  = construct_adjacency_matrix(feature, args.knns, args.pr1, args.pr2, args.common_neighbors)
            adj_s_hat = construct_adj_hat(raw)
            os.makedirs(os.path.dirname(direction_judge), exist_ok=True)
            print("Saving the adjacency matrix to " + direction_judge)
            ss.save_npz(direction_judge, adj_s_hat)
            del raw; gc.collect()
        sp_t = SparseTensor.from_scipy(adj_s_hat.tocoo()).to(args.device)
        adj_t.append(sp_t)
        del adj_s_hat, sp_t; gc.collect()


        feature = torch.from_numpy(feature).float().to(args.device)
        fea_list.append(feature)
        del feature
        gc.collect()



    return adj_t, fea_list, labels.to(args.device), train_mask, test_mask, num_classes

def load_omics_data(args, num):
    data = sio.loadmat(os.path.join(args.path, args.dataset, args.dataset + '.mat'))
    num_view = len(data['X'][0])
    adj_sparse_list = []
    feature_list = []
    for i in range(num_view):
        feature = data['X'][0][i]
        feature = np.array(feature)
        feature = np.squeeze(feature)
        feature = normalize(feature)
        if ss.isspmatrix(feature):
            feature = feature.todense()

        if feature.shape[1] > 128:
            print(f"View {i}: Applying PCA to reduce dim from {feature.shape[1]} to 128")
            pca = PCA(n_components=128)
            feature = pca.fit_transform(feature)

        direction_judge = os.path.join(_PROJECT_DIR, 'adj', args.dataset, f'v{i}', f'{args.knns}_adj.npz')
        if os.path.exists(direction_judge):
            print("Loading laplacian matrix from " + str(i) + "th view of " + args.dataset)
            adj_s = ss.load_npz(direction_judge)
        else:
            print("Constructing the adjacency matrix of " + 'v' + str(i) + args.dataset)
            adj_s =construct_adjacency_matrix(feature, args.knns, args.pr1, args.pr2, args.common_neighbors)
            adj_s = ss.coo_matrix(adj_s)
            adj_s = adj_s + adj_s.T.multiply(adj_s.T > adj_s) - adj_s.multiply(adj_s.T > adj_s)
            os.makedirs(os.path.dirname(direction_judge), exist_ok=True)
            ss.save_npz(direction_judge, adj_s)
            print(f"Saved to {direction_judge}")

        adj = adj_s.tocoo()
        row = torch.from_numpy(adj.row).long()
        col = torch.from_numpy(adj.col).long()
        val = torch.from_numpy(adj.data).float()
        N = adj.shape[0]
        adj_sparse = SparseTensor(row=row, col=col, value=val, sparse_sizes=(N, N)).coalesce()
        adj_sparse_list.append(adj_sparse.to(args.device))

        feature = torch.from_numpy(feature).float().to(args.device)
        feature_list.append(feature)

        del adj
        del feature


    Y = np.array(data['Y']).flatten()
    Y = Y - min(set(Y))
    train_mask, test_mask = generate_partition(Y, args.train_ratio, args.seed, num)
    Y = torch.from_numpy(Y).long()
    num_classes = len(np.unique(Y))


    return adj_sparse_list, feature_list, Y.to(args.device), train_mask, test_mask, num_classes

def normalized_adjacency(adj):
   adj = ss.coo_matrix(adj)
   row_sum = np.array(adj.sum(1))
   d_inv_sqrt = np.power(row_sum, -0.5).flatten()
   d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
   d_mat_inv_sqrt = ss.diags(d_inv_sqrt)
   mx = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
   if isinstance(mx, torch.Tensor):
        return mx, d_mat_inv_sqrt
   else:
        sp_mx = mx
        mx = np.array(mx.toarray())
        return torch.from_numpy(mx).float(), sp_mx

def generate_partition(labels, ratio, seed, num):
    each_class_num = count_each_class_num(labels)
    labeled_each_class_num = {}
    for label in each_class_num.keys():
        labeled_each_class_num[label] = max(round(each_class_num[label] * ratio), 1)

    p_labeled = []
    p_unlabeled = []
    index = [i for i in range(len(labels))]
    if seed >= 0:
        random.seed(seed)
        random.shuffle(index)
    labels = labels[index]
    for idx, label in enumerate(labels):
        if (labeled_each_class_num[label] > 0):
            labeled_each_class_num[label] -= 1
            p_labeled.append(index[idx])
        else:
            p_unlabeled.append(index[idx])
    return  torch.tensor(p_labeled, dtype=torch.long),  torch.tensor(p_unlabeled, dtype=torch.long)

def generate_partition_hete(gnd, args):
    '''
    Generate permutation for training, validating and testing data.
    '''
    train_ratio =  args.train_ratio
    valid_ratio = 0.1
    test_ratio = 1 - train_ratio - valid_ratio
    N = gnd.shape[0]
    each_class_num = count_each_class_num(gnd)
    training_each_class_num = {}

    for label in each_class_num.keys():
        if args.data_split_mode == "Ratio":
            training_each_class_num[label] = max(round(each_class_num[label] * train_ratio), 1)
            valid_num = max(round(N * valid_ratio), 1)
            test_num= max(round(N * test_ratio), 1)
        else:
            training_each_class_num[label] = args.num_train_per_class
            valid_num = args.num_val
            test_num = args.num_test

    train_mask = torch.from_numpy(np.full((N), False))
    valid_mask = torch.from_numpy(np.full((N), False))
    test_mask = torch.from_numpy(np.full((N), False))

    data_idx = [i for i in range(len(gnd))]
    if args.seed >= 0:
        random.seed(args.seed)
        random.shuffle(data_idx)

    for idx in data_idx:
        label = gnd[idx]
        if (training_each_class_num[label] > 0):
            training_each_class_num[label] -= 1
            train_mask[idx] = True
    for idx in data_idx:
        if train_mask[idx] == True:
            continue
        if (valid_num > 0):
            valid_num -= 1
            valid_mask[idx] = True
        elif (test_num > 0):
            test_num -= 1
            test_mask[idx] = True
    return train_mask, valid_mask, test_mask


def count_each_class_num(labels):
    '''
        Count the number of samples in each class
    '''
    count_dict = {}
    for label in labels:
        if label in count_dict.keys():
            count_dict[label] += 1
        else:
            count_dict[label] = 1
    return count_dict

