
from texttable import Texttable
from sklearn import metrics
import os
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from MLP import Sim
from torch_scatter import scatter
from torch_sparse import SparseTensor

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def tab_printer(args):
    args = vars(args)
    keys = sorted(args.keys())
    t = Texttable()
    t.add_rows([["Parameter", "Value"]] + [[k.replace("_", " ").capitalize(), args[k]] for k in keys])
    print(t.draw())


def get_evaluation_results(labels_true, labels_pred):
    ACC = metrics.accuracy_score(labels_true, labels_pred)
    P = metrics.precision_score(labels_true, labels_pred, average='macro')
    R = metrics.recall_score(labels_true, labels_pred, average='macro')
    F1 = metrics.f1_score(labels_true, labels_pred, average='macro')

    return ACC, P, R, F1

def compute_high_order_homophily_rate(Ak, Sk):
    from torch_scatter import scatter_add
    S_sparse = Sk.coalesce()
    row, _, val_s = S_sparse.coo()
    N = S_sparse.sizes()[0]

    is_same = (val_s > 0).float()
    homo_sum = scatter_add(is_same, row, dim=0, dim_size=N)
    deg = scatter_add(torch.ones_like(is_same), row, dim=0, dim_size=N)

    homo_ratio = homo_sum / deg.clamp(min=1.0)
    homo_ratio[deg == 0] = 0.0
    return homo_ratio


def compute_distance_with_absolute_difference(A, H_l_1, h_l, _curv):
    import lorentz as L
    row = A.storage.row()
    col = A.storage.col()

    d_hyp = L.rowwise_dist(H_l_1[row], H_l_1[col], _curv)
    abs_diff = torch.abs(h_l[row] - h_l[col]).view(-1)
    dmin, dmax = d_hyp.min(), d_hyp.max()
    norm = (d_hyp - dmin) / (dmax - dmin + 1e-8)
    dist_norm = (1 - 1e-2) * norm + 1e-2
    S_values = dist_norm + abs_diff

    S = A.set_value(S_values)
    return S


def compute_new_adj(A, S, Sign_A, beta):
    alpha = beta
    N = A.size(0)
    with torch.no_grad():
        row, col, vals = S.coalesce().coo()
        neg_exp = torch.exp(-alpha * vals)
        denom = scatter(neg_exp, row, dim=0, dim_size=N, reduce='sum')
        w = neg_exp / (denom[row] + 1e-6)

        final_vals = w.detach()
    from torch_sparse import SparseTensor
    new_A = SparseTensor(
        row=row, col=col, value=final_vals, sparse_sizes=(N, N)
    ).coalesce()

    return new_A


def Generate_New_Neighbors(args, adj, Sign_A, feature, _curv):
    adj = adj.coalesce().float()
    N = adj.size(0)
    row, col, vals = adj.coo()

    adj_st = SparseTensor(row=row, col=col, value=vals, sparse_sizes=(N, N))

    Ak = adj_st
    Sk = Sign_A.coalesce()

    Higher_homo = compute_high_order_homophily_rate(Ak, Sk)
    S = compute_distance_with_absolute_difference(adj_st, feature, Higher_homo, _curv)
    mathcal_A = compute_new_adj(Ak, S, Sk, args.beta)

    return mathcal_A


def normalized_adjacency(adj):
   adj = adj.coalesce()
   idx, vals = adj.indices(), adj.values()
   row, col = idx[0], idx[1]
   deg = torch.zeros(adj.size(0), device=vals.device).index_add_(0, row, vals)
   deg_inv_sqrt = deg.pow(-0.5)
   deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
   deg_inv_sqrt[deg_inv_sqrt == float('nan')] = 0
   vals_norm = vals * deg_inv_sqrt[row] * deg_inv_sqrt[col]
   return torch.sparse_coo_tensor(idx, vals_norm, size=adj.size(), device=vals.device).coalesce()


def Compute_train_edge_sign(train_mask, labels, adj, args):
    device = labels.device
    n = adj.size(0)

    adj = adj.coalesce()
    row, col, _ = adj.coo()


    if train_mask.dtype == torch.bool and train_mask.numel() == n:
        known_idx = train_mask.nonzero(as_tuple=False).view(-1)
    else:
        known_idx = train_mask.view(-1).long()
    known_idx = known_idx.to(device)
    print(f"number of labeled nodes used for sign pre-training: {known_idx.numel()}")
    flag = torch.zeros(n, dtype=torch.bool, device=device)
    flag[known_idx] = True
    mask = flag[row] & flag[col] & (row != col)

    row_k = row[mask]
    col_k = col[mask]

    same = (labels[row_k] == labels[col_k])
    vals = torch.where(same, torch.ones_like(row_k, dtype=torch.float),
                       -torch.ones_like(row_k, dtype=torch.float))

    W = SparseTensor(row=row_k,
                     col=col_k,
                     value=vals,
                     sparse_sizes=(n, n)).coalesce()

    return W


def Pre_training(adj, args, feature, train_mask, labels):

    Sign_A_list = []
    for i in range(len(adj)):
        if args.dataset in ['DBLP_0', 'ACM3025_0', 'yelp_0', 'imdb5k_0']:
            Sim_model = Sim(feature[0].shape[1]).to(args.device)
            optimizer_Sim = torch.optim.Adam(Sim_model.parameters(),
                                             lr=0.001,
                                             weight_decay=args.weight_decay)

            adj_st = adj[i].to(args.device)

            row, col, _ = adj_st.coo()

            edge_indices = torch.stack([row, col], dim=1)
            sign_vals = Load_Sign_A(train_mask,
                                    labels,
                                    adj_st,
                                    args,
                                    feature[0],
                                    Sim_model,
                                    optimizer_Sim,
                                    edge_indices,
                                    i)

            if sign_vals is None:
                print(f"View {i}: skipped because no labeled-labeled edges are available")
                Sign_A_list.append(None)
                continue
            N, M = adj_st.sparse_sizes()
            S_st = SparseTensor(row=row,
                                col=col,
                                value=sign_vals,
                                sparse_sizes=(N, M))

            Sign_A_list.append(S_st)

        else:
            Sim_model = Sim(feature[i].shape[1]).to(args.device)
            optimizer_Sim = torch.optim.Adam(Sim_model.parameters(),
                                             lr=0.001,
                                             weight_decay=args.weight_decay)

            adj_st = adj[i].to(args.device)

            row, col, _ = adj_st.coo()

            edge_indices = torch.stack([row, col], dim=1)

            sign_vals = Load_Sign_A(train_mask,
                                    labels,
                                    adj_st,
                                    args,
                                    feature[i],
                                    Sim_model,
                                    optimizer_Sim,
                                    edge_indices,
                                    i)

            if sign_vals is None:
                print(f"View {i}: skipped because no labeled-labeled edges are available")
                Sign_A_list.append(None)
                continue
            N, M = adj_st.sparse_sizes()
            S_st = SparseTensor(row=row,
                                col=col,
                                value=sign_vals,
                                sparse_sizes=(N, M))

            Sign_A_list.append(S_st)

    return Sign_A_list



def Load_edge_feature(feature, args, edge_indices, i):

    save_direction = os.path.join(_PROJECT_DIR, 'Edge_feature')
    direction_judge = os.path.join(save_direction, f'{args.dataset}_{i}_feature.pt')
    if os.path.exists(direction_judge):
        print("Loading the edge_feature of " + args.dataset)
        edge_feature = torch.load(direction_judge, map_location=args.device)
    else:
        print("Computing the edge_feature of " + args.dataset)
        edge_feature = torch.cat([feature[edge_indices[:, 0]], feature[edge_indices[:, 1]]], dim=1)
        if not os.path.exists(save_direction):
            os.makedirs(save_direction)
        print("Saving the Edge_feature to " + save_direction)
        torch.save(edge_feature, direction_judge)

    return edge_feature


def Load_Sign_A(train_mask, labels, adj, args, features, Sim_model, optimizer_Sim, edge_indices, i):
    save_direction = os.path.join(_PROJECT_DIR, 'Sign_A')
    ckpt = os.path.join(save_direction, f'{args.dataset}_{args.train_ratio}_{args.knns}_{i}_adj.pt')
    truth_check = Compute_train_edge_sign(train_mask, labels, adj, args).to(args.device)
    supervised_edge_count = truth_check.nnz()
    print(f"number of edges connecting two labeled nodes: {supervised_edge_count}")
    if supervised_edge_count == 0:
        print("no edges connect two labeled nodes; skip sign pre-training")
        return None
    if os.path.exists(ckpt):
        print(f"Loading Sign_A for {args.dataset}")
        dense_S = torch.load(ckpt, map_location=args.device)
        sign_vals = dense_S[edge_indices[:, 0], edge_indices[:, 1]].to(args.device)
    else:
        print(f"Computing Sign_A for {args.dataset}")

        Truth_edge = Compute_train_edge_sign(train_mask, labels, adj, args).to(args.device)
        row_t, col_t, val_t = Truth_edge.coo()

        N = adj.size(0)
        lin_all = edge_indices[:, 0] * N + edge_indices[:, 1]
        lin_truth = row_t * N + col_t

        sorted_lin, perm = lin_all.sort()
        pos = torch.searchsorted(sorted_lin, lin_truth)
        mask = (pos < lin_all.numel()) & (sorted_lin[pos] == lin_truth)
        train_pos = perm[pos[mask]]

        with tqdm(total=args.pre_num_epoch, desc="Training") as pbar:
            for _ in range(args.pre_num_epoch):
                Sim_model.train()
                preds = Sim_model(features, edge_indices).squeeze()
                pred_train = preds[train_pos]
                true_train = val_t[mask]
                loss = torch.nn.functional.mse_loss(pred_train, true_train)
                optimizer_Sim.zero_grad()
                loss.backward(retain_graph=True)
                optimizer_Sim.step()
                pbar.set_postfix({'Loss_edge': f'{loss.item():.4f}'})
                pbar.update()

        Sim_model.eval()
        with torch.no_grad():
            sign_vals = Sim_model(features, edge_indices).squeeze().to(args.device)
            sign_vals[train_pos] = val_t[mask]

        dense_S = torch.zeros_like(adj.to_dense(), dtype=torch.float32)
        sign_vals = sign_vals.to(torch.float32)
        dense_S[edge_indices[:, 0], edge_indices[:, 1]] = sign_vals
        if not os.path.exists(save_direction):
            os.makedirs(save_direction)
        torch.save(dense_S, ckpt)
        print(f"Saved Sign_A to {save_direction}")

    return sign_vals


def even_quantile_labels(vals, nclasses, verbose=True):
    """ partitions vals into nclasses by a quantile based split,
    where the first class is less than the 1/nclasses quantile,
    second class is less than the 2/nclasses quantile, and so on

    vals is np array
    returns an np array of int class labels
    """
    label = -1 * np.ones(vals.shape[0], dtype=np.int)
    interval_lst = []
    lower = -np.inf
    for k in range(nclasses - 1):
        upper = np.nanquantile(vals, (k + 1) / nclasses)
        interval_lst.append((lower, upper))
        inds = (vals >= lower) * (vals < upper)
        label[inds] = k
        lower = upper
    label[vals >= lower] = nclasses - 1
    interval_lst.append((lower, np.inf))
    if verbose:
        print('Class Label Intervals:')
        for class_idx, interval in enumerate(interval_lst):
            print(f'Class {class_idx}: [{interval[0]}, {interval[1]})]')
    return label

def rand_train_test_idx(label, train_prop=.5, valid_prop=.25, ignore_negative=True):
    """ randomly splits label into train/valid/test splits """
    np.random.seed(0)
    if ignore_negative:
        labeled_nodes = torch.where(label != -1)[0]
    else:
        labeled_nodes = label

    n = labeled_nodes.shape[0]
    train_num = int(n * train_prop)
    valid_num = int(n * valid_prop)

    perm = torch.as_tensor(np.random.permutation(n))

    train_indices = perm[:train_num]
    val_indices = perm[train_num:train_num + valid_num]
    test_indices = perm[train_num + valid_num:]

    if not ignore_negative:
        return train_indices, val_indices, test_indices

    train_idx = labeled_nodes[train_indices]
    valid_idx = labeled_nodes[val_indices]
    test_idx = labeled_nodes[test_indices]

    return train_idx, valid_idx, test_idx


def compute_sign(A_sparse: SparseTensor, X: torch.Tensor, mlp: nn.Module):
    N, M = A_sparse.sparse_sizes()
    row, col, _ = A_sparse.coo()
    edge_indices = torch.stack([row, col], dim=1)

    sign_vals = mlp(X, edge_indices)
    return SparseTensor(row=row, col=col, value=sign_vals,
                        sparse_sizes=(N, M)).coalesce()
