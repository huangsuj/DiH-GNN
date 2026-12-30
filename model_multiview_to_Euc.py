import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from utils import *
from torch_sparse import SparseTensor, matmul
import lorentz as L
import torch.nn.init as init
import math
from sklearn import metrics

def print_sign_v_metrics(sign_v, labels, view_index, args=None):
    """Print prediction metrics for the dynamically generated edge signs."""
    sign_v = sign_v.coalesce()
    row, col, values = sign_v.coo()
    if row.numel() == 0:
        print(f"View {view_index} Sign_v: Accuracy=N/A, Macro-F1=N/A, Micro-F1=N/A")
        return

    values = values.reshape(values.size(0), -1).mean(dim=1)
    row = row.to(labels.device)
    col = col.to(labels.device)
    y_true = (labels[row] == labels[col]).long().detach().cpu().numpy()
    y_pred = (values > 0).long().detach().cpu().numpy()

    accuracy = metrics.accuracy_score(y_true, y_pred)
    macro_f1 = metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1 = metrics.f1_score(y_true, y_pred, average="micro", zero_division=0)
    print(
        f"View {view_index} Sign_v: Accuracy={accuracy:.4f}, "
        f"Macro-F1={macro_f1:.4f}, Micro-F1={micro_f1:.4f}"
    )


def glorot_init(input_dim, output_dim):
    init_range = np.sqrt(6.0 / (input_dim + output_dim))
    initial = torch.rand(input_dim, output_dim) * 2 * init_range - init_range
    return nn.Parameter(initial)


class GraphConv(nn.Module):
    def __init__(self, args, input_dim, output_dim, device, activation=F.relu, **kwargs):
        super(GraphConv, self).__init__(**kwargs)
        self.weight = glorot_init(input_dim, output_dim)

    def forward(self, inputs, adj):
        output = matmul(adj, inputs)
        return output

class HypLinear(nn.Module):
    """
    Hyperbolic linear layer.
    """
    def __init__(self, in_features, out_features, c, dropout):
        super(HypLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))

    def forward(self, x):
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        mv = L.mobius_matvec(drop_weight, x, self.c)
        res = L.proj(mv, self.c)
        return res

    def extra_repr(self):
        return 'in_features={}, out_features={}, c={}'.format(
            self.in_features, self.out_features, self.c
        )


class EdgeWeightMLP(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self._curv = torch.tensor(0.1)

    def forward(self, edge_index, node_feats):
        x_i = L.proj_tan0(L.log_map0(node_feats[edge_index[0]], self._curv), self._curv)
        x_j = L.proj_tan0(L.log_map0(node_feats[edge_index[1]], self._curv), self._curv)
        edge_feat = torch.cat([x_i, x_j], dim=1)
        edge_weight = F.tanh(self.mlp(edge_feat).squeeze())

        num_nodes = node_feats.size(0)
        return SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes)).coalesce()


class HypAct(nn.Module):
    """
    Hyperbolic activation layer.
    """

    def __init__(self, c_in, c_out, act):
        super(HypAct, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.act = act

    def forward(self, x):
        xt = self.act(L.log_map0(x, self.c_in))
        xt = L.proj_tan0(xt, self.c_out)
        return L.proj(L.exp_map0(xt, self.c_out), self.c_out)

    def extra_repr(self):
        return 'c_in={}, c_out={}'.format(
            self.c_in, self.c_out
        )

class DSRGNN(nn.Module):
    def __init__(self, sparse_adj_t, feature, labels, num_class, num_views, input_dims, dropout, args):
        super(DSRGNN, self).__init__()
        self.args = args
        self.device = args.device
        self.num_views = num_views
        self.sparse_adj_t = sparse_adj_t
        self.hdim = args.hdim[0]
        self.dropout = dropout
        self.gc = nn.ModuleList([
                nn.ModuleList([
                    GraphConv(self.args, self.hdim, self.hdim, self.device)
                    for _ in range(args.layers + 1)
                ]) for _ in range(self.num_views)
            ])
        self._curv = torch.tensor(self.args.curve)
        self.fcs = nn.ModuleList()
        for i in range(len(feature)):
            self.fcs.append(nn.Linear(input_dims[i], self.hdim-1))
        self.clsaaifier = nn.Linear(self.hdim, num_class)
        self.weight = nn.ParameterList([nn.Parameter(torch.ones(self.args.layers + 1) / (self.args.layers + 1), requires_grad=True) for _ in range(self.num_views)])
        self.norms = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(self.hdim)
                for _ in range(args.layers + 1)
            ]) for _ in range(self.num_views + 1)
        ])
        self.logit_scale = nn.Parameter(torch.ones([]) * self.args.tau)

        self.edge_mlp_modules = nn.ModuleList()
        self.mlp = nn.ModuleList()
        for _ in range(self.num_views):
            self.edge_mlp_modules.append(EdgeWeightMLP(feat_dim=self.hdim))
            self.mlp.append(Sim(self.hdim).to(args.device))

        self.hyp_act = HypAct(self._curv, self._curv, F.relu)

    def forward(self, feature_list, adj_list, Sign_A_list, flag):
        Cl_loss = 0.
        cl_list = []


        for v in range(len(feature_list)):
            feature = feature_list[v]
            feature = F.dropout(feature, p=self.dropout, training=self.training)
            space = self.fcs[v](feature)
            pad = torch.zeros(feature.size(0), 1, device=feature.device, dtype=feature.dtype)
            feature_ = torch.cat([pad, space], dim=1)
            feature_ = F.dropout(self.norms[v][0](feature_), p=self.dropout, training=self.training)
            output_v_sum = feature_ * (self.weight[v][0])
            x_hyp = L.exp_map0(feature_, self._curv)
            output_t = L.proj(x_hyp, self._curv)

            for i in range(self.args.layers):

                output_t = F.dropout(self.gc[v][i](L.proj_tan0(L.log_map0(output_t, self._curv), self._curv), self.sparse_adj_t[v]),
                    p=self.dropout, training=self.training)
                output_t_Ecu = self.norms[v][i + 1](output_t)
                output_v_sum = output_v_sum + self.weight[v][i + 1] * output_t_Ecu 
                output_t = L.exp_map0(output_t_Ecu, self._curv)
                output_t = self.hyp_act(L.proj(output_t, self._curv))

            output_v_sum = L.exp_map0(output_v_sum, self._curv)
            output_v_sum = L.proj(output_v_sum, self._curv)
            cl_list.append(output_v_sum)
            self.sparse_adj_t[v] = Generate_New_Neighbors(self.args, self.sparse_adj_t[v], Sign_A_list[v], output_v_sum, self._curv)

        cl_latent = torch.stack(cl_list, dim=0)
        avg_x = self.hyavg(cl_latent)
        for v in range(self.num_views):
            Cl_loss += self.cal_cl_loss_sampled(cl_list[v], avg_x, num_neg=self.args.num_neg) * 1 / self.num_views

        avg_tan = L.proj_tan0(L.log_map0(avg_x, self._curv), self._curv)
        output_sum = self.clsaaifier(avg_tan)

        return output_sum, Cl_loss, self.sparse_adj_t

    def hyavg(self, xlist):
        """
        Compute the hyperbolic average of features across views.
        """
        hyx_sum = 0
        for v in range(self.num_views):
            x_tan = L.log_map0(xlist[v], self._curv)
            hyx_sum += x_tan
        hyx_sum = hyx_sum / self.num_views
        avg_x = L.exp_map0(hyx_sum, self._curv)
        return L.proj(avg_x, self._curv)


    def cal_cl_loss_sampled(self,
                            feature: torch.Tensor,
                            avgfeature: torch.Tensor,
                            num_neg: int = 256):
        B, D = feature.shape
        device = feature.device

        pos_dist = L.rowwise_dist(feature, avgfeature, self._curv).unsqueeze(1)

        neg_idx = torch.randint(0, B, (B, num_neg), device=device)
        neg_feat = avgfeature[neg_idx]

        anchor = feature.unsqueeze(1).expand(-1, num_neg, -1).reshape(-1, D)
        neg_feat_flat = neg_feat.reshape(-1, D)

        neg_dist = L.rowwise_dist(anchor, neg_feat_flat, self._curv).view(B, num_neg)

        logits = self.logit_scale * torch.exp(-torch.cat([pos_dist, neg_dist], 1))
        target = torch.zeros(B, dtype=torch.long, device=device)
        return F.cross_entropy(logits, target)

    def thred_proj(self, theta):
        theta_sigmoid = torch.sigmoid(theta)
        theta_sigmoid_mat = theta_sigmoid.repeat(1, theta_sigmoid.shape[0])
        theta_sigmoid_triu = torch.triu(theta_sigmoid_mat)
        theta_sigmoid_diag = torch.diag(theta_sigmoid_triu.diag())
        theta_sigmoid_tri = theta_sigmoid_triu + theta_sigmoid_triu.t() - theta_sigmoid_diag
        return theta_sigmoid_tri
