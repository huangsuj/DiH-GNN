
import os
import warnings
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from args import parameter_parser
from utils import *
from Dataloader import load_graph_data
from model_hete_graph import DSRGNN
import copy
import configparser


def train(args):

    sparse_adj_t, feature, labels, train_mask, valid_mask, test_mask, num_classes = load_graph_data(args)
    print("#### This is a pre-training procedure:")
    Sign_A_list = Pre_training(sparse_adj_t, args, feature, train_mask, labels)
    num_view = len(sparse_adj_t)
    input_dims = []

    input_dims.append(feature[0].shape[1])
    print('feature shape', feature[0].size())
    model = DSRGNN(sparse_adj_t, labels, num_classes, num_view, input_dims, args.dropout, args).to(args.device)
    loss_function = torch.nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_valid_acc = 0
    Loss_list = []
    Tr_ACC_list = []
    Te_ACC_list = []
    with tqdm(total=args.num_epoch, desc="Training") as pbar:
        for epoch in range(args.num_epoch):
            model.train()

            output, Cl_loss = model(feature[0], sparse_adj_t, Sign_A_list, 't')

            pred_labels = torch.argmax(output, 1).cpu().detach().numpy()
            Train_ACC, _, _, _ = get_evaluation_results(labels.cpu().detach().numpy()[train_mask],
                                                         pred_labels[train_mask])
            output = F.log_softmax(output, dim=1)
            loss_GCN = loss_function(output[train_mask], labels[train_mask])
            loss = loss_GCN + args.alpha * Cl_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            Loss_list.append(loss_GCN.item())
            Tr_ACC_list.append(Train_ACC)


            with torch.no_grad():
                model.eval()
                output, _ = model(feature[0], sparse_adj_t, Sign_A_list, 'r')
                pred_labels = torch.argmax(output, 1).cpu().detach().numpy()
                Valid_ACC, _, _, _ = get_evaluation_results(labels.cpu().detach().numpy()[valid_mask], pred_labels[valid_mask])
                pbar.set_postfix({
                                'Loss_GCN': '{:.4f}'.format(loss_GCN.item()),
                                'Train_ACC': '{:.2f}'.format(Train_ACC * 100),
                                'Valid_ACC': '{:.2f}'.format(Valid_ACC * 100)
                })
                pbar.update(1)
                Te_ACC_list.append(Valid_ACC)


            if (Valid_ACC >= best_valid_acc):
                best_valid_acc = Valid_ACC
                best_model_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch

            if args.early_stop:
                if (Valid_ACC >= best_valid_acc):
                    patience = args.patience
                else:
                    patience -= 1
                    if (patience < 0):
                        print("Early Stopped!")
                        break

        with torch.no_grad():
            model.load_state_dict(best_model_state)
            model.eval()
            output, _ = model(feature[0], sparse_adj_t, Sign_A_list, 'final')
            pred_labels = torch.argmax(output, 1).data.cpu().numpy()

            ACC, _, _, F1 = get_evaluation_results(labels.cpu().detach().numpy()[test_mask], pred_labels[test_mask])
        print("Best epoch:", str(best_epoch))
        print("------------------------")
        print("Test_ACC:   {:.2f}".format(ACC * 100))
        print("------------------------")

    return ACC, F1, Loss_list, Tr_ACC_list, Te_ACC_list

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    args = parameter_parser()

    multirelational_dataset = ['DBLP_0']

    for item in multirelational_dataset:
        args.early_stop = False
        args.n_repeated = 1
        args.device = 'cuda:0'
        args.dataset = item
        print('--------------Multi-relational Datasets: {}--------------------'.format(args.dataset))
        conf = configparser.ConfigParser()
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_hete_demo.ini')
        conf.read(config_path)
        args.num_epoch = int(conf.getfloat(args.dataset, 'epoch'))
        args.seed = conf.getint(args.dataset, 'seed')
        args.lr = conf.getfloat(args.dataset, 'lr')
        args.hdim = [conf.getint(args.dataset, 'hdim')]
        args.weight_decay = conf.getfloat(args.dataset, 'weight_decay')
        args.dropout = conf.getfloat(args.dataset, 'dropout')
        args.tau = conf.getfloat(args.dataset, 'tau')
        args.alpha = conf.getfloat(args.dataset, 'alpha')
        my_list_curve = conf.get(args.dataset, 'curve').split(',')
        curve_list = [float(item.strip()) for item in my_list_curve]

        args.train_ratio = conf.get(args.dataset, 'train_ratio').split(',')
        ratio_list = [float(item.strip()) for item in args.train_ratio]
        args.layers = conf.getint(args.dataset, 'layer')

        for a in range(len(curve_list)):
            for k in range(len(ratio_list)):
                args.curve = curve_list[a]
                args.train_ratio = ratio_list[k]

                all_ACC = []
                all_F1 = []
                tab_printer(args)

                if args.fix_seed:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    torch.manual_seed(args.seed)
                    torch.cuda.manual_seed(args.seed)
                for _ in range(args.n_repeated):

                    ACC, F1 = train(args)[:2]
                    all_ACC.append(ACC)
                    all_F1.append(F1)

                    print("-----------------------")
                    print("ACC: {:.2f} ({:.2f})".format(np.mean(all_ACC) * 100, np.std(all_ACC) * 100))
                    print("F1: {:.2f} ({:.2f})".format(np.mean(all_F1) * 100, np.std(all_F1) * 100))
                    print("-----------------------")
