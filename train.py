
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import gc
import warnings
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from args import parameter_parser
from utils import *
from Dataloader import load_multi_data
from model_multiview_to_Euc import DSRGNN
import configparser


def train(args, i):

    sparse_adj_t, feature_list, labels, train_mask, test_mask, num_classes = load_multi_data(args, i)
    print("#### This is a pre-training procedure:")
    Sign_A_list = Pre_training(sparse_adj_t, args, feature_list, train_mask, labels)
    missing_sign_views = [v for v, sign in enumerate(Sign_A_list) if sign is None]
    if missing_sign_views:
        print(
            f"Skip final model training: views {missing_sign_views} have no "
            "labeled-labeled edges."
        )
        del feature_list, sparse_adj_t, Sign_A_list
        torch.cuda.empty_cache()
        return np.nan, np.nan, [], [], []
    num_view = len(feature_list)
    input_dims = []
    for i in range(num_view):
        input_dims.append(feature_list[i].shape[1])
        print('feature shape', feature_list[i].size())
    model = DSRGNN(sparse_adj_t, feature_list, labels, num_classes, num_view, input_dims, args.dropout, args).to(args.device)
    loss_function = torch.nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    Loss_list = []
    Tr_ACC_list = []
    Te_ACC_list = []
    with tqdm(total=args.num_epoch, desc="Training") as pbar:
        for epoch in range(args.num_epoch):
            model.train()

            output, Cl_loss, _ = model(feature_list, sparse_adj_t, Sign_A_list, 't')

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
                eval_flag = 'final' if epoch == args.num_epoch - 1 else 'r'
                output, _, _ = model(feature_list, sparse_adj_t, Sign_A_list, eval_flag)
                pred_labels = torch.argmax(output, 1).cpu().detach().numpy()
                Test_ACC, _, _, F1 = get_evaluation_results(labels.cpu().detach().numpy()[test_mask], pred_labels[test_mask])
                pbar.set_postfix({
                                'Loss_GCN': '{:.4f}'.format(loss_GCN.item()),
                                'Train_ACC': '{:.2f}'.format(Train_ACC * 100),
                                'Test_ACC': '{:.2f}'.format(Test_ACC * 100)
                })
                pbar.update(1)
                Te_ACC_list.append(Test_ACC)

        print("------------------------")
        print("Test_ACC:   {:.2f}".format(Test_ACC * 100))
        print("------------------------")
        del output, Cl_loss
        del feature_list, sparse_adj_t, Sign_A_list
        torch.cuda.empty_cache()
    return Test_ACC, F1, Loss_list, Tr_ACC_list, Te_ACC_list

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    args = parameter_parser()
    tab_printer(args)

    multirelational_dataset = ['BDGP']

    for item in multirelational_dataset:
        args.n_repeated = 1
        args.early_stop = False
        args.dataset = item
        args.device = 'cuda:0'
        print('--------------Multi-modal Datasets: {}--------------------'.format(args.dataset))
        conf = configparser.ConfigParser()
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_demo.ini')
        conf.read(config_path)
        args.num_epoch = int(conf.getfloat(args.dataset, 'epoch'))
        args.seed = conf.getint(args.dataset, 'seed')
        args.lr = conf.getfloat(args.dataset, 'lr')
        args.train_ratio = conf.getfloat(args.dataset, 'train_ratio')
        args.hdim = [conf.getint(args.dataset, 'hdim')]
        args.weight_decay = conf.getfloat(args.dataset, 'weight_decay')
        args.dropout = conf.getfloat(args.dataset, 'dropout')
        args.alpha = conf.getfloat(args.dataset, 'alpha')
        args.tau = conf.getfloat(args.dataset, 'tau')
        my_list_curve = conf.get(args.dataset, 'curve').split(',')
        curve_list = [float(item.strip()) for item in my_list_curve]
        my_list_beta = conf.get(args.dataset, 'beta').split(',')
        beta_list = [float(item.strip()) for item in my_list_beta]

        args.layers = conf.getint(args.dataset, 'layer')

        for a in range(len(curve_list)):
            for k in range(len(beta_list)):
                args.curve = curve_list[a]
                args.beta = beta_list[k]

                all_ACC = []
                all_F1 = []
                if args.fix_seed:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    torch.manual_seed(args.seed)
                    torch.cuda.manual_seed(args.seed)

                for i in range(args.n_repeated):
                    gc.collect()
                    torch.cuda.empty_cache()
                    try:
                        ACC, F1 = train(args, i)[:2]
                    except torch.OutOfMemoryError as error:
                        print(
                            f"CUDA OOM: dataset={args.dataset}, curve={args.curve}, "
                            f"beta={args.beta}, repeat={i}. Skip this parameter pair."
                        )
                        print(f"OOM details: {error}")
                        gc.collect()
                        torch.cuda.empty_cache()
                        break
                    all_ACC.append(ACC)
                    all_F1.append(F1)
                    del ACC, F1
                    torch.cuda.empty_cache()
                    print("-----------------------")
                    print("ACC: {:.2f} ({:.2f})".format(np.mean(all_ACC) * 100, np.std(all_ACC) * 100))
                    print("F1: {:.2f} ({:.2f})".format(np.mean(all_F1) * 100, np.std(all_F1) * 100))
                    print("-----------------------")
