import argparse
import os

def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument("--path", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), help="Path of datasets")
    parser.add_argument("--dataset", type=str, default="MNIST10k", help="Name of datasets")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train-test split. Default is 2.")
    parser.add_argument("--fix_seed", action='store_true', default= True, help="xx")

    parser.add_argument("--early-stop", type=bool, default=False, help="If early stop")
    parser.add_argument("--patience", type=int, default=80, help="Patience for early stop")

    parser.add_argument("--knns", type=int, default=20, help="")
    parser.add_argument("--common_neighbors", type=int, default=2, help="Number of common neighbors (when using pruning strategy 2)")
    parser.add_argument("--pr1", action='store_true', default=True, help="Using prunning strategy 1 or not")
    parser.add_argument("--pr2", action='store_true', default=True, help="Using prunning strategy 2 or not")


    parser.add_argument("--n_repeated", type=int, default=5, help="Number of repeated times. Default is 10.")

    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-5, help="Weight decay")
    parser.add_argument("--num_epoch", type=int, default=300, help="Number of training epochs. Default is 200.")
    parser.add_argument("--pre_num_epoch", type=int, default=200, help="Number of pre-training epochs. Default is 200.")

    parser.add_argument("--data-split-mode", type=str, default="Ratio", help="Data split mode: Number or Ratio")
    parser.add_argument("--train-ratio", type=int, default=0.1, help="Train data ratio. Default is 0.48.")
    parser.add_argument("--valid-ratio", type=int, default=0.1, help="Valid data ratio. Default is 0.32.")
    parser.add_argument("--test-ratio", type=int, default=0.9, help="Test data ratio. Default is 0.2.")

    parser.add_argument("--hdim", nargs='+', type=int, default=[128], help="128, Number of hidden dimensions")
    parser.add_argument("--layers", type=int, default=2, help="number of layer.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate.")

    parser.add_argument("--alpha", type=float, default=0.05, help="Dropout rate.")
    parser.add_argument("--beta", type=float, default=1, help="Dropout rate.")
    parser.add_argument('--num_neg', type=int, default=50, help='NEG')
    parser.add_argument('--tau', type=float, default=1, help='temperature')
    parser.add_argument('--curve', type=float, default=0.1, help='temperature')

    args = parser.parse_args()

    return args

