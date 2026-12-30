# DiH-GNN

PyTorch implementation of a disparity-aware hyperbolic graph neural network for semi-supervised node classification on multi-view graphs.

## Requirements

Both training scripts use GPU 0 (`cuda:0`). Install PyTorch with CUDA support and matching builds of `torch-scatter` and `torch-sparse`. Then install the remaining dependencies.

```bash
python -m pip install numpy scipy scikit-learn tqdm texttable loguru
```

## Quick start

Run the commands from the project directory.

### Multi-relational graphs

```bash
python train_heterogeneous_graph.py
```
Training settings are in `config_hete_demo.ini`.

### Multi-attribute graphs

```bash
python train.py
```
Training settings are in `config_demo.ini`.

## Configuration and output

- To switch datasets, edit `multirelational_dataset` in the corresponding training script. Use the exact section name from its configuration file and provide the matching `.mat` file.
- The scripts print accuracy and macro-F1 to the terminal. Adjacency matrices and predicted edge signs are cached in `adj_matrix/` and `Sign_A/`, respectively.
