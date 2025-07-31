# PowerGrow

This is the implementation of paper "PowerGrow: Feasible Co-Growth of Structures and Dynamics for Power Grid Synthesis".

## Environment setup

Please follows the instructions in [Environment installation](https://github.com/cvignac/DiGress?tab=readme-ov-file#environment-installation) for environmental setup.

## Training pipeline

### LSTM-AE pretraining

```python
python src/train_lstm.py
```

### Graph beta diffusion module training and LSTM-AE finetuning

```python
python src/main.py
```

During training, generated graphs with respect to each checkpoints will be saved to /outputs/generated_graph, checkpoints will be saved to /outputs/grids.

## Evaluation

To generate more synthetic graphs for evaluation, you could use the graphs generated in checkpoints during training, or you could generate more graphs by filling in the checkpoint's absolute path to the general.test_only field in /configs/experiment/grids.yaml, then run

```python
python src/main.py
```

To evaluate the quality of generated graphs, run

```python
python evaluation --name <filename>
```

\<filename\> is the filename (not filepath) of the synthetic graph in /outputs/generated_graph.

## Acknowledgement

This repository is built on [GBD](https://github.com/xinyangATK/GraphBetaDiffusion).