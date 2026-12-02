# Config
Configuration files live in the `configs/` directory. `configs/base.yaml` is the default (used when `main.py` is run without `--config`); `configs/fedcsga.yaml` holds the main setting of the FedCSGA paper and `configs/fedmeanstd.yaml` a FedMeanStd vs. FedAvg setting (CIFAR-10, Dirichlet non-IID, 50 clients per round). Each config file is a complete configuration used to train a Federated Learning model with this framework.

It is divided into three sections: `common`, `server`, and `client`.

### Common Section
The `common` section contains the common configurations used in this framework. 

- `data_type` : This field specifies the data distribution type used in the training process. Currently supported data distributions are [`iid`,`dirichlet_niid`]. Detailed explination can be found [here](./data_distribution.md).
- `dataset` : This field specifies the dataset used in the training process. Currently supported datasets are [`mnist`, `cifar10`, `cifar100`,`fashion_mnist`, `sasha/dog-food`, `zh-plus/tiny-imagenet`]. Detailed explination can be found [here](./datasets.md).
- `dirichlet_alpha` : This field is used when `data_type` is set to `dirichlet_niid`. It specifies the Dirichlet concentration parameter.
- `target_acc` : This field specifies the target accuracy the model should achieve (must be `> 0`).
- `model` : This field specifies the model architecture used in the training process. Currently implemented models are [ `Net`, `CifarNet`, `SimpleCNN`, `KerasExpCNN`, `MNISTCNN`, `SimpleDNN`, `FMCNNModel`,`FedAVGCNN`,`Resnet18`, `Resnet34`,`ResNet18Pretrained`, `ResNet34Pretrained`,`ResNet18Small`, `ResNet20Small`,`MobileNetV2`,`EfficientNetB0`,`LSTMModel`]. Detailed explination can be found [here](./models.md).
- `optimizer` : This field specifies the optimizer used in the training process. It could be either `sgd` or `adam`.
- `seed` : This field fixes the seed for reproducibility.

- `out_dir` : Base directory for all outputs (default `out`). Outputs are saved to `<out_dir>/<date>/<strategy>/<data_type>/<run>/`.

### Server Section
The `server` section contains the configurations for the server that coordinates the Federated Learning process.

- `max_rounds` : This field specifies the maximum number of rounds for the training process.
- `address` : This field specifies the IP address of the server.
- `num_clients` : This field specifies the total number of clients participating in training.
- `fraction_fit` : This field specifies the fraction of participating clients used for training in each round.
- `min_fit_clients` : This field specifies the minimum number of participating clients required for training in each round.
- `fraction_evaluate` : This field specifies the fraction of participating clients used for evaluation in each round.
- `min_avalaible_clients` : This field specifies the minimum number of clients that should be available for the training process.
- `strategy` : This field specifies the strategy used for Federated Learning. Currently supported strategies are [`FedLaw`, `FedProx`, `FedAvgM`, `FedOpt`, `FedAdam`, `FedMedian`, `FedAvg`, `PowD`, `Scaffold`, `FedNova`, `FedTVD`, `FedLBW`, `FedCSGA`, `FedMeanStd`]. Detailed explanation can be found [here](./strategies.md).

### Client Section
The `client` section contains the configurations for the clients participating in the Federated Learning process.

- `epochs` : This field specifies the number of epochs for each client's training process.
- `batch_size` : This field specifies the batch size for each client's training process.
- `lr` : This field specifies the learning rate for each client's training process.
- `val_percent` : Percentage of local data used for client validation.
- `save_train_res` : This field specifies whether to save the training results. If `true`, saves training results (accuracy, loss, time, etc.) to the `out` directory.
- `total_cpus` : Number of CPU cores assigned for the whole simulation.
- `total_gpus` : Number of GPUs assigned for the whole simulation.
- `gpu` : `true` or `false`, use GPU for training or not. Default to `false`.
- `num_cpus` : Number of CPU cores assigned for each client. The default is `1`.
- `num_gpus` : Fraction of GPU assigned to each client. (num_cpus and num_gpus can only be used in simulation mode if `simulation` is set to `true`).

  For more details on simulation mode, please refer to [Flower's simulation guide](https://flower.dev/docs/framework/how-to-run-simulations.html) and [Ray's scheduling documentation](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html).

### Strategy-specific Sections
- `fedlaw_config`, `fedprox`, `powd_config`, `fedtvd`: hyper-parameters of the respective strategies.
- `fedcsga`: hyper-parameters of FedCSGA client selection.
  - `population_size`, `generations`: GA population size P and number of generations G per round.
  - `parent_frac`, `offspring_frac`: fraction of the population kept as parents (elitism) and produced as children (should sum to 1).
  - `tournament_size`: tournament size for parent selection.
  - `gamma`: decay of the history-aware weight `exp(-gamma * f_c)`, where `f_c` is how often client `c` was selected.
  - `lambda_stat`, `lambda_sys`: weights of the statistical (`|D_c| * L_c`) and system (`1 / tau_c`) resource terms.
  - `fitness`: `full`, `resource` or `history` (ablation study).
  - `loss_init`: loss assumed for clients that have not trained yet.
  - `privacy_noise_scale`, `system_variance`, `stale_prob`: robustness experiments (0 disables them).
- `fedmeanstd`: FedMeanStd filtering (see `configs/fedmeanstd.yaml`). Clients whose model is not filtered are averaged with FedAvg; the per-round kept / filtered clients are written to `client_filter.csv` in the run directory.
  - `lambda`: width of the confidence interval `mean ± lambda * std` (paper: 3-6 tested on FMNIST, 5 best; reference code default 4.0). With `m` clients per round no value can be more than `sqrt(m - 1)` standard deviations from the mean, so `lambda >= sqrt(m - 1)` never filters anything (e.g. 10 clients per round: `lambda` must be below 3).
  - `criterion`: `paper` (Algorithm 1: every parameter of the client must be within the interval), `original` (exact behaviour of the reference code, which checks the interval per layer with `np.all(..., axis=1)`) or `distance` (`||w_c - mean|| <= lambda * std` of the client distances).
  - Note: the filter treats any large deviation as an outlier. With strongly non-IID data or `client.tiers`, clients that trained more (larger updates) are filtered more often than clients that barely moved, so the `paper` criterion can keep only a few clients per round; check `client_filter.csv`.

### System Heterogeneity (`client.tiers`)
Optional. If `client.tiers` is set, every round each client is randomly assigned one tier (deterministic per seed / round / client), and that tier's `epochs` / `batch_size` / `lr` override the values in the `client` section. This applies to **all** strategies, so baselines and FedCSGA train under the same system heterogeneity. `tau` is the simulated time of one local update and is used by FedCSGA (`Res_sys = 1 / tau`). Example (FedCSGA paper setting, see `configs/fedcsga.yaml`):
```yaml
client:
  tiers :
    - {epochs: 1, batch_size: 8, lr: 0.001, tau: 3.0}
    - {epochs: 3, batch_size: 32, lr: 0.01, tau: 1.0}
```

### Sample config file (configs/base.yaml)


```
---
# config

common:
  data_type : dirichlet_niid # data_type = data distribution one among ['iid','dirichlet_niid']
  dataset : cifar10 # data_set = data set used  one among ['cifar10', 'cifar100', 'mnist', 'fashion_mnist', 'sasha/dog-food', 'zh-plus/tiny-imagenet', 'Mike0307/MNIST-M', 'flwrlabs/usps']
  dirichlet_alpha : 0.1 #dirichlet concentration parameter (only used if data_type is dirchlet-niid)
  target_acc : 0.95
  model : Net # one among [ Net, CifarNet, SimpleCNN, KerasExpCNN, MNISTCNN, SimpleDNN, FMCNNModel,FedAVGCNN,Resnet18, Resnet34,ResNet18Pretrained, ResNet34Pretrained,ResNet18Small, ResNet20Small,MobileNetV2,EfficientNetB0,LSTMModel]
  optimizer : sgd # one among [sgd,adam]
  sgd_momentum : 0.9
  seed : 8  #8,9,10
  multi_node : False
  save_log : True

server:
  num_rounds : 3
  address : 127.0.0.1
  fraction_fit : 0.1
  min_fit_clients: 2
  num_clients : 20  # total number of clients participating in training
  fraction_evaluate : 0.2
  strategy : FedAvg  #[FedLaw, FedProx, FedAvgM, FedOpt, FedAdam, FedMedian, FedAvg, PowD, Scaffold, FedNova, FedTVD, FedLBW, FedCSGA]

client:
  epochs : 3
  batch_size : 128
  test_batch_size : 128
  lr: 0.08 #  [0.0001,0.001,0.005,0.01,0.1,0.2]
  val_percent : 0.15 #percentage of local data used for client validation
  save_train_res : True
  total_cpus : 2 # no. of CPU cores that are assigned for all simulation
  total_gpus : 1 # no. of GPU's assigned for whole simulation
  gpu : False  # True or False, Use GPU for training or not.
  num_cpus : 1  # no. of CPU cores that are assigned for each actor
  num_gpus : 0.25 #  no. of GPU that are assigned for each actor (it can be fraction value as well)

fedlaw_config:
  server_funct : 'exp' #['exp' or 'quad'] #currently exp only is implemented
  server_optimizer : 'adam'
  server_valid_ratio : 0.02 #percentage of data used for server side retraining
  server_epochs : 10

fedprox:
  proximal_mu : 0.5



```