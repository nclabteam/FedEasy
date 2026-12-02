This page describes the strategies (Federated Optimization & Aggregation Algorithms) which are avalaible in this framework.

1. `FedAvg`: Federated Averaging (FedAvg) [McMahan et al., 2016] [[Paper](https://arxiv.org/abs/1602.05629)].
2. `FedProx`: Federated Optimization in Heterogeneous Networks [[Paper](https://arxiv.org/abs/1812.06127)].
3. `FedAvgM` : Federated Averaging with Momentum [Hsu et al., 2019] [[Paper](https://arxiv.org/pdf/1909.06335.pdf)].
4. `FedOpt` : Adaptive Federated Optimization [Reddi et al., 2020] [[Paper](https://arxiv.org/abs/2003.00295)].
5. `FedAdam` : Adaptive Federated Optimization using Adam [Reddi et al., 2020] [[Paper](https://arxiv.org/abs/2003.00295)].
6. `FedMedian` : Federated Median [Yin et al., 2018] [[Paper](https://arxiv.org/pdf/1803.01498v1.pdf)].
7. `FedLaw` : Revisiting Weighted Aggregation in Federated Learning with Neural Networks (ICML-2023) [[Paper](https://proceedings.mlr.press/v202/li23s.html)].
8. `PowD` : Power Of Choice Client Selection Algorithm. Towards Understanding Biased Client Selection in Federated Learning (AISTATS-2022) [[Paper](https://proceedings.mlr.press/v151/jee-cho22a.html)].
9. `Scaffold` : SCAFFOLD: Stochastic Controlled Averaging for Federated Learning (ICML-2020) [[Paper](https://proceedings.mlr.press/v119/karimireddy20a.html)].
10. `FedNova` : Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization (NeurIPS-2020) [[Paper](https://proceedings.neurips.cc/paper/2020/hash/564127c03caab942e503ee6f810f54fd-Abstract.html)].
11. `FedTVD` : FedTVD: Balancing Data Quality and Quantity for Robust Federated Learning (Future Generation Computer Systems, 2026) [[Paper](https://doi.org/10.1016/j.future.2025.108177)].
12. `FedLBW` : FedLBW: A Loss-Based Weighting Strategy for Federated Learning on Non-IID Data in Wireless Networks (Expert Systems with Applications, 2026) [[Paper](https://doi.org/10.1016/j.eswa.2025.130487)].
13. `FedCSGA` : Evolutionary Client Selection with Joint Statistical and System Heterogeneity in Federated Learning (Journal of Systems Architecture, 2026) [[Org Code](https://github.com/nclabteam/FedCSGA)] [[Paper](https://doi.org/10.1016/j.sysarc.2026.103813)].
14. `FedMeanStd` : FedMeanStd: Federated Aggregation With Outliers Filtering (IEEE Access, 2026) [[Org Code](https://github.com/nclabteam/FedMeanStd)] [[Paper](https://doi.org/10.1109/ACCESS.2025.3648805)]. Clients whose models fall outside `mean ± lambda * std` are excluded from FedAvg aggregation.
