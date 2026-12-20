Да. Для **CausalDynamics** я бы строил сравнение качества как **benchmark graph-recovery protocol**, а не как прогнозный эксперимент. Прогнозный gain оставить вторичной метрикой. Главная цель:

[
\widehat G \approx G^\star,
]

где (G^\star) — известный целевой directed graph CausalDynamics, а (\widehat G) — граф, восстановленный IG-SMap-CD.

Буду писать **CausalDynamics**: это свежий benchmark для structural discovery of dynamical causal models; он содержит true causal graphs, построенные из связанных ODE/SDE-систем и двух idealized climate models, и специально включает noisy, confounded и lagged dynamics. В версии статьи/страницы OpenReview он опубликован как NeurIPS 2025 Datasets and Benchmarks poster, с последним изменением 23 апреля 2026 года. ([OpenReview][1])

---

# 1. Главная идея сравнения

Для IG-SMap-CD нужно сравнивать не просто “насколько хорошо метод прогнозирует”, а:

[
\textbf{насколько хорошо он восстанавливает directed causal graph между causal units.}
]

CausalDynamics особенно удобен тем, что в coupled-сценариях каждый узел — это многомерный causal unit, а не один скаляр. В документации пример загрузки показывает `time_series` и `adjacency_matrix`, а для coupled systems используется `adjacency_matrix_summary` как true adjacency matrix. ([kausable.github.io][2])

Поэтому основной объект эксперимента:

[
X_i(t)\in\mathbb R^d,\quad i=1,\ldots,N,
]

где (i) — узел causal graph, а (d) — внутренняя размерность узла. Для IG-SMap-CD из каждого (X_i(t)) строится statistical state:

[
C_i(t)=\operatorname{Cov}\left(X_i(t-L+1:t)\right)+\lambda I
\in SPD(d).
]

Дальше IG-SMap-CD проверяет, улучшает ли история состояния (i) прогноз геометрической скорости состояния (j):

[
v_j(t)
======

\log_{C_j(t)} C_j(t+\Delta).
]

Итоговый edge score:

[
w_{i\to j}
==========

\max_{\tau\in\mathcal T}
S_{i\to j}(\tau).
]

Сравниваем матрицу весов (W=(w_{i\to j})) с true graph (G^\star).

---

# 2. Почему лучше начинать с Tier 2, а не Tier 1

Я бы начал с **Tier 2 — hierarchically coupled causal models**.

CausalDynamics Tier 1 содержит 59 трёхмерных chaotic dynamical systems из `dysts` и симулирует траектории с 5 начальными условиями по 1000 шагов, но это скорее sanity check для координат внутри одной системы. ([arXiv][3])

А Tier 2 как раз строит causal graph между многомерными узлами: каждый узел является causal unit, root nodes задаются chaotic, periodic или linear drivers, а связи реализуются через MLP-преобразования сигналов родителей. ([arXiv][3]) Это лучше соответствует IG-SMap-CD:

[
\text{node} \longrightarrow \text{multivariate local statistical state}
\longrightarrow \text{SPD trajectory}.
]

Для первой версии:

```text
Main benchmark: CausalDynamics Tier 2 coupled causal models
Optional sanity check: Tier 1 simple systems
Optional stress test: Tier 3 climate causal models
```

---

# 3. Экспериментальные условия

Я бы сделал три уровня сложности.

## Level A — clean recovery

Цель: доказать, что метод вообще восстанавливает граф.

```text
confounders = False
noise = 0.0 or 0.1
time_lag_edge_probability = 0.0
activations = identity / tanh
standardize = True
N = 5, 10
T = 1000
node_dim = 3
```

Ожидание: простые методы типа VARLiNGAM, DYNOTEARS, PCMCI+ должны быть сильными. IG-SMap-CD не обязан всех побеждать, но должен быть конкурентоспособен.

## Level B — nonlinear / noisy dynamics

Цель: показать преимущество S-map и геометрии.

```text
confounders = False
noise = 0.1, 0.5, 1.0
time_lag_edge_probability = 0.0 or 0.1
activations = mixed: identity, sin, sigmoid, tanh, relu
standardize = True / False
N = 10, 20
T = 1000, 2000
node_dim = 3
```

CausalDynamics прямо поддерживает параметры вроде `noise`, `time_lag`, `time_lag_edge_probability`, `standardize`, `system_name='random'`, `activations_names`, `num_nodes`, `node_dim`, `num_timesteps`. ([arXiv][3])

Ожидание:

[
\text{IG-SMap-CD}

>

\text{Vectorized covariance S-map}

>

\text{Raw S-map}
]

на нелинейных режимах.

## Level C — causal stress test

Цель: показать границы применимости.

```text
confounders = True
time_lag_edge_probability = 0.1, 0.3
time_lag = 5, 10
noise = 0.5
N = 20, 50
T = 1000, 2000
```

CausalDynamics включает специальные сценарии с confounders и time-lagged edges; delayed effects вводятся через time-lagged edges с фиксированным лагом на граф-инстанс, а hidden/confounded cases вводятся отдельной процедурой. ([arXiv][3])

Здесь важно не обещать победу. Лучше сформулировать:

> IG-SMap-CD should remain competitive under nonlinear state-dependent coupling, while hidden confounding is expected to increase false positives for all observational methods.

---

# 4. Что именно сравнивать

## 4.1 Основной метод

```text
IG-SMap-CD
```

Вариант для CausalDynamics:

[
C_i(t)=\operatorname{Cov}(X_i(t-L+1:t))+\lambda I.
]

[
z_i(t)=\operatorname{vech}(\log C_i(t)).
]

[
v_j(t)=z_j(t+\Delta)-z_j(t).
]

Для старта лучше использовать **log-Euclidean geometry**, потому что она проще, стабильнее и быстрее:

[
d_{\mathrm{LE}}(C_1,C_2)
========================

|\log C_1-\log C_2|_F.
]

А affine-invariant distance оставить как дополнительную ablation.

Это хорошо согласуется с твоей прежней римановой линией: в старых материалах ковариации EEG рассматривались как точки на (SPD(n)), а log-tangent переход использовался как “локальная евклидизация” перед причинным анализом . Отличие здесь в том, что теперь это не CaSCA, а recovery directed graph между statistical-state trajectories.

## 4.2 Обязательные ablations

Эти ablations важнее, чем внешние baselines, потому что они доказывают вклад IG-SMap-CD.

| Метод                                      | Что проверяет                                                       |
| ------------------------------------------ | ------------------------------------------------------------------- |
| **Raw S-map-CD**                           | S-map на исходных (X_i(t)), без statistical states                  |
| **Vectorized Cov S-map-CD**                | ковариации есть, но SPD-геометрия отключена                         |
| **Tangent Global Granger**                 | геометрия есть, но нет локального S-map                             |
| **IG-SMap-CD without target conditioning** | проверка ложных связей из-за autocorrelation                        |
| **IG-SMap-CD pairwise**                    | high-recall screening                                               |
| **IG-SMap-CD conditional**                 | основной вариант для direct graph recovery                          |
| **Wrong geometry**                         | Euclidean distance между SPD-матрицами вместо log/geodesic distance |
| **Centered-window leakage control**        | запрещённый вариант только для проверки, что causal windows важны   |

Минимальная цепочка, которую хочется увидеть:

[
\text{IG-SMap-CD}

>

\text{Vectorized Cov S-map-CD}

>

\text{Raw S-map-CD}
]

на nonlinear/noisy coupled systems.

## 4.3 Внешние baselines

CausalDynamics уже предлагает официальный набор baselines: PCMCI+, FPCMCI, VARLiNGAM, DYNOTEARS, Neural GC, CUTS+ и TSCI. ([kausable.github.io][4]) В eval pipeline также фигурируют TCDF, RCD, GIN и GRASP. ([kausable.github.io][2])

Я бы взял такой набор:

| Приоритет | Baseline              | Зачем                                                     |
| --------: | --------------------- | --------------------------------------------------------- |
|         1 | **PCMCI+**            | сильный conditional-independence baseline для time series |
|         2 | **DYNOTEARS**         | score-based dynamic graph baseline                        |
|         3 | **VARLiNGAM**         | линейный non-Gaussian temporal baseline                   |
|         4 | **Neural GC / cLSTM** | нелинейный Granger baseline                               |
|         5 | **TSCI**              | ближайший topology/tangent-space baseline                 |
|         6 | **CUTS+**             | современный time-series CD baseline                       |
|         7 | **TCDF**              | neural temporal causal discovery baseline                 |
|         8 | **Raw S-map / CCM**   | EDM baseline, нужен для позиционирования                  |

Минимальный первый запуск:

```text
IG-SMap-CD
Vectorized Cov S-map-CD
Raw S-map-CD
PCMCI+
DYNOTEARS
VARLiNGAM
Neural GC
TSCI
```

---

# 5. Как считать edge score в IG-SMap-CD

Я бы сделал два режима.

## Режим 1 — pairwise screening

Для каждой пары (i\to j):

Self model:

[
v_j(t)
======

B_j(t)\Phi_j(t)
+
\varepsilon_t.
]

Full model:

[
v_j(t)
======

B_j(t)\Phi_j(t)
+
A_{i\to j}^{(\tau)}(t)\Phi_i(t-\tau)
+
\varepsilon_t.
]

Score:

[
S_{i\to j}(\tau)
================

1-
\frac{
\mathcal L_{\text{full}}(j\mid j,i,\tau)
}{
\mathcal L_{\text{self}}(j\mid j)
}.
]

Итог:

[
w_{i\to j}
==========

\max_{\tau\in\mathcal T} S_{i\to j}(\tau).
]

Это простой и быстрый вариант. Он даст хорошую recall, но может ловить indirect links.

## Режим 2 — conditional graph recovery

Для direct graph лучше условная версия.

Base model без источника (i):

[
v_j(t)
======

B_j(t)\Phi_j(t)
+
\sum_{k\ne i,j}
A_{k\to j}(t)\Phi_k(t-\tau)
+
\varepsilon_t.
]

Full model с источником (i):

[
v_j(t)
======

B_j(t)\Phi_j(t)
+
\sum_{k\ne j}
A_{k\to j}(t)\Phi_k(t-\tau)
+
\varepsilon_t.
]

Conditional score:

[
S^{cond}_{i\to j}
=================

1-
\frac{
\mathcal L_{\text{full}}
}{
\mathcal L_{\setminus i}
}.
]

Именно этот вариант стоит считать **основным** для сравнения с true direct graph. Pairwise оставить как diagnostic.

Чтобы это не переобучалось, нужны:

```text
ridge / elastic net regularization
top-k preselection
cross-validated theta
minimum effective neighbors
stability selection over bootstrap blocks
```

---

# 6. Метрики качества

## 6.1 Главная метрика: AUPRC

Основная метрика:

[
\operatorname{AUPRC}(\widehat W, G^\star).
]

Почему AUPRC важнее AUROC: в CausalDynamics paper прямо отмечено, что для sparse graphs AUROC может быть обманчиво высоким из-за большого числа true negatives, а AUPRC для coupled systems может быть более репрезентативной, так как сильнее штрафует false positives. ([arXiv][3])

Значит, в таблицах:

```text
Primary: AUPRC
Secondary: AUROC, F1, SHD
```

## 6.2 Threshold-free graph metrics

Обязательно:

[
AUROC,\quad AUPRC.
]

CausalDynamics baseline docs тоже используют AUROC и AUPRC для оценки discovered summary graph. ([kausable.github.io][4])

Считать в двух режимах:

```text
Joint AUPRC/AUROC: все graph instances объединены
Macro AUPRC/AUROC: среднее по graph instances
```

Joint показывает общую ranking quality. Macro показывает устойчивость по разным системам.

## 6.3 Thresholded graph metrics

Для бинарного графа:

[
F1,\quad Precision,\quad Recall,\quad SHD.
]

Но threshold нельзя подбирать на test graph labels. Лучше так:

```text
train graph instances: не используются для финальной оценки
validation graph instances: подбор threshold / sparsity level
test graph instances: финальные метрики
```

Дополнительно можно считать:

[
Precision@|E^\star|,\quad Recall@|E^\star|.
]

Это удобная ranking-метрика: берём столько верхних рёбер, сколько есть истинных рёбер.

## 6.4 Direction quality

Отдельно:

```text
Skeleton F1
Directed F1
Orientation accuracy
False direction rate
```

Формулы:

[
\text{Skeleton edge } i-j
=========================

G_{i\to j}\lor G_{j\to i}.
]

[
\text{OrientationAccuracy}
==========================

\frac{
#{\text{correctly oriented predicted edges}}
}{
#{\text{predicted edges with true skeleton}}
}.
]

Это полезно, потому что некоторые методы хорошо находят связанность, но путают направление.

## 6.5 Lag quality

Для сценариев с `time_lag_edge_probability > 0`:

[
\widehat\tau_{i\to j}
=====================

\arg\max_{\tau\in\mathcal T} S_{i\to j}(\tau).
]

Метрики:

[
MAE_\tau
========

\frac1{|E^\star_{\text{lag}}|}
\sum_{(i,j)\in E^\star_{\text{lag}}}
|\widehat\tau_{ij}-\tau^\star_{ij}|.
]

```text
Lag hit rate: |tau_hat - tau_true| <= tolerance
```

Но для первой статьи lag quality лучше делать secondary: из-за скользящих covariance windows точный лаг может размываться.

## 6.6 Predictive quality

Прогнозную метрику оставить как дополнительное доказательство.

Self loss:

[
\mathcal L_{\text{self}}^{(j)}.
]

Full loss:

[
\mathcal L_{\text{full}}^{(j)}.
]

Gain:

[
\Delta_{\text{pred}}^{(j)}
==========================

1-
\frac{
\mathcal L_{\text{full}}^{(j)}
}{
\mathcal L_{\text{self}}^{(j)}
}.
]

Для SPD:

[
\mathcal L_{\text{geo}}
=======================

\sum_t
d^2_{\mathrm{LE}}
\left(
C_j(t+\Delta),
\widehat C_j(t+\Delta)
\right).
]

Но важно: это не главная метрика. В твоих старых работах качество CaSCA оценивалось через multicollinearity, reconstruction и predictive utility . Для IG-SMap-CD надо сдвинуть центр тяжести: **graph recovery first, prediction second**.

---

# 7. Fair comparison protocol

## 7.1 Разделение данных

Не перемешивать временные точки случайно.

Правильно:

```text
Split by graph instances:
  train/development graph instances
  validation graph instances
  test graph instances

Within each graph instance:
  chronological split for prediction loss:
    first 60% train
    next 20% validation
    final 20% test
```

Для graph discovery можно давать методу весь временной ряд конкретного graph instance, если официальный CausalDynamics evaluation так делает. Но для гиперпараметров и threshold лучше использовать только validation graph instances.

## 7.2 Гиперпараметры

Для IG-SMap-CD:

| Параметр                    | Grid                                                  |
| --------------------------- | ----------------------------------------------------- |
| window length (L)           | 25, 50, 100                                           |
| ridge (\alpha)              | (10^{-4},10^{-3},10^{-2},10^{-1},1)                   |
| S-map locality (\theta)     | 0, 0.5, 1, 2, 4, 8                                    |
| candidate lags (\mathcal T) | ({1,2,5,10,20})                                       |
| shrinkage (\lambda)         | (10^{-6},10^{-4},10^{-3}\cdot \operatorname{tr}(C)/d) |
| min effective neighbors     | 20, 50, 100                                           |

Выбор по validation:

```text
Primary tuning criterion:
  validation predictive geodesic loss

Secondary:
  validation graph AUPRC on development graphs
```

Чтобы не было обвинения в overfitting к target graph, лучше финальный метод выбирать по prediction loss, а graph labels использовать только для финальной оценки. Но для честного benchmark можно также показать “oracle-tuned on validation graphs” как upper-bound.

## 7.3 Повторы

Минимум:

```text
30 graph instances per scenario
5 random seeds per hyperparameter condition
```

Отчёт:

```text
mean ± std
95% bootstrap CI over graph instances
paired Wilcoxon or paired bootstrap vs best baseline
```

Unit of replication — **graph instance**, а не отдельное ребро. Иначе будет ложная уверенность из-за зависимости рёбер внутри одного графа.

---

# 8. Таблица сценариев для первой версии

Я бы начал с компактного benchmark grid.

| Scenario           |  N |    T | Noise | Nonlinearity | Lagged edges | Confounders | Цель                |
| ------------------ | -: | ---: | ----: | ------------ | -----------: | ----------- | ------------------- |
| S1-clean-small     |  5 | 1000 |   0.0 | identity     |          0.0 | False       | sanity check        |
| S2-clean-nonlinear | 10 | 1000 |   0.1 | tanh/sin     |          0.0 | False       | nonlinear advantage |
| S3-noisy           | 10 | 1000 |   0.5 | mixed        |          0.0 | False       | robustness          |
| S4-lagged          | 10 | 1000 |   0.5 | mixed        |          0.1 | False       | lag recovery        |
| S5-large           | 20 | 2000 |   0.5 | mixed        |          0.1 | False       | scalability         |
| S6-confounded      | 20 | 2000 |   0.5 | mixed        |          0.1 | True        | stress test         |

Первые результаты для статьи можно строить на S1–S5. S6 лучше показывать как limitation/stress-test.

---

# 9. Основные итоговые таблицы

## Таблица 1 — graph recovery

```text
Scenario | Method | AUPRC ↑ | AUROC ↑ | F1 ↑ | SHD ↓ | Precision@E ↑ | Runtime ↓
```

Главная сортировка — по AUPRC.

## Таблица 2 — ablation

```text
Scenario | Raw S-map | Vectorized Cov S-map | Tangent Global Granger | IG-SMap-CD
```

Метрика:

```text
AUPRC ± 95% CI
```

Эта таблица должна отвечать на вопрос:

> Даёт ли вклад именно information geometry + S-map locality?

## Таблица 3 — robustness

```text
Noise / Lag / Confounding / N / T
```

Графики:

```text
AUPRC vs noise
AUPRC vs N
AUPRC vs T
AUPRC vs time_lag_edge_probability
False positive rate under confounding
```

## Таблица 4 — prediction as secondary evidence

```text
Method | Geodesic prediction loss ↓ | Δpred ↑
```

---

# 10. Визуализации

Минимальный набор фигур:

1. **True vs recovered graph** для одного clean и одного noisy примера.
2. **Precision-recall curves** по сценариям.
3. **AUPRC vs noise**.
4. **AUPRC vs nonlinearity / activation type**.
5. **Ablation barplot**: IG-SMap-CD против raw/vectorized/global.
6. **Dynamic edge score over time** для настоящего ребра и ложного ребра:

[
|A_{i\to j}(t)|_F.
]

Последняя фигура особенно важна для позиционирования метода: IG-SMap-CD выдаёт не только (\widehat G), но и локальный динамический оператор.

---

# 11. Как формулировать успех метода

Я бы заранее зафиксировал ожидаемый результат так:

```text
IG-SMap-CD is not expected to dominate all baselines on linear clean systems.
Its target regime is nonlinear, noisy, state-dependent dynamics where causal influence is expressed through local changes of statistical states.
```

Иначе рецензент справедливо спросит, почему метод не лучше VAR/DYNOTEARS на линейном случае.

Правильная гипотеза:

[
\boxed{
\text{IG-SMap-CD выигрывает не везде, а там, где причинность проявляется через динамику локальных statistical states.}
}
]

---

# 12. Минимальный план для Codex

В проекте я бы добавил:

```text
configs/causaldynamics/
├── cd_s1_clean_small.yaml
├── cd_s2_clean_nonlinear.yaml
├── cd_s3_noisy.yaml
├── cd_s4_lagged.yaml
├── cd_s5_large.yaml
└── cd_s6_confounded.yaml

src/ig_smap_cd/data/
└── causaldynamics.py

scripts/
├── run_causaldynamics_ig_smap.py
├── run_causaldynamics_baselines.py
├── evaluate_causaldynamics_graphs.py
└── aggregate_causaldynamics_results.py
```

Единый формат predictions:

```text
graph_id
scenario
method
source
target
lag
score
is_edge_pred
runtime_sec
```

Единый формат metrics:

```text
scenario
method
graph_id
auprc
auroc
f1
precision
recall
shd
precision_at_true_edges
lag_mae
runtime_sec
```

---

# 13. Рекомендуемый стартовый protocol

Самый разумный первый запуск:

```text
Dataset:
  CausalDynamics Tier 2
  N = 5 and 10
  T = 1000
  node_dim = 3
  confounders = False
  time_lag_edge_probability = 0.0
  noise = 0.0, 0.1, 0.5
  activations = identity, tanh, mixed

Methods:
  IG-SMap-CD
  Vectorized Cov S-map
  Raw S-map
  Tangent Global Granger
  PCMCI+
  DYNOTEARS
  VARLiNGAM
  Neural GC
  TSCI

Metrics:
  Primary: AUPRC
  Secondary: AUROC, F1, SHD, Precision@|E|
  Diagnostic: geodesic prediction loss, runtime
```

После этого расширяться к lagged/confounded scenarios.

---

Итоговая методология:

[
\boxed{
\text{CausalDynamics Tier 2}
\rightarrow
\text{causal sliding-window SPD states}
\rightarrow
\text{IG-SMap-CD edge scores}
\rightarrow
\text{AUPRC-first graph recovery evaluation}
\rightarrow
\text{ablation against no-geometry/no-locality variants}
}
]

Это даст честное и сильное сравнение: не просто “наш метод лучше прогнозирует”, а **наш метод лучше восстанавливает целевой directed graph в режиме, для которого он и был разработан**.

---

# 14. Smoke scaffold usage

Первый исполняемый scaffold использует небольшой Tier-2-style synthetic fallback,
поэтому путь benchmark можно запускать даже без установленного внешнего пакета
CausalDynamics:

```bash
python scripts/run_causaldynamics_ig_smap.py \
  --config configs/causaldynamics/cd_s1_clean_small.yaml
```

Он пишет:

```text
results/causaldynamics/<scenario>/edge_scores.csv
results/causaldynamics/<scenario>/true_edges.csv
results/causaldynamics/<scenario>/graph_metrics.csv
results/causaldynamics/<scenario>/run_config.yaml
```

Формат prediction rows:

```text
graph_id, scenario, method, source, target, lag, score, is_edge_pred, runtime_sec
```

Формат metric rows:

```text
scenario, method, graph_id, auprc, auroc, f1, precision, recall, shd,
precision_at_true_edges, lag_mae, runtime_sec
```

Пересчёт метрик из сохранённых scores:

```bash
python scripts/evaluate_causaldynamics_graphs.py \
  --results-dir results/causaldynamics/cd_s1_clean_small
```

Агрегация нескольких запусков:

```bash
python scripts/aggregate_causaldynamics_results.py \
  --results-root results/causaldynamics
```

TODO для внешних baseline на следующей фазе:

```text
PCMCI+, DYNOTEARS, VARLiNGAM, Neural-GC, TSCI
```

[1]: https://openreview.net/forum?id=ck7euvU7V3&referrer=%5Bthe+profile+of+Carla+Roesch%5D%28%2Fprofile%3Fid%3D~Carla_Roesch1%29 "CausalDynamics: A large‐scale benchmark for structural discovery of dynamical causal models | OpenReview"
[2]: https://kausable.github.io/CausalDynamics/notebooks/eval_pipeline.html "Evaluation — CausalDynamics"
[3]: https://arxiv.org/html/2505.16620v2 "CausalDynamics: A large‐scale benchmark for structural discovery of dynamical causal models"
[4]: https://kausable.github.io/CausalDynamics/baseline.html "Baseline — CausalDynamics"
