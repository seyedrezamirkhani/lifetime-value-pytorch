# Customer Lifetime Value with PyTorch

This repository implements the zero-inflated lognormal (ZILN) loss and expected-spend prediction in native PyTorch. The notebooks cover returning-customer classification and spend regression on Kaggle, and donation regression on KDD Cup 98.

ZILN combines a point mass at zero with a lognormal distribution for positive spend. The model outputs a positive-spend logit, a lognormal location, and an unconstrained scale. [A Deep Probabilistic Model for Customer Lifetime Value Prediction](https://arxiv.org/abs/1912.07753) · [Google's original implementation](https://github.com/google/lifetime_value)

## Related implementations

- [TensorFlow 2.22 baseline](https://github.com/seyedrezamirkhani/lifetime_value)
- [Shared Keras 3 implementation with PyTorch and JAX backends](https://github.com/seyedrezamirkhani/lifetime-value-keras)
- [Native JAX with Flax and Optax](https://github.com/seyedrezamirkhani/lifetime-value-jax)

## Release 0.3.0

Version 0.3.0 is the native PyTorch release, tagged `v0.3.0`. It includes all four Kaggle model notebooks, both KDD regression objectives, and optional CUDA runs for Kaggle and KDD regression. The Keras and JAX dependency extras were removed. When migrating a training loop from the earlier Keras version, use the per-example loss as shown in [ZILN in a training loop](#ziln-in-a-training-loop).

To refresh an existing editable installation after changing versions, rerun `python -m pip install -r requirements.txt` with the intended environment active.

## CPU setup

Use Python 3.12 and the `lifetime-value-pytorch` Jupyter kernel. From the repository root, run the following for a fresh Linux CPU environment. With the staged environment, activate the existing `.venv`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name lifetime-value-pytorch \
  --display-name "Python (Lifetime Value PyTorch)"
```

## CUDA setup

Keep the CPU environment and create a separate Python 3.12 environment and Jupyter kernel for the CUDA 12.8 wheel. [PyTorch wheel index](https://pytorch.org/get-started/previous-versions/#v2100)

```bash
python3.12 -m venv .venv-torch-gpu
.venv-torch-gpu/bin/python -m pip install 'torch==2.10.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
.venv-torch-gpu/bin/python -m pip install -r requirements.txt
.venv-torch-gpu/bin/python -m ipykernel install --sys-prefix \
  --name lifetime-value-pytorch-gpu --display-name "Python (Lifetime Value PyTorch CUDA)"

nvidia-smi
for venv in .venv .venv-torch-gpu; do
  env -u LD_LIBRARY_PATH "$venv/bin/python" -m pip check
  env -u LD_LIBRARY_PATH "$venv/bin/python" -m unittest discover -s lifetime_value -p '*_test.py' -v
done
```

Kaggle regression and KDD regression use CPU by default. Select the GPU kernel and set `LTV_DEVICE=cuda:0` to run either notebook on CUDA. The notebook raises an error if the requested CUDA device is unavailable. Set `LTV_BENCHMARK_EPOCHS` for a fixed-length run. The learning-rate scheduler and KDD best-checkpoint tracking still run, and ordinary runs retain ten-epoch early stopping.

On the NVIDIA RTX A5000 with driver 580.178.04, PyTorch 2.10.0+cu128 reported CUDA 12.8 and executed an embedding DNN forward pass, ZILN backward pass, and Adam update on `cuda:0`. `pip check` passed in both environments. The CPU suite passed seven tests with the CUDA case skipped, and the GPU suite passed all eight. Across all seven TensorFlow reference cases on CUDA, the maximum relative differences were `2.06e-7` for the loss and `7.05e-8` for expected spend.

## ZILN in a training loop

```python
from lifetime_value import zero_inflated_lognormal_loss, zero_inflated_lognormal_pred

logits = model(features)  # Shape (batch_size, 3)
loss = zero_inflated_lognormal_loss(labels.reshape(-1, 1), logits).mean()
loss.backward()
expected_spend = zero_inflated_lognormal_pred(logits.detach())  # Shape (batch_size, 1)
```

The loss returns one float32 value per example. Expected spend returns a float32 tensor with one column. On seven TensorFlow 2.22.0 CPU reference cases from commit `5464946`, PyTorch 2.10.0 CPU matched the loss within a maximum relative difference of `2.06e-7` and expected spend within `7.05e-8`.

```bash
.venv/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
.venv/bin/python -m pip check
git diff --check
```

## Kaggle model notebooks

The notebook directory expects `customer_level_data_company_104900040.csv` for classification and `customer_level_data_company_103600030.csv` for regression under `tmp/acquire-valued-shoppers-challenge/`. Set `KAGGLE_DATA_DIR` to use another cache. The default models are DNNs with ZILN. The configuration cells also offer a linear model, BCE for classification, and MSE for regression.

All splits use `random_state=123`. The held-out notebooks reserve 20% for test, then use 20% of the remaining rows for validation. Their categorical vocabularies are learned from training rows. Unseen categories use a zero embedding in the DNN and all-zero dummy columns in the linear model. Five test customers in the held-out regression run had unseen category values. Both held-out notebooks use validation to stop training and score on test. The two 80/20 notebooks score on validation. As in the Keras notebooks, Kaggle scores the final weights at early stopping.

From the repository root with `.venv` active, run the four notebooks as follows.

```bash
cd notebooks/kaggle_acquire_valued_shoppers_challenge
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for name in classification classification_with_test_data regression_with_test_data regression; do
  run_dir=tmp/executed/pytorch-native
  if [ "$name" = regression ]; then
    run_dir="$run_dir/regression-recheck"
  fi
  LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics/$name" \
    python -m nbconvert --to notebook --execute "$name.ipynb" \
    --output "$name.executed.ipynb" --output-dir "$run_dir" \
    --ExecutePreprocessor.kernel_name=lifetime-value-pytorch --ExecutePreprocessor.timeout=3600
done
```

| Notebook | Train | Validation | Test | Best / final epoch | Final validation loss | Scoring metrics |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Classification](notebooks/kaggle_acquire_valued_shoppers_challenge/classification.ipynb) | 199,428 | 49,857 | — | 115 / 125 | 4.612232 | ROC AUC 0.66027, average precision 0.90747 |
| [Classification with test data](notebooks/kaggle_acquire_valued_shoppers_challenge/classification_with_test_data.ipynb) | 159,542 | 39,886 | 49,857 | 98 / 108 | 4.592977 | ROC AUC 0.65964, average precision 0.90715 |
| [Regression](notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) | 180,145 | 45,037 | — | 157 / 167 | 4.170443 | Normalized Gini 0.46249, decile MAPE 5.98% |
| [Regression with test data](notebooks/kaggle_acquire_valued_shoppers_challenge/regression_with_test_data.ipynb) | 144,116 | 36,029 | 45,037 | 110 / 120 | 4.148458 | Normalized Gini 0.45789, decile MAPE 5.98% |

Executed notebooks, full metrics CSVs, and `runs.csv` are under `notebooks/kaggle_acquire_valued_shoppers_challenge/tmp/executed/pytorch-native/`. The regression rerun in `regression-recheck/` reproduced the first native regression run's metrics exactly.

The two pandas-only notebooks passed byte-for-byte verification against the TensorFlow checkout during setup. Each produced 20 CSVs with 5,041,007 rows in total. [Preprocessing](notebooks/kaggle_acquire_valued_shoppers_challenge/preprocess_data.ipynb) · [Post-processing](notebooks/kaggle_acquire_valued_shoppers_challenge/post_processing.ipynb)

## KDD Cup 98 regression

Place `cup98LRN.txt`, `cup98VAL.txt`, and `valtargt.txt` in `notebooks/kdd_cup_98/tmp/kdd_cup_98/`. The official split contains 95,412 training donors and 96,367 validation donors. **The official validation split is used for both checkpoint selection and scoring.**

The port preserves the embeddings, dense widths of 128/128/64/64, Nadam at 0.001, batch size 2,048, 200-epoch cap, and validation-loss learning-rate scheduling. Native NAdam uses `momentum_decay=1.0` to match the reference's `0.96 ** step` schedule. Native PyTorch initialization and batch shuffling use the same seed numbers as the references with PyTorch's own random-number sequence. Early stopping has a patience of ten epochs. Each run restores the best model state in memory and reevaluates its validation loss before scoring. [KDD regression notebook](notebooks/kdd_cup_98/regression.ipynb)

From the repository root with `.venv` active, run the six trials as follows.

```bash
cd notebooks/kdd_cup_98
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for objective in mse ziln; do
  for seed in 123 124 125; do
    run_dir="tmp/executed/pytorch-native/$objective/seed-$seed"
    LTV_KDD_LOSS="$objective" LTV_KDD_SEED="$seed" LTV_KDD_OUTPUT_DIR="$run_dir/metrics" \
      python -m nbconvert --to notebook --execute regression.ipynb \
      --output regression.executed.ipynb --output-dir "$run_dir" \
      --ExecutePreprocessor.kernel_name=lifetime-value-pytorch --ExecutePreprocessor.timeout=3600
  done
done
```

### Per-seed CPU results

The restored validation loss exactly reproduced the best logged loss in all six runs. Prediction MSE, normalized Gini, decile MAPE, and mean predicted donation use the restored model.

| Objective | Seed | Best epoch | Final epoch | Best / restored val loss | Final val loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean predicted donation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSE | 123 | 7 | 17 | 22.183360 | 23.290783 | 22.18336 | 0.17072 | 23.59% | 0.69107 |
| MSE | 124 | 8 | 18 | 22.164592 | 23.448356 | 22.16459 | 0.17643 | 8.95% | 0.72255 |
| MSE | 125 | 7 | 17 | 22.142689 | 23.196278 | 22.14269 | 0.18007 | 6.98% | 0.80807 |
| ZILN | 123 | 7 | 17 | 0.350237 | 0.381679 | 22.24905 | 0.17624 | 5.14% | 0.75510 |
| ZILN | 124 | 3 | 13 | 0.351527 | 0.359015 | 22.34170 | 0.06722 | 7.60% | 0.72858 |
| ZILN | 125 | 6 | 16 | 0.350371 | 0.373536 | 22.29186 | 0.15593 | 7.88% | 0.72401 |

### Three-seed comparison

Values are means ± sample standard deviations across seeds 123, 124, and 125. Mean observed validation donation was 0.78958 for all runs.

| Objective | Implementation | Best epoch | Final epoch | Best / restored val loss | Final val loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean predicted donation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSE | Native PyTorch | 7.33 ± 0.58 | 17.33 ± 0.58 | 22.16355 ± 0.02036 | 23.31181 ± 0.12735 | 22.16355 ± 0.02036 | 0.17574 ± 0.00471 | 13.18% ± 9.07 pp | 0.74056 ± 0.06055 |
| MSE | TensorFlow 2.22 | 3.00 ± 0.00 | 13.00 ± 0.00 | 22.22711 ± 0.00312 | 23.88601 ± 0.61147 | 22.22711 ± 0.00312 | 0.19158 ± 0.00164 | 10.46% ± 0.89 pp | 0.84670 ± 0.00399 |
| MSE | Keras 3 / PyTorch | 8.00 ± 0.00 | 18.00 ± 0.00 | 22.16012 ± 0.00655 | 24.93944 ± 0.11542 | 22.16012 ± 0.00655 | 0.17463 ± 0.00348 | 8.08% ± 2.09 pp | 0.77370 ± 0.01891 |
| ZILN | Native PyTorch | 5.33 ± 2.08 | 15.33 ± 2.08 | 0.35071 ± 0.00071 | 0.37141 ± 0.01148 | 22.29420 ± 0.04637 | 0.13313 ± 0.05798 | 6.87% ± 1.51 pp | 0.73590 ± 0.01678 |
| ZILN | TensorFlow 2.22 | 6.00 ± 1.00 | 16.00 ± 1.00 | 0.34983 ± 0.00035 | 0.37392 ± 0.01103 | 22.27215 ± 0.05100 | 0.17145 ± 0.02802 | 7.73% ± 3.61 pp | 0.74180 ± 0.03922 |
| ZILN | Keras 3 / PyTorch | 6.33 ± 3.21 | 16.33 ± 3.21 | 0.35117 ± 0.00029 | 0.37248 ± 0.01353 | 22.29526 ± 0.04397 | 0.13969 ± 0.06272 | 5.85% ± 2.28 pp | 0.76813 ± 0.02128 |

Executed notebooks and metrics are under `notebooks/kdd_cup_98/tmp/executed/pytorch-native/`, grouped by objective and seed. In that directory, `runs.csv` contains the native metrics, `comparison.csv` contains all three implementations' per-seed results, and `summary.csv` contains the means and sample standard deviations.

## CPU and RTX A5000 benchmark

The comparison uses the staged data and the CPU baseline at commit `3941f9d` on an Intel Xeon W-2255 and an NVIDIA RTX A5000. Both devices use seed 123, the same CPU-initialized weights and CPU-generated shuffle orders, float32 with CUDA TF32 disabled, and per-tensor Adam or NAdam updates. CUDA transfers the initialized weights, tensors, and epoch indices to the selected device. The runs use eager execution with two CPU threads. The loop reads the scalar loss after each batch, which synchronizes the CUDA device. Device kernels can differ in rounding and reduction order, including CUDA embedding gradients.

Training time covers the fit loop, per-epoch validation, scheduling, and KDD best-weight restoration. CUDA synchronizes before and after that section. Total time covers the `nbconvert` command, including kernel startup, input preparation, training, scoring, and writing the executed notebook. Timings come from one sequential run per device and workload. [PyTorch matmul precision](https://docs.pytorch.org/docs/2.10/generated/torch.set_float32_matmul_precision.html) · [CUDA synchronization](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.synchronize.html)

From the repository root, run each workload with its fixed epoch count.

```bash
repo_root=$PWD
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
runtime_dir=$(mktemp -d)
export IPYTHONDIR="$runtime_dir/ipython" JUPYTER_RUNTIME_DIR="$runtime_dir/jupyter"
export MPLCONFIGDIR="$runtime_dir/matplotlib" PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -c 'import matplotlib.font_manager'
for workload in kaggle_acquire_valued_shoppers_challenge kdd_cup_98; do
  if [ "$workload" = kdd_cup_98 ]; then
    cat notebooks/kdd_cup_98/tmp/kdd_cup_98/{cup98LRN.txt,cup98VAL.txt,valtargt.txt} > /dev/null
  else
    cat notebooks/"$workload"/tmp/acquire-valued-shoppers-challenge/customer_level_data_company_103600030.csv > /dev/null
  fi
  for target in cpu cuda; do
    (
      cd "$repo_root/notebooks/$workload"
      run_dir="tmp/executed/pytorch-benchmark/$target"
      mkdir -p "$run_dir"
      if [ "$target" = cpu ]; then
        venv=.venv
        kernel=lifetime-value-pytorch
        export LTV_DEVICE=cpu CUDA_VISIBLE_DEVICES=-1
      else
        venv=.venv-torch-gpu
        kernel=lifetime-value-pytorch-gpu
        export LTV_DEVICE=cuda:0 CUDA_VISIBLE_DEVICES=0
      fi
      if [ "$workload" = kdd_cup_98 ]; then
        export LTV_BENCHMARK_EPOCHS=17 LTV_KDD_LOSS=mse LTV_KDD_SEED=123
        export LTV_KDD_OUTPUT_DIR="$run_dir/metrics"
      else
        export LTV_BENCHMARK_EPOCHS=167
        export KAGGLE_DATA_DIR=./tmp/acquire-valued-shoppers-challenge
        export LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics"
      fi
      env -u LD_LIBRARY_PATH /usr/bin/time -f '%e' -o "$run_dir/elapsed-seconds.txt" \
        "$repo_root/$venv/bin/python" -m nbconvert --to notebook --execute regression.ipynb \
        --output regression.executed.ipynb --output-dir "$run_dir" \
        --ExecutePreprocessor.kernel_name="$kernel" --ExecutePreprocessor.timeout=3600
    )
  done
done
```

### Benchmark results

The CPU runs reproduced the saved validation and prediction metrics from `3941f9d` exactly. Kaggle scores the final weights, and KDD scores the restored best checkpoint. On both devices, KDD restored epoch 7 and reproduced its best logged validation loss with a difference of `0.0`.

| Workload | Device | Batch | Epochs | Best epoch | Training (s) | Total notebook (s) | Scored validation loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean prediction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kaggle DNN/ZILN | CPU | 1,024 | 167 | 157 | 63.54 | 71.40 | 4.170443 | — | 0.46249 | 5.98% | 41.37389 |
| Kaggle DNN/ZILN | RTX A5000 | 1,024 | 167 | 144 | 87.77 | 96.96 | 4.170550 | — | 0.46235 | 5.97% | 41.38689 |
| KDD MSE | CPU | 2,048 | 17 | 7 | 11.01 | 26.52 | 22.183360 | 22.183360 | 0.17072 | 23.59% | 0.69107 |
| KDD MSE | RTX A5000 | 2,048 | 17 | 7 | 11.86 | 28.63 | 22.174236 | 22.174236 | 0.17487 | 16.30% | 0.72227 |

CPU was faster for both workloads in training and end to end. The A5000 took 1.38× the CPU training time for Kaggle and 1.08× for KDD. These timings cover one eager float32 run per workload and device at the specified batch sizes.

The benchmark commands write the executed notebooks, per-run metrics, and elapsed times to `tmp/executed/pytorch-benchmark/cpu/` and `tmp/executed/pytorch-benchmark/cuda/` under each notebook directory. During release verification, the Kaggle benchmark directory also received `cpu-gpu-comparison.csv` and `cuda-verification.log`. The staged data and generated outputs live under Git-ignored `tmp/` directories.

## Authors

The original package was created by Xiaojing Wang, Tianqi Liu, and Jingang Miao.
