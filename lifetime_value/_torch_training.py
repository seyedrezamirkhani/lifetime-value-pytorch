# Copyright 2019 The Lifetime Value Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Shared model and training code for the PyTorch notebooks."""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn

from .zero_inflated_lognormal import zero_inflated_lognormal_loss


def resolve_device(name):
  """Return the requested CPU or CUDA device, with CUDA availability checked."""
  device = torch.device(name)
  if device.type == 'cpu':
    return device
  if device.type != 'cuda':
    raise ValueError(f'Expected a CPU or CUDA device, got {name!r}.')
  if not torch.cuda.is_available():
    raise RuntimeError('CUDA was requested but is unavailable. Use the CUDA-enabled '
                       'PyTorch kernel with a visible NVIDIA GPU, or set LTV_DEVICE=cpu.')
  index = 0 if device.index is None else device.index
  device_count = torch.cuda.device_count()
  if index >= device_count:
    raise RuntimeError(f'CUDA device cuda:{index} is unavailable. '
                       f'{device_count} CUDA device(s) visible.')
  return torch.device('cuda', index)


class EmbeddingDNN(nn.Module):
  """Combine categorical embeddings and numeric features in a dense network."""

  def __init__(self, vocab_sizes, num_numeric, hidden_dims, output_units, *,
               numeric_first=True, pad_unknown=False):
    super().__init__()
    self.numeric_first = numeric_first
    embedding_dims = [int(size**0.25) + 1 for size in vocab_sizes]
    self.embeddings = nn.ModuleList([
        nn.Embedding(size + int(pad_unknown), dim,
                     padding_idx=size if pad_unknown else None)
        for size, dim in zip(vocab_sizes, embedding_dims)
    ])
    for embedding in self.embeddings:
      nn.init.uniform_(embedding.weight, -0.05, 0.05)
      if embedding.padding_idx is not None:
        with torch.no_grad():
          embedding.weight[embedding.padding_idx].zero_()

    layers = []
    input_dim = num_numeric + sum(embedding_dims)
    for width in hidden_dims:
      layers.extend([nn.Linear(input_dim, width), nn.ReLU()])
      input_dim = width
    layers.append(nn.Linear(input_dim, output_units))
    self.layers = nn.Sequential(*layers)

  def forward(self, numeric, categorical):
    embedded = [embedding(categorical[:, index])
                for index, embedding in enumerate(self.embeddings)]
    features = [numeric, *embedded] if self.numeric_first else [*embedded, numeric]
    return self.layers(torch.cat(features, dim=1))


def initialize_dense(model):
  """Apply Glorot uniform weights and zero biases to dense layers."""
  for layer in model.modules():
    if isinstance(layer, nn.Linear):
      nn.init.xavier_uniform_(layer.weight)
      nn.init.zeros_(layer.bias)


def objective(name):
  """Return the loss callable and the number of model outputs."""
  if name == 'mse':
    return nn.MSELoss(), 1
  if name == 'bce':
    return nn.BCEWithLogitsLoss(), 1
  if name == 'ziln':
    def loss(logits, labels):
      return zero_inflated_lognormal_loss(labels, logits).mean()

    return loss, 3
  raise ValueError(f'Unknown loss: {name}')


def model_inputs(features, categorical_features, device):
  """Convert either a linear design matrix or DNN features to model inputs."""
  if isinstance(features, dict):
    categorical = np.column_stack([features[key] for key in categorical_features])
    return (
        torch.as_tensor(features['numeric'], dtype=torch.float32, device=device),
        torch.as_tensor(categorical, dtype=torch.long, device=device),
    )
  return (torch.as_tensor(features, dtype=torch.float32, device=device),)


def run_epoch(model, loss_fn, data, batch_size, optimizer=None):
  """Return the example-weighted epoch loss, updating weights when training."""
  features, labels = data
  training = optimizer is not None
  model.train(training)
  # Use the CPU RNG for the same permutation on either training device.
  rows = (torch.randperm(len(labels), device='cpu').to(labels.device) if training
          else torch.arange(len(labels), device=labels.device))
  total_loss = 0.0
  with torch.set_grad_enabled(training):
    for indices in rows.split(batch_size):
      if training:
        optimizer.zero_grad(set_to_none=True)
      logits = model(*(feature[indices] for feature in features))
      loss = loss_fn(logits, labels[indices])
      if training:
        loss.backward()
        optimizer.step()
      total_loss += loss.item() * len(indices)
  return total_loss / len(labels)


def fit(model, optimizer, loss_fn, train, validation, *, batch_size, epochs,
        restore_best=False, early_stopping=True):
  """Train with validation-loss scheduling and optional ten-epoch early stopping."""
  # The scheduler reduces the rate after more than patience bad epochs.
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, factor=0.1, patience=9, threshold=1e-4,
      threshold_mode='abs', min_lr=1e-6)
  history = {'loss': [], 'val_loss': []}
  best_val_loss = float('inf')
  best_weights = None
  epochs_without_improvement = 0

  for epoch in range(1, epochs + 1):
    train_loss = run_epoch(model, loss_fn, train, batch_size, optimizer)
    val_loss = run_epoch(model, loss_fn, validation, batch_size)
    if not math.isfinite(train_loss) or not math.isfinite(val_loss):
      raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
    history['loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    print(f'Epoch {epoch:3d}/{epochs} - loss: {train_loss:.6f} - val_loss: {val_loss:.6f}')

    scheduler.step(val_loss)
    if val_loss < best_val_loss:
      best_val_loss = val_loss
      epochs_without_improvement = 0
      if restore_best:
        best_weights = deepcopy(model.state_dict())
    elif early_stopping:
      epochs_without_improvement += 1
      if epochs_without_improvement >= 10:
        print(f'Early stopping at epoch {epoch}.')
        break

  if restore_best:
    model.load_state_dict(best_weights)
  return history


@torch.inference_mode()
def predict(model, features, batch_size, transform=None):
  """Predict in input order, optionally transforming the model logits."""
  model.eval()
  predictions = []
  for batch in zip(*(feature.split(batch_size) for feature in features)):
    logits = model(*batch)
    predictions.append(logits if transform is None else transform(logits))
  return torch.cat(predictions).cpu()
