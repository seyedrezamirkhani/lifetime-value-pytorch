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
# Lint as: python3
"""Zero-inflated lognormal loss and mean for lifetime value prediction."""
import math

import torch
from torch.nn import functional as F

__all__ = ['zero_inflated_lognormal_loss', 'zero_inflated_lognormal_pred']

# TensorFlow's default Keras epsilon determines the likelihood scale floor.
_MIN_SCALE = math.sqrt(1e-7)


def zero_inflated_lognormal_pred(logits):
  """Returns expected spend as a float32 tensor of shape (..., 1).

  The last axis of logits contains the positive-spend logit, lognormal
  location, and unconstrained scale. The mean uses the softplus scale.
  """
  logits = torch.as_tensor(logits, dtype=torch.float32)
  positive_logit, loc, raw_scale = logits.unbind(dim=-1)
  scale = F.softplus(raw_scale)
  mean = positive_logit.sigmoid() * (loc + 0.5 * scale.square()).exp()
  return mean.unsqueeze(-1)


def zero_inflated_lognormal_loss(labels, logits):
  """Returns the per-example negative log likelihood as a float32 tensor.

  Labels have shape (..., 1) and logits have shape (..., 3) with matching
  leading dimensions. The lognormal term applies only to positive labels.
  Average the returned losses before calling backward for a batch.
  """
  logits = torch.as_tensor(logits, dtype=torch.float32)
  labels = torch.as_tensor(labels, dtype=torch.float32, device=logits.device)
  if (labels.ndim == 0 or labels.ndim != logits.ndim
      or labels.shape[-1] != 1 or logits.shape[-1] != 3
      or labels.shape[:-1] != logits.shape[:-1]):
    raise ValueError(
        'Expected labels of shape (..., 1) and logits of shape (..., 3) '
        f'with matching leading dimensions. Got {labels.shape} and {logits.shape}.')

  labels = labels.squeeze(-1)
  positive = labels > 0
  positive_logit, loc, raw_scale = logits.unbind(dim=-1)
  classification_loss = F.softplus(
      torch.where(positive, -positive_logit, positive_logit))

  # Mask unused regression inputs before computing the log likelihood.
  loc = torch.where(positive, loc, 0.0)
  scale = F.softplus(torch.where(positive, raw_scale, 0.0)).clamp_min(_MIN_SCALE)
  log_labels = torch.where(positive, labels, 1.0).log()
  standardized = (log_labels - loc) / scale
  regression_loss = (0.5 * standardized.square() + scale.log()
                     + 0.5 * math.log(2.0 * math.pi) + log_labels)
  return classification_loss + torch.where(positive, regression_loss, 0.0)
