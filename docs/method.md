# Method

## Network
1024 inputs, hidden layers of 64 and 32 units with ReLU, and 3 outputs. Weights use Kaiming initialisation.

## Training
| Setting | Value |
| --- | --- |
| Optimiser | Adam, learning rate 0.001, weight decay 0.0001 |
| Schedule | 20 epoch warm up, then cosine decay |
| Epochs | 800 |
| Batch size | 256 |
| Ensemble | 5 models with different seeds |
| Label smoothing | 0.05 |
| Gradient clipping | norm 1.0 |

## Regularisation
* Gaussian noise and random replacement of 1% of pixels.
* Mixup with alpha 0.2.
* Sphere images are sampled and weighted twice as heavily.

## Evaluation
Predictions are averaged over the ensemble with 10 augmented passes per model. A noise check replaces 0% to 100% of test pixels with random values.
