# 3D Shape Classification

A fully connected network in PyTorch that classifies 32 x 32 greyscale images of spheres, cubes and tetrahedra.

## Files
| File | Purpose |
| --- | --- |
| `train.py` | Trains the ensemble, checks noise robustness and saves outputs |
| `predict.py` | Classifies images with the saved ensemble |
| `docs/method.md` | Network and training settings |

## Setup
```bash
pip install -r requirements.txt
```
Beside `train.py`, add:
* a `Training files` folder of text files with `sphere`, `cube` or `tetrahedron` in each name (one image per line, 1024 values from 0 to 255)
* `simple_test_set_fixed.txt` (values from 0 to 1, lines cycling sphere, cube, tetrahedron)

The data is not included.

## Usage
```bash
python train.py
python predict.py simple_test_set_fixed.txt
```

## Status
This is an earlier version (v4) of the training script. It has not been trained end to end in this form, and no trained weights or final results are included. The saved predictions are an ensemble average, so they will not match a single pass of the saved weights. The score function subtracts a network size penalty.

## Licence
MIT. See `LICENSE`.
