# Logistic Regression and Bad Initialization Value

A PyTorch lab showing how a **poor choice of starting weights**, combined with the
**Mean Squared Error (MSE)** loss, can stop a logistic regression model from learning.

## Objective

- Build a 1D logistic regression model in PyTorch
- Initialize its parameters with deliberately bad values
- Train with MSE loss and watch the training stall
- Visualize the loss surface to see why the model gets stuck

## Requirements

	pip install numpy matplotlib torch

## Libraries Used

| Library                                      | Purpose                                  |
| -------------------------------------------- | ---------------------------------------- |
| `numpy`                                      | Numerical arrays                         |
| `matplotlib` / `mpl_toolkits.mplot3d`        | 2D and 3D plots of data and loss surface |
| `torch`                                      | Tensors and automatic differentiation    |
| `torch.utils.data` (`Dataset`, `DataLoader`) | Custom dataset and mini-batch loading    |
| `torch.nn`                                   | `nn.Linear`, `nn.Sigmoid`, `nn.MSELoss`  |

## Lab Steps

1. **Create the data.** Generate 1D inputs `x` between -1 and 1. Label `y = 1` when `x`
   is above a threshold and `y = 0` otherwise.
2. **Build the model.** Use a single linear layer followed by a sigmoid:
   `ŷ = σ(wx + b)`.
3. **Set a bad initialization.** Manually set the weight and bias to large negative
   values (for example `w = -5`, `b = -10`), so the sigmoid starts out saturated near 0.
4. **Define the loss and optimizer.** Use `nn.MSELoss()` and `torch.optim.SGD`.
5. **Train.** Loop over epochs and mini-batches from the `DataLoader`, updating
   parameters and recording the loss.
6. **Visualize.** Plot the loss surface, the parameter path, and the model's final
   predictions against the data.

## Key Takeaway

With a bad initialization, the sigmoid output sits in its **flat (saturated) region**,
where its gradient is close to zero. MSE does not make up for this, so the parameter
updates are tiny and the model **barely improves**, even after many epochs.

**Fix:** Use **Binary Cross-Entropy loss (`nn.BCELoss`)** for logistic regression.
Its gradient does not vanish when predictions are badly wrong, so training recovers
even from a poor starting point. Sensible (small or random) initial weights also help.

## Expected Results

- The loss decreases very slowly or plateaus
- Accuracy stays low
- On the loss-surface plot, the parameter path starts on a flat plateau and moves very
  little

## Author
Capt L K Tauhidur Rahman

Completed as part of a Deep Learning with PyTorch course lab.
