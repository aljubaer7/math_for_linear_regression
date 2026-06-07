# Linear Regression - Forward and Backward Propagation

Implementation of linear regression using gradient descent with forward and backward propagation, built from scratch using NumPy's mathematical operations.

## Overview

This project demonstrates the mathematical foundations (Linear Algebra) of linear regression in the context of house price prediction. It shows how to:

- Implement forward propagation to make predictions
- Compute cost using mean squared error
- Perform backward propagation to calculate gradients
- Update parameters using gradient descent

## Dataset

The project uses the [Ames Housing Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) with two features:

- `GrLivArea`: Above grade (ground) living area in square feet
- `YearBuilt`: Original construction date
- Target: `SalePrice` - sale price of the house

## Mathematical Background

### Model Hypothesis
```
ŷ = w₁x₁ + w₂x₂ + b = Wx + b
```

### Cost Function (Mean Squared Error)
```
L(w, b) = (1/2m) * Σ(ŷ⁽ⁱ⁾ - y⁽ⁱ⁾)²
```

### Gradient Descent Updates
```
∂L/∂w = (1/m) * Σ(ŷ⁽ⁱ⁾ - y⁽ⁱ⁾)x⁽ⁱ⁾
∂L/∂b = (1/m) * Σ(ŷ⁽ⁱ⁾ - y⁽ⁱ⁾)

w := w - α * ∂L/∂w
b := b - α * ∂L/∂b
```

## Usage

Run the notebook cells in order to:

1. Load and prepare the dataset
2. Initialize parameters (weights and bias)
3. Perform forward propagation
4. Compute the cost
5. Perform backward propagation (calculate gradients)
6. Update parameters
7. Iterate until convergence

## Example Predictions

```python
# Single prediction
x = [[1042],    # GrLivArea
     [1965]]    # YearBuilt
# Predicted price: $157,816.75

# Multiple predictions
x = [[1042, 1262],  # GrLivArea
     [1965, 1976]]  # YearBuilt
# Predicted prices: [$157,816.75, $170,603.23]
```

## Notes

- The implementation uses zero-initialized parameters
- Learning rate requires tuning based on feature scaling
- Feature normalization would allow using higher learning rates
- This is a simplified implementation for educational purposes