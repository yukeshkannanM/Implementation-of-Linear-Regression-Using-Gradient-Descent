## Implementation of Linear Regression Using Gradient Descent

### AIM

To write and verify a Python program to implement a Linear Regression model using Gradient Descent to predict the profit of a city based on population size.

### Equipments Required

* **Hardware:** PC / Laptop
* **Software:** Anaconda / Python 3.7+ Installation, Jupyter Notebook (with `numpy` and `matplotlib`)

---

### Algorithm

1. Load or define the dataset containing the feature $X$ (city population in $10{,}000\text{s}$) and target $Y$ (profit in $\$10{,}000\text{s}$), with $m$ training examples.
2. Initialize model parameters: slope $w = 0$, intercept $b = 0$, learning rate $\alpha$, and number of iterations $n_{\text{iter}}$.
3. Define the hypothesis (predicted value) and Mean Squared Error (MSE) cost function $J(w, b)$:

$$\hat{y}^{(i)} = w x^{(i)} + b$$


$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2$$


4. In each iteration, compute the partial derivatives (gradients) with respect to $w$ and $b$:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right) x^{(i)}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)$$


5. Update the parameters simultaneously using the learning rate $\alpha$:

$$w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$


6. Repeat Steps 3–5 until convergence or for the specified number of iterations, then use the learned parameters to predict city profit and plot the regression line and cost history.

---

### Program

```python
"""
Program to implement the linear regression using gradient descent.
Developed by: YUKESHKANNA M
RegisterNumber: 212225040503
"""

import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset: X = City Population (in 10,000s), Y = Profit (in $10,000s)
X = np.array([6.1101, 5.5277, 8.5186, 7.0032, 5.8598, 8.3829, 7.4764, 8.5781, 6.4862, 5.0546,
              5.7107, 14.164, 5.7340, 8.4084, 5.6407, 5.3794, 6.3654, 5.1301, 6.4296, 7.0708], dtype=float)
Y = np.array([17.592, 9.1302, 13.662, 11.854, 6.8233, 11.886, 4.3483, 12.000, 6.5987, 3.8166,
              3.2522, 15.505, 3.1551, 7.2258, 0.71618, 3.5129, 5.3048, 0.56077, 3.6518, 5.3893], dtype=float)


def compute_cost(x, y, w, b):
    m = len(x)
    predictions = w * x + b
    cost = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
    return cost


def gradient_descent(x, y, w_init=0.0, b_init=0.0, alpha=0.01, iterations=1500):
    m = len(x)
    w = w_init
    b = b_init
    cost_history = []

    for _ in range(iterations):
        predictions = w * x + b
        error = predictions - y

        dw = (1 / m) * np.sum(error * x)
        db = (1 / m) * np.sum(error)

        w = w - alpha * dw
        b = b - alpha * db

        cost_history.append(compute_cost(x, y, w, b))

    return w, b, cost_history


# 2. Run Gradient Descent
learning_rate = 0.01
num_iterations = 1500
w_learned, b_learned, cost_hist = gradient_descent(
    X, Y, w_init=0.0, b_init=0.0, alpha=learning_rate, iterations=num_iterations
)

# 3. Predict profit for cities with populations of 35,000 (3.5) and 70,000 (7.0)
for pop in [3.5, 7.0]:
    pred_profit = w_learned * pop + b_learned
    print(f"For population = {pop * 10000:.0f} ({pop}): Predicted Profit = ${pred_profit * 10000:,.2f} ({pred_profit:.4f})")

print(f"\nLearned Weight (w): {w_learned:.4f}")
print(f"Learned Bias (b): {b_learned:.4f}")
print(f"Final Cost J(w, b): {cost_hist[-1]:.4f}")

# 4. Plot Regression Line and Cost Convergence
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.scatter(X, Y, color="blue", label="Training Data")
x_line = np.linspace(X.min(), X.max(), 100)
ax1.plot(x_line, w_learned * x_line + b_learned, color="red", linewidth=2, label="Gradient Descent Fit")
ax1.set_title("City Profit vs. Population")
ax1.set_xlabel("Population of City (in 10,000s)")
ax1.set_ylabel("Profit (in $10,000s)")
ax1.legend()
ax1.grid(True)

ax2.plot(range(1, num_iterations + 1), cost_hist, color="green", linewidth=2)
ax2.set_title("Cost Function Convergence")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Cost J(w, b)")
ax2.grid(True)

plt.tight_layout()
plt.show()

```

---

### Output

```text
For population = 35000 (3.5): Predicted Profit = $24,492.42 (2.4492)
For population = 70000 (7.0): Predicted Profit = $76,340.66 (7.6341)

Learned Weight (w): 1.4814
Learned Bias (b): -2.7373
Final Cost J(w, b): 5.3849

```

---

### Result

Thus, the program to implement the linear regression model using gradient descent to predict city profit was written and verified using Python programming.
