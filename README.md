# Gradient Checking in Deep Neural Networks

## 📌 Project Overview

This project implements **Gradient Checking** to verify the correctness of Backpropagation in a Deep Neural Network.

Gradient Checking is a numerical technique used to validate whether the gradients computed using backpropagation are correct by comparing them with gradients computed using the definition of a derivative.

This project includes:

* 1D Gradient Checking (Simple Linear Model)
* Multi-dimensional Gradient Checking (3-Layer Neural Network)
* Forward Propagation
* Backward Propagation
* Numerical Gradient Approximation

---

# 🧠 Mathematical Background

## 1️⃣ Derivative Definition

For a function ( J(\theta) ), the derivative is defined as:

[
\frac{dJ}{d\theta} = \lim_{\epsilon \to 0}
\frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}
]

In practice, we approximate it using a very small value:

[
\text{grad}_{approx} =
\frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}
]

where:

* ( \epsilon \approx 10^{-7} )

---

## 2️⃣ Backpropagation Gradient

Backpropagation computes:

[
\text{grad} = \frac{\partial J}{\partial \theta}
]

Gradient Checking verifies:

[
\text{grad} \approx \text{grad}_{approx}
]

---

## 3️⃣ Difference Formula

To compare both gradients:

[
\text{difference} =
\frac{||\text{grad} - \text{grad}*{approx}||}
{||\text{grad}|| + ||\text{grad}*{approx}||}
]

If:

[
\text{difference} < 2 \times 10^{-7}
]

Backpropagation is considered correct.

---

# 🧩 1D Gradient Checking

## Model

[
J(\theta) = \theta x
]

### Forward Propagation

[
J = \theta x
]

### Backward Propagation

[
\frac{dJ}{d\theta} = x
]

### Numerical Approximation

[
\frac{(\theta + \epsilon)x - (\theta - \epsilon)x}{2\epsilon}
]

[
= \frac{2\epsilon x}{2\epsilon} = x
]

Analytical and numerical gradients match ✔

---

# 🏗 Neural Network Architecture

This project implements a 3-layer neural network:

Input (4 features)
→ Linear (W1, b1)
→ ReLU
→ Linear (W2, b2)
→ ReLU
→ Linear (W3, b3)
→ Sigmoid
→ Binary Cross-Entropy Cost

---

## Forward Propagation Equations

### Layer 1

[
Z_1 = W_1X + b_1
]

[
A_1 = ReLU(Z_1)
]

### Layer 2

[
Z_2 = W_2A_1 + b_2
]

[
A_2 = ReLU(Z_2)
]

### Output Layer

[
Z_3 = W_3A_2 + b_3
]

[
A_3 = \sigma(Z_3)
]

where sigmoid is:

[
\sigma(z) = \frac{1}{1 + e^{-z}}
]

---

## Cost Function (Binary Cross-Entropy)

[
J = -\frac{1}{m} \sum_{i=1}^{m}
\left[
y^{(i)}\log(a_3^{(i)}) +
(1 - y^{(i)})\log(1 - a_3^{(i)})
\right]
]

---

# 🔁 Multi-Dimensional Gradient Checking Algorithm

Let total number of parameters = n.

### Step 1: Convert Parameters to Vector

[
\theta = [W_1, b_1, W_2, b_2, W_3, b_3]
]

---

### Step 2: For each parameter i

For ( i = 1 ) to ( n ):

1. Create copy of parameters
2. Add epsilon to parameter i:

[
\theta_i^+ = \theta_i + \epsilon
]

3. Compute:

[
J^+ = J(\theta_i^+)
]

4. Subtract epsilon:

[
\theta_i^- = \theta_i - \epsilon
]

5. Compute:

[
J^- = J(\theta_i^-)
]

6. Approximate gradient:

[
\text{grad}_{approx}[i] =
\frac{J^+ - J^-}{2\epsilon}
]

---

### Step 3: Compare with Backprop Gradient

Compute difference:

[
\text{difference} =
\frac{||grad - grad_{approx}||}
{||grad|| + ||grad_{approx}||}
]

---

# ⚠ Important Notes

* Gradient checking is computationally expensive.
* Requires 2 forward passes per parameter.
* Should be used only for debugging.
* Not used during training.

---

# 🛠 Technologies Used

* Python
* NumPy
* ReLU & Sigmoid activation functions
* Vectorized parameter handling

---

# 📊 Result

Observed difference:

[
\text{difference} \approx 2.9 \times 10^{-10}
]

Since this is much smaller than threshold:

✔ Backpropagation implementation is correct.

---

# 🎯 Learning Outcomes

After completing this project:

* Understood mathematical foundation of derivatives
* Implemented forward and backward propagation
* Learned debugging of neural networks
* Understood vectorized gradient checking

---

# 👩‍💻 Author

Soumya Sharma
Deep Learning Practice Project

---

If you found this helpful, consider ⭐ starring the repository!
