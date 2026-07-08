### 1. Define the Input and Kernel

**Input `I`** has 3 channels (R, G, B). Each is a 3×3 matrix:

- **Channel 1 (Red) – `I₁`** 

[ 1 2 3 ]
[ 4 5 6 ]
[ 7 8 9 ]


- **Channel 2 (Green) – `I₂`**

[ 9 8 7 ]
[ 6 5 4 ]
[ 3 2 1 ]


- **Channel 3 (Blue) – `I₃`**

[ 2 4 6 ]
[ 8 10 12 ]
[14 16 18 ]


**Kernel `K`** also has 3 channels (matching `Cin`), each of size 2×2:

- **Kernel Channel 1 – `K₁`**
[ 0 1 ]
[ -1 2 ]

- **Kernel Channel 2 – `K₂`**
[ 1 0 ]
[ 0 -1 ]

- **Kernel Channel 3 – `K₃`**
[ 0.5 0 ]
[ 0 0.5 ]




**Learnable bias** `b = 0.5`  
**Activation** `σ` = ReLU (which is `max(0, x)`).

---

### 2. Apply the Multi‑Channel Convolution Formula

We want to compute the output at position `(i=0, j=0)`. Using the formula you provided:

$$
(I*K)(0,0) = \sum_{c=1}^{C_{in}} \sum_{m=0}^{H_k-1} \sum_{n=0}^{W_k-1} I_c(0+m, 0+n) \cdot K_c(m, n)
$$

Since `Hk=2` and `Wk=2`, `m` goes from `0` to `1`, and `n` goes from `0` to `1`.  
We expand this step‑by‑step for each channel.

---

#### **Channel 1** (`c=1`)
$$
\sum_{m=0}^{1} \sum_{n=0}^{1} I_1(m,n) \cdot K_1(m,n)
$$
This is:
- `m=0, n=0`: `I₁(0,0) * K₁(0,0) = 1 * 0 = 0`
- `m=0, n=1`: `I₁(0,1) * K₁(0,1) = 2 * 1 = 2`
- `m=1, n=0`: `I₁(1,0) * K₁(1,0) = 4 * (-1) = -4`
- `m=1, n=1`: `I₁(1,1) * K₁(1,1) = 5 * 2 = 10`

**Sum for Channel 1:** `0 + 2 - 4 + 10 = 8`

---

#### **Channel 2** (`c=2`)
$$
\sum_{m=0}^{1} \sum_{n=0}^{1} I_2(m,n) \cdot K_2(m,n)
$$
- `m=0, n=0`: `I₂(0,0) * K₂(0,0) = 9 * 1 = 9`
- `m=0, n=1`: `I₂(0,1) * K₂(0,1) = 8 * 0 = 0`
- `m=1, n=0`: `I₂(1,0) * K₂(1,0) = 6 * 0 = 0`
- `m=1, n=1`: `I₂(1,1) * K₂(1,1) = 5 * (-1) = -5`

**Sum for Channel 2:** `9 + 0 + 0 - 5 = 4`

---

#### **Channel 3** (`c=3`)
$$
\sum_{m=0}^{1} \sum_{n=0}^{1} I_3(m,n) \cdot K_3(m,n)
$$
- `m=0, n=0`: `I₃(0,0) * K₃(0,0) = 2 * 0.5 = 1`
- `m=0, n=1`: `I₃(0,1) * K₃(0,1) = 4 * 0 = 0`
- `m=1, n=0`: `I₃(1,0) * K₃(1,0) = 8 * 0 = 0`
- `m=1, n=1`: `I₃(1,1) * K₃(1,1) = 10 * 0.5 = 5`

**Sum for Channel 3:** `1 + 0 + 0 + 5 = 6`

---

### 3. Sum Across All Channels

$$
(I*K)(0,0) = 8 + 4 + 6 = 18
$$

---

### 4. Add the Bias and Apply Activation

Using the final formula:

$$
O(0,0) = \sigma\big((I*K)(0,0) + b\big)
$$

Plug in the values:

$$
O(0,0) = \text{ReLU}(18 + 0.5) = \text{ReLU}(18.5) = 18.5
$$

*(Since 18.5 > 0, ReLU leaves it unchanged.)*

---

### 5. Parameter Math for This Layer

Following the parameter formula you gave:

- **Kernel size:** `Hk = 2`, `Wk = 2`
- **Input channels:** `Cin = 3`
- **Number of filters:** We are using `1` filter here (`Cout = 1`).

**Total weights** = `Hk * Wk * Cin * Cout = 2 * 2 * 3 * 1 = 12`  
**Total biases** = `Cout = 1`  

**Total learnable parameters for this convolutional layer** = `12 + 1 = 13`

---

### 6. Bonus: Why This Beats a Dense Layer

If we flattened this tiny 3×3×3 image (27 pixels) and connected it to just **1 neuron** in a Dense layer, we would have `27 + 1 = 28` parameters—more than double the **13** parameters of this Conv2D layer, and we haven't even slid the filter yet! For a real 32×32 RGB image, the difference is massive (as your notes showed: **110x fewer parameters**). This is the magic of weight sharing and local connectivity.
