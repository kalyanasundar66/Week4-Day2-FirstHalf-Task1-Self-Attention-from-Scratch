# Self-Attention from Scratch

## 1. Project Overview

This project implements the **Self-Attention mechanism from scratch** using Python and NumPy.

The objective is to understand how self-attention works by creating Query (Q), Key (K), and Value (V) matrices, calculating scaled dot-product attention scores, applying Softmax, and generating the final attention output.

This implementation demonstrates the fundamental concepts behind the attention mechanism used in Transformer architectures without using deep learning frameworks.

## 2. Project Objectives

- Create 4 token vectors, each with 3 features.
- Initialize random Query, Key, and Value weight matrices.
- Calculate Q, K, and V representations.
- Compute scaled dot-product attention scores.
- Apply row-wise Softmax to calculate attention weights.
- Verify that each row of the attention matrix sums to 1.
- Calculate the final attention output.
- Visualize the self-attention data flow using a flowchart.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Matrix operations and numerical calculations |
| Mermaid | Self-attention flow diagram |
| VS Code | Development environment |

## 4. Project Structure

```text
Self-Attention from Scratch/
│
├── main.py
├── requirements.txt
├── README.md
├── self_attention_flow.mmd
└── self_attention_flow.png
```

## 5. Implementation Details

### Step 1: Create Input Token Vectors

Used NumPy with a fixed random seed to generate 4 token vectors of size 3.

```python
np.random.seed(0)
X = np.random.rand(4, 3)
```

Input matrix shape: (4, 3)

### Step 2: Create Weight Matrices

Generated three random weight matrices:

```python
Wq = np.random.rand(3, 3)
Wk = np.random.rand(3, 3)
Wv = np.random.rand(3, 3)
```

Each weight matrix has a shape of (3, 3).

### Step 3: Calculate Query, Key and Value

The input matrix is multiplied by the corresponding weight matrices.

```python
Q = X @ Wq
K = X @ Wk
V = X @ Wv
```

The resulting Q, K, and V matrices each have a shape of (4, 3).

### Step 4: Calculate Scaled Dot-Product Attention Scores

Calculated the similarity scores between Query and Key matrices.

Formula:

Attention Scores = (Q × Kᵀ) / √d

Python implementation:

```python
d = Q.shape[1]
scores = (Q @ K.T) / np.sqrt(d)
```

The resulting attention score matrix has a shape of (4, 4).

### Step 5: Apply Softmax

Applied Softmax independently to each row of the attention score matrix.

```python
attention_weights = softmax(scores)
```

Softmax converts the attention scores into normalized attention weights.

### Step 6: Verify Attention Weights

Calculated the sum of every row.

```python
row_sums = np.sum(attention_weights, axis=1)
```

Expected row sums:

```text
[1. 1. 1. 1.]
```

All four rows sum to 1, confirming that Softmax normalization works correctly.

### Step 7: Calculate Final Attention Output

Multiplied the attention weights by the Value matrix.

```python
output = attention_weights @ V
```

Final output shape: (4, 3).

## 6. Query, Key and Value – Library Analogy

1. **Query (Q):** Represents what a person is searching for in a library.
2. **Key (K):** Represents the book titles and catalogue labels used to identify books.
3. The Query is compared with all Keys to identify the most relevant information.
4. **Value (V):** Represents the actual information or content stored inside each book.
5. Attention weights determine how much information the model takes from each Value.

## 7. Execution Results

The program was successfully executed using Python and NumPy in VS Code.

### 7.1 Input Token Vectors

```text
[[0.5488135  0.71518937 0.60276338]
 [0.54488318 0.4236548  0.64589411]
 [0.43758721 0.891773   0.96366276]
 [0.38344152 0.79172504 0.52889492]]
```

### 7.2 Scaled Attention Scores

```text
[[1.70359035 1.58579299 2.04985758 1.46473859]
 [1.63337609 1.51603629 1.97439815 1.41004329]
 [2.19959383 2.05399799 2.63861413 1.88435019]
 [1.47536437 1.37828665 1.76664181 1.26258536]]
```

### 7.3 Attention Weight Matrix (4 × 4)

```text
[[0.24448753 0.21731914 0.34565167 0.19254166]
 [0.24416949 0.21713576 0.34339612 0.19529862]
 [0.24123678 0.20855089 0.37420330 0.17600903]
 [0.24667263 0.22385183 0.33008148 0.19939406]]
```

### 7.4 Row Sum Verification

```text
[1. 1. 1. 1.]
```

**Result:** All four attention-weight rows sum to 1.

### 7.5 Final Attention Output (4 × 3)

```text
[[0.98230364 0.82933501 1.34929421]
 [0.98154575 0.82854158 1.34815045]
 [0.99261884 0.83601590 1.36354001]
 [0.97653097 0.82609584 1.34149006]]
```

## 8. Self-Attention Data Flow Diagram

The following diagram illustrates the complete self-attention process, from input token vectors to the final attention output.

![Self-Attention Data Flow Diagram](self_attention_flow.png)

The process includes:

1. Input token vectors.
2. Linear projections into Query, Key, and Value.
3. Query-Key dot-product calculation.
4. Scaling by the square root of the feature dimension.
5. Softmax normalization.
6. Attention weight calculation.
7. Weighted combination of Value vectors.
8. Final attention output.

## 9. Installation and Execution

### Prerequisites

- Python 3.10 or above
- VS Code
- NumPy

### Step 1: Clone the repository

```bash
git clone https://github.com/kalyanasundar66/Week4-Day2-FirstHalf-Task1-Self-Attention-from-Scratch.git
```

### Step 2: Navigate to the project folder

```bash
cd Self-Attention-from-Scratch
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment (Windows)

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the program

```bash
python main.py
```

## 10. Expected Output

When the program executes successfully, it displays:

- Input token vectors (4 × 3).
- Query matrix (Q).
- Key matrix (K).
- Value matrix (V).
- Scaled attention score matrix (4 × 4).
- Attention weight matrix (4 × 4).
- Sum of each attention row.
- Final attention output (4 × 3).

## 11. Key Concepts Learned

- Self-Attention
- Query, Key and Value representations
- Matrix multiplication
- Scaled Dot-Product Attention
- Softmax normalization
- Attention weight calculation
- Weighted Value aggregation

## 12. Conclusion

Successfully implemented the Self-Attention mechanism from scratch using Python and NumPy.

The implementation demonstrates how input token vectors are transformed into Query, Key, and Value representations, how attention scores are calculated using scaled dot-product, and how Softmax generates normalized attention weights.

The final attention output was successfully calculated, and all four rows of the attention weight matrix were verified to sum to 1.

This exercise provided practical understanding of the fundamental self-attention mechanism used in Transformer-based models.

---

**Task:** Week 4 – Day 2 – First Half – Task 1

**Project:** Self-Attention from Scratch

**Status:** Completed
