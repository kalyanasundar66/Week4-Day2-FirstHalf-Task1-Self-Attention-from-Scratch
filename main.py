
import numpy as np


# Step 1: Define the softmax function
def softmax(x):

    # Subtract maximum value for numerical stability
    x = x - np.max(x, axis=1, keepdims=True)

    exp_values = np.exp(x)

    probabilities = exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )

    return probabilities


# Step 2: Main function
def main():

    # Set random seed
    np.random.seed(0)

    # Step 3: Create 4 token vectors of size 3
    X = np.random.rand(4, 3)

    print("Input Token Vectors:")
    print(X)

    # Step 4: Create Query, Key and Value weight matrices
    Wq = np.random.rand(3, 3)
    Wk = np.random.rand(3, 3)
    Wv = np.random.rand(3, 3)

    # Step 5: Calculate Q, K and V
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    print("\nQuery Matrix (Q):")
    print(Q)

    print("\nKey Matrix (K):")
    print(K)

    print("\nValue Matrix (V):")
    print(V)

    # Step 6: Calculate attention scores
    d = Q.shape[1]

    scores = (Q @ K.T) / np.sqrt(d)

    print("\nScaled Attention Scores:")
    print(scores)

    # Step 7: Apply softmax to get attention weights
    attention_weights = softmax(scores)

    print("\nAttention Weight Matrix (4x4):")
    print(attention_weights)

    # Step 8: Verify each row sums to 1
    row_sums = np.sum(attention_weights, axis=1)

    print("\nSum of Each Attention Row:")
    print(row_sums)

    # Step 9: Calculate final attention output
    output = attention_weights @ V

    print("\nFinal Attention Output:")
    print(output)


# Step 10: Run the program
if __name__ == "__main__":
    main()
