# Linear Algebra for Machine Learning

### ML Zoomcamp Study Notes

## 1. What is linear algebra?

**Linear algebra** is the branch of mathematics that studies vectors,
matrices, and linear transformations.

It is important in machine learning because data and model computations
are often represented as vectors and matrices:

- A row of numerical features can be represented as a vector.
- A dataset can be represented as a matrix.
- Model parameters (weights) can be represented as vectors or
  matrices.
- Predictions often involve dot products and matrix multiplication.
- Dimensionality-reduction methods such as PCA use eigenvectors and
  eigenvalues.

You do not need to become a mathematician before building ML models.
However, understanding these operations helps you reason about what
libraries such as NumPy and scikit-learn are doing.

## 2. Scalars, vectors, and matrices

### Scalar

A **scalar** is a single number.

```python
learning_rate = 0.01
```

### Vector

A **vector** is an ordered collection of numbers. It has one dimension
(one axis).

```python
import numpy as np

u = np.array([2, 4, 5, 6])

print(u)
print(u.shape)  # (4,)
```

The vector has four components. Its shape is `(4,)`, meaning one axis
containing four elements.

### Matrix

A **matrix** is a rectangular arrangement of numbers in rows and
columns.

```python
A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(A.shape)  # (2, 3)
```

This is a matrix with 2 rows and 3 columns.

### Tensor

A **tensor** is a general term for a multidimensional array. Scalars,
vectors, and matrices are special cases of tensors.

| Object    | Dimensions | Example shape |
| --------- | ---------: | ------------: |
| Scalar    |         0D |          `()` |
| Vector    |         1D |        `(3,)` |
| Matrix    |         2D |      `(2, 3)` |
| 3D tensor |         3D |   `(2, 3, 4)` |

## 3. Vector operations

### 3.1 Scalar-vector multiplication

Scalar-vector multiplication means multiplying every component of a
vector by the same scalar.

For scalar $c$ and vector $u$:

$$
cu = (cu_1, cu_2, \ldots, cu_n)
$$

Example:

$$
2[2,4,5] = [4,8,10]
$$

```python
u = np.array([2, 4, 5, 6])

result = 2 * u
print(result)
# [ 4  8 10 12]
```

**Intuition:** A scalar changes the scale of a vector. A positive scalar
greater than 1 increases its magnitude; a scalar between 0 and 1 reduces
it; a negative scalar also reverses its direction.

### 3.2 Vector addition

Two vectors can be added when they have the same shape. Add
corresponding components:

$$
u + v = (u_1+v_1, u_2+v_2, \ldots, u_n+v_n)
$$

```python
u = np.array([2, 4, 5, 6])
v = np.array([1, 0, 0, 2])

print(u + v)
# [3 4 5 8]
```

### 3.3 Vector subtraction

Subtract corresponding components:

$$
u-v=(u_1-v_1, u_2-v_2, \ldots, u_n-v_n)
$$

```python
print(u - v)
# [1 4 5 4]
```

### 3.4 Vector magnitude (length)

The Euclidean magnitude of a vector is its length:

$$
\|u\|_2 = \sqrt{u_1^2 + u_2^2 + \cdots + u_n^2}
$$

```python
u = np.array([3, 4])

print(np.linalg.norm(u))
# 5.0
```

The magnitude is useful when measuring distances, normalizing vectors,
and comparing directions.

### 3.5 Vector normalization

Normalization scales a non-zero vector to have a magnitude of 1:

$$
\hat{u} = \frac{u}{\|u\|_2}
$$

```python
u = np.array([3, 4])
u_normalized = u / np.linalg.norm(u)

print(u_normalized)
print(np.linalg.norm(u_normalized))
# 1.0
```

A zero vector cannot be normalized this way because its magnitude is
zero.

---

## 4. Dot product (vector-vector multiplication)

The **dot product**, also called the scalar product or inner product,
multiplies corresponding components and adds the results.

For two vectors of equal length:

$$
u \cdot v = \sum_{i=1}^{n} u_i v_i
$$

Example:

$$
[1,2,3] \cdot [4,5,6]
= 1(4)+2(5)+3(6)
= 32
$$

```python
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])

print(np.dot(u, v))
# 32

# Equivalent for 1D NumPy arrays:
print(u @ v)
# 32
```

The result is a scalar, not another vector.

### Why is the dot product useful in ML?

A linear model often calculates a weighted sum of input features:

$$
\hat{y} = w \cdot x + b
$$

Here:

- \(x\) is the input feature vector.
- \(w\) is the weight vector learned by the model.
- \(b\) is the bias.
- $\hat{y}$ is the prediction.

```python
features = np.array([2.0, 3.0, 5.0])
weights = np.array([0.5, 1.0, 0.2])
bias = 1.5

prediction = weights @ features + bias
print(prediction)
# 5.5
```

### Geometric interpretation

The dot product is also related to the angle between two vectors:

$$
u \cdot v = \|u\|_2\|v\|_2\cos(\theta)
$$

- Positive dot product: the angle is less than 90°.
- Zero dot product: the vectors are perpendicular (orthogonal).
- Negative dot product: the angle is greater than 90°.

This relationship is useful in similarity calculations, including cosine
similarity.

### Cosine similarity

$$
\text{cosine\_similarity}(u,v) =
\frac{u\cdot v}{\|u\|_2\|v\|_2}
$$

```python
u = np.array([1, 0])
v = np.array([1, 1])

cosine_similarity = np.dot(u, v) / (
    np.linalg.norm(u) * np.linalg.norm(v)
)

print(cosine_similarity)
# 0.707106...
```

---

## 5. Matrix operations

### 5.1 Matrix addition

Matrices can be added when they have the same shape. Add corresponding
elements.

$$
A+B = [a_{ij}+b_{ij}]
$$

```python
A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

print(A + B)
# [[ 6  8]
#  [10 12]]
```

### 5.2 Scalar-matrix multiplication

Multiply every matrix element by the scalar:

```python
print(2 * A)
# [[2 4]
#  [6 8]]
```

### 5.3 Matrix-vector multiplication

A matrix $A$ with shape $(m,n)$ can multiply a vector $x$ with shape
$(n,)$. The result has shape $(m,)$.

$$
A_{m\times n}x_n = y_m
$$

Example:

$$
\begin{bmatrix}
1 & 2 \\
3 & 4
\end{bmatrix}
\begin{bmatrix}
5 \\
6
\end{bmatrix}
=
\begin{bmatrix}
17 \\
39
\end{bmatrix}
$$

```python
A = np.array([
    [1, 2],
    [3, 4]
])

x = np.array([5, 6])

print(A @ x)
# [17 39]
```

Each output element is the dot product of one matrix row with the
vector.

### 5.4 Matrix-matrix multiplication

Matrix multiplication combines rows of the first matrix with columns of
the second matrix.

If $A$ has shape $(m,n)$ and $B$ has shape $(n,p)$, then:

$$
A_{m\times n}B_{n\times p}=C_{m\times p}
$$

The **inner dimensions must match**. The output uses the outer
dimensions.

```python
A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])  # (2, 3)

B = np.array([
    [7, 8],
    [9, 10],
    [11, 12]
])  # (3, 2)

C = A @ B

print(C)
# [[ 58  64]
#  [139 154]]

print(C.shape)
# (2, 2)
```

### Important: `*` versus `@`

In NumPy, these operators do different things:

- `A * B`: element-wise multiplication (matching positions are
  multiplied).
- `A @ B`: matrix multiplication.
- `np.dot(A, B)`: dot product for vectors and matrix multiplication
  for 2D arrays.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(A * B)  # Element-wise
# [[ 5 12]
#  [21 32]]

print(A @ B)  # Matrix multiplication
# [[19 22]
#  [43 50]]
```

### 5.5 Transpose

The transpose switches rows and columns. It is written as $A^T$.

```python
A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(A.T)
# [[1 4]
#  [2 5]
#  [3 6]]
```

A matrix with shape `(2, 3)` becomes `(3, 2)`.

---

## 6. Special matrix types

### 6.1 Square matrix

A square matrix has the same number of rows and columns.

```python
A = np.array([
    [1, 2],
    [3, 4]
])

print(A.shape)  # (2, 2)
```

Square matrices are required for concepts such as determinants,
eigenvalues, and matrix inverses.

### 6.2 Identity matrix

An **identity matrix** is a square matrix with ones on the main diagonal
and zeros everywhere else.

$$
I_3 =
\begin{bmatrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{bmatrix}
$$

It behaves like the number 1 in matrix multiplication:

$$
AI = IA = A
$$

```python
I = np.eye(3)

print(I)
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]

A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(A @ np.eye(3))
# A is unchanged
```

The identity matrix must have a compatible size for the multiplication.

### 6.3 Diagonal matrix

A diagonal matrix has non-zero values only on its main diagonal.

```python
D = np.diag([2, 3, 4])

print(D)
# [[2 0 0]
#  [0 3 0]
#  [0 0 4]]
```

### 6.4 Zero matrix

A zero matrix contains only zeros.

```python
Z = np.zeros((2, 3))
print(Z)
```

### 6.5 Symmetric matrix

A matrix is symmetric if it equals its transpose:

$$
A=A^T
$$

```python
A = np.array([
    [1, 2],
    [2, 3]
])

print(np.array_equal(A, A.T))
# True
```

---

## 7. Determinant

The **determinant** is a scalar value calculated from a square matrix.
It tells us important things about the matrix, including whether it is
invertible.

For a 2×2 matrix:

$$
A =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}
$$

$$
\det(A)=ad-bc
$$

Example:

$$
\det
\begin{bmatrix}
1 & 2 \\
3 & 4
\end{bmatrix}
= 1(4)-2(3)=-2
$$

```python
A = np.array([
    [1, 2],
    [3, 4]
])

print(np.linalg.det(A))
# -2.0000000000000004 (floating-point approximation)
```

### Key facts

- If the determinant is non-zero, the square matrix is invertible.
- If the determinant is zero, the matrix is singular and has no
  inverse.
- The absolute value of the determinant describes the volume-scaling
  factor of the associated linear transformation.
- A negative determinant indicates an orientation reversal.

For numerical work, avoid relying on exact equality to zero with
floating-point determinant results. Use suitable numerical methods and
tolerances.

---

## 8. Inverse matrix

The inverse of a square matrix $A$, written $A^{-1}$, is a matrix that
satisfies:

$$
AA^{-1}=A^{-1}A=I
$$

It is analogous to the reciprocal of a non-zero number.

A matrix has an inverse only if it is square and non-singular
(equivalently, its determinant is non-zero).

For a 2×2 matrix:

$$
A =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}
$$

$$
A^{-1} = \frac{1}{ad-bc}
\begin{bmatrix}
d & -b \\
-c & a
\end{bmatrix}
$$

This formula is useful for understanding the concept. In practical
numerical computing, use NumPy's linear algebra routines rather than
manually implementing the formula.

```python
A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

A_inv = np.linalg.inv(A)

print(A_inv)
print(A @ A_inv)
# Approximately the identity matrix
```

### Singular matrix example

```python
S = np.array([
    [1, 2],
    [2, 4]
], dtype=float)

print(np.linalg.det(S))
# 0.0 (or very close to zero)

# np.linalg.inv(S) raises a LinAlgError
```

### Practical ML note

Although the inverse appears in some mathematical derivations,
explicitly calculating an inverse is often not the best way to solve a
linear system. Prefer:

```python
A = np.array([
    [3, 1],
    [1, 2]
], dtype=float)

b = np.array([9, 8], dtype=float)

x = np.linalg.solve(A, b)
print(x)
```

This solves $Ax=b$ directly and is generally more numerically
appropriate than computing `np.linalg.inv(A) @ b`.

---

## 9. Eigenvalues and eigenvectors

Eigenvalues and eigenvectors describe special directions of a square
matrix transformation.

An eigenvector $v$ is a **non-zero** vector whose direction does not
change when multiplied by a matrix $A$. Its magnitude may change or its
direction may reverse.

$$
Av=\lambda v
$$

Where:

- \(A\) is a square matrix.
- \(v\) is an eigenvector.
- $\lambda$ is the corresponding eigenvalue.

### Simple example

```python
A = np.array([
    [2, 0],
    [0, 3]
], dtype=float)

eigenvalues, eigenvectors = np.linalg.eig(A)

print(eigenvalues)
# [2. 3.]

print(eigenvectors)
```

For this diagonal matrix:

- The first coordinate direction is scaled by 2.
- The second coordinate direction is scaled by 3.

Each column of `eigenvectors` corresponds to an eigenvalue in
`eigenvalues`.

### Why are they useful in ML?

Eigenvalues and eigenvectors are important in:

- **Principal Component Analysis (PCA):** principal directions are
  related to eigenvectors of the covariance matrix; eigenvalues
  describe variance along those directions.
- **Spectral clustering:** eigenvectors of graph-related matrices help
  reveal structure in data.
- **Linear dynamical systems:** they help describe how repeated
  transformations behave.

For symmetric matrices, `np.linalg.eigh()` is usually preferable to
`np.linalg.eig()` because it is designed for real symmetric (or complex
Hermitian) matrices.

```python
covariance = np.array([
    [2.0, 1.0],
    [1.0, 2.0]
])

values, vectors = np.linalg.eigh(covariance)
```

---

## 10. How the three source articles fit together

The supplied articles form a progression from basic operations to more
advanced matrix concepts.

---

| Source  | Main topics                                                             | What to understand                                        |
| ------- | ----------------------------------------------------------------------- | --------------------------------------------------------- |
| Part 9  | Scalar-vector multiplication, vector addition                           | How to scale and combine vectors                          |
| Part 10 | Dot product, matrix-vector multiplication, matrix-matrix multiplication | How weighted sums and matrix operations work              |
| Part 11 | Identity matrix, inverse, eigenvalues/eigenvectors, determinants        | How to reason about matrix properties and transformations |

### Recommended learning order

1.  Understand scalar, vector, matrix, and shape.
2.  Practice scalar multiplication, addition, and subtraction.
3.  Understand vector magnitude and normalization.
4.  Master the dot product.
5.  Learn matrix multiplication and dimension compatibility.
6.  Understand transpose and special matrices.
7.  Study determinants and matrix inverses.
8.  Learn eigenvalues and eigenvectors, then connect them to PCA.

---

## 11. NumPy linear algebra cheat sheet

| Task                        | NumPy                      |
| --------------------------- | -------------------------- |
| Create an array             | `np.array([...])`          |
| Create a zero matrix        | `np.zeros((rows, cols))`   |
| Create an identity matrix   | `np.eye(n)`                |
| Get shape                   | `A.shape`                  |
| Add arrays                  | `A + B`                    |
| Subtract arrays             | `A - B`                    |
| Scalar multiplication       | `3 * A`                    |
| Element-wise multiplication | `A * B`                    |
| Dot product                 | `np.dot(u, v)`             |
| Matrix multiplication       | `A @ B`                    |
| Transpose                   | `A.T`                      |
| Vector magnitude            | `np.linalg.norm(u)`        |
| Determinant                 | `np.linalg.det(A)`         |
| Matrix inverse              | `np.linalg.inv(A)`         |
| Solve $Ax=b$                | `np.linalg.solve(A, b)`    |
| Eigenvalues/eigenvectors    | `np.linalg.eig(A)`         |
| Symmetric eigenproblem      | `np.linalg.eigh(A)`        |
| Matrix rank                 | `np.linalg.matrix_rank(A)` |

## 12. Common mistakes to avoid

1.  **Confusing `*` and `@`:** NumPy's `*` is element-wise
    multiplication; `@` is matrix multiplication.
2.  **Ignoring shapes:** for `(m, n) @ (n, p)`, the inner dimensions `n`
    must match.
3.  **Adding incompatible arrays:** ordinary vector addition requires
    matching shapes. NumPy broadcasting can allow other shapes, but
    understand the resulting behavior before relying on it.
4.  **Assuming every square matrix has an inverse:** singular matrices
    do not.
5.  **Treating eigenvectors as arbitrary zero vectors:** eigenvectors
    must be non-zero.
6.  **Comparing floating-point results with exact equality:** use
    `np.allclose()` for approximate numerical comparisons.

```python
A = np.eye(3)
B = A @ A

print(np.allclose(A, B))
# True
```

---

## 13. Practice exercises

Try these before checking the solutions.

### Exercise 1: Vector operations

Given:

```python
u = np.array([2, 3, 4])
v = np.array([1, 5, 2])
```

1.  Calculate `u + v`.
2.  Calculate `u - v`.
3.  Multiply `u` by 3.
4.  Calculate the magnitude of `u`.

### Exercise 2: Dot product

Calculate the dot product of:

```python
weights = np.array([0.2, 0.5, 0.3])
features = np.array([10, 4, 6])
```

Then add a bias of `1.0`.

### Exercise 3: Matrix multiplication

Create a matrix with shape `(2, 3)` and another with shape `(3, 2)`.
Multiply them using `@`. What is the shape of the result?

### Exercise 4: Identity matrix

Create a 4×4 identity matrix. Multiply a compatible matrix by it.
Confirm that the original matrix is unchanged using `np.allclose()`.

### Exercise 5: Determinant and inverse

For the matrix below, calculate its determinant and inverse:

```python
A = np.array([
    [4, 7],
    [2, 6]
], dtype=float)
```

Check whether `A @ np.linalg.inv(A)` is approximately the identity
matrix.

### Exercise 6: Eigenvalues

Use `np.linalg.eig()` on:

```python
A = np.array([
    [2, 0],
    [0, 5]
], dtype=float)
```

Inspect the eigenvalues and eigenvectors. Verify the relationship
$Av=\lambda v$ for one eigenpair.

---

## 14. Exercise solutions

```python
# Exercise 1
u = np.array([2, 3, 4])
v = np.array([1, 5, 2])

print(u + v)                 # [3 8 6]
print(u - v)                 # [ 1 -2  2]
print(3 * u)                 # [ 6  9 12]
print(np.linalg.norm(u))     # 5.385...

# Exercise 2
weights = np.array([0.2, 0.5, 0.3])
features = np.array([10, 4, 6])
bias = 1.0

prediction = weights @ features + bias
print(prediction)            # 6.8

# Exercise 3
A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 2], [3, 4], [5, 6]])

C = A @ B
print(C)
print(C.shape)               # (2, 2)

# Exercise 4
I = np.eye(4)
A = np.arange(16).reshape(4, 4)

print(np.allclose(A @ I, A)) # True

# Exercise 5
A = np.array([[4, 7], [2, 6]], dtype=float)

print(np.linalg.det(A))      # 10.0
A_inv = np.linalg.inv(A)
print(A_inv)
print(np.allclose(A @ A_inv, np.eye(2)))  # True

# Exercise 6
A = np.array([[2, 0], [0, 5]], dtype=float)
values, vectors = np.linalg.eig(A)

print(values)
print(vectors)

# Verify A @ v = lambda * v for the first eigenpair
v = vectors[:, 0]
lam = values[0]

print(np.allclose(A @ v, lam * v))       # True
```

---

## 15. Final takeaway

Linear algebra is the mathematical language behind many machine learning
computations:

- **Vectors** represent individual observations, features, and model
  parameters.
- **Matrices** represent datasets and groups of transformations or
  weights.
- **Dot products** calculate weighted sums.
- **Matrix multiplication** combines linear transformations and
  supports efficient batch computations.
- **Identity matrices** leave compatible matrices unchanged under
  multiplication.
- **Determinants and inverses** describe important properties of
  square matrices.
- **Eigenvalues and eigenvectors** reveal special directions and
  scaling behavior of transformations.

The most important practical skill is to understand the shapes of your
arrays and what each operation computes. Practice these concepts with
NumPy until the operations become familiar.
