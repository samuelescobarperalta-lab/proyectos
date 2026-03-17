import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import linalg
import sympy as sp
from sklearn.linear_model import LinearRegression

# ── NUMPY: operaciones básicas ──────────────────────────
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("=== NUMPY ===")
print("Suma:\n", A + B)
print("Multiplicación:\n", A @ B)
print("Transpuesta:\n", A.T)
print("Inversa:\n", np.linalg.inv(A))

# ── SYMPY: resultados exactos, no decimales ──────────────
print("\n=== SYMPY ===")
M = sp.Matrix([[1, 2], [3, 4]])
print("Inversa exacta:\n", M.inv())
print("Determinante:", M.det())

# ── SCIPY: sistema de ecuaciones ────────────────────────
# Resolver Ax = b
print("\n=== SCIPY ===")
b = np.array([1, 2])
x = linalg.solve(A, b)
print("Solución de Ax = b:", x)

# ── PANDAS: organizar datos ──────────────────────────────
print("\n=== PANDAS ===")
df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 5, 4, 5]})
print(df)

# ── SCIKIT-LEARN: modelo de IA simple ───────────────────
print("\n=== SCIKIT-LEARN ===")
modelo = LinearRegression()
modelo.fit(df[["x"]], df["y"])
print("Pendiente:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

# ── MATPLOTLIB y SEABORN: graficar ──────────────────────
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x="x", y="y")
plt.title("Datos")

plt.subplot(1, 2, 2)
sns.heatmap(A, annot=True, cmap="Blues")
plt.title("Matriz A")

plt.tight_layout()
plt.savefig("grafica.png")
print("\nGráfica guardada como grafica.png")