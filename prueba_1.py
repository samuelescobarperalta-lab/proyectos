import numpy as np

# Definir dos matrices
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# Suma
print("Suma:")
print(A + B)

# Multiplicación de matrices
print("\nMultiplicación:")
print(A @ B)

# Multiplicar por escalar
print("\nEscalar (x3):")
print(A * 3)

# Transpuesta
print("\nTranspuesta:")
print(A.T)

# Inversa
print("\nInversa:")
print(np.linalg.inv(A))