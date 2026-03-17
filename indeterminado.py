#matriz indeterinada
import numpy as np

# Definir el sistema Ax = b
A = np.array([
    [1, 2, 1],
    [2, 1, 3]
], dtype=float)

b = np.array([5, 8], dtype=float)

# 1. Forma de la matriz
print(f"Matriz A: {A.shape[0]} ecuaciones, {A.shape[1]} variables")
print(f"Sistema subdeterminado: {A.shape[1] > A.shape[0]}\n")

# 2. Solución de mínima norma (la más pequeña de todas las infinitas)
x_min, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
print(f"Solución mínima norma: x={x_min[0]:.3f}, y={x_min[1]:.3f}, z={x_min[2]:.3f}")

# 3. Verificar que cumple las ecuaciones
print(f"Verificación Ax = {A @ x_min}")
print(f"Debe ser igual a b = {b}\n")

# 4. Demostrar infinitas soluciones
# El espacio nulo de A nos da la dirección de variación libre
_, _, Vt = np.linalg.svd(A)
null_vector = Vt[-1]  # último vector = espacio nulo

print("Espacio nulo (dirección libre):", np.round(null_vector, 3))
print()

# 5. Generar otras soluciones válidas sumando el espacio nulo
print("Otras soluciones igualmente válidas:")
for t in [-2, -1, 0, 1, 2]:
    x_t = x_min + t * null_vector
    residual = np.round(A @ x_t - b, 6)
    print(f"  t={t:+d}: x={x_t[0]:+.3f}, y={x_t[1]:+.3f}, z={x_t[2]:+.3f}  → Ax-b={residual}")

# 6. Conexión con IA — regularización L2 hace lo mismo que lstsq
print("\n— Conexión con IA —")
print("lstsq elige la solución de MÍNIMA NORMA.")
print("Ridge Regression hace exactamente esto: de infinitas")
print("soluciones, elige la que tenga pesos más pequeños.")