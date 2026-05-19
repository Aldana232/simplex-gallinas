from scipy.optimize import linprog

def resolver_simplex():

    # COSTOS
    c = [2.5, 1.8, 6.5, 2.2, 8, 1.5, 0.8, 3.5]

    # RESTRICCIONES (Se usan valores negativos para representar >=)
    A = [
        [-8.5, -16, -44, -10, -60, -3, 0, 0],
        [-0.02, -0.13, -0.30, -0.03, -5, -0.9, -38, -30],
        [-0.28, -1.17, -0.65, -0.30, -3, -0.10, 0, -10],
    ]

    b = [-18, -3, -0.5]

    # RESTRICCIÓN TOTAL (Suma de componentes = 100%)
    A_eq = [[1, 1, 1, 1, 1, 1, 1, 1]]
    b_eq = [100]

    # LÍMITES (No negatividad)
    x_bounds = [(0, None)] * 8

    resultado = linprog(
        c,
        A_ub=A,
        b_ub=b,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=x_bounds,
        method='highs'
    )

    return resultado