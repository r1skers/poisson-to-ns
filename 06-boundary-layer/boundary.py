import numpy as np

def make_grid(N): #total grid points = N+1
    h = 1.0 / N
    x = np.arange(N + 1) * h
    return x, h

def central(epsilon, N):
    h = 1.0 / N
    u = np.zeros(N + 1)
    u[0] = 0.0
    u[N] = 1.0

    A = np.zeros((N + 1, N + 1))
    for j in range(1, N): 
        A[j, j - 1] = -epsilon - h / 2
        A[j, j] = 2.0 * epsilon
        A[j , j + 1] = -epsilon + h / 2
        j += 1
    A[N, N] = 1.0
    A[0, 0] = 1.0
    b = np.zeros(N + 1)
    b[N] = 1.0
    u = np.linalg.solve(A, b)
    return u

def central_repair(epsilon, N):
    h = 1.0 / N
    u = np.zeros(N + 1)
    u[0] = 0.0
    u[N] = 1.0

    A = np.zeros((N + 1, N + 1))
    for j in range(1, N): 
        A[j, j - 1] = -np.exp(h / epsilon)
        A[j, j] = np.exp(h / epsilon) + 1
        A[j , j + 1] = -1
        j += 1
    A[N, N] = 1.0
    A[0, 0] = 1.0
    b = np.zeros(N + 1)
    b[N] = 1.0
    u = np.linalg.solve(A, b)
    return u

def upwind(epsilon, N):
    h = 1.0 / N
    u = np.zeros(N + 1)
    u[0] = 0.0
    u[N] = 1.0

    A = np.zeros((N + 1, N + 1))
    for j in range(1, N): 
        A[j, j - 1] = -epsilon / (h ** 2) - 1 / h
        A[j, j] = 2 * epsilon / (h ** 2) + 1 / h
        A[j, j + 1] = - epsilon / (h ** 2)
        j += 1
    A[N, N] = 1.0
    A[0, 0] = 1.0
    b = np.zeros(N + 1)
    b[N] = 1.0
    u = np.linalg.solve(A, b)
    return u

def real_solution(x, epsilon):
    return (np.exp((x - 1) / epsilon) - np.exp(-1 / epsilon)) / (1 - np.exp(-1 / epsilon))


def solve(epsilon, N):
    x, h = make_grid(N)
    u_central = central(epsilon, N)
    u_central_repair = central_repair(epsilon, N)
    u_upwind = upwind(epsilon, N)
    u_real = real_solution(x, epsilon)
    max_error_central = np.max(np.abs(u_central - u_real))
    max_error_upwind = np.max(np.abs(u_upwind - u_real))
    min_central = np.min(u_central)
    min_upwind = np.min(u_upwind)
    min_central_repair = np.min(u_central_repair)

    return x, u_central, u_upwind, u_real, u_central_repair, min_central_repair, max_error_central, max_error_upwind, min_central, min_upwind



if __name__ == "__main__":
    epsilon = 0.01
    N = 20
    '''
    for N in [10, 20, 40, 50, 80, 160, 320, 500, 640]:
        x, u_central, u_upwind, u_real, max_error_central, max_error_upwind, min_central, min_upwind = solve(epsilon, N)
        print(f"N={N}, max_error_central={max_error_central:.3e}, max_error_upwind={max_error_upwind:.3e}, min_central={min_central:.3e}, min_upwind={min_upwind:.3e}")   
    '''
    x, u_central, u_upwind, u_real, u_central_repair, min_central_repair, max_error_central, max_error_upwind, min_central, min_upwind = solve(epsilon, N)
    max_error_central_repair = np.max(np.abs(u_central_repair - u_real))
    print("N=", N)
    print(
        f"N={N}, max_error_central={max_error_central:.3e}, max_error_upwind={max_error_upwind:.3e}, "
        f"max_error_central_repair={max_error_central_repair:.3e}, "
        f"min_central={min_central:.3e}, min_upwind={min_upwind:.3e}, "
        f"min_central_repair={min_central_repair:.3e}"
    )
    #print("u_central=", u_central)
    #print("u_upwind=", u_upwind)
    #print("u_real=", u_real)
