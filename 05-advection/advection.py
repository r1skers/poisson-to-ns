import numpy as np

def advection_ring(N, nu, sigma, n_max=2000, threshold=10.0):
    h = 1.0 / N
    x = np.arange(N) * h
    u = np.exp(-(x - 0.5) ** 2 / (2 * sigma ** 2))
    M = round(N/nu) 
    blowup = None
    for n in range(M):
        # u = u - nu * (u - np.roll(u, 1))
        left = np.roll(u, 1)
        right = np.roll(u, -1)
        u =0.375 * left + 0.75 * u - 0.125 * right
        if np.max(np.abs(u)) > threshold:
            blowup = n          # 第 n 步首次超阈值
            break

    peak = np.max(np.abs(u))
    return u, peak, blowup


if __name__ == "__main__":
    sigma = 0.05
    N = 128
    nu = 0.5
    u, peak, blowup = advection_ring(N, nu, sigma)
    if blowup is None:
        print(f"N={N}, nu={nu}, 未炸, peak={peak:.6e}")
    else:
        print(f"N={N}, nu={nu}, 第{blowup}步炸, peak={peak:.3e}")

    '''
    sigma = 0.05
    for N in [64, 128, 256, 512, 1024]:
        for nu in [1.05, 1.0, 0.8, 0.5, 0.2, 0.1]:
            u, peak, blowup = advection_ring(N, nu, sigma)
            if blowup is None:
                print(f"N={N}, nu={nu}, 未炸, peak={peak:.6e}")
            else:
                print(f"N={N}, nu={nu}, 第{blowup}步炸, peak={peak:.3e}")
    '''