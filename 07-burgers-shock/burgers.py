# 核心推进与插值由用户编写；Codex 按用户请求修正时间步设置并整理 main 的输出、作图。
import numpy as np
import matplotlib.pyplot as plt

def burgers(N):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    u = np.where(x < 0.25, 2.0, 1.0)
    dt = 0.5 * h / 2.0
    lam = dt / h
    for n in range(round(0.4 / dt)):
        um, uj = u[:-1], u[1:]                     # u_{j-1}, u_j，j = 1..N
        # new = uj - lam * (uj * uj - um * um) / 2   # 写法 A
        new = uj - lam * uj * (uj - um)          # 写法 B
        u = np.concatenate([[2.0], new])           # 左端保持 2
        for j in range(len(u) - 1):
            if u[j] >= 1.5 and u[j + 1] < 1.5:
                # 找到了，激波位置用 x[j] 和 x[j + 1] 来插值
                break
    shock_x = x[j] + (x[j + 1] - x[j]) * (1.5 - u[j]) / (u[j + 1] - u[j])
    print(f"Shock position: {shock_x:.4f}")  
    return x, u

def burgers_extention(N, epsilon):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    u = np.where(x < 0.25, 2.0, 1.0)
    dt0 = 0.45 / (2 / h + 2 * epsilon / h ** 2)
    steps = int(np.ceil(0.4 / dt0))
    dt = 0.4 / steps
    lam = dt / h
    for n in range(steps):
        um, uj , up = u[:-1], u[1:], np.append(u[2:], u[-1])                     # u_{j-1}, u_j，j = 1..N
        # new = uj - lam * (uj * uj - um * um) / 2   # 写法 A
        # new = uj - lam * uj * (uj - um)          # 写法 B
        # new_A_extend = uj + (epsilon * dt / (h ** 2))*(up + um - 2 * uj) - (((uj ** 2)-(um ** 2)) * dt)/(2*h)
        new_B_extend = uj + (epsilon * dt / (h ** 2))*(up + um - 2 * uj) - (uj * (uj - um) * dt)/h
        u = np.concatenate([[2.0], new_B_extend])           # 左端保持 2
        for j in range(len(u) - 1):
            if u[j] >= 1.5 and u[j + 1] < 1.5:
                    # 找到了，激波位置用 x[j] 和 x[j + 1] 来插值
                break
    shock_x = x[j] + (x[j + 1] - x[j]) * (1.5 - u[j]) / (u[j + 1] - u[j])
    print(f"Shock position: {shock_x:.4f}")  
    return x, u

if __name__ == "__main__":
    epsilon = 0.01
    form = "B"  # 标签须与 burgers_extention 中启用的更新式一致。
    print(f"Viscous Burgers: form={form}, epsilon={epsilon}, t=0.4")
    plt.figure()
    for N in [100, 200, 400, 800]:
        print(f"N={N:4d}, form={form}, ", end="")
        x, u = burgers_extention(N, epsilon)
        plt.plot(x, u, label=f"{form}, N={N}")
    plt.xlabel('x')
    plt.ylabel('u')
    plt.title(f'Viscous Burgers: form {form}, epsilon={epsilon}, t=0.4')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
