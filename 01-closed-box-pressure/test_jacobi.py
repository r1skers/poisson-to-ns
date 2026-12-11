# 2026-10-28 Claude 改动（胶水代码，按用户的选择）：test_case_a 改为调用 solve_case(16, "A")，
# 并按 4 个返回值解包；判据（K 与 1104 相差不超过 3、残差 < 1e-8）没改。
import numpy as np
from jacobi import neighbors_sum, jacobi_step, solve_case, max_abs_residual, build_F

def test_corner_neighbors():
    p = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])

    result = neighbors_sum(p)

    assert result[0, 0] == 4 + 4 + 2 + 2

def test_one_jacobi_step():
    P = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])
    F = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])
    h = 0.5

    result = jacobi_step(P, F, h)

    expected = np.array([
        [0.25 * (4 + 4 + 2 + 2 + 0.5**2 * 1), 0.25 * (1 + 3 + 5 + 5 + 0.5**2 * 2), 0.25 * (2 + 2 + 6 + 6 + 0.5**2 * 3)],
        [0.25 * (5 + 5 + 1 + 7 + 0.5**2 * 4), 0.25 * (2 + 6 + 4 + 8 + 0.5**2 * 5), 0.25 * (3 + 5 + 5 + 9 + 0.5**2 * 6)],
        [0.25 * (8 + 8 + 4 + 4 + 0.5**2 * 7), 0.25 * (5 + 5 + 7 + 9 + 0.5**2 * 8), 0.25 * (6 + 6 + 8 + 8 + 0.5**2 * 9)],
    ])

    np.testing.assert_allclose(result, expected)

def test_case_a():
    P, k, residual, mean_p = solve_case(16, "A")

    assert abs(k - 1104) <= 3
    assert residual < 1e-8