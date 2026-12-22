import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    param_new, m_new, v_new = [], [], []
    for i in range(len(param)):
        m_t = beta1 * m[i] + (1.0 - beta1) * grad[i]
        v_t = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i]
        m_hat = m_t / (1.0 - beta1 ** t)
        v_hat = v_t / (1.0 - beta2 ** t)
        param_new.append(param[i] - lr * m_hat / (math.sqrt(v_hat) + eps))
        m_new.append(m_t)
        v_new.append(v_t)
    return np.array(param_new), np.array(m_new), np.array(v_new)