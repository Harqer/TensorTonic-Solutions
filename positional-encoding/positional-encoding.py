import numpy as np


def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    positions = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]
    even_dims = np.arange(0, d_model, 2, dtype=np.float64)
    div_term = np.power(base, -(even_dims / d_model))  # <-- missing line
    angles = positions * div_term
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])
    return pe
