# Практическая работа №5 — параллельная редукция CUDA

Проект содержит два алгоритма суммы элементов вектора:

- `kernel_vecred_nobr` — древовидная редукция через Shared Memory и `__syncthreads()`;
- `kernel_vecred_br` — редукция внутри warp через `__shfl_down_sync`, затем объединение сумм warp через Shared Memory.

