import numpy as np
import kernel_tuner
import os

#import logging
#logging.basicConfig(level=logging.DEBUG)

m = 2**10
n = m
k = m

sizeA = m * k
sizeB = k * n
sizeC = m * n
A = np.random.randn(sizeA).astype(np.float32)
B = np.random.randn(sizeB).astype(np.float32)
C = np.random.randn(sizeC).astype(np.float32)

alpha = 1.0
beta = 2.0

args = [np.uint32(m), np.uint32(n), np.uint32(k), np.float32(alpha), A, B, np.float32(beta), C]

tune_params = dict()
# Must use parameters names that are different from the ones used in the kernel.
# This is because Kernel Tuner will insert macros with the parameter names.

# BEST PERFORMING CONFIGURATION FOR OBJECTIVE time:
# BX=32, BY=16, QX=4, QY=4, L=32, P=1, UP=0, UABSROW=0, UABSCOL=1, time=1.951ms

tune_params["BX"] = [32, 64]
tune_params["BY"] = [1, 2, 4, 8, 16, 32]
tune_params["QX"] = [1, 2, 4, 8]
tune_params["QY"] = [1, 2, 4, 8]
tune_params["L"] = [32, 64]
tune_params["P"] = [1, 2, 4]
tune_params["UP"] = [0, 1]
tune_params["UABSROW"] = [0, 1]
tune_params["UABSCOL"] = [0, 1]

def is_even(n):
    return (n%2 == 0)

def is_odd(n):
    return (not is_even(n))

def make_odd(n):
    if is_even(n):
        return n + 1
    else:
        return n

def params_are_valid(BX, BY, QX, QY, L, P, UP, UABSROW, UABSCOL):
    warpSize = 32
    b1 = (BX % warpSize == 0)
    b2 = (L % BX == 0)
    b3 = (L % BY == 0)
    b4 = (L % P == 0)
    TX = QX * BX
    TY = QY * BY
    sharedABlockRows = TX
    sharedABlockCols = make_odd(L)
    sharedBBlockRows = L
    sharedBBlockCols = make_odd(TY)
    sharedMemoryUsageInFloats = sharedABlockRows * sharedABlockCols + sharedBBlockRows * sharedBBlockCols
    maxFloatsInSharedMemory = 8192
    b5 = (sharedABlockCols >= L)
    b6 = (sharedBBlockCols >= TY)
    b7 = is_odd(sharedABlockCols)
    b8 = is_odd(sharedBBlockCols)
    b9 = (sharedMemoryUsageInFloats <= maxFloatsInSharedMemory)
    return b1 and b2 and b3 and b4 and b5 and b6 and b7 and b8 and b9

kernel_src = "../../src/kernels/kernel10.cu"
src_dir = os.path.dirname(os.path.abspath(kernel_src))
problem_size = (m,n)

results, env = kernel_tuner.tune_kernel(
    "kernel10",
    kernel_src,
    problem_size,
    args,
    tune_params,
    block_size_names = ["BX", "BY"],
    grid_div_x = ["BX", "QX"],
    grid_div_y = ["BY", "QY"],
    compiler = "nvcc",
    lang = "nvcuda",
    compiler_options = [
        "-std=c++23",
        "-DKERNEL_TUNER",
        f"-I{src_dir}",
        "-I/usr/local/cuda/include/cccl",
        "-I/usr/local/cuda/include"
    ],
    restrictions = params_are_valid,
    #strategy = "greedy_ils",
    verbose = True,
    cache = "kernel10cache.json"
)

#for result in results:
#    print("best time = " + str(result["time"]))
