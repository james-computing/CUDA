#pragma once

uint constexpr BLOCKSIZE_KERNEL3 {32}; // Can be any multiple of 32, if the GPU has enough shared memory. Mine supports 32 and 64. Must be 32, because a thread block only supports up to 32 * 32 = 1024 threads.