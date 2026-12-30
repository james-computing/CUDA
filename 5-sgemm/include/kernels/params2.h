#pragma once

uint constexpr BLOCKSIZE_KERNEL2 {32};
uint constexpr TILESIZE_KERNEL2 {1}; // Better performace was 1, which reduces to the idea of kernel1. That is, kernel2 is less performant any tile size greater than 1.