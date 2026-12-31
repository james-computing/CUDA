#include "../include/kernel10Params.hpp"

#include "../include/ceilDiv.hpp"

void modifyBlockGrid(
    ktt::Tuner & tuner,
    ktt::KernelId const & kernel,
    ktt::KernelDefinitionId const & definition,
    std::string const & B,
    std::string const & Q,
    ktt::ModifierDimension modifierDim
) {
    // blockDim.? was initiliazed as 1.ner, kernel, r
    // Now make
    // blockDim.? = blockDim.? * B,
    // so blockDim.? = B.
    tuner.AddThreadModifier(
        kernel,
        {definition},
        ktt::ModifierType::Local,
        modifierDim,
        B,
        ktt::ModifierAction::Multiply
    );
    // gridDim.? was initialized as default_size.
    // Now make
    // gridDim.? = ceil_div(gridDim.?, B * Q),
    // so gridDim.? = ceil_div(default_size, B * Q).
    tuner.AddThreadModifier(
        kernel,
        {definition},
        ktt::ModifierType::Global,
        modifierDim,
        {B, Q},
        [](uint64_t default_size, std::vector<uint64_t> const & params) -> uint64_t {
            uint64_t const B {params[0]};
            uint64_t const Q {params[1]};
            uint64_t const T {B * Q}; // tile dimension
            return CEIL_DIV(default_size, T);
        }
    );
}

bool isEven(uint64_t const n) {
    return (n%2 == 0);
}

bool isOdd(uint64_t const n) {
    return !isEven(n);
}

uint64_t makeOdd(uint64_t const n) {
    if (isEven(n)) {
        return n + 1;
    } else {
        return n;
    }
}

bool constexpr isPowerOfTwo(uint64_t const n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

// Same checks from static asserts of kernel10
bool paramsAreValid(std::vector<uint64_t> const & params) {
    uint64_t const BX {params[0]};
    uint64_t const BY {params[1]};
    uint64_t const QX {params[2]};
    uint64_t const QY {params[3]};
    uint64_t const L {params[4]};

    uint64_t const TX {QX * BX};
    uint64_t const TY {QY * BY};

    uint64_t constexpr warpSize {32};
    static_assert(isPowerOfTwo(warpSize));

    uint64_t const sharedABlockRows {TX};
    uint64_t const sharedABlockCols {makeOdd(L)};
    uint64_t const sharedBBlockRows {L};
    uint64_t const sharedBBlockCols {makeOdd(TY)};
    uint64_t const sharedMemoryUsageInFloats {
        sharedABlockRows * sharedABlockCols
        + sharedBBlockRows * sharedBBlockCols
    };
    uint64_t constexpr maxFloatsInSharedMemory {8192};

    return (BX % warpSize == 0) &&
        (L % BY == 0) &&
        (L % BX == 0) &&
        (sharedABlockCols >= L) &&
        (sharedBBlockCols >= TY) &&
        (isOdd(sharedABlockCols)) &&
        (isOdd(sharedBBlockCols)) &&
        (sharedMemoryUsageInFloats <= maxFloatsInSharedMemory);
}

void addKernel10Parameters(
    ktt::Tuner & tuner,
    ktt::KernelId const & kernel,
    ktt::KernelDefinitionId const & definition
) {
    // Best configuration: BX 32, BY 1, QX 1, QY 64, L 32
    // Kernel duration: 11.9577 ms

    tuner.AddParameter(kernel, "BX", std::vector<uint64_t>{32, 64});
    tuner.AddParameter(kernel, "BY", std::vector<uint64_t>{1, 2, 4, 8, 16, 32});
    tuner.AddParameter(kernel, "QX", std::vector<uint64_t>{1, 2, 4, 8, 16, 32, 64});
    tuner.AddParameter(kernel, "QY", std::vector<uint64_t>{1, 2, 4, 8, 16, 32, 64, 128, 256});
    tuner.AddParameter(kernel, "L", std::vector<uint64_t>{32, 64, 128});

    modifyBlockGrid(tuner, kernel, definition, "BX", "QX", ktt::ModifierDimension::X);
    modifyBlockGrid(tuner, kernel, definition, "BY", "QY", ktt::ModifierDimension::Y);

    std::vector<std::string> const paramsNames {"BX", "BY", "QX", "QY", "L"};
    tuner.AddConstraint(kernel, paramsNames, paramsAreValid);
}