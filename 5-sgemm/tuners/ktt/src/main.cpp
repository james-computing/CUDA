#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <ranges>

#include <Ktt.h>

#include "../include/rng.hpp"
#include "../include/kernelParams.hpp"

void fillVectorRandomly(std::vector<float> & v, RNG & rng) {
    for (float & entry : v) {
        entry = rng.generate();
    }
}

void setTunerArgumentsForDefinition(
    uint64_t const m,
    uint64_t const n,
    uint64_t const k,
    ktt::Tuner & tuner,
    ktt::KernelDefinitionId const & definition
) {
    uint64_t const size_A {m * k};
    uint64_t const size_B {k * n};
    uint64_t const size_C {m * n};
    std::vector<float> A(size_A);
    std::vector<float> B(size_B);
    std::vector<float> C(size_C);
    float const alpha {2.0f};
    float const beta {3.0f};

    RNG rng;
    fillVectorRandomly(A, rng);
    fillVectorRandomly(B, rng);
    fillVectorRandomly(C, rng);

    ktt::ArgumentId const mId {tuner.AddArgumentScalar(m)};
    ktt::ArgumentId const nId {tuner.AddArgumentScalar(n)};
    ktt::ArgumentId const kId {tuner.AddArgumentScalar(k)};
    ktt::ArgumentId const alphaId {tuner.AddArgumentScalar(alpha)};
    ktt::ArgumentId const AId {tuner.AddArgumentVector(A, ktt::ArgumentAccessType::ReadOnly)};
    ktt::ArgumentId const BId {tuner.AddArgumentVector(B, ktt::ArgumentAccessType::ReadOnly)};
    ktt::ArgumentId const betaId {tuner.AddArgumentScalar(beta)};
    ktt::ArgumentId const CId {tuner.AddArgumentVector(C, ktt::ArgumentAccessType::ReadWrite)};
    tuner.SetArguments(definition, {mId, nId, kId, alphaId, AId, BId, betaId, CId});
}



void printBestConfiguration(std::vector<ktt::KernelResult> const & results) {
    // Filter the results that are valid
    auto validResults {results | std::views::filter(&ktt::KernelResult::IsValid)};
    // Get the best result as an iterator.
    // The best is the one with minimum kernel duration.
    // Passing {} to the 2nd argument means to use the standard comparator, <.
    // I'll pass std::ranges::less{} explicitly for readability.
    auto const bestIt {std::ranges::min_element(validResults, std::ranges::less{}, &ktt::KernelResult::GetKernelDuration)};
    // Print the best result, if there is any.
    if (bestIt != validResults.end()) {
        std::cout << "Best configuration: " << bestIt->GetConfiguration().GetString() << '\n';
        std::cout << "Kernel duration: " << bestIt->GetKernelDuration()/1e6 << " ms" << std::endl;
    }
}

void tunerKernel(uint kernelNumber) {
    ktt::DeviceIndex constexpr deviceIndex {0};

    // Will be using uint64_t instead of size_t or uint,
    // because KTT doesn't support uint32_t.
    uint64_t constexpr m {1 << 10};
    uint64_t constexpr n {1 << 10};
    uint64_t constexpr k {1 << 10};

    ktt::Tuner tuner(0, deviceIndex, ktt::ComputeApi::CUDA);
    // Add compiler options such as include paths.
    // For NVRTC, it isn't enough to pass cuda/include, must also pass cccl folder.
    // That is not a problem for nvcc.
    std::string const cmathInclude {"-I/usr/local/cuda/include/cccl -I/usr/local/cuda/include"};
    tuner.SetCompilerOptions(cmathInclude + " -std=c++23");

    // Grid dim and block dim are initialized with these values, but later they will be modified by modifyBlockDim.
    ktt::DimensionVector const gridDim(m, n, 1);
    ktt::DimensionVector const blockDim(1, 1, 1);

    std::string const kernelFile {"../../src/kernels/kernel" + std::to_string(kernelNumber) + ".cu"};
    std::string const kernelName {"kernel" + std::to_string(kernelNumber)};
    ktt::KernelDefinitionId const definition {tuner.AddKernelDefinitionFromFile(kernelName, kernelFile, gridDim, blockDim)};

    setTunerArgumentsForDefinition(m, n, k, tuner, definition);

    ktt::KernelId const kernel {tuner.CreateSimpleKernel(kernelName, definition)};

    addKernelParameters(tuner, kernel, definition, kernelNumber);

    tuner.SetTimeUnit(ktt::TimeUnit::Milliseconds);

    std::vector<ktt::KernelResult> const results {tuner.Tune(kernel)};

    printBestConfiguration(results);

    /*
    // Save tuning output to JSON file
    std::filesystem::create_directory("output");
    tuner.SaveResults(results, "output/kernel" + std::to_string(kernelNumber), ktt::OutputFormat::JSON);
    */
}

int main() {
    tunerKernel(10);

    return 0;
}