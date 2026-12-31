#include "../include/kernelParams.hpp"

#include "../include/kernel10Params.hpp"

void addKernelParameters(
    ktt::Tuner & tuner,
    ktt::KernelId const & kernel,
    ktt::KernelDefinitionId const & definition,
    uint const kernelNumber
) {
    switch(kernelNumber) {
        case 10:
            addKernel10Parameters(tuner, kernel, definition);
            break;
        default:
            throw std::runtime_error("addKernelParameters not configured for kernel" + std::to_string(kernelNumber));
    }
}