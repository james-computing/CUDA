#pragma once

#include <Ktt.h>

void addKernelParameters(
    ktt::Tuner & tuner,
    ktt::KernelId const & kernel,
    ktt::KernelDefinitionId const & definition,
    uint const kernelNumber
);