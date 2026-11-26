#include <cuda_runtime.h>

#include "reference.hpp"

#include <iostream>
#include <string>

constexpr unsigned block_size = 256;
constexpr unsigned max_blocks = 1024;

inline void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template <typename T>
class DeviceBuffer {
    T* ptr_ = nullptr;
public:
    explicit DeviceBuffer(std::size_t n) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T)));
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const { return ptr_; }
};

__device__ Moments as_moments(double x) { return {1, x, 0}; }
__device__ Moments as_moments(Moments x) { return x; }

// All threads participate in each barrier, including those with no samples.
template <typename Input>
__global__ void reduce(const Input* src, std::size_t n, Moments* partials) {
    __shared__ Moments local[block_size];
    Moments acc{};
    const auto step = static_cast<std::size_t>(gridDim.x) * block_size;
    for (auto i = static_cast<std::size_t>(blockIdx.x) * block_size + threadIdx.x;
         i < n; i += step)
        acc = combine(acc, as_moments(src[i]));
    local[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned gap = block_size / 2; gap; gap /= 2) {
        if (threadIdx.x < gap)
            local[threadIdx.x] = combine(local[threadIdx.x], local[threadIdx.x + gap]);
        __syncthreads();
    }
    if (!threadIdx.x) partials[blockIdx.x] = local[0];
}

Moments gpu_reduce(const std::vector<double>& data) {
    if (data.empty()) return {};
    const auto blocks = static_cast<unsigned>(
        std::min<std::size_t>((data.size() - 1) / block_size + 1, max_blocks));
    DeviceBuffer<double> src(data.size());
    DeviceBuffer<Moments> partials(blocks);
    DeviceBuffer<Moments> output(1);
    cuda_check(cudaMemcpy(src.data(), data.data(), data.size() * sizeof(double),
                          cudaMemcpyHostToDevice));
    reduce<<<blocks, block_size>>>(src.data(), data.size(), partials.data());
    cuda_check(cudaGetLastError());
    reduce<<<1, block_size>>>(partials.data(), blocks, output.data());
    cuda_check(cudaGetLastError());
    Moments result{};
    cuda_check(cudaMemcpy(&result, output.data(), sizeof result, cudaMemcpyDeviceToHost));
    return result;
}

int main() try {
    unsigned cases = 0;
    check_cases([&](const char* label, const std::vector<double>& data) {
        try {
            verify(gpu_reduce(data), two_pass(data));
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string(label) + ": " + error.what());
        }
        ++cases;
    });
    std::cout << "CUDA reduction passed " << cases << " cases\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
