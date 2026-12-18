#include "hailo/hailort.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <vector>

using namespace hailort;

static std::shared_ptr<uint8_t> page_aligned_alloc(size_t size)
{
    auto addr = mmap(nullptr, size, PROT_WRITE | PROT_READ,
        MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (MAP_FAILED == addr) {
        throw std::bad_alloc();
    }
    return std::shared_ptr<uint8_t>(reinterpret_cast<uint8_t *>(addr),
        [size](void *ptr) { munmap(ptr, size); });
}

static std::vector<uint8_t> read_file(const std::string &path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open input file: " + path);
    }
    const auto size = static_cast<size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<uint8_t> data(size);
    stream.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

static double percentile(std::vector<double> values, double quantile)
{
    std::sort(values.begin(), values.end());
    const double position = quantile * static_cast<double>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 6) {
        std::cerr << "Usage: hailo_infer MODEL.hef INPUT_FLOAT32.bin OUTPUT_FLOAT32.bin [warmup=5] [runs=50]\n";
        return 2;
    }
    const std::string hef_path = argv[1];
    const std::string input_path = argv[2];
    const std::string output_path = argv[3];
    const int warmup = (argc >= 5) ? std::stoi(argv[4]) : 5;
    const int runs = (argc >= 6) ? std::stoi(argv[5]) : 50;

    try {
        auto vdevice = VDevice::create().expect("Failed to create VDevice");
        auto infer_model = vdevice->create_infer_model(hef_path)
            .expect("Failed to create InferModel");
        const auto input_names = infer_model->get_input_names();
        const auto output_names = infer_model->get_output_names();
        if ((1 != input_names.size()) || (1 != output_names.size())) {
            throw std::runtime_error("Expected exactly one input and one output");
        }

        auto input_stream = infer_model->input(input_names[0]).expect("Missing input stream");
        auto output_stream = infer_model->output(output_names[0]).expect("Missing output stream");
        input_stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        output_stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
        const size_t input_size = input_stream.get_frame_size();
        const size_t output_size = output_stream.get_frame_size();
        auto file_data = read_file(input_path);
        if (file_data.size() != input_size) {
            throw std::runtime_error("Input byte size " + std::to_string(file_data.size()) +
                " does not match HEF user frame size " + std::to_string(input_size));
        }

        auto configured = infer_model->configure().expect("Failed to configure model");
        auto bindings = configured.create_bindings().expect("Failed to create bindings");
        auto input_buffer = page_aligned_alloc(input_size);
        auto output_buffer = page_aligned_alloc(output_size);
        std::memcpy(input_buffer.get(), file_data.data(), input_size);
        auto status = bindings.input(input_names[0])->set_buffer(
            MemoryView(input_buffer.get(), input_size));
        if (HAILO_SUCCESS != status) {
            throw hailort_error(status, "Failed to bind input buffer");
        }
        status = bindings.output(output_names[0])->set_buffer(
            MemoryView(output_buffer.get(), output_size));
        if (HAILO_SUCCESS != status) {
            throw hailort_error(status, "Failed to bind output buffer");
        }

        auto run_once = [&]() {
            auto job = configured.run_async(bindings).expect("Failed to start inference");
            const auto wait_status = job.wait(std::chrono::seconds(10));
            if (HAILO_SUCCESS != wait_status) {
                throw hailort_error(wait_status, "Inference wait failed");
            }
        };
        for (int index = 0; index < warmup; ++index) {
            run_once();
        }
        std::vector<double> timings;
        timings.reserve(static_cast<size_t>(runs));
        for (int index = 0; index < runs; ++index) {
            const auto begin = std::chrono::steady_clock::now();
            run_once();
            const auto end = std::chrono::steady_clock::now();
            timings.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
        }

        std::ofstream output(output_path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(output_buffer.get()),
            static_cast<std::streamsize>(output_size));
        struct rusage usage {};
        getrusage(RUSAGE_SELF, &usage);
        const double mean = std::accumulate(timings.begin(), timings.end(), 0.0) /
            static_cast<double>(timings.size());
        std::cout << std::fixed << std::setprecision(6)
                  << "{\n"
                  << "  \"input_name\": \"" << input_names[0] << "\",\n"
                  << "  \"output_name\": \"" << output_names[0] << "\",\n"
                  << "  \"input_bytes\": " << input_size << ",\n"
                  << "  \"output_bytes\": " << output_size << ",\n"
                  << "  \"latency_ms_mean\": " << mean << ",\n"
                  << "  \"latency_ms_p50\": " << percentile(timings, 0.50) << ",\n"
                  << "  \"latency_ms_p95\": " << percentile(timings, 0.95) << ",\n"
                  << "  \"process_peak_rss_mib\": "
                  << (static_cast<double>(usage.ru_maxrss) / 1024.0) << ",\n"
                  << "  \"runs\": " << runs << "\n"
                  << "}\n";
    } catch (const hailort_error &error) {
        std::cerr << "HailoRT error " << error.status() << ": " << error.what() << "\n";
        return 1;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
