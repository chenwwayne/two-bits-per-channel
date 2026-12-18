#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<float> read_f32(const std::string &path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open " + path);
    }
    const auto bytes = static_cast<size_t>(stream.tellg());
    if (0 != (bytes % sizeof(float))) {
        throw std::runtime_error("Invalid float32 file size: " + path);
    }
    stream.seekg(0);
    std::vector<float> values(bytes / sizeof(float));
    stream.read(reinterpret_cast<char *>(values.data()),
        static_cast<std::streamsize>(bytes));
    return values;
}

static float cosine(const std::vector<float> &left, const std::vector<float> &right)
{
    if (left.size() != right.size()) {
        throw std::runtime_error("Cosine vector sizes differ");
    }
    double dot = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (size_t index = 0; index < left.size(); ++index) {
        dot += static_cast<double>(left[index]) * right[index];
        left_norm += static_cast<double>(left[index]) * left[index];
        right_norm += static_cast<double>(right[index]) * right[index];
    }
    return static_cast<float>(dot / std::sqrt(left_norm * right_norm));
}

static float max_abs_error(const std::vector<float> &left, const std::vector<float> &right)
{
    if (left.size() != right.size()) {
        throw std::runtime_error("Error vector sizes differ");
    }
    float result = 0.0F;
    for (size_t index = 0; index < left.size(); ++index) {
        result = std::max(result, std::abs(left[index] - right[index]));
    }
    return result;
}

int main(int argc, char **argv)
{
    if (8 != argc) {
        std::cerr << "Usage: hailo_postprocess HAILO_OUTPUT.bin NORM_WEIGHT.bin "
                  << "NORM_BIAS.bin PROJECTION.bin EXPECTED_CLS.bin "
                  << "EXPECTED_EMBEDDING.bin TEXT_EMBEDDINGS.bin\n";
        return 2;
    }
    try {
        const auto output = read_f32(argv[1]);
        const auto weight = read_f32(argv[2]);
        const auto bias = read_f32(argv[3]);
        const auto projection = read_f32(argv[4]);
        const auto expected_cls = read_f32(argv[5]);
        const auto expected_embedding = read_f32(argv[6]);
        const auto text = read_f32(argv[7]);
        const size_t width = weight.size();
        const size_t embedding_dim = expected_embedding.size();
        if ((output.size() != width) || (bias.size() != width) ||
            (projection.size() != width * embedding_dim) ||
            (0 != text.size() % embedding_dim)) {
            throw std::runtime_error("Inconsistent sidecar tensor sizes");
        }

        const double mean = std::accumulate(output.begin(), output.end(), 0.0) /
            static_cast<double>(width);
        double variance = 0.0;
        for (const auto value : output) {
            const double centered = static_cast<double>(value) - mean;
            variance += centered * centered;
        }
        variance /= static_cast<double>(width);
        std::vector<float> normalized(width);
        const double denominator = std::sqrt(variance + 1e-5);
        for (size_t index = 0; index < width; ++index) {
            normalized[index] = static_cast<float>(
                ((static_cast<double>(output[index]) - mean) / denominator) *
                weight[index] + bias[index]);
        }

        std::vector<float> embedding(embedding_dim, 0.0F);
        for (size_t row = 0; row < width; ++row) {
            for (size_t column = 0; column < embedding_dim; ++column) {
                embedding[column] += normalized[row] *
                    projection[row * embedding_dim + column];
            }
        }
        double norm = 0.0;
        for (const auto value : embedding) {
            norm += static_cast<double>(value) * value;
        }
        norm = std::sqrt(norm);
        for (auto &value : embedding) {
            value = static_cast<float>(value / norm);
        }

        const size_t class_count = text.size() / embedding_dim;
        size_t prediction = 0;
        double best_logit = -INFINITY;
        for (size_t class_index = 0; class_index < class_count; ++class_index) {
            double logit = 0.0;
            for (size_t index = 0; index < embedding_dim; ++index) {
                logit += static_cast<double>(embedding[index]) *
                    text[class_index * embedding_dim + index];
            }
            if (logit > best_logit) {
                best_logit = logit;
                prediction = class_index;
            }
        }

        std::cout << std::fixed << std::setprecision(9)
                  << "{\n"
                  << "  \"raw_max_abs_error\": " << max_abs_error(output, expected_cls) << ",\n"
                  << "  \"raw_cosine\": " << cosine(output, expected_cls) << ",\n"
                  << "  \"embedding_max_abs_error\": "
                  << max_abs_error(embedding, expected_embedding) << ",\n"
                  << "  \"embedding_cosine\": "
                  << cosine(embedding, expected_embedding) << ",\n"
                  << "  \"prediction\": " << prediction << "\n"
                  << "}\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
