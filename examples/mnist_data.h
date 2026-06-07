// Minimal MNIST loader: fetches the IDX/ubyte files from a public mirror into a
// (gitignored) data/ directory if absent, then parses them into cppt tensors.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cppt/core/Tensor.h"

namespace mnist {

struct Split {
    cppt::Tensor images;  // [N, 784] float32, normalized to [0, 1]
    cppt::Tensor labels;  // [N]      int64 class indices
    int64_t      n = 0;
};

struct Dataset {
    Split train;
    Split test;
};

namespace detail {

// IDX headers store 32-bit sizes big-endian.
inline uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

// Download `name`.gz from the mirror into `dir` and decompress it, unless the
// decompressed file is already present. Relies on curl and gunzip.
inline void download_if_missing(const std::filesystem::path& dir, const std::string& name) {
    namespace fs = std::filesystem;
    const fs::path out = dir / name;
    if (fs::exists(out)) return;

    fs::create_directories(dir);
    const std::string url = "https://ossci-datasets.s3.amazonaws.com/mnist/" + name + ".gz";
    const fs::path     gz  = dir / (name + ".gz");
    std::fprintf(stderr, "[mnist] downloading %s ...\n", name.c_str());
    const std::string cmd =
        "curl -fsSL '" + url + "' -o '" + gz.string() + "' && gunzip -f '" + gz.string() + "'";
    if (std::system(cmd.c_str()) != 0 || !fs::exists(out))
        throw std::runtime_error("mnist: failed to fetch " + url +
                                 " (needs network access plus curl and gunzip)");
}

inline cppt::Tensor read_images(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("mnist: cannot open " + path.string());
    if (read_be_u32(f) != 2051)
        throw std::runtime_error("mnist: bad image magic in " + path.string());
    const int64_t n = read_be_u32(f);
    const int64_t d = static_cast<int64_t>(read_be_u32(f)) * read_be_u32(f);  // rows * cols

    std::vector<unsigned char> buf(static_cast<size_t>(n * d));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!f) throw std::runtime_error("mnist: truncated image file " + path.string());

    cppt::Tensor t = cppt::Tensor::empty({n, d}, cppt::DType::Float32);
    float* p = t.data_ptr<float>();
    for (size_t i = 0; i < buf.size(); ++i) p[i] = static_cast<float>(buf[i]) / 255.0f;
    return t;
}

inline cppt::Tensor read_labels(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("mnist: cannot open " + path.string());
    if (read_be_u32(f) != 2049)
        throw std::runtime_error("mnist: bad label magic in " + path.string());
    const int64_t n = read_be_u32(f);

    std::vector<unsigned char> buf(static_cast<size_t>(n));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!f) throw std::runtime_error("mnist: truncated label file " + path.string());

    cppt::Tensor t = cppt::Tensor::empty({n}, cppt::DType::Int64);
    int64_t* p = t.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(buf[i]);
    return t;
}

}  // namespace detail

// Load MNIST from `data_dir`, downloading any missing IDX files first.
inline Dataset load(const std::filesystem::path& data_dir = "data") {
    using namespace detail;
    const char* files[4] = {
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",  "t10k-labels-idx1-ubyte",
    };
    for (const char* name : files) download_if_missing(data_dir, name);

    Dataset ds;
    ds.train.images = read_images(data_dir / files[0]);
    ds.train.labels = read_labels(data_dir / files[1]);
    ds.test.images  = read_images(data_dir / files[2]);
    ds.test.labels  = read_labels(data_dir / files[3]);
    ds.train.n      = ds.train.labels.numel();
    ds.test.n       = ds.test.labels.numel();
    return ds;
}

}  // namespace mnist