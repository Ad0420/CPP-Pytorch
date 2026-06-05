#include "cppt/core/Tensor.h"

#include <algorithm>
#include <cstring>
#include <optional>

#include "cppt/autograd/Node.h"
#include "cppt/core/Broadcast.h"
#include "cppt/core/Error.h"

namespace cppt {

namespace {

// Row-major (C-contiguous) strides, in elements, for `sizes`. Templated on the
// container so it serves both DimVector (members) and std::vector (API params).
template <class V>
DimVector contiguous_strides(const V& sizes) {
    DimVector strides;
    strides.resize(sizes.size());
    int64_t acc = 1;
    for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
        strides[i] = acc;
        acc *= sizes[i];
    }
    return strides;
}

template <class V>
int64_t product(const V& v) {
    int64_t p = 1;
    for (int64_t s : v) p *= s;
    return p;
}

int normalize_dim(int dim, int ndim) {
    int d = dim < 0 ? dim + ndim : dim;
    CPPT_CHECK(d >= 0 && d < ndim, "dimension index out of range");
    return d;
}

// PyTorch's is_contiguous rule: size-1 dims don't constrain contiguity.
bool compute_contiguous(const DimVector& sizes, const DimVector& strides) {
    int64_t expected = 1;
    for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
        if (sizes[i] != 1) {
            if (strides[i] != expected) return false;
            expected *= sizes[i];
        }
    }
    return true;
}

// Resolve a single -1 in a requested shape against the element count.
DimVector infer_size(const std::vector<int64_t>& shape, int64_t numel) {
    DimVector out(shape);
    int64_t known = 1;
    int infer = -1;
    for (int i = 0; i < static_cast<int>(out.size()); ++i) {
        if (out[i] == -1) {
            CPPT_CHECK(infer == -1, "only one dimension can be inferred (-1)");
            infer = i;
        } else {
            CPPT_CHECK(out[i] >= 0, "negative dimension in shape");
            known *= out[i];
        }
    }
    if (infer >= 0) {
        CPPT_CHECK(known > 0 && numel % known == 0, "cannot infer -1 dimension for shape");
        out[infer] = numel / known;
    } else {
        CPPT_CHECK(known == numel, "shape is incompatible with number of elements");
    }
    return out;
}

// PyTorch's computeStride: strides that view `oldshape`/`oldstride` as `newshape`
// without copying, or nullopt if no such strides exist (caller must copy).
std::optional<DimVector> compute_view_strides(const DimVector& oldshape,
                                              const DimVector& oldstride,
                                              const DimVector& newshape) {
    int64_t numel = product(oldshape);
    if (oldshape.empty() || numel == 0) {
        // 0-dim or empty: any same-numel shape is viewable as contiguous.
        return contiguous_strides(newshape);
    }

    DimVector newstride;
    newstride.resize(newshape.size());
    int64_t view_d = static_cast<int64_t>(newshape.size()) - 1;
    int64_t chunk_base_stride = oldstride.back();
    int64_t tensor_numel = 1;
    int64_t view_numel = 1;
    for (int64_t tensor_d = static_cast<int64_t>(oldshape.size()) - 1; tensor_d >= 0; --tensor_d) {
        tensor_numel *= oldshape[tensor_d];
        // End of a contiguous chunk?
        if (tensor_d == 0 ||
            (oldshape[tensor_d - 1] != 1 &&
             oldstride[tensor_d - 1] != tensor_numel * chunk_base_stride)) {
            while (view_d >= 0 && (view_numel < tensor_numel || newshape[view_d] == 1)) {
                newstride[view_d] = view_numel * chunk_base_stride;
                view_numel *= newshape[view_d];
                --view_d;
            }
            if (view_numel != tensor_numel) return std::nullopt;
            if (tensor_d > 0) {
                chunk_base_stride = oldstride[tensor_d - 1];
                tensor_numel = 1;
                view_numel = 1;
            }
        }
    }
    if (view_d != -1) return std::nullopt;
    return newstride;
}

// Set the bytes of `data` to the dtype's representation of 1.
void fill_ones(void* data, int64_t n, DType dt) {
    switch (dt) {
        case DType::Float32:  std::fill_n(static_cast<float*>(data),    n, 1.0f); break;
        case DType::Int32:    std::fill_n(static_cast<int32_t*>(data),  n, int32_t{1}); break;
        case DType::Int64:    std::fill_n(static_cast<int64_t*>(data),  n, int64_t{1}); break;
        case DType::Bool:     std::fill_n(static_cast<uint8_t*>(data),  n, uint8_t{1}); break;
        // 16-bit floats: write the bit pattern for 1.0 (no native host type).
        case DType::Float16:  std::fill_n(static_cast<uint16_t*>(data), n, uint16_t{0x3C00}); break;
        case DType::BFloat16: std::fill_n(static_cast<uint16_t*>(data), n, uint16_t{0x3F80}); break;
    }
}

// Copy a (possibly strided/offset) tensor into a contiguous destination buffer.
void copy_into_contiguous(void* dst, const Tensor& src) {
    const int64_t n = src.numel();
    if (n == 0) return;
    const size_t es = itemsize(src.dtype());
    const char* sbase = src.offset_ptr<char>();
    char* d = static_cast<char*>(dst);

    const int nd = src.ndim();
    if (nd == 0) {  // scalar
        std::memcpy(d, sbase, es);
        return;
    }
    if (src.is_contiguous()) {  // one shot
        std::memcpy(d, sbase, static_cast<size_t>(n) * es);
        return;
    }

    const DimVector& sizes = src.sizes();
    const DimVector& strides = src.strides();  // elements
    DimVector idx(static_cast<size_t>(nd), 0);
    for (int64_t written = 0; written < n; ++written) {
        int64_t off = 0;  // element offset into src
        for (int i = 0; i < nd; ++i) off += idx[i] * strides[i];
        std::memcpy(d + written * es, sbase + off * es, es);
        for (int i = nd - 1; i >= 0; --i) {  // mixed-radix increment, last dim fastest
            if (++idx[i] < sizes[i]) break;
            idx[i] = 0;
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

Device Tensor::device() const {
    return storage_ ? storage_->device() : Device::cpu();
}

int64_t Tensor::numel() const {
    if (!storage_) return 0;  // undefined tensor
    return product(sizes_);
}

bool Tensor::is_contiguous() const {
    return compute_contiguous(sizes_, strides_);
}

// ---------------------------------------------------------------------------
// Internal constructors / fast-path allocation
// ---------------------------------------------------------------------------

Tensor Tensor::make_view_(std::shared_ptr<Storage> storage, int64_t offset,
                          DimVector sizes, DimVector strides, DType dtype) {
    Tensor t;
    t.storage_ = std::move(storage);
    t.offset_  = offset;
    t.sizes_   = std::move(sizes);
    t.strides_ = std::move(strides);
    t.dtype_   = dtype;
    return t;
}

Tensor Tensor::empty_dims_(const DimVector& sizes, DType dtype, Device device) {
    for (int64_t s : sizes) CPPT_CHECK(s >= 0, "empty: negative dimension");
    DimVector strides = contiguous_strides(sizes);
    const int64_t n = product(sizes);
    const size_t nbytes = static_cast<size_t>(n) * itemsize(dtype);

    Tensor t;
    t.storage_ = std::make_shared<Storage>(nbytes, device);
    t.offset_  = 0;
    t.sizes_   = sizes;
    t.strides_ = std::move(strides);
    t.dtype_   = dtype;
    return t;
}

// ---------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------

Tensor Tensor::empty(std::vector<int64_t> sizes, DType dtype, Device device) {
    return empty_dims_(DimVector(sizes), dtype, device);
}

Tensor Tensor::zeros(std::vector<int64_t> sizes, DType dtype, Device device) {
    Tensor t = empty(std::move(sizes), dtype, device);
    const int64_t n = t.numel();
    if (n > 0) std::memset(t.data_ptr(), 0, static_cast<size_t>(n) * itemsize(dtype));
    return t;
}

Tensor Tensor::ones(std::vector<int64_t> sizes, DType dtype, Device device) {
    Tensor t = empty(std::move(sizes), dtype, device);
    const int64_t n = t.numel();
    if (n > 0) fill_ones(t.data_ptr(), n, dtype);
    return t;
}

Tensor Tensor::from_blob(void* data, std::vector<int64_t> sizes, DType dtype, Device device) {
    DimVector dsizes(sizes);
    DimVector strides = contiguous_strides(dsizes);
    const size_t nbytes = static_cast<size_t>(product(dsizes)) * itemsize(dtype);

    Tensor t;
    t.storage_ = std::make_shared<Storage>(Storage::from_data(data, nbytes, device));
    t.offset_  = 0;
    t.sizes_   = std::move(dsizes);
    t.strides_ = std::move(strides);
    t.dtype_   = dtype;
    return t;
}

// ---------------------------------------------------------------------------
// Views and reshapes
// ---------------------------------------------------------------------------

Tensor Tensor::view(std::vector<int64_t> new_sizes) const {
    DimVector sizes = infer_size(new_sizes, numel());
    auto strides = compute_view_strides(sizes_, strides_, sizes);
    CPPT_CHECK(strides.has_value(),
               "view: tensor is not contiguous-compatible with this shape; use reshape()");
    return make_view_(storage_, offset_, std::move(sizes), std::move(*strides), dtype_);
}

Tensor Tensor::reshape(std::vector<int64_t> new_sizes) const {
    DimVector sizes = infer_size(new_sizes, numel());
    if (auto strides = compute_view_strides(sizes_, strides_, sizes)) {
        return make_view_(storage_, offset_, sizes, std::move(*strides), dtype_);
    }
    // Not viewable: materialize contiguous, then view (always succeeds).
    Tensor c = contiguous();
    auto strides = compute_view_strides(c.sizes_, c.strides_, sizes);
    return make_view_(c.storage_, c.offset_, std::move(sizes), std::move(*strides), c.dtype_);
}

Tensor Tensor::permute(std::vector<int64_t> dims) const {
    const int n = ndim();
    CPPT_CHECK(static_cast<int>(dims.size()) == n, "permute: dims count must equal ndim");
    std::vector<bool> seen(static_cast<size_t>(n), false);
    DimVector ns(static_cast<size_t>(n)), nst(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int d = normalize_dim(static_cast<int>(dims[i]), n);
        CPPT_CHECK(!seen[d], "permute: repeated dimension");
        seen[d] = true;
        ns[i]  = sizes_[d];
        nst[i] = strides_[d];
    }
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    const int n = ndim();
    dim0 = normalize_dim(dim0, n);
    dim1 = normalize_dim(dim1, n);
    DimVector ns = sizes_;
    DimVector nst = strides_;
    std::swap(ns[dim0], ns[dim1]);
    std::swap(nst[dim0], nst[dim1]);
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::t() const {
    CPPT_CHECK(ndim() <= 2, "t(): expects a tensor with <= 2 dimensions");
    if (ndim() < 2) return *this;
    return transpose(0, 1);
}

Tensor Tensor::slice(int dim, int64_t start, int64_t end, int64_t step) const {
    const int n = ndim();
    dim = normalize_dim(dim, n);
    CPPT_CHECK(step > 0, "slice: step must be > 0");
    const int64_t sz = sizes_[dim];
    if (start < 0) start += sz;
    if (end < 0)   end += sz;
    start = std::clamp<int64_t>(start, 0, sz);
    end   = std::clamp<int64_t>(end, 0, sz);
    if (end < start) end = start;

    const int64_t new_offset = offset_ + start * strides_[dim];
    const int64_t len = (end - start + step - 1) / step;  // ceil division
    DimVector ns = sizes_;
    DimVector nst = strides_;
    ns[dim]  = len;
    nst[dim] = strides_[dim] * step;
    return make_view_(storage_, new_offset, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::narrow(int dim, int64_t start, int64_t length) const {
    return slice(dim, start, start + length, 1);
}

Tensor Tensor::select(int dim, int64_t index) const {
    const int n = ndim();
    dim = normalize_dim(dim, n);
    const int64_t sz = sizes_[dim];
    if (index < 0) index += sz;
    CPPT_CHECK(index >= 0 && index < sz, "select: index out of range");

    const int64_t new_offset = offset_ + index * strides_[dim];
    DimVector ns, nst;
    ns.reserve(static_cast<size_t>(n - 1));
    nst.reserve(static_cast<size_t>(n - 1));
    for (int i = 0; i < n; ++i) {
        if (i == dim) continue;
        ns.push_back(sizes_[i]);
        nst.push_back(strides_[i]);
    }
    return make_view_(storage_, new_offset, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::squeeze() const {
    DimVector ns, nst;
    for (int i = 0; i < ndim(); ++i) {
        if (sizes_[i] != 1) {
            ns.push_back(sizes_[i]);
            nst.push_back(strides_[i]);
        }
    }
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::squeeze(int dim) const {
    const int n = ndim();
    dim = normalize_dim(dim, n);
    if (sizes_[dim] != 1) return *this;  // no-op, matching PyTorch
    DimVector ns = sizes_;
    DimVector nst = strides_;
    ns.erase(ns.begin() + dim);
    nst.erase(nst.begin() + dim);
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::unsqueeze(int dim) const {
    const int n = ndim();
    const int d = dim < 0 ? dim + n + 1 : dim;  // valid insertion points are [0, n]
    CPPT_CHECK(d >= 0 && d <= n, "unsqueeze: dim out of range");
    DimVector ns = sizes_;
    DimVector nst = strides_;
    // Stride for the size-1 dim is irrelevant to addressing; pick a value that
    // preserves contiguity of an already-contiguous tensor.
    const int64_t new_stride = (d < n) ? nst[d] * ns[d] : 1;
    ns.insert(ns.begin() + d, 1);
    nst.insert(nst.begin() + d, new_stride);
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::flatten(int start_dim, int end_dim) const {
    const int n = ndim();
    if (n == 0) return reshape({1});
    const int s = normalize_dim(start_dim, n);
    const int e = normalize_dim(end_dim, n);
    CPPT_CHECK(s <= e, "flatten: start_dim must be <= end_dim");

    std::vector<int64_t> ns;
    for (int i = 0; i < s; ++i) ns.push_back(sizes_[i]);
    int64_t flat = 1;
    for (int i = s; i <= e; ++i) flat *= sizes_[i];
    ns.push_back(flat);
    for (int i = e + 1; i < n; ++i) ns.push_back(sizes_[i]);
    return reshape(std::move(ns));
}

Tensor Tensor::expand(std::vector<int64_t> new_sizes) const {
    const int n = ndim();
    const int m = static_cast<int>(new_sizes.size());
    CPPT_CHECK(m >= n, "expand: cannot reduce the number of dimensions");

    DimVector ns(static_cast<size_t>(m)), nst(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) {
        const int src = i - (m - n);  // right-aligned source dim, or < 0 for new dims
        int64_t target = new_sizes[i];
        if (src < 0) {
            CPPT_CHECK(target >= 0, "expand: a new leading dimension must have a concrete size");
            ns[i]  = target;
            nst[i] = 0;
        } else {
            const int64_t cur = sizes_[src];
            if (target == -1) target = cur;
            if (cur == target) {
                ns[i]  = target;
                nst[i] = strides_[src];
            } else {
                CPPT_CHECK(cur == 1, "expand: only size-1 dimensions can be expanded");
                ns[i]  = target;
                nst[i] = 0;  // stride-0 broadcast
            }
        }
    }
    return make_view_(storage_, offset_, std::move(ns), std::move(nst), dtype_);
}

Tensor Tensor::as_strided(std::vector<int64_t> sizes, std::vector<int64_t> strides,
                          int64_t storage_offset) const {
    CPPT_CHECK(sizes.size() == strides.size(), "as_strided: sizes/strides rank mismatch");
    return make_view_(storage_, storage_offset, DimVector(sizes), DimVector(strides), dtype_);
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    Tensor out = empty_dims_(sizes_, dtype_, device());
    copy_into_contiguous(out.data_ptr(), *this);
    return out;
}

Tensor Tensor::clone() const {
    Tensor out = empty_dims_(sizes_, dtype_, device());
    copy_into_contiguous(out.data_ptr(), *this);
    return out;
}

// ---------------------------------------------------------------------------
// Broadcasting helpers
// ---------------------------------------------------------------------------

DimVector broadcast_shapes(const DimVector& a, const DimVector& b) {
    const int na = static_cast<int>(a.size());
    const int nb = static_cast<int>(b.size());
    const int n = std::max(na, nb);
    DimVector out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int64_t da = (i < n - na) ? 1 : a[i - (n - na)];
        const int64_t db = (i < n - nb) ? 1 : b[i - (n - nb)];
        CPPT_CHECK(da == db || da == 1 || db == 1, "broadcast: incompatible shapes");
        out[i] = std::max(da, db);
    }
    return out;
}

bool can_broadcast_to(const DimVector& from, const DimVector& to) {
    const int nf = static_cast<int>(from.size());
    const int nt = static_cast<int>(to.size());
    if (nf > nt) return false;
    for (int i = 0; i < nf; ++i) {
        const int64_t f = from[nf - 1 - i];
        const int64_t t = to[nt - 1 - i];
        if (f != t && f != 1) return false;
    }
    return true;
}

Tensor broadcast_to(const Tensor& t, const DimVector& shape) {
    CPPT_CHECK(can_broadcast_to(t.sizes(), shape), "broadcast_to: cannot broadcast to shape");
    return t.expand(shape.to_vector());
}

// ---------------------------------------------------------------------------
// Autograd
// ---------------------------------------------------------------------------

Tensor& Tensor::set_requires_grad(bool requires_grad) {
    if (requires_grad) {
        CPPT_CHECK(dtype_ == DType::Float32, "set_requires_grad: only float tensors can require grad");
        requires_grad_ = true;
        if (!autograd_) autograd_ = std::make_shared<AutogradMeta>();
    } else {
        requires_grad_ = false;
        autograd_.reset();
    }
    return *this;
}

Tensor Tensor::grad() const {
    return autograd_ ? autograd_->grad : Tensor();
}

void Tensor::zero_grad() {
    if (autograd_) autograd_->grad = Tensor();
}

Tensor Tensor::detach() const {
    return make_view_(storage_, offset_, sizes_, strides_, dtype_);
}

bool Tensor::is_leaf() const {
    return requires_grad_ && (!autograd_ || !autograd_->grad_fn);
}

}  // namespace cppt