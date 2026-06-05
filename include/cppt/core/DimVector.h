#pragma once
// Small inline vector for tensor shapes/strides. Holds up to kInline dims inline
// (no heap); larger ranks spill to a heap buffer. int64_t is trivially copyable,
// so storage is managed with plain copies — no element ctors/dtors. This removes
// the two per-Tensor heap allocations (sizes_ + strides_) that std::vector forced
// on every op/view, which dominate small-op latency.
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace cppt {

class DimVector {
public:
    using value_type = int64_t;
    using size_type = std::size_t;
    using iterator = int64_t*;
    using const_iterator = const int64_t*;

    static constexpr size_type kInline = 5;  // covers the vast majority of tensor ranks

    DimVector() noexcept : data_(inline_), size_(0), capacity_(kInline) {}

    DimVector(std::initializer_list<int64_t> init) : DimVector() {
        assign(init.begin(), init.end());
    }
    explicit DimVector(size_type count) : DimVector() { resize(count); }
    DimVector(size_type count, int64_t value) : DimVector() { resize(count, value); }
    explicit DimVector(const std::vector<int64_t>& v) : DimVector() {
        assign(v.data(), v.data() + v.size());
    }

    DimVector(const DimVector& o) : DimVector() { assign(o.begin(), o.end()); }
    DimVector(DimVector&& o) noexcept : DimVector() { move_from(o); }

    DimVector& operator=(const DimVector& o) {
        if (this != &o) assign(o.begin(), o.end());
        return *this;
    }
    DimVector& operator=(DimVector&& o) noexcept {
        if (this != &o) { reset(); move_from(o); }
        return *this;
    }

    ~DimVector() { if (!is_inline()) delete[] data_; }

    size_type size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    int64_t& operator[](size_type i) noexcept { return data_[i]; }
    const int64_t& operator[](size_type i) const noexcept { return data_[i]; }
    int64_t& at(size_type i) { range_check(i); return data_[i]; }
    const int64_t& at(size_type i) const { range_check(i); return data_[i]; }
    int64_t& front() noexcept { return data_[0]; }
    const int64_t& front() const noexcept { return data_[0]; }
    int64_t& back() noexcept { return data_[size_ - 1]; }
    const int64_t& back() const noexcept { return data_[size_ - 1]; }
    int64_t* data() noexcept { return data_; }
    const int64_t* data() const noexcept { return data_; }

    iterator begin() noexcept { return data_; }
    iterator end() noexcept { return data_ + size_; }
    const_iterator begin() const noexcept { return data_; }
    const_iterator end() const noexcept { return data_ + size_; }
    const_iterator cbegin() const noexcept { return data_; }
    const_iterator cend() const noexcept { return data_ + size_; }

    void clear() noexcept { size_ = 0; }
    void push_back(int64_t v) {
        if (size_ == capacity_) grow(size_ + 1);
        data_[size_++] = v;
    }
    void pop_back() noexcept { --size_; }
    void reserve(size_type n) { if (n > capacity_) grow(n); }
    void resize(size_type n) { resize(n, 0); }
    void resize(size_type n, int64_t v) {
        if (n > capacity_) grow(n);
        for (size_type i = size_; i < n; ++i) data_[i] = v;
        size_ = n;
    }
    void assign(const int64_t* first, const int64_t* last) {
        const size_type n = static_cast<size_type>(last - first);
        if (n > capacity_) grow(n);
        for (size_type i = 0; i < n; ++i) data_[i] = first[i];
        size_ = n;
    }
    iterator insert(const_iterator pos, int64_t v) {
        const size_type idx = static_cast<size_type>(pos - data_);
        if (size_ == capacity_) grow(size_ + 1);
        for (size_type i = size_; i > idx; --i) data_[i] = data_[i - 1];
        data_[idx] = v;
        ++size_;
        return data_ + idx;
    }
    iterator erase(const_iterator pos) {
        const size_type idx = static_cast<size_type>(pos - data_);
        for (size_type i = idx; i + 1 < size_; ++i) data_[i] = data_[i + 1];
        --size_;
        return data_ + idx;
    }

    // Drop-in compatibility with std::vector<int64_t> for the public API surface
    // (factories/views take std::vector by value; callers compare against it).
    operator std::vector<int64_t>() const { return std::vector<int64_t>(data_, data_ + size_); }
    std::vector<int64_t> to_vector() const { return std::vector<int64_t>(data_, data_ + size_); }

    friend bool operator==(const DimVector& a, const DimVector& b) {
        if (a.size_ != b.size_) return false;
        for (size_type i = 0; i < a.size_; ++i)
            if (a.data_[i] != b.data_[i]) return false;
        return true;
    }
    friend bool operator!=(const DimVector& a, const DimVector& b) { return !(a == b); }
    friend bool operator==(const DimVector& a, const std::vector<int64_t>& b) {
        if (a.size_ != b.size()) return false;
        for (size_type i = 0; i < a.size_; ++i)
            if (a.data_[i] != b[i]) return false;
        return true;
    }
    friend bool operator==(const std::vector<int64_t>& a, const DimVector& b) { return b == a; }
    friend bool operator!=(const DimVector& a, const std::vector<int64_t>& b) { return !(a == b); }
    friend bool operator!=(const std::vector<int64_t>& a, const DimVector& b) { return !(b == a); }

private:
    bool is_inline() const noexcept { return data_ == inline_; }
    void range_check(size_type i) const {
        if (i >= size_) throw std::out_of_range("DimVector::at out of range");
    }
    void reset() noexcept {
        if (!is_inline()) delete[] data_;
        data_ = inline_;
        size_ = 0;
        capacity_ = kInline;
    }
    void move_from(DimVector& o) noexcept {
        if (o.is_inline()) {
            for (size_type i = 0; i < o.size_; ++i) inline_[i] = o.inline_[i];
            data_ = inline_;
            size_ = o.size_;
            capacity_ = kInline;
        } else {
            data_ = o.data_;
            size_ = o.size_;
            capacity_ = o.capacity_;
            o.data_ = o.inline_;
            o.size_ = 0;
            o.capacity_ = kInline;
        }
    }
    void grow(size_type min_cap) {
        size_type newcap = capacity_ * 2;
        if (newcap < min_cap) newcap = min_cap;
        if (newcap < kInline) newcap = kInline;
        int64_t* nd = new int64_t[newcap];
        for (size_type i = 0; i < size_; ++i) nd[i] = data_[i];
        if (!is_inline()) delete[] data_;
        data_ = nd;
        capacity_ = newcap;
    }

    int64_t inline_[kInline];
    int64_t* data_;
    size_type size_;
    size_type capacity_;
};

}  // namespace cppt