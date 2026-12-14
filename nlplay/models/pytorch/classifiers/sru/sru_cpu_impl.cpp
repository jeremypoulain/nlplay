#include <torch/extension.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

// glibc's vector math library (libmvec) provides SIMD versions of these functions, but <math.h> only advertises them to
// the vectorizer under -ffast-math. Declaring them here lets GCC vectorize the per-step loop below while keeping IEEE
// semantics: libmvec handles NaN/Inf like the scalar functions and stays within a few ulp of them.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__GLIBC__) && !defined(__FAST_MATH__)
extern "C" {
__attribute__((__simd__("notinbranch"))) float expf(float) noexcept;
__attribute__((__simd__("notinbranch"))) float tanhf(float) noexcept;
__attribute__((__simd__("notinbranch"))) double exp(double) noexcept;
__attribute__((__simd__("notinbranch"))) double tanh(double) noexcept;
}
#endif

namespace {

template <typename scalar_t>
inline scalar_t sigmoid(scalar_t x) {
    return scalar_t(1) / (scalar_t(1) + std::exp(-x));
}

template <int ACTIVATION, typename scalar_t>
inline scalar_t apply_activation(scalar_t x) {
    if (ACTIVATION == 1) {
        return std::tanh(x);
    } else if (ACTIVATION == 2) {
        return (x > scalar_t(0)) ? x : scalar_t(0);
    } else if (ACTIVATION == 3) {
        return scalar_t(1.0507009873554804934193349852946) * (
            (x > scalar_t(0)) ? x : scalar_t(1.6732632423543772848170429916717) * (std::exp(x) - scalar_t(1))
        );
    }
    return x;
}

//  One time step for the columns [begin, end), which share a batch entry and direction.
//  The options are template parameters so that the loop has no branches and can be vectorized.
//  K: number of sub-matrices in U; SKIP: 0 = no skip term, 1 = scaled x, 2 = u[3]
template <typename scalar_t, int ACTIVATION, bool IS_CUSTOM, int64_t K, int SKIP>
inline void sru_cpu_forward_step(
        scalar_t* __restrict__ h_row,
        scalar_t* __restrict__ c_ptr,
        const scalar_t* __restrict__ U_row,
        const scalar_t* __restrict__ x_row,
        const scalar_t* __restrict__ V_row,
        const scalar_t* __restrict__ forget_w_ptr,
        const scalar_t* __restrict__ reset_w_ptr,
        const scalar_t* __restrict__ forget_b_ptr,
        const scalar_t* __restrict__ reset_b_ptr,
        const int64_t begin,
        const int64_t end,
        const int64_t j_offset,
        const scalar_t scale_x) {

    #pragma omp simd
    for (int64_t col = begin; col < end; col++) {
        const int64_t j = col - j_offset;  // index into the per-feature parameters

        // U[l,i,j,*]
        const scalar_t* u = U_row + col * K;
        const scalar_t u0 = u[0];
        const scalar_t u1 = u[1];
        const scalar_t u2 = u[2];

        // V[l,i,j,*]
        const scalar_t fw = IS_CUSTOM ? V_row[col * 2] : forget_w_ptr[j];
        const scalar_t rw = IS_CUSTOM ? V_row[col * 2 + 1] : reset_w_ptr[j];

        const scalar_t prev_c = c_ptr[col];

        // forget gate
        const scalar_t fg = sigmoid(u1 + fw * prev_c + forget_b_ptr[j]);
        // reset gate
        const scalar_t rg = sigmoid(u2 + rw * prev_c + reset_b_ptr[j]);

        const scalar_t c_val = (prev_c - u0) * fg + u0;  // prev_c * fg + u0 * (1 - fg);
        const scalar_t gc_val = apply_activation<ACTIVATION>(c_val);

        const scalar_t x_val = (SKIP == 2) ? u[K - 1] : ((SKIP == 1) ? x_row[col] * scale_x : scalar_t(0));
        const scalar_t h_val = (gc_val - x_val) * rg + x_val;  // gc_val * rg + x_val * (1 - rg);

        h_row[col] = h_val;
        c_ptr[col] = c_val;
    }
}

//  Shared by the unidirectional (bidir = 1) and bidirectional (bidir = 2) forward passes.
//  Every column (batch entry, direction, hidden unit) is an independent recurrence over time, so columns are split
//  across threads and each thread walks its own columns through the whole sequence. Within a thread the time loop is
//  outermost so that each step reads a contiguous slice of U.
template <typename scalar_t, int ACTIVATION, bool IS_CUSTOM, int64_t K, int SKIP>
void sru_cpu_forward_kernel(
        scalar_t* h_ptr,
        scalar_t* c_ptr,
        const scalar_t* U_ptr,
        const scalar_t* x_ptr,
        const scalar_t* weight_c_ptr,
        const scalar_t* bias_ptr,
        const bool* pad_ptr,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t bidir,
        const scalar_t scale_x) {

    const int64_t width = hidden_size * bidir;  // columns per batch entry
    const int64_t ncols = batch_size * width;
    const int64_t ncols_u = ncols * K;
    const scalar_t* forget_w_ptr = weight_c_ptr;
    const scalar_t* reset_w_ptr = weight_c_ptr + width;
    const scalar_t* forget_b_ptr = bias_ptr;
    const scalar_t* reset_b_ptr = bias_ptr + width;

    const int64_t grain_size = std::max<int64_t>(16, at::internal::GRAIN_SIZE / std::max<int64_t>(length, 1));

    at::parallel_for(0, ncols, grain_size, [&](int64_t begin, int64_t end) {
        for (int64_t step = 0; step < length; step++) {
            // [begin, end) is visited in segments of columns sharing one batch entry and direction, so the time
            // index and the pad check are resolved once per segment.
            for (int64_t seg_begin = begin; seg_begin < end; ) {
                const int64_t group = seg_begin / hidden_size;
                const int64_t seg_end = std::min(end, (group + 1) * hidden_size);
                const int64_t i = group / bidir;
                const bool reverse = (group % bidir) == 1;
                const int64_t l = reverse ? (length - step - 1) : step;

                scalar_t* h_row = h_ptr + l * ncols;
                if (pad_ptr && pad_ptr[l * batch_size + i]) {
                    // pad token: output 0 and carry the cell state over unchanged
                    std::fill(h_row + seg_begin, h_row + seg_end, scalar_t(0));
                } else {
                    sru_cpu_forward_step<scalar_t, ACTIVATION, IS_CUSTOM, K, SKIP>(
                        h_row,
                        c_ptr,
                        U_ptr + l * ncols_u,
                        (SKIP == 1) ? (x_ptr + l * ncols) : nullptr,
                        IS_CUSTOM ? (weight_c_ptr + l * ncols * 2) : nullptr,
                        forget_w_ptr,
                        reset_w_ptr,
                        forget_b_ptr,
                        reset_b_ptr,
                        seg_begin,
                        seg_end,
                        i * width,
                        scale_x);
                }
                seg_begin = seg_end;
            }
        }
    });
}

// Calls fn(std::integral_constant<T, v>{}) for the value v in Values... that equals value.
template <typename T, T... Values, typename Fn>
void dispatch_constant(const T value, Fn&& fn) {
    const bool found = ((value == Values ? (fn(std::integral_constant<T, Values>{}), true) : false) || ...);
    TORCH_CHECK(found, "unsupported SRU CPU kernel option: ", value);
}

std::vector<at::Tensor> sru_cpu_forward(
        const at::Tensor & U,
        const at::Tensor & x,
        const at::Tensor & weight_c,
        const at::Tensor & bias,
        const at::Tensor & c_init,
        const at::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t bidir,
        const int64_t k,
        const int64_t activation_type,
        const bool has_skip_term,
        const double scale_x,
        const bool is_custom) {

    TORCH_CHECK(k == 3 || k == 4, "k must be 3 or 4, got ", k);
    for (const auto* t : {&U, &x, &weight_c, &bias, &c_init}) {
        TORCH_CHECK(t->is_contiguous(), "SRU CPU kernel expects contiguous tensors");
        TORCH_CHECK(t->scalar_type() == U.scalar_type(), "SRU CPU kernel expects tensors of a single dtype");
    }
    TORCH_CHECK(mask_pad.numel() == 0 ||
                (mask_pad.is_contiguous() && mask_pad.scalar_type() == at::kBool &&
                 mask_pad.dim() == 2 && mask_pad.size(0) == length && mask_pad.size(1) == batch_size),
                "mask_pad must be a contiguous bool tensor of shape (length, batch_size), got shape ",
                mask_pad.sizes());

    const int64_t width = hidden_size * bidir;
    auto h = at::empty({length, batch_size, width}, U.options());
    auto c = c_init.clone();
    const bool* pad_ptr = (mask_pad.numel() == 0) ? nullptr : mask_pad.data_ptr<bool>();

    // skip term: 0 = none, 1 = x * scale_x, 2 = U[..., 3]
    const int skip = has_skip_term ? ((k == 4) ? 2 : 1) : 0;

    AT_DISPATCH_FLOATING_TYPES(U.scalar_type(), "sru_cpu_forward", ([&] {
        dispatch_constant<int64_t, 0, 1, 2, 3>(activation_type, [&](auto activation) {
        dispatch_constant<bool, false, true>(is_custom, [&](auto custom) {
        dispatch_constant<int64_t, 3, 4>(k, [&](auto k_) {
        dispatch_constant<int, 0, 1, 2>(skip, [&](auto skip_) {
            sru_cpu_forward_kernel<scalar_t, activation, custom, k_, skip_>(
                h.data_ptr<scalar_t>(),
                c.data_ptr<scalar_t>(),
                U.data_ptr<scalar_t>(),
                x.data_ptr<scalar_t>(),
                weight_c.data_ptr<scalar_t>(),
                bias.data_ptr<scalar_t>(),
                pad_ptr,
                length,
                batch_size,
                hidden_size,
                bidir,
                static_cast<scalar_t>(scale_x));
        });
        });
        });
        });
    }));
    return {h, c};
}

}  // namespace

//  unidirectional forward()
//  k: the number of sub-matrices in grouped multiplication
//  U: the result of grouped multiplication
//  The size of U is [length, batch_size, hidden_size, k]
std::vector<at::Tensor> cpu_forward(
        const at::Tensor & U,
        const at::Tensor & x,
        const at::Tensor & weight_c,
        const at::Tensor & bias,
        const at::Tensor & c_init,
        const at::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const bool has_skip_term,
        const double scale_x,
        const bool is_custom) {
    return sru_cpu_forward(U, x, weight_c, bias, c_init, mask_pad, length, batch_size, hidden_size, 1, k,
                           activation_type, has_skip_term, scale_x, is_custom);
}

//  bidirectional forward()
//  The size of U is [length, batch_size, 2*hidden_size, k]
std::vector<at::Tensor> cpu_bi_forward(
        const at::Tensor & U,
        const at::Tensor & x,
        const at::Tensor & weight_c,
        const at::Tensor & bias,
        const at::Tensor & c_init,
        const at::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const bool has_skip_term,
        const double scale_x,
        const bool is_custom) {
    return sru_cpu_forward(U, x, weight_c, bias, c_init, mask_pad, length, batch_size, hidden_size, 2, k,
                           activation_type, has_skip_term, scale_x, is_custom);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cpu_forward", &cpu_forward, "SRU forward (CPU version)");
  m.def("cpu_bi_forward", &cpu_bi_forward, "SRU bidirectional forward (CPU version)");
}
