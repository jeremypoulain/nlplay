#include <torch/types.h>

#include <ATen/AccumulateType.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <initializer_list>
#include <limits>

namespace {

// Each thread runs a long dependency chain over time, so the work is latency bound for small batches. Smaller blocks
// spread the columns over more multiprocessors; 256 was measured faster than 512 for small batches and equal for
// large ones (#pragma unroll on the time loop was slower).
constexpr int kThreads = 256;

// Loads are converted to acc_t (float for half and bfloat16) and all arithmetic, including the
// gradients accumulated over time, is done in acc_t.
template <typename scalar_t>
using acc_type = at::acc_type<scalar_t, /*is_cuda=*/true>;

template <typename acc_t>
__forceinline__ __device__ acc_t sigmoidf(acc_t x) {
    return acc_t(1) / (acc_t(1) + exp(-x));
}

template <typename acc_t>
__forceinline__ __device__ acc_t calc_activation(int type, acc_t x)
{
    return type ? tanh(x) : x;
}

template <typename acc_t>
__forceinline__ __device__ acc_t calc_grad_activation(int type, acc_t x)
{
    return type ? (acc_t(1) - x * x) : acc_t(1);
}

//  One thread per column (batch entry, direction, hidden unit), walking the sequence. In the bidirectional case
//  (bidir = 2) the second half of each batch entry's columns is the reverse direction and walks the sequence
//  backwards.
//  k: the number of sub-matrices in grouped multiplication; u is [len, batch, bidir*d, k]
//  skip_type: 0 = no skip term, 1 = skip term from x (k = 3), 2 = skip term from u[..., 3] (k = 4)
//  c receives the cell state of every step, which backward needs, in the accumulation type (float for float16 /
//  bfloat16 weights) so backward recomputes the gates from the exact state the forward pass used; it is null for
//  inference, where only the final state (c_final, [batch, bidir*d]) is written.
//  u_t is the dtype of u (and of grad_u in backward), scalar_t the dtype of every other tensor: under autocast u comes
//  out of the matrix products in float16 or bfloat16 and is read as is, while the recurrence runs in float32.
//  Every element of h (backward: grad_u, grad_x and the custom grad_wc) is written, pad steps included, so the
//  caller can allocate them uninitialized.
template <typename scalar_t, typename u_t>
__global__ void sru_cuda_forward_kernel(
                        scalar_t* __restrict__ h,
                        acc_type<scalar_t>* __restrict__ c,
                        scalar_t* __restrict__ c_final,
                        const u_t* __restrict__ u,
                        const scalar_t* __restrict__ x,
                        const scalar_t* __restrict__ weight_c,
                        const scalar_t* __restrict__ bias,
                        const scalar_t* __restrict__ init,
                        const scalar_t* __restrict__ mask_c,
                        const unsigned char* __restrict__ mask_pad,
                        const int len,
                        const int batch,
                        const int d,
                        const int bidir,
                        const int k,
                        const int activation_type,
                        const int skip_type,
                        const int is_custom)
{
    using acc_t = acc_type<scalar_t>;

    const int width = d*bidir;  // columns per batch entry
    const int ncols = batch*width;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols) return;

    const int j = col % width;  // index into the per-feature parameters
    const int64_t ncols_u = int64_t(ncols)*k;

    // the reverse direction starts at the last time step and moves backwards
    const bool flip = j >= d;
    const int64_t first = flip ? (len - 1) : 0;
    const int64_t dir = flip ? -1 : 1;

    const acc_t shared_wc1 = is_custom ? acc_t(0) : acc_t(weight_c[j]);
    const acc_t shared_wc2 = is_custom ? acc_t(0) : acc_t(weight_c[j + width]);
    const acc_t bias1 = bias[j];
    const acc_t bias2 = bias[j + width];
    const acc_t mask = (mask_c == nullptr) ? acc_t(1) : acc_t(mask_c[col]);
    acc_t cur = init[col];

    // skip_type 2 reads the skip term from u[..., 3]
    const u_t* up = u + first*ncols_u + int64_t(col)*k;
    const scalar_t* xp = (skip_type == 1) ? (x + first*ncols + col) : nullptr;
    const scalar_t* vp = is_custom ? (weight_c + first*ncols*2 + int64_t(col)*2) : nullptr;
    const unsigned char* pad_p = (mask_pad == nullptr) ? nullptr : (mask_pad + first*batch + col/width);
    acc_type<scalar_t>* cp = (c == nullptr) ? nullptr : (c + first*ncols + col);
    scalar_t* hp = h + first*ncols + col;

    for (int cnt = 0; cnt < len; ++cnt)
    {
        if ((pad_p == nullptr) || !(*pad_p)) {
            const acc_t u0 = up[0];
            const acc_t u1 = up[1];
            const acc_t u2 = up[2];
            const acc_t wc1 = is_custom ? acc_t(vp[0]) : shared_wc1;
            const acc_t wc2 = is_custom ? acc_t(vp[1]) : shared_wc2;

            const acc_t x_val = (skip_type == 1) ? acc_t(*xp) : ((skip_type == 2) ? acc_t(up[3]) : acc_t(0));
            const acc_t g1 = sigmoidf(u1 + wc1*cur + bias1);
            const acc_t g2 = sigmoidf(u2 + wc2*cur + bias2);
            cur = (cur-u0)*g1 + u0;
            const acc_t val = calc_activation(activation_type, cur);
            *hp = skip_type ? ((val - x_val) * mask * g2 + x_val) : (val * mask * g2);
        } else {
            *hp = scalar_t(0);  // pad tokens output 0 and carry c over
        }
        if (cp) {
            *cp = cur;  // useful for backward
            cp += dir*ncols;
        }
        up += dir*ncols_u;
        hp += dir*ncols;
        if (skip_type == 1) xp += dir*ncols;
        if (pad_p) pad_p += dir*batch;
        if (is_custom) vp += dir*ncols*2;
    }
    c_final[col] = cur;
}

//  Walks each column in the opposite order of sru_cuda_forward_kernel and backpropagates through time.
template <typename scalar_t, typename u_t>
__global__ void sru_cuda_backward_kernel(
                        u_t* __restrict__ grad_u,
                        scalar_t* __restrict__ grad_x,
                        scalar_t* __restrict__ grad_wc,
                        scalar_t* __restrict__ grad_bias,
                        scalar_t* __restrict__ grad_init,
                        const u_t* __restrict__ u,
                        const scalar_t* __restrict__ x,
                        const scalar_t* __restrict__ weight_c,
                        const scalar_t* __restrict__ bias,
                        const scalar_t* __restrict__ init,
                        const scalar_t* __restrict__ mask_c,
                        const unsigned char* __restrict__ mask_pad,
                        const acc_type<scalar_t>* __restrict__ c,
                        const scalar_t* __restrict__ grad_h,
                        const scalar_t* __restrict__ grad_last,
                        const int len,
                        const int batch,
                        const int d,
                        const int bidir,
                        const int k,
                        const int activation_type,
                        const int skip_type,
                        const int is_custom)
{
    using acc_t = acc_type<scalar_t>;

    const int width = d*bidir;
    const int ncols = batch*width;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols) return;

    const int j = col % width;
    const int64_t ncols_u = int64_t(ncols)*k;

    // start from the last step of the forward pass: len-1 for the forward direction, 0 for the reverse one
    const bool flip = j >= d;
    const int64_t first = flip ? 0 : (len - 1);
    const int64_t dir = flip ? 1 : -1;

    const acc_t shared_wc1 = is_custom ? acc_t(0) : acc_t(weight_c[j]);
    const acc_t shared_wc2 = is_custom ? acc_t(0) : acc_t(weight_c[j + width]);
    const acc_t bias1 = bias[j];
    const acc_t bias2 = bias[j + width];
    const acc_t mask = (mask_c == nullptr) ? acc_t(1) : acc_t(mask_c[col]);
    acc_t gwc1 = 0;
    acc_t gwc2 = 0;
    acc_t gbias1 = 0;
    acc_t gbias2 = 0;
    acc_t cur = grad_last[col];

    const u_t* up = u + first*ncols_u + int64_t(col)*k;
    const scalar_t* xp = (skip_type == 1) ? (x + first*ncols + col) : nullptr;
    const scalar_t* vp = is_custom ? (weight_c + first*ncols*2 + int64_t(col)*2) : nullptr;
    scalar_t* gvp = is_custom ? (grad_wc + first*ncols*2 + int64_t(col)*2) : nullptr;
    const acc_type<scalar_t>* cp = c + first*ncols + col;
    const scalar_t* ghp = grad_h + first*ncols + col;
    const unsigned char* pad_p = (mask_pad == nullptr) ? nullptr : (mask_pad + first*batch + col/width);
    u_t* gup = grad_u + first*ncols_u + int64_t(col)*k;
    scalar_t* gxp = (skip_type == 1) ? (grad_x + first*ncols + col) : nullptr;

    for (int cnt = 0; cnt < len; ++cnt)
    {
        if ((pad_p == nullptr) || !(*pad_p)) {
            // c of the previous forward step, which is the next one visited here
            const acc_t prev_c_val = (cnt < len-1) ? acc_t(*(cp + dir*ncols)) : acc_t(init[col]);
            const acc_t cp_val = *cp;
            const acc_t u0 = up[0];
            const acc_t u1 = up[1];
            const acc_t u2 = up[2];
            const acc_t wc1 = is_custom ? acc_t(vp[0]) : shared_wc1;
            const acc_t wc2 = is_custom ? acc_t(vp[1]) : shared_wc2;

            const acc_t x_val = (skip_type == 1) ? acc_t(*xp) : ((skip_type == 2) ? acc_t(up[3]) : acc_t(0));
            const acc_t gh_val = *ghp;
            const acc_t g1 = sigmoidf(u1 + wc1*prev_c_val + bias1);
            const acc_t g2 = sigmoidf(u2 + wc2*prev_c_val + bias2);
            const acc_t c_val = calc_activation(activation_type, cp_val);

            // h = c*g2 + x*(1-g2) = (c-x)*g2 + x
            // c = c'*g1 + u0*(1-g1) = (c'-u0)*g1 + u0

            // gradient with respect to values in the second gate g2
            const acc_t gg2 = gh_val*(c_val-x_val)*mask*(g2*(acc_t(1)-g2));
            gbias2 += gg2;

            // gradient with respect to c[t]
            const acc_t tmp = g2*calc_grad_activation(activation_type, c_val);
            const acc_t gc = gh_val*mask*tmp + cur;

            // gradient with respect to values in the first gate g1
            const acc_t gg1 = gc*(prev_c_val-u0)*(g1*(acc_t(1)-g1));
            gbias1 += gg1;

            // per-step gradients of the custom weights, the shared weights sum them over time
            if (is_custom) {
                gvp[0] = gg1*prev_c_val;
                gvp[1] = gg2*prev_c_val;
            } else {
                gwc1 += gg1*prev_c_val;
                gwc2 += gg2*prev_c_val;
            }

            // gradient with respect to c[t-1]
            cur = gc*g1 + gg1*wc1 + gg2*wc2;

            // gradient with respect to U
            gup[0] = gc*(acc_t(1)-g1);
            gup[1] = gg1;
            gup[2] = gg2;

            // gradient with respect to x[t]
            const acc_t gx = gh_val*(acc_t(1)-g2*mask);
            if (skip_type == 1)
                *gxp = gx;
            if (k == 4)  // u[..., 3] is the skip term (skip_type 2) or unused
                gup[3] = (skip_type == 2) ? gx : acc_t(0);
        } else {
            // pad tokens: no gradient
            for (int i = 0; i < k; ++i) gup[i] = u_t(0);
            if (skip_type == 1) *gxp = scalar_t(0);
            if (is_custom) {
                gvp[0] = scalar_t(0);
                gvp[1] = scalar_t(0);
            }
        }

        up += dir*ncols_u;
        cp += dir*ncols;
        gup += dir*ncols_u;
        ghp += dir*ncols;
        if (skip_type == 1) {
            xp += dir*ncols;
            gxp += dir*ncols;
        }
        if (pad_p) pad_p += dir*batch;
        if (is_custom) {
            vp += dir*ncols*2;
            gvp += dir*ncols*2;
        }
    }

    // per-column partial sums; the caller reduces them over the batch
    if (!is_custom) {
        grad_wc[col] = gwc1;
        grad_wc[col + ncols] = gwc2;
    }
    grad_bias[col] = gbias1;
    grad_bias[col + ncols] = gbias2;
    grad_init[col] = cur;
}

template <typename T>
struct type_tag { using type = T; };

// Calls fn(type_tag<scalar_t>, type_tag<u_t>): u_t, the dtype of U, is scalar_t, or float16 / bfloat16 with
// scalar_t = float (the projections of an autocast region feeding a float32 recurrence).
template <typename Fn>
void dispatch_dtypes(const torch::Tensor & U, const torch::Tensor & weight_c, Fn&& fn) {
    if (U.scalar_type() == weight_c.scalar_type()) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, U.scalar_type(), "sru_cuda", ([&] {
            fn(type_tag<scalar_t>{}, type_tag<scalar_t>{});
        }));
        return;
    }
    TORCH_CHECK(weight_c.scalar_type() == at::kFloat
                && (U.scalar_type() == at::kHalf || U.scalar_type() == at::kBFloat16),
                "SRU CUDA kernel: U must have the dtype of the weights, or be float16 / bfloat16 with float32 weights, "
                "got U ", U.scalar_type(), " and weights ", weight_c.scalar_type());
    AT_DISPATCH_REDUCED_FLOATING_TYPES(U.scalar_type(), "sru_cuda_autocast", ([&] {
        fn(type_tag<float>{}, type_tag<scalar_t>{});
    }));
}

// Every tensor but U (and grad_u) must have the dtype of the weights.
void check_dtypes(const torch::Tensor & weight_c, std::initializer_list<const torch::Tensor*> tensors) {
    for (const torch::Tensor* t : tensors) {
        TORCH_CHECK(t->numel() == 0 || t->scalar_type() == weight_c.scalar_type(),
                    "SRU CUDA kernel: expected ", weight_c.scalar_type(), " tensors, got ", t->scalar_type());
    }
}

// The per-step cell state c is the exception: it is stored in the accumulation type (float for float16 /
// bfloat16 weights, the weight dtype otherwise), as the forward kernel writes it unrounded.
void check_c_dtype(const torch::Tensor & weight_c, const torch::Tensor & c) {
    if (c.numel() == 0) return;
    const auto expected = (weight_c.scalar_type() == at::kHalf || weight_c.scalar_type() == at::kBFloat16)
                              ? at::kFloat
                              : weight_c.scalar_type();
    TORCH_CHECK(c.scalar_type() == expected,
                "SRU CUDA kernel: expected c in the accumulation dtype ", expected, ", got ", c.scalar_type());
}

dim3 num_blocks(const int64_t batch_size, const int64_t hidden_size, const int64_t bidir) {
    const int64_t total = batch_size * hidden_size * bidir;
    TORCH_CHECK(total <= std::numeric_limits<int>::max(), "SRU CUDA kernel: batch_size * output size is too large");
    // at least one block so that an empty batch is still a valid launch
    return dim3(static_cast<unsigned int>(std::max<int64_t>((total + kThreads - 1) / kThreads, 1)));
}

void launch_forward(
        torch::Tensor & h,
        torch::Tensor & c,
        torch::Tensor & c_final,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t bidir,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {

    const c10::cuda::CUDAGuard device_guard(U.device());
    const dim3 blocks = num_blocks(batch_size, hidden_size, bidir);
    check_dtypes(weight_c, {&h, &c_final, &x, &bias, &c_init, &mask_c});
    check_c_dtype(weight_c, c);

    dispatch_dtypes(U, weight_c, [&](auto scalar_tag, auto u_tag) {
        using scalar_t = typename decltype(scalar_tag)::type;
        using u_t = typename decltype(u_tag)::type;
        sru_cuda_forward_kernel<scalar_t, u_t><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            h.data_ptr<scalar_t>(),
            c.numel() ? c.data_ptr<acc_type<scalar_t>>() : nullptr,
            c_final.data_ptr<scalar_t>(),
            U.data_ptr<u_t>(),
            x.numel() ? x.data_ptr<scalar_t>() : nullptr,
            weight_c.data_ptr<scalar_t>(),
            bias.data_ptr<scalar_t>(),
            c_init.data_ptr<scalar_t>(),
            mask_c.numel() ? mask_c.data_ptr<scalar_t>() : nullptr,
            mask_pad.numel() ? mask_pad.data_ptr<unsigned char>() : nullptr,
            length,
            batch_size,
            hidden_size,
            bidir,
            k,
            activation_type,
            skip_type,
            is_custom);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}

void launch_backward(
        torch::Tensor & grad_u,
        torch::Tensor & grad_x,
        torch::Tensor & grad_wc,
        torch::Tensor & grad_bias,
        torch::Tensor & grad_init,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const torch::Tensor & c,
        const torch::Tensor & grad_h,
        const torch::Tensor & grad_last,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t bidir,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {

    const c10::cuda::CUDAGuard device_guard(U.device());
    const dim3 blocks = num_blocks(batch_size, hidden_size, bidir);
    TORCH_CHECK(grad_u.scalar_type() == U.scalar_type(), "SRU CUDA kernel: grad_u must have the dtype of U");
    check_dtypes(weight_c, {&grad_x, &grad_wc, &grad_bias, &grad_init, &x, &bias, &c_init, &mask_c, &grad_h,
                            &grad_last});
    check_c_dtype(weight_c, c);

    dispatch_dtypes(U, weight_c, [&](auto scalar_tag, auto u_tag) {
        using scalar_t = typename decltype(scalar_tag)::type;
        using u_t = typename decltype(u_tag)::type;
        sru_cuda_backward_kernel<scalar_t, u_t><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            grad_u.data_ptr<u_t>(),
            grad_x.numel() ? grad_x.data_ptr<scalar_t>() : nullptr,
            grad_wc.data_ptr<scalar_t>(),
            grad_bias.data_ptr<scalar_t>(),
            grad_init.data_ptr<scalar_t>(),
            U.data_ptr<u_t>(),
            x.numel() ? x.data_ptr<scalar_t>() : nullptr,
            weight_c.data_ptr<scalar_t>(),
            bias.data_ptr<scalar_t>(),
            c_init.data_ptr<scalar_t>(),
            mask_c.numel() ? mask_c.data_ptr<scalar_t>() : nullptr,
            mask_pad.numel() ? mask_pad.data_ptr<unsigned char>() : nullptr,
            c.data_ptr<acc_type<scalar_t>>(),
            grad_h.data_ptr<scalar_t>(),
            grad_last.data_ptr<scalar_t>(),
            length,
            batch_size,
            hidden_size,
            bidir,
            k,
            activation_type,
            skip_type,
            is_custom);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}

} //  end of namespace

//  unidirectional forward()
void sru_cuda_forward(
        torch::Tensor & h,
        torch::Tensor & c,
        torch::Tensor & c_final,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {
    launch_forward(h, c, c_final, U, x, weight_c, bias, c_init, mask_c, mask_pad,
                   length, batch_size, hidden_size, 1, k, activation_type, skip_type, is_custom);
}

//  bidirectional forward()
void sru_cuda_bi_forward(
        torch::Tensor & h,
        torch::Tensor & c,
        torch::Tensor & c_final,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {
    launch_forward(h, c, c_final, U, x, weight_c, bias, c_init, mask_c, mask_pad,
                   length, batch_size, hidden_size, 2, k, activation_type, skip_type, is_custom);
}

//  unidirectional backward()
void sru_cuda_backward(
        torch::Tensor & grad_u,
        torch::Tensor & grad_x,
        torch::Tensor & grad_wc,
        torch::Tensor & grad_bias,
        torch::Tensor & grad_init,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const torch::Tensor & c,
        const torch::Tensor & grad_h,
        const torch::Tensor & grad_last,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {
    launch_backward(grad_u, grad_x, grad_wc, grad_bias, grad_init, U, x, weight_c, bias, c_init, mask_c, mask_pad,
                    c, grad_h, grad_last, length, batch_size, hidden_size, 1, k, activation_type, skip_type, is_custom);
}

//  bidirectional backward()
void sru_cuda_bi_backward(
        torch::Tensor & grad_u,
        torch::Tensor & grad_x,
        torch::Tensor & grad_wc,
        torch::Tensor & grad_bias,
        torch::Tensor & grad_init,
        const torch::Tensor & U,
        const torch::Tensor & x,
        const torch::Tensor & weight_c,
        const torch::Tensor & bias,
        const torch::Tensor & c_init,
        const torch::Tensor & mask_c,
        const torch::Tensor & mask_pad,
        const torch::Tensor & c,
        const torch::Tensor & grad_h,
        const torch::Tensor & grad_last,
        const int64_t length,
        const int64_t batch_size,
        const int64_t hidden_size,
        const int64_t k,
        const int64_t activation_type,
        const int64_t skip_type,
        const int64_t is_custom) {
    launch_backward(grad_u, grad_x, grad_wc, grad_bias, grad_init, U, x, weight_c, bias, c_init, mask_c, mask_pad,
                    c, grad_h, grad_last, length, batch_size, hidden_size, 2, k, activation_type, skip_type, is_custom);
}
