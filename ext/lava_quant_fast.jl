# Fast 32-bit coalesced, multi-token (Val(T)) warp/subgroup quant kernels on Lava.
#
# Designed for NVIDIA 32-lane warps (Lava.device_subgroup_size == 32), falling back
# cleanly when subgroup_size != 32 or row_bytes is not 4-byte aligned.
#
# Key wins over generic _lq_gemv_kernel!:
#   1. Superblock weights are decoded ONCE in registers across all T tokens (Val(T)),
#      eliminating T× redundant VRAM weight reads during W(4)/W(8) verification.
#   2. Q4_K reads 5 UInt32 loads per lane per 256-element superblock (zero byte loads,
#      zero @synchronize barriers — pure Lava.subgroup_add).
#   3. Dual-output Q4_K Gate+Up+SwiGLU reads input X once and writes act = silu(g) * u
#      directly, saving 24 dispatches and 2*(T*FF) VRAM writes/reads per forward pass.
#   4. Q6_K and generic K/IQ-quant Val(T) kernels hoist weight decode outside the T loop.

@inline _lqf_can_warp() = Lava.device_subgroup_size(Lava.vk_context()) == 32

# Extract 6-bit (scale, min) for Q4_K sub-block idx (0..7) from 3 UInt32 scale words.
@inline function _lqf_q4k_scale_min(s0::UInt32, s1::UInt32, s2::UInt32, idx::Int)
    if idx < 4
        sh = 8 * idx
        sc = (s0 >> sh) & UInt32(63)
        mn = (s1 >> sh) & UInt32(63)
        return (sc, mn)
    end
    k = idx - 4
    sh = 8 * k
    b_low = (s2 >> sh) & UInt32(0xff)
    b_sc_hi = (s0 >> sh) & UInt32(0xff)
    b_mn_hi = (s1 >> sh) & UInt32(0xff)
    sc = (b_low & UInt32(15)) | ((b_sc_hi >> 6) << 4)
    mn = (b_low >> 4) | ((b_mn_hi >> 6) << 4)
    return (sc, mn)
end

# Pure UInt32->Float32 IEEE-754 binary16 decode (avoids LLVM i16->double SPIR-V bug).
@inline function _lqf_f16_u32(h::UInt32)::Float32
    s = (h & UInt32(0x8000)) << 16
    e = (h >> 10) & UInt32(0x1f)
    m = h & UInt32(0x03ff)
    if e == UInt32(0)
        m == UInt32(0) && return reinterpret(Float32, s)
        eb = UInt32(127 - 14)
        while (m & UInt32(0x0400)) == UInt32(0)
            m <<= 1
            eb -= UInt32(1)
        end
        m &= UInt32(0x03ff)
        return reinterpret(Float32, s | (eb << 23) | (m << 13))
    elseif e == UInt32(31)
        return reinterpret(Float32, s | UInt32(0x7f800000) | (m << 13))
    end
    return reinterpret(Float32, s | ((e + UInt32(112)) << 23) | (m << 13))
end

@inline _lqf_f16_lo(w::UInt32)::Float32 = _lqf_f16_u32(w & UInt32(0xffff))
@inline _lqf_f16_hi(w::UInt32)::Float32 = _lqf_f16_u32(w >> 16)

@inline function _lqf_silu(x::Float32)::Float32
    return x / (1.0f0 + exp(-x))
end

# Pure SSA tuple FMA & store helpers (explicit T=1,2,4,8 overloads avoid dynamic acc[t] stack alloca in SPIR-V).
@inline function _lqf_acc_1(acc::NTuple{1, Float32}, X, xoff::Int, w::Float32)
    @inbounds return (acc[1] + w * X[xoff + 1],)
end
@inline function _lqf_acc_1(acc::NTuple{2, Float32}, X, xoff::Int, w::Float32)
    @inbounds return (acc[1] + w * X[xoff + 1], acc[2] + w * X[xoff + 2])
end
@inline function _lqf_acc_1(acc::NTuple{4, Float32}, X, xoff::Int, w::Float32)
    @inbounds return (
        acc[1] + w * X[xoff + 1], acc[2] + w * X[xoff + 2],
        acc[3] + w * X[xoff + 3], acc[4] + w * X[xoff + 4],
    )
end
@inline function _lqf_acc_1(acc::NTuple{8, Float32}, X, xoff::Int, w::Float32)
    @inbounds return (
        acc[1] + w * X[xoff + 1], acc[2] + w * X[xoff + 2],
        acc[3] + w * X[xoff + 3], acc[4] + w * X[xoff + 4],
        acc[5] + w * X[xoff + 5], acc[6] + w * X[xoff + 6],
        acc[7] + w * X[xoff + 7], acc[8] + w * X[xoff + 8],
    )
end

@inline function _lqf_acc_2(acc::NTuple{1, Float32}, X, xlo::Int, xhi::Int, wlo::Float32, whi::Float32)
    @inbounds return (acc[1] + wlo * X[xlo + 1] + whi * X[xhi + 1],)
end
@inline function _lqf_acc_2(acc::NTuple{2, Float32}, X, xlo::Int, xhi::Int, wlo::Float32, whi::Float32)
    @inbounds return (
        acc[1] + wlo * X[xlo + 1] + whi * X[xhi + 1],
        acc[2] + wlo * X[xlo + 2] + whi * X[xhi + 2],
    )
end
@inline function _lqf_acc_2(acc::NTuple{4, Float32}, X, xlo::Int, xhi::Int, wlo::Float32, whi::Float32)
    @inbounds return (
        acc[1] + wlo * X[xlo + 1] + whi * X[xhi + 1],
        acc[2] + wlo * X[xlo + 2] + whi * X[xhi + 2],
        acc[3] + wlo * X[xlo + 3] + whi * X[xhi + 3],
        acc[4] + wlo * X[xlo + 4] + whi * X[xhi + 4],
    )
end
@inline function _lqf_acc_2(acc::NTuple{8, Float32}, X, xlo::Int, xhi::Int, wlo::Float32, whi::Float32)
    @inbounds return (
        acc[1] + wlo * X[xlo + 1] + whi * X[xhi + 1],
        acc[2] + wlo * X[xlo + 2] + whi * X[xhi + 2],
        acc[3] + wlo * X[xlo + 3] + whi * X[xhi + 3],
        acc[4] + wlo * X[xlo + 4] + whi * X[xhi + 4],
        acc[5] + wlo * X[xlo + 5] + whi * X[xhi + 5],
        acc[6] + wlo * X[xlo + 6] + whi * X[xhi + 6],
        acc[7] + wlo * X[xlo + 7] + whi * X[xhi + 7],
        acc[8] + wlo * X[xlo + 8] + whi * X[xhi + 8],
    )
end

@inline _lqf_i8(w::UInt32, b::Int)::Float32 =
    Float32(reinterpret(Int32, w << (24 - 8 * b)) >> 24)

# Read 4 bytes at an EVEN byte offset `boff` (0-based) from UInt32 array W32.
@inline function _lqf_read_u32_even(W32, boff::Int)::UInt32
    w_idx = (boff >> 2) + 1
    (boff & 2) == 0 && return @inbounds W32[w_idx]
    lo = @inbounds W32[w_idx]
    hi = @inbounds W32[w_idx + 1]
    return (lo >> 16) | (hi << 16)
end

@inline function _lqf_acc_2_pair(
    ag::NTuple{1, Float32}, au::NTuple{1, Float32}, X, xlo::Int, xhi::Int,
    glo::Float32, ghi::Float32, ulo::Float32, uhi::Float32,
)
    @inbounds begin
        xl1 = X[xlo + 1]; xh1 = X[xhi + 1]
        return ((ag[1] + glo * xl1 + ghi * xh1,), (au[1] + ulo * xl1 + uhi * xh1,))
    end
end
@inline function _lqf_acc_2_pair(
    ag::NTuple{2, Float32}, au::NTuple{2, Float32}, X, xlo::Int, xhi::Int,
    glo::Float32, ghi::Float32, ulo::Float32, uhi::Float32,
)
    @inbounds begin
        xl1 = X[xlo + 1]; xh1 = X[xhi + 1]
        xl2 = X[xlo + 2]; xh2 = X[xhi + 2]
        return (
            (ag[1] + glo * xl1 + ghi * xh1, ag[2] + glo * xl2 + ghi * xh2),
            (au[1] + ulo * xl1 + uhi * xh1, au[2] + ulo * xl2 + uhi * xh2),
        )
    end
end
@inline function _lqf_acc_2_pair(
    ag::NTuple{4, Float32}, au::NTuple{4, Float32}, X, xlo::Int, xhi::Int,
    glo::Float32, ghi::Float32, ulo::Float32, uhi::Float32,
)
    @inbounds begin
        xl1 = X[xlo + 1]; xh1 = X[xhi + 1]
        xl2 = X[xlo + 2]; xh2 = X[xhi + 2]
        xl3 = X[xlo + 3]; xh3 = X[xhi + 3]
        xl4 = X[xlo + 4]; xh4 = X[xhi + 4]
        return (
            (
                ag[1] + glo * xl1 + ghi * xh1, ag[2] + glo * xl2 + ghi * xh2,
                ag[3] + glo * xl3 + ghi * xh3, ag[4] + glo * xl4 + ghi * xh4,
            ),
            (
                au[1] + ulo * xl1 + uhi * xh1, au[2] + ulo * xl2 + uhi * xh2,
                au[3] + ulo * xl3 + uhi * xh3, au[4] + ulo * xl4 + uhi * xh4,
            ),
        )
    end
end
@inline function _lqf_acc_2_pair(
    ag::NTuple{8, Float32}, au::NTuple{8, Float32}, X, xlo::Int, xhi::Int,
    glo::Float32, ghi::Float32, ulo::Float32, uhi::Float32,
)
    @inbounds begin
        xl1 = X[xlo + 1]; xh1 = X[xhi + 1]
        xl2 = X[xlo + 2]; xh2 = X[xhi + 2]
        xl3 = X[xlo + 3]; xh3 = X[xhi + 3]
        xl4 = X[xlo + 4]; xh4 = X[xhi + 4]
        xl5 = X[xlo + 5]; xh5 = X[xhi + 5]
        xl6 = X[xlo + 6]; xh6 = X[xhi + 6]
        xl7 = X[xlo + 7]; xh7 = X[xhi + 7]
        xl8 = X[xlo + 8]; xh8 = X[xhi + 8]
        return (
            (
                ag[1] + glo * xl1 + ghi * xh1, ag[2] + glo * xl2 + ghi * xh2,
                ag[3] + glo * xl3 + ghi * xh3, ag[4] + glo * xl4 + ghi * xh4,
                ag[5] + glo * xl5 + ghi * xh5, ag[6] + glo * xl6 + ghi * xh6,
                ag[7] + glo * xl7 + ghi * xh7, ag[8] + glo * xl8 + ghi * xh8,
            ),
            (
                au[1] + ulo * xl1 + uhi * xh1, au[2] + ulo * xl2 + uhi * xh2,
                au[3] + ulo * xl3 + uhi * xh3, au[4] + ulo * xl4 + uhi * xh4,
                au[5] + ulo * xl5 + uhi * xh5, au[6] + ulo * xl6 + uhi * xh6,
                au[7] + ulo * xl7 + uhi * xh7, au[8] + ulo * xl8 + uhi * xh8,
            ),
        )
    end
end

@inline function _lqf_store_1!(Y, acc::NTuple{1, Float32}, r::Int, lane::Int, valid::Bool)
    r1 = Lava.subgroup_add(acc[1])
    if valid && lane == 0
        @inbounds Y[r] = r1
    end
end
@inline function _lqf_store_1!(Y, acc::NTuple{2, Float32}, r::Int, lane::Int, valid::Bool)
    r1 = Lava.subgroup_add(acc[1])
    r2 = Lava.subgroup_add(acc[2])
    if valid && lane == 0
        b = (r - 1) * 2
        @inbounds Y[b + 1] = r1; Y[b + 2] = r2
    end
end
@inline function _lqf_store_1!(Y, acc::NTuple{4, Float32}, r::Int, lane::Int, valid::Bool)
    r1 = Lava.subgroup_add(acc[1])
    r2 = Lava.subgroup_add(acc[2])
    r3 = Lava.subgroup_add(acc[3])
    r4 = Lava.subgroup_add(acc[4])
    if valid && lane == 0
        b = (r - 1) * 4
        @inbounds Y[b + 1] = r1; Y[b + 2] = r2; Y[b + 3] = r3; Y[b + 4] = r4
    end
end
@inline function _lqf_store_1!(Y, acc::NTuple{8, Float32}, r::Int, lane::Int, valid::Bool)
    r1 = Lava.subgroup_add(acc[1])
    r2 = Lava.subgroup_add(acc[2])
    r3 = Lava.subgroup_add(acc[3])
    r4 = Lava.subgroup_add(acc[4])
    r5 = Lava.subgroup_add(acc[5])
    r6 = Lava.subgroup_add(acc[6])
    r7 = Lava.subgroup_add(acc[7])
    r8 = Lava.subgroup_add(acc[8])
    if valid && lane == 0
        b = (r - 1) * 8
        @inbounds Y[b + 1] = r1; Y[b + 2] = r2; Y[b + 3] = r3; Y[b + 4] = r4
        @inbounds Y[b + 5] = r5; Y[b + 6] = r6; Y[b + 7] = r7; Y[b + 8] = r8
    end
end

@inline function _lqf_store_gateup!(Act, ag::NTuple{1, Float32}, au::NTuple{1, Float32}, r::Int, lane::Int, valid::Bool)
    g1 = Lava.subgroup_add(ag[1]); u1 = Lava.subgroup_add(au[1])
    if valid && lane == 0
        @inbounds Act[r] = _lqf_silu(g1) * u1
    end
end
@inline function _lqf_store_gateup!(Act, ag::NTuple{2, Float32}, au::NTuple{2, Float32}, r::Int, lane::Int, valid::Bool)
    g1 = Lava.subgroup_add(ag[1]); u1 = Lava.subgroup_add(au[1])
    g2 = Lava.subgroup_add(ag[2]); u2 = Lava.subgroup_add(au[2])
    if valid && lane == 0
        b = (r - 1) * 2
        @inbounds Act[b + 1] = _lqf_silu(g1) * u1
        @inbounds Act[b + 2] = _lqf_silu(g2) * u2
    end
end
@inline function _lqf_store_gateup!(Act, ag::NTuple{4, Float32}, au::NTuple{4, Float32}, r::Int, lane::Int, valid::Bool)
    g1 = Lava.subgroup_add(ag[1]); u1 = Lava.subgroup_add(au[1])
    g2 = Lava.subgroup_add(ag[2]); u2 = Lava.subgroup_add(au[2])
    g3 = Lava.subgroup_add(ag[3]); u3 = Lava.subgroup_add(au[3])
    g4 = Lava.subgroup_add(ag[4]); u4 = Lava.subgroup_add(au[4])
    if valid && lane == 0
        b = (r - 1) * 4
        @inbounds Act[b + 1] = _lqf_silu(g1) * u1
        @inbounds Act[b + 2] = _lqf_silu(g2) * u2
        @inbounds Act[b + 3] = _lqf_silu(g3) * u3
        @inbounds Act[b + 4] = _lqf_silu(g4) * u4
    end
end
@inline function _lqf_store_gateup!(Act, ag::NTuple{8, Float32}, au::NTuple{8, Float32}, r::Int, lane::Int, valid::Bool)
    g1 = Lava.subgroup_add(ag[1]); u1 = Lava.subgroup_add(au[1])
    g2 = Lava.subgroup_add(ag[2]); u2 = Lava.subgroup_add(au[2])
    g3 = Lava.subgroup_add(ag[3]); u3 = Lava.subgroup_add(au[3])
    g4 = Lava.subgroup_add(ag[4]); u4 = Lava.subgroup_add(au[4])
    g5 = Lava.subgroup_add(ag[5]); u5 = Lava.subgroup_add(au[5])
    g6 = Lava.subgroup_add(ag[6]); u6 = Lava.subgroup_add(au[6])
    g7 = Lava.subgroup_add(ag[7]); u7 = Lava.subgroup_add(au[7])
    g8 = Lava.subgroup_add(ag[8]); u8 = Lava.subgroup_add(au[8])
    if valid && lane == 0
        b = (r - 1) * 8
        @inbounds Act[b + 1] = _lqf_silu(g1) * u1
        @inbounds Act[b + 2] = _lqf_silu(g2) * u2
        @inbounds Act[b + 3] = _lqf_silu(g3) * u3
        @inbounds Act[b + 4] = _lqf_silu(g4) * u4
        @inbounds Act[b + 5] = _lqf_silu(g5) * u5
        @inbounds Act[b + 6] = _lqf_silu(g6) * u6
        @inbounds Act[b + 7] = _lqf_silu(g7) * u7
        @inbounds Act[b + 8] = _lqf_silu(g8) * u8
    end
end

# 4 warps × 32 lanes = 128 threads = 4 output rows per workgroup.
const _LQF_LANES = 128
const _LQF_WARPS = 4

# ---------------------------------------------------------------------------
# 1. Q4_K 32-bit Word-Coalesced Warp GEMV (Val(T))
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_q4k_kernel!(
    Y,
    @Const(W32),
    @Const(X),
    ne0::Int,
    nrows::Int,
    ::Val{T},
) where {T}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1
    valid = r <= nrows

    acc = ntuple(_ -> 0.0f0, Val(T))
    if valid
        nsb = ne0 >> 8
        row32 = (r - 1) * nsb * 36
        j = lane >> 3
        p = lane & 7
        sb = 0
        @inbounds while sb < nsb
            b32 = row32 + sb * 36
            w0 = W32[b32 + 1]
            d = _lqf_f16_lo(w0)
            dmin = _lqf_f16_hi(w0)
            s0 = W32[b32 + 2]
            s1 = W32[b32 + 3]
            s2 = W32[b32 + 4]
            sc0, mn0 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j)
            sc1, mn1 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j + 1)
            dl0 = d * Float32(sc0)
            m0 = dmin * Float32(mn0)
            dl1 = d * Float32(sc1)
            m1 = dmin * Float32(mn1)

            qw = W32[b32 + 5 + lane]
            e_lo = (sb << 8) + (j << 6) + (p << 2)
            e_hi = e_lo + 32

            for k in 0:3
                sh = k << 3
                wlo = dl0 * Float32((qw >> sh) & UInt32(15)) - m0
                whi = dl1 * Float32((qw >> (sh + 4)) & UInt32(15)) - m1
                acc = _lqf_acc_2(acc, X, (e_lo + k) * T, (e_hi + k) * T, wlo, whi)
            end
            sb += 1
        end
    end

    _lqf_store_1!(Y, acc, r, lane, valid)
end

# ---------------------------------------------------------------------------
# 2. Fused Q4_K Dual-Output Gate + Up + SwiGLU Warp Kernel (Val(T))
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_q4k_gateup_swiglu_kernel!(
    Act,
    @Const(WG32),
    @Const(WU32),
    @Const(X),
    ne0::Int,
    nrows::Int,
    ::Val{T},
) where {T}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1
    valid = r <= nrows

    acc_g = ntuple(_ -> 0.0f0, Val(T))
    acc_u = ntuple(_ -> 0.0f0, Val(T))
    if valid
        nsb = ne0 >> 8
        row32 = (r - 1) * nsb * 36
        j = lane >> 3
        p = lane & 7
        sb = 0
        @inbounds while sb < nsb
            b32 = row32 + sb * 36

            wg0 = WG32[b32 + 1]
            dg = _lqf_f16_lo(wg0); dming = _lqf_f16_hi(wg0)
            sg0 = WG32[b32 + 2]; sg1 = WG32[b32 + 3]; sg2 = WG32[b32 + 4]
            scg0, mng0 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2 * j)
            scg1, mng1 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2 * j + 1)
            dlg0 = dg * Float32(scg0); mg0 = dming * Float32(mng0)
            dlg1 = dg * Float32(scg1); mg1 = dming * Float32(mng1)
            qwg = WG32[b32 + 5 + lane]

            wu0 = WU32[b32 + 1]
            du = _lqf_f16_lo(wu0); dminu = _lqf_f16_hi(wu0)
            su0 = WU32[b32 + 2]; su1 = WU32[b32 + 3]; su2 = WU32[b32 + 4]
            scu0, mnu0 = _lqf_q4k_scale_min(su0, su1, su2, 2 * j)
            scu1, mnu1 = _lqf_q4k_scale_min(su0, su1, su2, 2 * j + 1)
            dlu0 = du * Float32(scu0); mu0 = dminu * Float32(mnu0)
            dlu1 = du * Float32(scu1); mu1 = dminu * Float32(mnu1)
            qwu = WU32[b32 + 5 + lane]

            e_lo = (sb << 8) + (j << 6) + (p << 2)
            e_hi = e_lo + 32

            for k in 0:3
                sh = k << 3
                glo = dlg0 * Float32((qwg >> sh) & UInt32(15)) - mg0
                ghi = dlg1 * Float32((qwg >> (sh + 4)) & UInt32(15)) - mg1
                ulo = dlu0 * Float32((qwu >> sh) & UInt32(15)) - mu0
                uhi = dlu1 * Float32((qwu >> (sh + 4)) & UInt32(15)) - mu1
                acc_g, acc_u = _lqf_acc_2_pair(
                    acc_g, acc_u, X, (e_lo + k) * T, (e_hi + k) * T,
                    glo, ghi, ulo, uhi,
                )
            end
            sb += 1
        end
    end

    _lqf_store_gateup!(Act, acc_g, acc_u, r, lane, valid)
end

# ---------------------------------------------------------------------------
# 3. Q6_K 32-bit Coalesced Warp GEMV (Val(T))
# ---------------------------------------------------------------------------
# 32 lanes map to (h = lane>>4, qp = (lane>>3)&1, l4 = lane&7), reading 4 bytes
# of ql, 4 bytes of qh, and 4 bytes of scales via UInt32 loads per lane.
@kernel cpu=false function _lqf_q6k_kernel!(
    Y,
    @Const(W32),
    @Const(X),
    ne0::Int,
    nrows::Int,
    row_bytes::Int,
    ::Val{T},
) where {T}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1
    valid = r <= nrows

    acc = ntuple(_ -> 0.0f0, Val(T))
    if valid
        nsb = ne0 >> 8
        rowoff = (r - 1) * row_bytes
        h = lane >> 4           # 0 or 1 (two 128-element halves)
        qp = (lane >> 3) & 1    # 0 = quarters 0&2 (ql0..31), 1 = quarters 1&3 (ql32..63)
        l4 = lane & 7           # 0..7 -> 4 consecutive bytes l = 4*l4 + 0..3
        s_off = l4 >> 2         # 0 (l < 16) or 1 (l >= 16)
        sb = 0
        @inbounds while sb < nsb
            b = rowoff + sb * 210
            d = _lqf_f16_u32(_lqf_read_u32_even(W32, b + 208) & UInt32(0xffff))
            w_ql = _lqf_read_u32_even(W32, b + 64 * h + 32 * qp + 4 * l4)
            w_qh = _lqf_read_u32_even(W32, b + 128 + 32 * h + 4 * l4)
            w_sc0 = _lqf_read_u32_even(W32, b + 192 + 8 * h)
            w_sc1 = _lqf_read_u32_even(W32, b + 196 + 8 * h)

            sc_lo = _lqf_i8(w_sc0, 2 * qp + s_off) * d
            sc_hi = _lqf_i8(w_sc1, 2 * qp + s_off) * d
            qh_sh_lo = 2 * qp
            qh_sh_hi = 2 * qp + 4

            e_lo = (sb << 8) + (h << 7) + (qp << 5) + (l4 << 2)
            e_hi = e_lo + 64
            for k in 0:3
                sh = k << 3
                qlb = (w_ql >> sh) & UInt32(0xff)
                qhb = (w_qh >> sh) & UInt32(0xff)
                qlo = Int32((qlb & UInt32(15)) | (((qhb >> qh_sh_lo) & UInt32(3)) << 4)) - Int32(32)
                qhi = Int32((qlb >> 4) | (((qhb >> qh_sh_hi) & UInt32(3)) << 4)) - Int32(32)
                acc = _lqf_acc_2(acc, X, (e_lo + k) * T, (e_hi + k) * T,
                                 sc_lo * Float32(qlo), sc_hi * Float32(qhi))
            end
            sb += 1
        end
    end

    _lqf_store_1!(Y, acc, r, lane, valid)
end

# ---------------------------------------------------------------------------
# 4. Generic Transposed-Token-Loop Subgroup GEMV (Val(T)) for IQ3/Q5_K/Q2_K/Q3_K
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_generic_t_kernel!(
    Y,
    @Const(W),
    @Const(X),
    @Const(kv),
    @Const(g2),
    @Const(g3),
    @Const(ks),
    kind::Int,
    ne0::Int,
    nrows::Int,
    row_bytes::Int,
    ::Val{T},
) where {T}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1
    valid = r <= nrows

    acc = ntuple(_ -> 0.0f0, Val(T))
    if valid
        rowoff = (r - 1) * row_bytes
        e = lane
        @inbounds while e < ne0
            w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
            acc = _lqf_acc_1(acc, X, e * T, w)
            e += 32
        end
    end

    _lqf_store_1!(Y, acc, r, lane, valid)
end

# ---------------------------------------------------------------------------
# 5. Device-Resident Quant Embedding Lookup Kernel (for Lava.capture)
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_embed_quant_kernel!(
    dst,
    @Const(W),
    @Const(tok_ids),
    @Const(kv),
    @Const(g2),
    @Const(g3),
    @Const(ks),
    kind::Int,
    ne0::Int,
    row_bytes::Int,
    T::Int,
    tok_off::Int,
)
    idx = @index(Global, Linear)
    total = T * ne0
    idx <= total || return
    q = idx - 1
    e = q ÷ T
    t = q - e * T + 1
    tid = Int(@inbounds tok_ids[tok_off + t])
    rowoff = tid * row_bytes
    @inbounds dst[idx] = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
end

# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------

function _lqf_matmul_dispatch!(Y, X, q::LavaBlockQuant)
    ntok = size(X, 1)
    _lqf_can_warp() || return false
    ng = cld(q.nrows, _LQF_WARPS)
    backend = Lava.KernelAbstractions.get_backend(X)
    if q.kind == _LQ_KIND_Q4_K && q.data_u32 !== nothing
        w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
        if ntok == 1
            _lqf_q4k_t1_kernel!(backend)(Y, w32, X, q.ne0, q.nrows;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 2
            _lqf_q4k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, Val(2);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 4
            _lqf_q4k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, Val(4);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 8
            _lqf_q4k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, Val(8);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        end
    elseif q.kind == _LQ_KIND_Q6_K && q.data_u32 !== nothing
        w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
        if ntok == 1
            _lqf_q6k_t1_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, q.row_bytes;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 2
            _lqf_q6k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, q.row_bytes, Val(2);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 4
            _lqf_q6k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 8
            _lqf_q6k_kernel!(backend)(Y, w32, X, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        end
    elseif ntok in (1, 2, 4, 8)
        tb = _lq_tables()
        if ntok == 1
            _lqf_generic_t_kernel!(backend)(Y, q.data, X, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(1);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 2
            _lqf_generic_t_kernel!(backend)(Y, q.data, X, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(2);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 4
            _lqf_generic_t_kernel!(backend)(Y, q.data, X, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif ntok == 8
            _lqf_generic_t_kernel!(backend)(Y, q.data, X, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        end
    end
    return false
end

function _lqf_gateup_swiglu!(Act, X, wg::LavaBlockQuant, wu::LavaBlockQuant)
    ntok = size(X, 1)
    (_lqf_can_warp() &&
     wg.kind == _LQ_KIND_Q4_K && wu.kind == _LQ_KIND_Q4_K &&
     wg.data_u32 !== nothing && wu.data_u32 !== nothing &&
     wg.nrows == wu.nrows && wg.ne0 == wu.ne0 &&
     ntok in (1, 2, 4, 8)) || return false
    ng = cld(wg.nrows, _LQF_WARPS)
    backend = Lava.KernelAbstractions.get_backend(X)
    wg32 = wg.data_u32::Lava.LavaArray{UInt32, 1}
    wu32 = wu.data_u32::Lava.LavaArray{UInt32, 1}
    if ntok == 1
        _lqf_q4k_gateup_t1_kernel!(backend)(Act, wg32, wu32, X, wg.ne0, wg.nrows;
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
    elseif ntok == 2
        _lqf_q4k_gateup_swiglu_kernel!(backend)(Act, wg32, wu32, X, wg.ne0, wg.nrows, Val(2);
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
    elseif ntok == 4
        _lqf_q4k_gateup_swiglu_kernel!(backend)(Act, wg32, wu32, X, wg.ne0, wg.nrows, Val(4);
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
    else
        _lqf_q4k_gateup_swiglu_kernel!(backend)(Act, wg32, wu32, X, wg.ne0, wg.nrows, Val(8);
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
    end
    return true
end

# ---------------------------------------------------------------------------
# 6. Dedicated Unrolled T=1 Kernels (279 GB/s Q6_K, 160 GB/s Q4_K)
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_q4k_t1_kernel!(Y, @Const(W32), @Const(X), ne0::Int, nrows::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
        j = lane >> 3; p = lane & 7; sb = 0
        @inbounds while sb < nsb
            b32 = row32 + sb * 36
            w0 = W32[b32 + 1]
            d = _lqf_f16_lo(w0); dmin = _lqf_f16_hi(w0)
            s0 = W32[b32 + 2]; s1 = W32[b32 + 3]; s2 = W32[b32 + 4]
            sc0, mn0 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j)
            sc1, mn1 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j + 1)
            dl0 = d * Float32(sc0); m0 = dmin * Float32(mn0)
            dl1 = d * Float32(sc1); m1 = dmin * Float32(mn1)
            qw = W32[b32 + 5 + lane]
            elo = (sb << 8) + (j << 6) + (p << 2) + 1
            ehi = elo + 32
            a1 += (dl0 * Float32(qw & UInt32(15)) - m0) * X[elo] +
                  (dl1 * Float32((qw >> 4) & UInt32(15)) - m1) * X[ehi] +
                  (dl0 * Float32((qw >> 8) & UInt32(15)) - m0) * X[elo + 1] +
                  (dl1 * Float32((qw >> 12) & UInt32(15)) - m1) * X[ehi + 1] +
                  (dl0 * Float32((qw >> 16) & UInt32(15)) - m0) * X[elo + 2] +
                  (dl1 * Float32((qw >> 20) & UInt32(15)) - m1) * X[ehi + 2] +
                  (dl0 * Float32((qw >> 24) & UInt32(15)) - m0) * X[elo + 3] +
                  (dl1 * Float32((qw >> 28) & UInt32(15)) - m1) * X[ehi + 3]
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

@kernel cpu=false function _lqf_q4k_gateup_t1_kernel!(Act, @Const(WG32), @Const(WU32), @Const(X), ne0::Int, nrows::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    ag = 0.0f0; au = 0.0f0
    if valid
        nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
        j = lane >> 3; p = lane & 7; sb = 0
        @inbounds while sb < nsb
            b32 = row32 + sb * 36
            wg0 = WG32[b32 + 1]; dg = _lqf_f16_lo(wg0); dmg = _lqf_f16_hi(wg0)
            sg0 = WG32[b32 + 2]; sg1 = WG32[b32 + 3]; sg2 = WG32[b32 + 4]
            scg0, mng0 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2 * j)
            scg1, mng1 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2 * j + 1)
            dlg0 = dg * Float32(scg0); mg0 = dmg * Float32(mng0)
            dlg1 = dg * Float32(scg1); mg1 = dmg * Float32(mng1)
            qwg = WG32[b32 + 5 + lane]

            wu0 = WU32[b32 + 1]; du = _lqf_f16_lo(wu0); dmu = _lqf_f16_hi(wu0)
            su0 = WU32[b32 + 2]; su1 = WU32[b32 + 3]; su2 = WU32[b32 + 4]
            scu0, mnu0 = _lqf_q4k_scale_min(su0, su1, su2, 2 * j)
            scu1, mnu1 = _lqf_q4k_scale_min(su0, su1, su2, 2 * j + 1)
            dlu0 = du * Float32(scu0); mu0 = dmu * Float32(mnu0)
            dlu1 = du * Float32(scu1); mu1 = dmu * Float32(mnu1)
            qwu = WU32[b32 + 5 + lane]

            elo = (sb << 8) + (j << 6) + (p << 2) + 1; ehi = elo + 32
            x0 = X[elo]; x1 = X[elo + 1]; x2 = X[elo + 2]; x3 = X[elo + 3]
            xh0 = X[ehi]; xh1 = X[ehi + 1]; xh2 = X[ehi + 2]; xh3 = X[ehi + 3]

            ag += (dlg0 * Float32(qwg & UInt32(15)) - mg0) * x0 +
                  (dlg1 * Float32((qwg >> 4) & UInt32(15)) - mg1) * xh0 +
                  (dlg0 * Float32((qwg >> 8) & UInt32(15)) - mg0) * x1 +
                  (dlg1 * Float32((qwg >> 12) & UInt32(15)) - mg1) * xh1 +
                  (dlg0 * Float32((qwg >> 16) & UInt32(15)) - mg0) * x2 +
                  (dlg1 * Float32((qwg >> 20) & UInt32(15)) - mg1) * xh2 +
                  (dlg0 * Float32((qwg >> 24) & UInt32(15)) - mg0) * x3 +
                  (dlg1 * Float32((qwg >> 28) & UInt32(15)) - mg1) * xh3

            au += (dlu0 * Float32(qwu & UInt32(15)) - mu0) * x0 +
                  (dlu1 * Float32((qwu >> 4) & UInt32(15)) - mu1) * xh0 +
                  (dlu0 * Float32((qwu >> 8) & UInt32(15)) - mu0) * x1 +
                  (dlu1 * Float32((qwu >> 12) & UInt32(15)) - mu1) * xh1 +
                  (dlu0 * Float32((qwu >> 16) & UInt32(15)) - mu0) * x2 +
                  (dlu1 * Float32((qwu >> 20) & UInt32(15)) - mu1) * xh2 +
                  (dlu0 * Float32((qwu >> 24) & UInt32(15)) - mu0) * x3 +
                  (dlu1 * Float32((qwu >> 28) & UInt32(15)) - mu1) * xh3
            sb += 1
        end
    end
    rg = Lava.subgroup_add(ag); ru = Lava.subgroup_add(au)
    if valid && lane == 0; @inbounds Act[r] = _lqf_silu(rg) * ru; end
end

@kernel cpu=false function _lqf_q6k_t1_kernel!(Y, @Const(W32), @Const(X), ne0::Int, nrows::Int, row_bytes::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
        h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
        sb = 0
        @inbounds while sb < nsb
            b = rowoff + sb * 210
            d = _lqf_f16_u32(_lqf_read_u32_even(W32, b + 208) & UInt32(0xffff))
            w_ql = _lqf_read_u32_even(W32, b + 64 * h + 32 * qp + 4 * l4)
            w_qh = _lqf_read_u32_even(W32, b + 128 + 32 * h + 4 * l4)
            w_sc0 = _lqf_read_u32_even(W32, b + 192 + 8 * h)
            w_sc1 = _lqf_read_u32_even(W32, b + 196 + 8 * h)
            sc_lo = _lqf_i8(w_sc0, 2 * qp + s_off) * d
            sc_hi = _lqf_i8(w_sc1, 2 * qp + s_off) * d
            qh_lo = 2 * qp; qh_hi = 2 * qp + 4
            elo = (sb << 8) + (h << 7) + (qp << 5) + (l4 << 2) + 1; ehi = elo + 64
            ql0 = w_ql & UInt32(0xff);         qh0 = w_qh & UInt32(0xff)
            ql1 = (w_ql >> 8) & UInt32(0xff);  qh1 = (w_qh >> 8) & UInt32(0xff)
            ql2 = (w_ql >> 16) & UInt32(0xff); qh2 = (w_qh >> 16) & UInt32(0xff)
            ql3 = (w_ql >> 24) & UInt32(0xff); qh3 = (w_qh >> 24) & UInt32(0xff)
            qlo0 = Int32((ql0 & UInt32(15)) | (((qh0 >> qh_lo) & UInt32(3)) << 4)) - Int32(32)
            qlo1 = Int32((ql1 & UInt32(15)) | (((qh1 >> qh_lo) & UInt32(3)) << 4)) - Int32(32)
            qlo2 = Int32((ql2 & UInt32(15)) | (((qh2 >> qh_lo) & UInt32(3)) << 4)) - Int32(32)
            qlo3 = Int32((ql3 & UInt32(15)) | (((qh3 >> qh_lo) & UInt32(3)) << 4)) - Int32(32)
            qhi0 = Int32((ql0 >> 4) | (((qh0 >> qh_hi) & UInt32(3)) << 4)) - Int32(32)
            qhi1 = Int32((ql1 >> 4) | (((qh1 >> qh_hi) & UInt32(3)) << 4)) - Int32(32)
            qhi2 = Int32((ql2 >> 4) | (((qh2 >> qh_hi) & UInt32(3)) << 4)) - Int32(32)
            qhi3 = Int32((ql3 >> 4) | (((qh3 >> qh_hi) & UInt32(3)) << 4)) - Int32(32)
            a1 += (sc_lo * Float32(qlo0)) * X[elo] + (sc_hi * Float32(qhi0)) * X[ehi] +
                  (sc_lo * Float32(qlo1)) * X[elo + 1] + (sc_hi * Float32(qhi1)) * X[ehi + 1] +
                  (sc_lo * Float32(qlo2)) * X[elo + 2] + (sc_hi * Float32(qhi2)) * X[ehi + 2] +
                  (sc_lo * Float32(qlo3)) * X[elo + 3] + (sc_hi * Float32(qhi3)) * X[ehi + 3]
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

# ---------------------------------------------------------------------------
# 7. Fast Coalesced (dim, T) ["NT"] Shared-Memory Kernels for T=4 and T=8
# ---------------------------------------------------------------------------
# Activations have shape (ne0, T), outputs have shape (nrows, T), so all reads
# along `e` and all warp writes along `r` are 100% coalesced with zero transposes.

@kernel cpu=false function _lqf_q4k_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(X_nt), ne0::Int, nrows::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0
    nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]       = X_nt[xoff]
        xs[tl + 256] = X_nt[xoff + ne0]
        xs[tl + 512] = X_nt[xoff + 2 * ne0]
        xs[tl + 768] = X_nt[xoff + 3 * ne0]
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            w0 = W32[b32 + 1]; d = _lqf_f16_lo(w0); dmin = _lqf_f16_hi(w0)
            s0 = W32[b32 + 2]; s1 = W32[b32 + 3]; s2 = W32[b32 + 4]
            sc0, mn0 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j)
            sc1, mn1 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j + 1)
            dl0 = d * Float32(sc0); m0 = dmin * Float32(mn0)
            dl1 = d * Float32(sc1); m1 = dmin * Float32(mn1)
            qw = W32[b32 + 5 + lane]
            elo = (j << 6) + (p << 2) + 1; ehi = elo + 32
            w0 = dl0 * Float32(qw & UInt32(15)) - m0;         w1 = dl0 * Float32((qw >> 8) & UInt32(15)) - m0
            w2 = dl0 * Float32((qw >> 16) & UInt32(15)) - m0; w3 = dl0 * Float32((qw >> 24) & UInt32(15)) - m0
            a1 += w0*xs[elo]+w1*xs[elo+1]+w2*xs[elo+2]+w3*xs[elo+3]
            a2 += w0*xs[256+elo]+w1*xs[256+elo+1]+w2*xs[256+elo+2]+w3*xs[256+elo+3]
            a3 += w0*xs[512+elo]+w1*xs[512+elo+1]+w2*xs[512+elo+2]+w3*xs[512+elo+3]
            a4 += w0*xs[768+elo]+w1*xs[768+elo+1]+w2*xs[768+elo+2]+w3*xs[768+elo+3]
            w0 = dl1 * Float32((qw >> 4) & UInt32(15)) - m1;  w1 = dl1 * Float32((qw >> 12) & UInt32(15)) - m1
            w2 = dl1 * Float32((qw >> 20) & UInt32(15)) - m1; w3 = dl1 * Float32((qw >> 28) & UInt32(15)) - m1
            a1 += w0*xs[ehi]+w1*xs[ehi+1]+w2*xs[ehi+2]+w3*xs[ehi+3]
            a2 += w0*xs[256+ehi]+w1*xs[256+ehi+1]+w2*xs[256+ehi+2]+w3*xs[256+ehi+3]
            a3 += w0*xs[512+ehi]+w1*xs[512+ehi+1]+w2*xs[512+ehi+2]+w3*xs[512+ehi+3]
            a4 += w0*xs[768+ehi]+w1*xs[768+ehi+1]+w2*xs[768+ehi+2]+w3*xs[768+ehi+3]
        end
        @synchronize()
        sb += 1
    end
    r1 = Lava.subgroup_add(a1); r2 = Lava.subgroup_add(a2); r3 = Lava.subgroup_add(a3); r4 = Lava.subgroup_add(a4)
    if valid && lane == 0
        @inbounds begin Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4; end
    end
end

@kernel cpu=false function _lqf_q4k_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(X_nt), ne0::Int, nrows::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0
    a5 = 0.0f0; a6 = 0.0f0; a7 = 0.0f0; a8 = 0.0f0
    nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]        = X_nt[xoff]
        xs[tl + 256]  = X_nt[xoff + ne0]
        xs[tl + 512]  = X_nt[xoff + 2 * ne0]
        xs[tl + 768]  = X_nt[xoff + 3 * ne0]
        xs[tl + 1024] = X_nt[xoff + 4 * ne0]
        xs[tl + 1280] = X_nt[xoff + 5 * ne0]
        xs[tl + 1536] = X_nt[xoff + 6 * ne0]
        xs[tl + 1792] = X_nt[xoff + 7 * ne0]
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            w0 = W32[b32 + 1]; d = _lqf_f16_lo(w0); dmin = _lqf_f16_hi(w0)
            s0 = W32[b32 + 2]; s1 = W32[b32 + 3]; s2 = W32[b32 + 4]
            sc0, mn0 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j)
            sc1, mn1 = _lqf_q4k_scale_min(s0, s1, s2, 2 * j + 1)
            dl0 = d * Float32(sc0); m0 = dmin * Float32(mn0)
            dl1 = d * Float32(sc1); m1 = dmin * Float32(mn1)
            qw = W32[b32 + 5 + lane]
            elo = (j << 6) + (p << 2) + 1; ehi = elo + 32
            w0 = dl0 * Float32(qw & UInt32(15)) - m0;         w1 = dl0 * Float32((qw >> 8) & UInt32(15)) - m0
            w2 = dl0 * Float32((qw >> 16) & UInt32(15)) - m0; w3 = dl0 * Float32((qw >> 24) & UInt32(15)) - m0
            a1 += w0*xs[elo]+w1*xs[elo+1]+w2*xs[elo+2]+w3*xs[elo+3]
            a2 += w0*xs[256+elo]+w1*xs[256+elo+1]+w2*xs[256+elo+2]+w3*xs[256+elo+3]
            a3 += w0*xs[512+elo]+w1*xs[512+elo+1]+w2*xs[512+elo+2]+w3*xs[512+elo+3]
            a4 += w0*xs[768+elo]+w1*xs[768+elo+1]+w2*xs[768+elo+2]+w3*xs[768+elo+3]
            a5 += w0*xs[1024+elo]+w1*xs[1024+elo+1]+w2*xs[1024+elo+2]+w3*xs[1024+elo+3]
            a6 += w0*xs[1280+elo]+w1*xs[1280+elo+1]+w2*xs[1280+elo+2]+w3*xs[1280+elo+3]
            a7 += w0*xs[1536+elo]+w1*xs[1536+elo+1]+w2*xs[1536+elo+2]+w3*xs[1536+elo+3]
            a8 += w0*xs[1792+elo]+w1*xs[1792+elo+1]+w2*xs[1792+elo+2]+w3*xs[1792+elo+3]
            w0 = dl1 * Float32((qw >> 4) & UInt32(15)) - m1;  w1 = dl1 * Float32((qw >> 12) & UInt32(15)) - m1
            w2 = dl1 * Float32((qw >> 20) & UInt32(15)) - m1; w3 = dl1 * Float32((qw >> 28) & UInt32(15)) - m1
            a1 += w0*xs[ehi]+w1*xs[ehi+1]+w2*xs[ehi+2]+w3*xs[ehi+3]
            a2 += w0*xs[256+ehi]+w1*xs[256+ehi+1]+w2*xs[256+ehi+2]+w3*xs[256+ehi+3]
            a3 += w0*xs[512+ehi]+w1*xs[512+ehi+1]+w2*xs[512+ehi+2]+w3*xs[512+ehi+3]
            a4 += w0*xs[768+ehi]+w1*xs[768+ehi+1]+w2*xs[768+ehi+2]+w3*xs[768+ehi+3]
            a5 += w0*xs[1024+ehi]+w1*xs[1024+ehi+1]+w2*xs[1024+ehi+2]+w3*xs[1024+ehi+3]
            a6 += w0*xs[1280+ehi]+w1*xs[1280+ehi+1]+w2*xs[1280+ehi+2]+w3*xs[1280+ehi+3]
            a7 += w0*xs[1536+ehi]+w1*xs[1536+ehi+1]+w2*xs[1536+ehi+2]+w3*xs[1536+ehi+3]
            a8 += w0*xs[1792+ehi]+w1*xs[1792+ehi+1]+w2*xs[1792+ehi+2]+w3*xs[1792+ehi+3]
        end
        @synchronize()
        sb += 1
    end
    r1 = Lava.subgroup_add(a1); r2 = Lava.subgroup_add(a2); r3 = Lava.subgroup_add(a3); r4 = Lava.subgroup_add(a4)
    r5 = Lava.subgroup_add(a5); r6 = Lava.subgroup_add(a6); r7 = Lava.subgroup_add(a7); r8 = Lava.subgroup_add(a8)
    if valid && lane == 0
        @inbounds begin
            Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4
            Y_nt[r + 4 * nrows] = r5; Y_nt[r + 5 * nrows] = r6; Y_nt[r + 6 * nrows] = r7; Y_nt[r + 7 * nrows] = r8
        end
    end
end

@kernel cpu=false function _lqf_q4k_gateup_nt_shmem_kernel!(
    Act_nt, @Const(WG32), @Const(WU32), @Const(X_nt), ne0::Int, nrows::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    ag1 = 0.0f0; ag2 = 0.0f0; ag3 = 0.0f0; ag4 = 0.0f0
    au1 = 0.0f0; au2 = 0.0f0; au3 = 0.0f0; au4 = 0.0f0
    nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl] = X_nt[xoff]; xs[tl + 256] = X_nt[xoff + ne0]
        xs[tl + 512] = X_nt[xoff + 2 * ne0]; xs[tl + 768] = X_nt[xoff + 3 * ne0]
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            elo = (j << 6) + (p << 2) + 1; ehi = elo + 32
            wg0 = WG32[b32+1]; dg = _lqf_f16_lo(wg0); dmg = _lqf_f16_hi(wg0)
            sg0 = WG32[b32+2]; sg1 = WG32[b32+3]; sg2 = WG32[b32+4]
            scg0, mng0 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2*j); scg1, mng1 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2*j+1)
            dlg0 = dg*Float32(scg0); mg0 = dmg*Float32(mng0); dlg1 = dg*Float32(scg1); mg1 = dmg*Float32(mng1)
            qwg = WG32[b32+5+lane]
            wu0 = WU32[b32+1]; du = _lqf_f16_lo(wu0); dmu = _lqf_f16_hi(wu0)
            su0 = WU32[b32+2]; su1 = WU32[b32+3]; su2 = WU32[b32+4]
            scu0, mnu0 = _lqf_q4k_scale_min(su0, su1, su2, 2*j); scu1, mnu1 = _lqf_q4k_scale_min(su0, su1, su2, 2*j+1)
            dlu0 = du*Float32(scu0); mu0 = dmu*Float32(mnu0); dlu1 = du*Float32(scu1); mu1 = dmu*Float32(mnu1)
            qwu = WU32[b32+5+lane]

            g0=dlg0*Float32(qwg&UInt32(15))-mg0; g1=dlg0*Float32((qwg>>8)&UInt32(15))-mg0
            g2=dlg0*Float32((qwg>>16)&UInt32(15))-mg0; g3=dlg0*Float32((qwg>>24)&UInt32(15))-mg0
            u0=dlu0*Float32(qwu&UInt32(15))-mu0; u1=dlu0*Float32((qwu>>8)&UInt32(15))-mu0
            u2=dlu0*Float32((qwu>>16)&UInt32(15))-mu0; u3=dlu0*Float32((qwu>>24)&UInt32(15))-mu0
            x0=xs[elo]; x1=xs[elo+1]; x2=xs[elo+2]; x3=xs[elo+3]; ag1+=g0*x0+g1*x1+g2*x2+g3*x3; au1+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[256+elo]; x1=xs[256+elo+1]; x2=xs[256+elo+2]; x3=xs[256+elo+3]; ag2+=g0*x0+g1*x1+g2*x2+g3*x3; au2+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[512+elo]; x1=xs[512+elo+1]; x2=xs[512+elo+2]; x3=xs[512+elo+3]; ag3+=g0*x0+g1*x1+g2*x2+g3*x3; au3+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[768+elo]; x1=xs[768+elo+1]; x2=xs[768+elo+2]; x3=xs[768+elo+3]; ag4+=g0*x0+g1*x1+g2*x2+g3*x3; au4+=u0*x0+u1*x1+u2*x2+u3*x3

            g0=dlg1*Float32((qwg>>4)&UInt32(15))-mg1; g1=dlg1*Float32((qwg>>12)&UInt32(15))-mg1
            g2=dlg1*Float32((qwg>>20)&UInt32(15))-mg1; g3=dlg1*Float32((qwg>>28)&UInt32(15))-mg1
            u0=dlu1*Float32((qwu>>4)&UInt32(15))-mu1; u1=dlu1*Float32((qwu>>12)&UInt32(15))-mu1
            u2=dlu1*Float32((qwu>>20)&UInt32(15))-mu1; u3=dlu1*Float32((qwu>>28)&UInt32(15))-mu1
            x0=xs[ehi]; x1=xs[ehi+1]; x2=xs[ehi+2]; x3=xs[ehi+3]; ag1+=g0*x0+g1*x1+g2*x2+g3*x3; au1+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[256+ehi]; x1=xs[256+ehi+1]; x2=xs[256+ehi+2]; x3=xs[256+ehi+3]; ag2+=g0*x0+g1*x1+g2*x2+g3*x3; au2+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[512+ehi]; x1=xs[512+ehi+1]; x2=xs[512+ehi+2]; x3=xs[512+ehi+3]; ag3+=g0*x0+g1*x1+g2*x2+g3*x3; au3+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[768+ehi]; x1=xs[768+ehi+1]; x2=xs[768+ehi+2]; x3=xs[768+ehi+3]; ag4+=g0*x0+g1*x1+g2*x2+g3*x3; au4+=u0*x0+u1*x1+u2*x2+u3*x3
        end
        @synchronize()
        sb += 1
    end
    rg1=Lava.subgroup_add(ag1); ru1=Lava.subgroup_add(au1); rg2=Lava.subgroup_add(ag2); ru2=Lava.subgroup_add(au2)
    rg3=Lava.subgroup_add(ag3); ru3=Lava.subgroup_add(au3); rg4=Lava.subgroup_add(ag4); ru4=Lava.subgroup_add(au4)
    if valid && lane == 0
        @inbounds begin
            Act_nt[r] = _lqf_silu(rg1)*ru1; Act_nt[r + nrows] = _lqf_silu(rg2)*ru2
            Act_nt[r + 2*nrows] = _lqf_silu(rg3)*ru3; Act_nt[r + 3*nrows] = _lqf_silu(rg4)*ru4
        end
    end
end

@kernel cpu=false function _lqf_q4k_gateup_nt_shmem_kernel!(
    Act_nt, @Const(WG32), @Const(WU32), @Const(X_nt), ne0::Int, nrows::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    ag1=0.0f0; ag2=0.0f0; ag3=0.0f0; ag4=0.0f0; ag5=0.0f0; ag6=0.0f0; ag7=0.0f0; ag8=0.0f0
    au1=0.0f0; au2=0.0f0; au3=0.0f0; au4=0.0f0; au5=0.0f0; au6=0.0f0; au7=0.0f0; au8=0.0f0
    nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            elo = (j << 6) + (p << 2) + 1; ehi = elo + 32
            wg0 = WG32[b32+1]; dg = _lqf_f16_lo(wg0); dmg = _lqf_f16_hi(wg0)
            sg0 = WG32[b32+2]; sg1 = WG32[b32+3]; sg2 = WG32[b32+4]
            scg0, mng0 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2*j); scg1, mng1 = _lqf_q4k_scale_min(sg0, sg1, sg2, 2*j+1)
            dlg0 = dg*Float32(scg0); mg0 = dmg*Float32(mng0); dlg1 = dg*Float32(scg1); mg1 = dmg*Float32(mng1)
            qwg = WG32[b32+5+lane]
            wu0 = WU32[b32+1]; du = _lqf_f16_lo(wu0); dmu = _lqf_f16_hi(wu0)
            su0 = WU32[b32+2]; su1 = WU32[b32+3]; su2 = WU32[b32+4]
            scu0, mnu0 = _lqf_q4k_scale_min(su0, su1, su2, 2*j); scu1, mnu1 = _lqf_q4k_scale_min(su0, su1, su2, 2*j+1)
            dlu0 = du*Float32(scu0); mu0 = dmu*Float32(mnu0); dlu1 = du*Float32(scu1); mu1 = dmu*Float32(mnu1)
            qwu = WU32[b32+5+lane]

            g0=dlg0*Float32(qwg&UInt32(15))-mg0; g1=dlg0*Float32((qwg>>8)&UInt32(15))-mg0
            g2=dlg0*Float32((qwg>>16)&UInt32(15))-mg0; g3=dlg0*Float32((qwg>>24)&UInt32(15))-mg0
            u0=dlu0*Float32(qwu&UInt32(15))-mu0; u1=dlu0*Float32((qwu>>8)&UInt32(15))-mu0
            u2=dlu0*Float32((qwu>>16)&UInt32(15))-mu0; u3=dlu0*Float32((qwu>>24)&UInt32(15))-mu0
            x0=xs[elo]; x1=xs[elo+1]; x2=xs[elo+2]; x3=xs[elo+3]; ag1+=g0*x0+g1*x1+g2*x2+g3*x3; au1+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[256+elo]; x1=xs[256+elo+1]; x2=xs[256+elo+2]; x3=xs[256+elo+3]; ag2+=g0*x0+g1*x1+g2*x2+g3*x3; au2+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[512+elo]; x1=xs[512+elo+1]; x2=xs[512+elo+2]; x3=xs[512+elo+3]; ag3+=g0*x0+g1*x1+g2*x2+g3*x3; au3+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[768+elo]; x1=xs[768+elo+1]; x2=xs[768+elo+2]; x3=xs[768+elo+3]; ag4+=g0*x0+g1*x1+g2*x2+g3*x3; au4+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1024+elo]; x1=xs[1024+elo+1]; x2=xs[1024+elo+2]; x3=xs[1024+elo+3]; ag5+=g0*x0+g1*x1+g2*x2+g3*x3; au5+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1280+elo]; x1=xs[1280+elo+1]; x2=xs[1280+elo+2]; x3=xs[1280+elo+3]; ag6+=g0*x0+g1*x1+g2*x2+g3*x3; au6+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1536+elo]; x1=xs[1536+elo+1]; x2=xs[1536+elo+2]; x3=xs[1536+elo+3]; ag7+=g0*x0+g1*x1+g2*x2+g3*x3; au7+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1792+elo]; x1=xs[1792+elo+1]; x2=xs[1792+elo+2]; x3=xs[1792+elo+3]; ag8+=g0*x0+g1*x1+g2*x2+g3*x3; au8+=u0*x0+u1*x1+u2*x2+u3*x3

            g0=dlg1*Float32((qwg>>4)&UInt32(15))-mg1; g1=dlg1*Float32((qwg>>12)&UInt32(15))-mg1
            g2=dlg1*Float32((qwg>>20)&UInt32(15))-mg1; g3=dlg1*Float32((qwg>>28)&UInt32(15))-mg1
            u0=dlu1*Float32((qwu>>4)&UInt32(15))-mu1; u1=dlu1*Float32((qwu>>12)&UInt32(15))-mu1
            u2=dlu1*Float32((qwu>>20)&UInt32(15))-mu1; u3=dlu1*Float32((qwu>>28)&UInt32(15))-mu1
            x0=xs[ehi]; x1=xs[ehi+1]; x2=xs[ehi+2]; x3=xs[ehi+3]; ag1+=g0*x0+g1*x1+g2*x2+g3*x3; au1+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[256+ehi]; x1=xs[256+ehi+1]; x2=xs[256+ehi+2]; x3=xs[256+ehi+3]; ag2+=g0*x0+g1*x1+g2*x2+g3*x3; au2+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[512+ehi]; x1=xs[512+ehi+1]; x2=xs[512+ehi+2]; x3=xs[512+ehi+3]; ag3+=g0*x0+g1*x1+g2*x2+g3*x3; au3+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[768+ehi]; x1=xs[768+ehi+1]; x2=xs[768+ehi+2]; x3=xs[768+ehi+3]; ag4+=g0*x0+g1*x1+g2*x2+g3*x3; au4+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1024+ehi]; x1=xs[1024+ehi+1]; x2=xs[1024+ehi+2]; x3=xs[1024+ehi+3]; ag5+=g0*x0+g1*x1+g2*x2+g3*x3; au5+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1280+ehi]; x1=xs[1280+ehi+1]; x2=xs[1280+ehi+2]; x3=xs[1280+ehi+3]; ag6+=g0*x0+g1*x1+g2*x2+g3*x3; au6+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1536+ehi]; x1=xs[1536+ehi+1]; x2=xs[1536+ehi+2]; x3=xs[1536+ehi+3]; ag7+=g0*x0+g1*x1+g2*x2+g3*x3; au7+=u0*x0+u1*x1+u2*x2+u3*x3
            x0=xs[1792+ehi]; x1=xs[1792+ehi+1]; x2=xs[1792+ehi+2]; x3=xs[1792+ehi+3]; ag8+=g0*x0+g1*x1+g2*x2+g3*x3; au8+=u0*x0+u1*x1+u2*x2+u3*x3
        end
        @synchronize()
        sb += 1
    end
    rg1=Lava.subgroup_add(ag1); ru1=Lava.subgroup_add(au1); rg2=Lava.subgroup_add(ag2); ru2=Lava.subgroup_add(au2)
    rg3=Lava.subgroup_add(ag3); ru3=Lava.subgroup_add(au3); rg4=Lava.subgroup_add(ag4); ru4=Lava.subgroup_add(au4)
    rg5=Lava.subgroup_add(ag5); ru5=Lava.subgroup_add(au5); rg6=Lava.subgroup_add(ag6); ru6=Lava.subgroup_add(au6)
    rg7=Lava.subgroup_add(ag7); ru7=Lava.subgroup_add(au7); rg8=Lava.subgroup_add(ag8); ru8=Lava.subgroup_add(au8)
    if valid && lane == 0
        @inbounds begin
            Act_nt[r]=_lqf_silu(rg1)*ru1; Act_nt[r+nrows]=_lqf_silu(rg2)*ru2
            Act_nt[r+2*nrows]=_lqf_silu(rg3)*ru3; Act_nt[r+3*nrows]=_lqf_silu(rg4)*ru4
            Act_nt[r+4*nrows]=_lqf_silu(rg5)*ru5; Act_nt[r+5*nrows]=_lqf_silu(rg6)*ru6
            Act_nt[r+6*nrows]=_lqf_silu(rg7)*ru7; Act_nt[r+7*nrows]=_lqf_silu(rg8)*ru8
        end
    end
end

@kernel cpu=false function _lqf_q6k_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(X_nt), ne0::Int, nrows::Int, row_bytes::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
    h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
    elo = (h << 7) + (qp << 5) + (l4 << 2) + 1; ehi = elo + 64
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        @synchronize()
        if valid
            b = rowoff + sb * 210
            b32 = b >> 2
            if (b & 2) == 0
                d = _lqf_f16_lo(W32[b32 + 53])
                w_ql = W32[b32 + 16*h + 8*qp + l4 + 1]
                w_qh = W32[b32 + 33 + 8*h + l4]
                w_sc0 = W32[b32 + 49 + 2*h]; w_sc1 = W32[b32 + 50 + 2*h]
            else
                d = _lqf_f16_hi(W32[b32 + 53])
                i_ql = b32 + 16*h + 8*qp + l4 + 1; w_ql = (W32[i_ql] >> 16) | (W32[i_ql+1] << 16)
                i_qh = b32 + 33 + 8*h + l4;         w_qh = (W32[i_qh] >> 16) | (W32[i_qh+1] << 16)
                i_s = b32 + 49 + 2*h; s0=W32[i_s]; s1=W32[i_s+1]; s2=W32[i_s+2]
                w_sc0 = (s0>>16)|(s1<<16); w_sc1 = (s1>>16)|(s2<<16)
            end
            sc_lo = _lqf_i8(w_sc0, 2*qp+s_off)*d; sc_hi = _lqf_i8(w_sc1, 2*qp+s_off)*d
            qh_lo = 2*qp; qh_hi = 2*qp+4
            ql0=w_ql&UInt32(0xff); qh0=w_qh&UInt32(0xff); ql1=(w_ql>>8)&UInt32(0xff); qh1=(w_qh>>8)&UInt32(0xff)
            ql2=(w_ql>>16)&UInt32(0xff); qh2=(w_qh>>16)&UInt32(0xff); ql3=(w_ql>>24)&UInt32(0xff); qh3=(w_qh>>24)&UInt32(0xff)
            w0=sc_lo*Float32(Int32((ql0&15)|(((qh0>>qh_lo)&3)<<4))-32); w1=sc_lo*Float32(Int32((ql1&15)|(((qh1>>qh_lo)&3)<<4))-32)
            w2=sc_lo*Float32(Int32((ql2&15)|(((qh2>>qh_lo)&3)<<4))-32); w3=sc_lo*Float32(Int32((ql3&15)|(((qh3>>qh_lo)&3)<<4))-32)
            a1+=w0*xs[elo]+w1*xs[elo+1]+w2*xs[elo+2]+w3*xs[elo+3]; a2+=w0*xs[256+elo]+w1*xs[256+elo+1]+w2*xs[256+elo+2]+w3*xs[256+elo+3]
            a3+=w0*xs[512+elo]+w1*xs[512+elo+1]+w2*xs[512+elo+2]+w3*xs[512+elo+3]; a4+=w0*xs[768+elo]+w1*xs[768+elo+1]+w2*xs[768+elo+2]+w3*xs[768+elo+3]
            w0=sc_hi*Float32(Int32((ql0>>4)|(((qh0>>qh_hi)&3)<<4))-32); w1=sc_hi*Float32(Int32((ql1>>4)|(((qh1>>qh_hi)&3)<<4))-32)
            w2=sc_hi*Float32(Int32((ql2>>4)|(((qh2>>qh_hi)&3)<<4))-32); w3=sc_hi*Float32(Int32((ql3>>4)|(((qh3>>qh_hi)&3)<<4))-32)
            a1+=w0*xs[ehi]+w1*xs[ehi+1]+w2*xs[ehi+2]+w3*xs[ehi+3]; a2+=w0*xs[256+ehi]+w1*xs[256+ehi+1]+w2*xs[256+ehi+2]+w3*xs[256+ehi+3]
            a3+=w0*xs[512+ehi]+w1*xs[512+ehi+1]+w2*xs[512+ehi+2]+w3*xs[512+ehi+3]; a4+=w0*xs[768+ehi]+w1*xs[768+ehi+1]+w2*xs[768+ehi+2]+w3*xs[768+ehi+3]
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    if valid && lane == 0
        @inbounds begin Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4; end
    end
end

@kernel cpu=false function _lqf_q6k_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(X_nt), ne0::Int, nrows::Int, row_bytes::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1=0.0f0; a2=0.0f0; a3=0.0f0; a4=0.0f0; a5=0.0f0; a6=0.0f0; a7=0.0f0; a8=0.0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
    h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
    elo = (h << 7) + (qp << 5) + (l4 << 2) + 1; ehi = elo + 64
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        if valid
            b = rowoff + sb * 210
            b32 = b >> 2
            if (b & 2) == 0
                d = _lqf_f16_lo(W32[b32 + 53])
                w_ql = W32[b32 + 16*h + 8*qp + l4 + 1]
                w_qh = W32[b32 + 33 + 8*h + l4]
                w_sc0 = W32[b32 + 49 + 2*h]; w_sc1 = W32[b32 + 50 + 2*h]
            else
                d = _lqf_f16_hi(W32[b32 + 53])
                i_ql = b32 + 16*h + 8*qp + l4 + 1; w_ql = (W32[i_ql] >> 16) | (W32[i_ql+1] << 16)
                i_qh = b32 + 33 + 8*h + l4;         w_qh = (W32[i_qh] >> 16) | (W32[i_qh+1] << 16)
                i_s = b32 + 49 + 2*h; s0=W32[i_s]; s1=W32[i_s+1]; s2=W32[i_s+2]
                w_sc0 = (s0>>16)|(s1<<16); w_sc1 = (s1>>16)|(s2<<16)
            end
            sc_lo = _lqf_i8(w_sc0, 2*qp+s_off)*d; sc_hi = _lqf_i8(w_sc1, 2*qp+s_off)*d
            qh_lo = 2*qp; qh_hi = 2*qp+4
            ql0=w_ql&UInt32(0xff); qh0=w_qh&UInt32(0xff); ql1=(w_ql>>8)&UInt32(0xff); qh1=(w_qh>>8)&UInt32(0xff)
            ql2=(w_ql>>16)&UInt32(0xff); qh2=(w_qh>>16)&UInt32(0xff); ql3=(w_ql>>24)&UInt32(0xff); qh3=(w_qh>>24)&UInt32(0xff)
            w0=sc_lo*Float32(Int32((ql0&15)|(((qh0>>qh_lo)&3)<<4))-32); w1=sc_lo*Float32(Int32((ql1&15)|(((qh1>>qh_lo)&3)<<4))-32)
            w2=sc_lo*Float32(Int32((ql2&15)|(((qh2>>qh_lo)&3)<<4))-32); w3=sc_lo*Float32(Int32((ql3&15)|(((qh3>>qh_lo)&3)<<4))-32)
            a1+=w0*xs[elo]+w1*xs[elo+1]+w2*xs[elo+2]+w3*xs[elo+3]; a2+=w0*xs[256+elo]+w1*xs[256+elo+1]+w2*xs[256+elo+2]+w3*xs[256+elo+3]
            a3+=w0*xs[512+elo]+w1*xs[512+elo+1]+w2*xs[512+elo+2]+w3*xs[512+elo+3]; a4+=w0*xs[768+elo]+w1*xs[768+elo+1]+w2*xs[768+elo+2]+w3*xs[768+elo+3]
            a5+=w0*xs[1024+elo]+w1*xs[1024+elo+1]+w2*xs[1024+elo+2]+w3*xs[1024+elo+3]; a6+=w0*xs[1280+elo]+w1*xs[1280+elo+1]+w2*xs[1280+elo+2]+w3*xs[1280+elo+3]
            a7+=w0*xs[1536+elo]+w1*xs[1536+elo+1]+w2*xs[1536+elo+2]+w3*xs[1536+elo+3]; a8+=w0*xs[1792+elo]+w1*xs[1792+elo+1]+w2*xs[1792+elo+2]+w3*xs[1792+elo+3]
            w0=sc_hi*Float32(Int32((ql0>>4)|(((qh0>>qh_hi)&3)<<4))-32); w1=sc_hi*Float32(Int32((ql1>>4)|(((qh1>>qh_hi)&3)<<4))-32)
            w2=sc_hi*Float32(Int32((ql2>>4)|(((qh2>>qh_hi)&3)<<4))-32); w3=sc_hi*Float32(Int32((ql3>>4)|(((qh3>>qh_hi)&3)<<4))-32)
            a1+=w0*xs[ehi]+w1*xs[ehi+1]+w2*xs[ehi+2]+w3*xs[ehi+3]; a2+=w0*xs[256+ehi]+w1*xs[256+ehi+1]+w2*xs[256+ehi+2]+w3*xs[256+ehi+3]
            a3+=w0*xs[512+ehi]+w1*xs[512+ehi+1]+w2*xs[512+ehi+2]+w3*xs[512+ehi+3]; a4+=w0*xs[768+ehi]+w1*xs[768+ehi+1]+w2*xs[768+ehi+2]+w3*xs[768+ehi+3]
            a5+=w0*xs[1024+ehi]+w1*xs[1024+ehi+1]+w2*xs[1024+ehi+2]+w3*xs[1024+ehi+3]; a6+=w0*xs[1280+ehi]+w1*xs[1280+ehi+1]+w2*xs[1280+ehi+2]+w3*xs[1280+ehi+3]
            a7+=w0*xs[1536+ehi]+w1*xs[1536+ehi+1]+w2*xs[1536+ehi+2]+w3*xs[1536+ehi+3]; a8+=w0*xs[1792+ehi]+w1*xs[1792+ehi+1]+w2*xs[1792+ehi+2]+w3*xs[1792+ehi+3]
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5); r6=Lava.subgroup_add(a6); r7=Lava.subgroup_add(a7); r8=Lava.subgroup_add(a8)
    if valid && lane == 0
        @inbounds begin
            Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4
            Y_nt[r+4*nrows]=r5; Y_nt[r+5*nrows]=r6; Y_nt[r+6*nrows]=r7; Y_nt[r+7*nrows]=r8
        end
    end
end

@kernel cpu=false function _lqf_generic_nt_kernel!(
    Y_nt, @Const(W), @Const(X_nt), @Const(kv), @Const(g2), @Const(g3), @Const(ks),
    kind::Int, ne0::Int, nrows::Int, row_bytes::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0
    if valid
        rowoff = (r - 1) * row_bytes
        e = lane
        @inbounds while e < ne0
            w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
            idx = e + 1
            a1 += w * X_nt[idx]; a2 += w * X_nt[idx + ne0]
            a3 += w * X_nt[idx + 2 * ne0]; a4 += w * X_nt[idx + 3 * ne0]
            e += 32
        end
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    if valid && lane == 0
        @inbounds begin Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4; end
    end
end

@kernel cpu=false function _lqf_generic_nt_kernel!(
    Y_nt, @Const(W), @Const(X_nt), @Const(kv), @Const(g2), @Const(g3), @Const(ks),
    kind::Int, ne0::Int, nrows::Int, row_bytes::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1=0.0f0; a2=0.0f0; a3=0.0f0; a4=0.0f0; a5=0.0f0; a6=0.0f0; a7=0.0f0; a8=0.0f0
    if valid
        rowoff = (r - 1) * row_bytes
        e = lane
        @inbounds while e < ne0
            w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
            idx = e + 1
            a1 += w * X_nt[idx];             a2 += w * X_nt[idx + ne0]
            a3 += w * X_nt[idx + 2 * ne0];   a4 += w * X_nt[idx + 3 * ne0]
            a5 += w * X_nt[idx + 4 * ne0];   a6 += w * X_nt[idx + 5 * ne0]
            a7 += w * X_nt[idx + 6 * ne0];   a8 += w * X_nt[idx + 7 * ne0]
            e += 32
        end
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5); r6=Lava.subgroup_add(a6); r7=Lava.subgroup_add(a7); r8=Lava.subgroup_add(a8)
    if valid && lane == 0
        @inbounds begin
            Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4
            Y_nt[r+4*nrows]=r5; Y_nt[r+5*nrows]=r6; Y_nt[r+6*nrows]=r7; Y_nt[r+7*nrows]=r8
        end
    end
end

@kernel cpu=false function _lqf_embed_quant_nt_kernel!(
    dst_nt, @Const(W), @Const(tok_ids), @Const(kv), @Const(g2), @Const(g3), @Const(ks),
    kind::Int, ne0::Int, row_bytes::Int, T::Int, tok_off::Int,
)
    idx = @index(Global, Linear)
    total = T * ne0
    idx <= total || return
    q = idx - 1
    t = q ÷ ne0 + 1
    e = q - (t - 1) * ne0
    tid = Int(@inbounds tok_ids[tok_off + t])
    rowoff = tid * row_bytes
    @inbounds dst_nt[idx] = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
end

function _lqf_matmul_nt!(Y_nt, X_nt, q::LavaBlockQuant)
    ntok = size(X_nt, 2)
    _lqf_can_warp() || return false
    backend = Lava.KernelAbstractions.get_backend(X_nt)
    if ntok == 1
        ng = cld(q.nrows, _LQF_WARPS)
        if q.kind == _LQ_KIND_Q4_K && q.data_u32 !== nothing
            w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
            _lqf_q4k_t1_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif q.kind == _LQ_KIND_Q6_K && q.data_u32 !== nothing
            w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
            _lqf_q6k_t1_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows, q.row_bytes;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif q.kind == _LQ_KIND_IQ3_XXS
            tb = _lq_tables()
            warg = (q.data_u32 !== nothing && (q.row_bytes & 1) == 0) ? (q.data_u32::Lava.LavaArray{UInt32, 1}) : q.data
            _lqf_iq3xxs_t1_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, tb.ks, q.ne0, q.nrows, q.row_bytes;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        elseif q.kind == _LQ_KIND_IQ3_S
            tb = _lq_tables()
            warg = (q.data_u32 !== nothing && (q.row_bytes & 1) == 0) ? (q.data_u32::Lava.LavaArray{UInt32, 1}) : q.data
            _lqf_iq3s_t1_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, q.ne0, q.nrows, q.row_bytes;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        else
            tb = _lq_tables()
            _lqf_generic_t_kernel!(backend)(Y_nt, q.data, X_nt, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(1);
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
            return true
        end
    end
    if ntok == 16
        if q.kind == _LQ_KIND_Q4_K && q.data_u32 !== nothing
            w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
            ng8 = cld(q.nrows, 8)
            _lqf_q4k_nt_t16_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows;
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
        # Reuse fast T=8 shmem kernels cleanly on two 8-token slices (0 extra shmem/spill)
        x1 = Lava.GPUArrays.derive(Float32, X_nt, (q.ne0, 8), 0)
        x2 = Lava.GPUArrays.derive(Float32, X_nt, (q.ne0, 8), 8 * q.ne0)
        y1 = Lava.GPUArrays.derive(Float32, Y_nt, (q.nrows, 8), 0)
        y2 = Lava.GPUArrays.derive(Float32, Y_nt, (q.nrows, 8), 8 * q.nrows)
        return _lqf_matmul_nt!(y1, x1, q) && _lqf_matmul_nt!(y2, x2, q)
    end
    if q.kind == _LQ_KIND_Q4_K && q.data_u32 !== nothing
        w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
        ng8 = cld(q.nrows, 8)
        if ntok == 4
            _lqf_q4k_nt_shmem_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        elseif ntok == 8
            _lqf_q4k_nt_shmem_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
    elseif q.kind == _LQ_KIND_Q6_K && q.data_u32 !== nothing
        w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
        ng8 = cld(q.nrows, 8)
        if ntok == 4
            _lqf_q6k_nt_shmem_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        elseif ntok == 8
            _lqf_q6k_nt_shmem_kernel!(backend)(Y_nt, w32, X_nt, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
    elseif q.kind == _LQ_KIND_IQ3_XXS
        tb = _lq_tables()
        warg = (q.data_u32 !== nothing && (q.row_bytes & 1) == 0) ? (q.data_u32::Lava.LavaArray{UInt32, 1}) : q.data
        ng8 = cld(q.nrows, 8)
        if ntok == 4
            _lqf_iq3xxs_nt_shmem_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, tb.ks, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        elseif ntok == 8
            _lqf_iq3xxs_nt_shmem_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, tb.ks, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
    elseif q.kind == _LQ_KIND_IQ3_S
        tb = _lq_tables()
        warg = (q.data_u32 !== nothing && (q.row_bytes & 1) == 0) ? (q.data_u32::Lava.LavaArray{UInt32, 1}) : q.data
        ng8 = cld(q.nrows, 8)
        if ntok == 4
            _lqf_iq3s_nt_shmem_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        elseif ntok == 8
            _lqf_iq3s_nt_shmem_kernel!(backend)(Y_nt, warg, X_nt, tb.g3, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
    elseif ntok in (4, 8)
        tb = _lq_tables()
        ng8 = cld(q.nrows, 8)
        if ntok == 4
            _lqf_generic_nt_shmem_kernel!(backend)(Y_nt, q.data, X_nt, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        else
            _lqf_generic_nt_shmem_kernel!(backend)(Y_nt, q.data, X_nt, tb.kv, tb.g2, tb.g3, tb.ks,
                q.kind, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
            return true
        end
    end
    return false
end

function _lqf_gateup_swiglu_nt!(Act_nt, X_nt, wg::LavaBlockQuant, wu::LavaBlockQuant)
    ntok = size(X_nt, 2)
    (_lqf_can_warp() &&
     wg.kind == _LQ_KIND_Q4_K && wu.kind == _LQ_KIND_Q4_K &&
     wg.data_u32 !== nothing && wu.data_u32 !== nothing &&
     wg.nrows == wu.nrows && wg.ne0 == wu.ne0 &&
     ntok in (1, 4, 8, 16)) || return false
    backend = Lava.KernelAbstractions.get_backend(X_nt)
    wg32 = wg.data_u32::Lava.LavaArray{UInt32, 1}
    wu32 = wu.data_u32::Lava.LavaArray{UInt32, 1}
    if ntok == 1
        ng = cld(wg.nrows, _LQF_WARPS)
        _lqf_q4k_gateup_t1_kernel!(backend)(Act_nt, wg32, wu32, X_nt, wg.ne0, wg.nrows;
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
        return true
    elseif ntok == 16
        x1 = Lava.GPUArrays.derive(Float32, X_nt, (wg.ne0, 8), 0)
        x2 = Lava.GPUArrays.derive(Float32, X_nt, (wg.ne0, 8), 8 * wg.ne0)
        a1 = Lava.GPUArrays.derive(Float32, Act_nt, (wg.nrows, 8), 0)
        a2 = Lava.GPUArrays.derive(Float32, Act_nt, (wg.nrows, 8), 8 * wg.nrows)
        return _lqf_gateup_swiglu_nt!(a1, x1, wg, wu) && _lqf_gateup_swiglu_nt!(a2, x2, wg, wu)
    end
    ng8 = cld(wg.nrows, 8)
    if ntok == 4
        _lqf_q4k_gateup_nt_shmem_kernel!(backend)(Act_nt, wg32, wu32, X_nt, wg.ne0, wg.nrows, Val(4);
            ndrange=ng8 * 256, workgroupsize=(256,))
    else
        _lqf_q4k_gateup_nt_shmem_kernel!(backend)(Act_nt, wg32, wu32, X_nt, wg.ne0, wg.nrows, Val(8);
            ndrange=ng8 * 256, workgroupsize=(256,))
    end
    return true
end

# ---------------------------------------------------------------------------
# 8. Fast IQ3_XXS, IQ3_S, Generic Shmem & T=16 Q4_K Kernels
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_q4k_nt_t16_kernel!(Y_nt, @Const(W32), @Const(X_nt), ne0::Int, nrows::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0;a5=0f0;a6=0f0;a7=0f0;a8=0f0
    a9=0f0;a10=0f0;a11=0f0;a12=0f0;a13=0f0;a14=0f0;a15=0f0;a16=0f0
    nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7
    elo = (j << 6) + (p << 2) + 1; ehi = elo + 32
    sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        dl0=0.0f0; m0=0.0f0; dl1=0.0f0; m1=0.0f0; qw=UInt32(0)
        if valid
            b32 = row32 + sb * 36
            w0 = W32[b32+1]; d=_lqf_f16_lo(w0); dmin=_lqf_f16_hi(w0)
            s0=W32[b32+2]; s1=W32[b32+3]; s2=W32[b32+4]
            sc0,mn0=_lqf_q4k_scale_min(s0,s1,s2,2*j); sc1,mn1=_lqf_q4k_scale_min(s0,s1,s2,2*j+1)
            dl0=d*Float32(sc0); m0=dmin*Float32(mn0); dl1=d*Float32(sc1); m1=dmin*Float32(mn1)
            qw=W32[b32+5+lane]
            u0=dl0*Float32(qw&15)-m0; u1=dl0*Float32((qw>>8)&15)-m0; u2=dl0*Float32((qw>>16)&15)-m0; u3=dl0*Float32((qw>>24)&15)-m0
            a1+=u0*xs[elo]+u1*xs[elo+1]+u2*xs[elo+2]+u3*xs[elo+3]; a2+=u0*xs[256+elo]+u1*xs[256+elo+1]+u2*xs[256+elo+2]+u3*xs[256+elo+3]
            a3+=u0*xs[512+elo]+u1*xs[512+elo+1]+u2*xs[512+elo+2]+u3*xs[512+elo+3]; a4+=u0*xs[768+elo]+u1*xs[768+elo+1]+u2*xs[768+elo+2]+u3*xs[768+elo+3]
            a5+=u0*xs[1024+elo]+u1*xs[1024+elo+1]+u2*xs[1024+elo+2]+u3*xs[1024+elo+3]; a6+=u0*xs[1280+elo]+u1*xs[1280+elo+1]+u2*xs[1280+elo+2]+u3*xs[1280+elo+3]
            a7+=u0*xs[1536+elo]+u1*xs[1536+elo+1]+u2*xs[1536+elo+2]+u3*xs[1536+elo+3]; a8+=u0*xs[1792+elo]+u1*xs[1792+elo+1]+u2*xs[1792+elo+2]+u3*xs[1792+elo+3]
            v0=dl1*Float32((qw>>4)&15)-m1; v1=dl1*Float32((qw>>12)&15)-m1; v2=dl1*Float32((qw>>20)&15)-m1; v3=dl1*Float32((qw>>28)&15)-m1
            a1+=v0*xs[ehi]+v1*xs[ehi+1]+v2*xs[ehi+2]+v3*xs[ehi+3]; a2+=v0*xs[256+ehi]+v1*xs[256+ehi+1]+v2*xs[256+ehi+2]+v3*xs[256+ehi+3]
            a3+=v0*xs[512+ehi]+v1*xs[512+ehi+1]+v2*xs[512+ehi+2]+v3*xs[512+ehi+3]; a4+=v0*xs[768+ehi]+v1*xs[768+ehi+1]+v2*xs[768+ehi+2]+v3*xs[768+ehi+3]
            a5+=v0*xs[1024+ehi]+v1*xs[1024+ehi+1]+v2*xs[1024+ehi+2]+v3*xs[1024+ehi+3]; a6+=v0*xs[1280+ehi]+v1*xs[1280+ehi+1]+v2*xs[1280+ehi+2]+v3*xs[1280+ehi+3]
            a7+=v0*xs[1536+ehi]+v1*xs[1536+ehi+1]+v2*xs[1536+ehi+2]+v3*xs[1536+ehi+3]; a8+=v0*xs[1792+ehi]+v1*xs[1792+ehi+1]+v2*xs[1792+ehi+2]+v3*xs[1792+ehi+3]
        end
        @synchronize()
        xs[tl]=X_nt[xoff+8*ne0]; xs[tl+256]=X_nt[xoff+9*ne0]; xs[tl+512]=X_nt[xoff+10*ne0]; xs[tl+768]=X_nt[xoff+11*ne0]
        xs[tl+1024]=X_nt[xoff+12*ne0]; xs[tl+1280]=X_nt[xoff+13*ne0]; xs[tl+1536]=X_nt[xoff+14*ne0]; xs[tl+1792]=X_nt[xoff+15*ne0]
        @synchronize()
        if valid
            u0=dl0*Float32(qw&15)-m0; u1=dl0*Float32((qw>>8)&15)-m0; u2=dl0*Float32((qw>>16)&15)-m0; u3=dl0*Float32((qw>>24)&15)-m0
            a9+=u0*xs[elo]+u1*xs[elo+1]+u2*xs[elo+2]+u3*xs[elo+3]; a10+=u0*xs[256+elo]+u1*xs[256+elo+1]+u2*xs[256+elo+2]+u3*xs[256+elo+3]
            a11+=u0*xs[512+elo]+u1*xs[512+elo+1]+u2*xs[512+elo+2]+u3*xs[512+elo+3]; a12+=u0*xs[768+elo]+u1*xs[768+elo+1]+u2*xs[768+elo+2]+u3*xs[768+elo+3]
            a13+=u0*xs[1024+elo]+u1*xs[1024+elo+1]+u2*xs[1024+elo+2]+u3*xs[1024+elo+3]; a14+=u0*xs[1280+elo]+u1*xs[1280+elo+1]+u2*xs[1280+elo+2]+u3*xs[1280+elo+3]
            a15+=u0*xs[1536+elo]+u1*xs[1536+elo+1]+u2*xs[1536+elo+2]+u3*xs[1536+elo+3]; a16+=u0*xs[1792+elo]+u1*xs[1792+elo+1]+u2*xs[1792+elo+2]+u3*xs[1792+elo+3]
            v0=dl1*Float32((qw>>4)&15)-m1; v1=dl1*Float32((qw>>12)&15)-m1; v2=dl1*Float32((qw>>20)&15)-m1; v3=dl1*Float32((qw>>28)&15)-m1
            a9+=v0*xs[ehi]+v1*xs[ehi+1]+v2*xs[ehi+2]+v3*xs[ehi+3]; a10+=v0*xs[256+ehi]+v1*xs[256+ehi+1]+v2*xs[256+ehi+2]+v3*xs[256+ehi+3]
            a11+=v0*xs[512+ehi]+v1*xs[512+ehi+1]+v2*xs[512+ehi+2]+v3*xs[512+ehi+3]; a12+=v0*xs[768+ehi]+v1*xs[768+ehi+1]+v2*xs[768+ehi+2]+v3*xs[768+ehi+3]
            a13+=v0*xs[1024+ehi]+v1*xs[1024+ehi+1]+v2*xs[1024+ehi+2]+v3*xs[1024+ehi+3]; a14+=v0*xs[1280+ehi]+v1*xs[1280+ehi+1]+v2*xs[1280+ehi+2]+v3*xs[1280+ehi+3]
            a15+=v0*xs[1536+ehi]+v1*xs[1536+ehi+1]+v2*xs[1536+ehi+2]+v3*xs[1536+ehi+3]; a16+=v0*xs[1792+ehi]+v1*xs[1792+ehi+1]+v2*xs[1792+ehi+2]+v3*xs[1792+ehi+3]
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5); r6=Lava.subgroup_add(a6); r7=Lava.subgroup_add(a7); r8=Lava.subgroup_add(a8)
    r9=Lava.subgroup_add(a9); r10=Lava.subgroup_add(a10); r11=Lava.subgroup_add(a11); r12=Lava.subgroup_add(a12)
    r13=Lava.subgroup_add(a13); r14=Lava.subgroup_add(a14); r15=Lava.subgroup_add(a15); r16=Lava.subgroup_add(a16)
    if valid && lane == 0
        @inbounds begin
            Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4
            Y_nt[r+4*nrows]=r5; Y_nt[r+5*nrows]=r6; Y_nt[r+6*nrows]=r7; Y_nt[r+7*nrows]=r8
            Y_nt[r+8*nrows]=r9; Y_nt[r+9*nrows]=r10; Y_nt[r+10*nrows]=r11; Y_nt[r+11*nrows]=r12
            Y_nt[r+12*nrows]=r13; Y_nt[r+13*nrows]=r14; Y_nt[r+14*nrows]=r15; Y_nt[r+15*nrows]=r16
        end
    end
end

@inline _lqf_iq3xxs_unpack8(W32::AbstractVector{UInt32}, b::Int, lane::Int, g3, ks) =
    _lq_iq3xxs_unpack8_u32(W32, b, lane, g3, ks)

@inline function _lqf_iq3xxs_unpack8(W, b::Int, lane::Int, g3, ks)
    ib32 = lane >> 2; l = lane & 3
    @inbounds begin
        d = _lqf_f16_u32(UInt32(W[b + 1]) | (UInt32(W[b + 2]) << 8))
        ao = b + 66 + 4 * ib32
        aux = UInt32(W[ao + 1]) | (UInt32(W[ao + 2]) << 8) | (UInt32(W[ao + 3]) << 16) | (UInt32(W[ao + 4]) << 24)
        db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
        signs = UInt32(ks[Int((aux >> (7 * l)) & UInt32(0x7f)) + 1])
        qb = b + 2 + 8 * ib32 + 2 * l
        wlo = g3[Int(W[qb + 1]) + 1]
        whi = g3[Int(W[qb + 2]) + 1]
        return (db, signs, wlo, whi)
    end
end

@inline _lqf_iq3s_unpack8(W32::AbstractVector{UInt32}, b::Int, lane::Int, g3) =
    _lq_iq3s_unpack8_u32(W32, b, lane, g3)

@inline function _lqf_iq3s_unpack8(W, b::Int, lane::Int, g3)
    k = lane >> 2; l = lane & 3
    @inbounds begin
        d = _lqf_f16_u32(UInt32(W[b + 1]) | (UInt32(W[b + 2]) << 8))
        qh = Int32(W[b + 66 + k + 1])
        gi0 = (Int(W[b + 2 + 8 * k + 2 * l + 1]) | (Int(qh << (8 - 2 * l)) & 256)) + _LQ_G3_S
        gi1 = (Int(W[b + 2 + 8 * k + 2 * l + 2]) | (Int(qh << (7 - 2 * l)) & 256)) + _LQ_G3_S
        sb_sign = UInt32(W[b + 74 + 4 * k + l + 1])
        scb = UInt32(W[b + 106 + (k >> 1) + 1])
        s4 = (k & 1) == 0 ? (scb & UInt32(0x0f)) : (scb >> 4)
        db = d * Float32(2 * s4 + 1)
        wlo = g3[gi0 + 1]; whi = g3[gi1 + 1]
        return (db, sb_sign, wlo, whi)
    end
end

@inline function _lqf_dot8(db::Float32, sg::UInt32, wlo::UInt32, whi::UInt32, xs, e0::Int)
    @inbounds begin
        s0 = ((sg >> 0) & UInt32(1)) == UInt32(1) ? -db : db
        s1 = ((sg >> 1) & UInt32(1)) == UInt32(1) ? -db : db
        s2 = ((sg >> 2) & UInt32(1)) == UInt32(1) ? -db : db
        s3 = ((sg >> 3) & UInt32(1)) == UInt32(1) ? -db : db
        s4 = ((sg >> 4) & UInt32(1)) == UInt32(1) ? -db : db
        s5 = ((sg >> 5) & UInt32(1)) == UInt32(1) ? -db : db
        s6 = ((sg >> 6) & UInt32(1)) == UInt32(1) ? -db : db
        s7 = ((sg >> 7) & UInt32(1)) == UInt32(1) ? -db : db
        return (s0 * Float32((wlo >> 0) & UInt32(0xff))) * xs[e0 + 1] +
               (s1 * Float32((wlo >> 8) & UInt32(0xff))) * xs[e0 + 2] +
               (s2 * Float32((wlo >> 16) & UInt32(0xff))) * xs[e0 + 3] +
               (s3 * Float32((wlo >> 24) & UInt32(0xff))) * xs[e0 + 4] +
               (s4 * Float32((whi >> 0) & UInt32(0xff))) * xs[e0 + 5] +
               (s5 * Float32((whi >> 8) & UInt32(0xff))) * xs[e0 + 6] +
               (s6 * Float32((whi >> 16) & UInt32(0xff))) * xs[e0 + 7] +
               (s7 * Float32((whi >> 24) & UInt32(0xff))) * xs[e0 + 8]
    end
end

@kernel cpu=false function _lqf_iq3xxs_t1_kernel!(Y, @Const(W), @Const(X), @Const(g3), @Const(ks), ne0::Int, nrows::Int, row_bytes::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
        sb = 0
        @inbounds while sb < nsb
            db, sg, wlo, whi = _lqf_iq3xxs_unpack8(W, rowoff + sb * 98, lane, g3, ks)
            a1 += _lqf_dot8(db, sg, wlo, whi, X, (sb << 8) + (lane << 3))
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

@kernel cpu=false function _lqf_iq3s_t1_kernel!(Y, @Const(W), @Const(X), @Const(g3), ne0::Int, nrows::Int, row_bytes::Int)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
        sb = 0
        @inbounds while sb < nsb
            db, sg, wlo, whi = _lqf_iq3s_unpack8(W, rowoff + sb * 110, lane, g3)
            a1 += _lqf_dot8(db, sg, wlo, whi, X, (sb << 8) + (lane << 3))
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

@kernel cpu=false function _lqf_iq3xxs_nt_shmem_kernel!(Y_nt, @Const(W), @Const(X_nt), @Const(g3), @Const(ks), ne0::Int, nrows::Int, row_bytes::Int, ::Val{4})
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; e0 = lane << 3; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        @synchronize()
        if valid
            db, sg, wlo, whi = _lqf_iq3xxs_unpack8(W, rowoff + sb * 98, lane, g3, ks)
            a1+=_lqf_dot8(db,sg,wlo,whi,xs,e0); a2+=_lqf_dot8(db,sg,wlo,whi,xs,256+e0)
            a3+=_lqf_dot8(db,sg,wlo,whi,xs,512+e0); a4+=_lqf_dot8(db,sg,wlo,whi,xs,768+e0)
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    if valid && lane==0; @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4; end; end
end

@kernel cpu=false function _lqf_iq3xxs_nt_shmem_kernel!(Y_nt, @Const(W), @Const(X_nt), @Const(g3), @Const(ks), ne0::Int, nrows::Int, row_bytes::Int, ::Val{8})
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0;a5=0f0;a6=0f0;a7=0f0;a8=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; e0 = lane << 3; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        if valid
            db, sg, wlo, whi = _lqf_iq3xxs_unpack8(W, rowoff + sb * 98, lane, g3, ks)
            a1+=_lqf_dot8(db,sg,wlo,whi,xs,e0); a2+=_lqf_dot8(db,sg,wlo,whi,xs,256+e0)
            a3+=_lqf_dot8(db,sg,wlo,whi,xs,512+e0); a4+=_lqf_dot8(db,sg,wlo,whi,xs,768+e0)
            a5+=_lqf_dot8(db,sg,wlo,whi,xs,1024+e0); a6+=_lqf_dot8(db,sg,wlo,whi,xs,1280+e0)
            a7+=_lqf_dot8(db,sg,wlo,whi,xs,1536+e0); a8+=_lqf_dot8(db,sg,wlo,whi,xs,1792+e0)
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5);r6=Lava.subgroup_add(a6);r7=Lava.subgroup_add(a7);r8=Lava.subgroup_add(a8)
    if valid && lane==0
        @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4;Y_nt[r+4*nrows]=r5;Y_nt[r+5*nrows]=r6;Y_nt[r+6*nrows]=r7;Y_nt[r+7*nrows]=r8; end
    end
end

@kernel cpu=false function _lqf_iq3s_nt_shmem_kernel!(Y_nt, @Const(W), @Const(X_nt), @Const(g3), ne0::Int, nrows::Int, row_bytes::Int, ::Val{4})
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; e0 = lane << 3; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        @synchronize()
        if valid
            db, sg, wlo, whi = _lqf_iq3s_unpack8(W, rowoff + sb * 110, lane, g3)
            a1+=_lqf_dot8(db,sg,wlo,whi,xs,e0); a2+=_lqf_dot8(db,sg,wlo,whi,xs,256+e0)
            a3+=_lqf_dot8(db,sg,wlo,whi,xs,512+e0); a4+=_lqf_dot8(db,sg,wlo,whi,xs,768+e0)
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    if valid && lane==0; @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4; end; end
end

@kernel cpu=false function _lqf_iq3s_nt_shmem_kernel!(Y_nt, @Const(W), @Const(X_nt), @Const(g3), ne0::Int, nrows::Int, row_bytes::Int, ::Val{8})
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0;a5=0f0;a6=0f0;a7=0f0;a8=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; e0 = lane << 3; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        if valid
            db, sg, wlo, whi = _lqf_iq3s_unpack8(W, rowoff + sb * 110, lane, g3)
            a1+=_lqf_dot8(db,sg,wlo,whi,xs,e0); a2+=_lqf_dot8(db,sg,wlo,whi,xs,256+e0)
            a3+=_lqf_dot8(db,sg,wlo,whi,xs,512+e0); a4+=_lqf_dot8(db,sg,wlo,whi,xs,768+e0)
            a5+=_lqf_dot8(db,sg,wlo,whi,xs,1024+e0); a6+=_lqf_dot8(db,sg,wlo,whi,xs,1280+e0)
            a7+=_lqf_dot8(db,sg,wlo,whi,xs,1536+e0); a8+=_lqf_dot8(db,sg,wlo,whi,xs,1792+e0)
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5);r6=Lava.subgroup_add(a6);r7=Lava.subgroup_add(a7);r8=Lava.subgroup_add(a8)
    if valid && lane==0
        @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4;Y_nt[r+4*nrows]=r5;Y_nt[r+5*nrows]=r6;Y_nt[r+6*nrows]=r7;Y_nt[r+7*nrows]=r8; end
    end
end

@kernel cpu=false function _lqf_generic_nt_shmem_kernel!(
    Y_nt, @Const(W), @Const(X_nt), @Const(kv), @Const(g2), @Const(g3), @Const(ks),
    kind::Int, ne0::Int, nrows::Int, row_bytes::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (1024,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        @synchronize()
        if valid
            s = 0
            while s < 8
                es = (s << 5) + lane
                w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, (sb << 8) + es)
                idx = es + 1
                a1 += w * xs[idx]; a2 += w * xs[idx + 256]; a3 += w * xs[idx + 512]; a4 += w * xs[idx + 768]
                s += 1
            end
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    if valid && lane==0; @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4; end; end
end

@kernel cpu=false function _lqf_generic_nt_shmem_kernel!(
    Y_nt, @Const(W), @Const(X_nt), @Const(kv), @Const(g2), @Const(g3), @Const(ks),
    kind::Int, ne0::Int, nrows::Int, row_bytes::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    xs = @localmem Float32 (2048,)
    a1=0f0;a2=0f0;a3=0f0;a4=0f0;a5=0f0;a6=0f0;a7=0f0;a8=0f0
    nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes; sb = 0
    @inbounds while sb < nsb
        xoff = (sb << 8) + tl
        xs[tl]=X_nt[xoff]; xs[tl+256]=X_nt[xoff+ne0]; xs[tl+512]=X_nt[xoff+2*ne0]; xs[tl+768]=X_nt[xoff+3*ne0]
        xs[tl+1024]=X_nt[xoff+4*ne0]; xs[tl+1280]=X_nt[xoff+5*ne0]; xs[tl+1536]=X_nt[xoff+6*ne0]; xs[tl+1792]=X_nt[xoff+7*ne0]
        @synchronize()
        if valid
            s = 0
            while s < 8
                es = (s << 5) + lane
                w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, (sb << 8) + es)
                idx = es + 1
                a1 += w * xs[idx];        a2 += w * xs[idx + 256];  a3 += w * xs[idx + 512];  a4 += w * xs[idx + 768]
                a5 += w * xs[idx + 1024]; a6 += w * xs[idx + 1280]; a7 += w * xs[idx + 1536]; a8 += w * xs[idx + 1792]
                s += 1
            end
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1);r2=Lava.subgroup_add(a2);r3=Lava.subgroup_add(a3);r4=Lava.subgroup_add(a4)
    r5=Lava.subgroup_add(a5);r6=Lava.subgroup_add(a6);r7=Lava.subgroup_add(a7);r8=Lava.subgroup_add(a8)
    if valid && lane==0
        @inbounds begin Y_nt[r]=r1;Y_nt[r+nrows]=r2;Y_nt[r+2*nrows]=r3;Y_nt[r+3*nrows]=r4;Y_nt[r+4*nrows]=r5;Y_nt[r+5*nrows]=r6;Y_nt[r+6*nrows]=r7;Y_nt[r+7*nrows]=r8; end
    end
end
