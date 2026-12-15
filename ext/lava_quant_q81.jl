# Q8_1 on-the-fly activation quantization + hardware OpSDot (`Lava.sdot4`) GEMV/GEMM kernels
# for Q4_K, Q6_K, and fused Q4_K Gate+Up+SwiGLU across T in (1, 4, 8, 16).
#
# Layout of Q8_1 activations for X_nt::(ne0, T):
#   - q81_q::(8, nblk, T) UInt32   (8 packed Int8x4 words per 32-element block)
#   - q81_ds::(2, nblk, T) Float32 ([1]=dx=amax/127, [2]=sum_x exact FP32 block sum)
# Note: storing exact sum_x avoids Q8_1 rounding noise on Q4_K `-m` sub-block bias terms,
# while Q6_K weights are shifted symmetrically to [-32, 31] signed Int8 via 4 bitwise ops.

@inline function _lqf_q4k_q81_lane_unpack(W32, b32::Int, j::Int, lane::Int)
    @inbounds begin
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
        qw_lo = qw & UInt32(0x0f0f0f0f)
        qw_hi = (qw >> 4) & UInt32(0x0f0f0f0f)
        return (dl0, m0, dl1, m1, qw_lo, qw_hi)
    end
end

@inline function _lqf_q6k_q81_lane_unpack(W32, b::Int, h::Int, qp::Int, l4::Int, s_off::Int)
    @inbounds begin
        d = _lqf_f16_u32(_lqf_read_u32_even(W32, b + 208) & UInt32(0xffff))
        w_ql = _lqf_read_u32_even(W32, b + 64 * h + 32 * qp + 4 * l4)
        w_qh = _lqf_read_u32_even(W32, b + 128 + 32 * h + 4 * l4)
        w_sc0 = _lqf_read_u32_even(W32, b + 192 + 8 * h)
        w_sc1 = _lqf_read_u32_even(W32, b + 196 + 8 * h)
        sc_lo = _lqf_i8(w_sc0, 2 * qp + s_off) * d
        sc_hi = _lqf_i8(w_sc1, 2 * qp + s_off) * d
        qh_lo = 2 * qp
        qh_hi = 2 * qp + 4
        u_lo = (w_ql & UInt32(0x0f0f0f0f)) | (((w_qh >> qh_lo) & UInt32(0x03030303)) << 4)
        m_lo = (~u_lo) & UInt32(0x20202020)
        w_lo_s = (u_lo & UInt32(0x1f1f1f1f)) | m_lo | (m_lo << 1) | (m_lo << 2)
        u_hi = ((w_ql >> 4) & UInt32(0x0f0f0f0f)) | (((w_qh >> qh_hi) & UInt32(0x03030303)) << 4)
        m_hi = (~u_hi) & UInt32(0x20202020)
        w_hi_s = (u_hi & UInt32(0x1f1f1f1f)) | m_hi | (m_hi << 1) | (m_hi << 2)
        return (sc_lo, sc_hi, w_lo_s, w_hi_s)
    end
end

@kernel cpu=false function _lqf_quantize_q81_nt_kernel!(
    q81_q,          # (8, nblk, T) UInt32
    q81_ds,         # (2, nblk, T) Float32
    @Const(X_nt),   # (ne0, T) Float32
    ne0::Int,
    nblk::Int,
    ntok::Int,
)
    tl = @index(Local, Linear) # 1..256
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    widx = (g - 1) * 8 + wid # 0-based warp index across (nblk, ntok)
    total_warps = nblk * ntok
    widx < total_warps || return

    blk = widx % nblk + 1
    t = widx ÷ nblk + 1
    xidx = (t - 1) * ne0 + (blk - 1) * 32 + lane + 1
    v = @inbounds X_nt[xidx]

    amax = Lava.subgroup_max(abs(v))
    sum_x = Lava.subgroup_add(v)
    dx = amax / 127.0f0
    inv = amax > 0.0f0 ? (127.0f0 / amax) : 0.0f0
    qi = unsafe_trunc(Int32, clamp(round(v * inv), -127.0f0, 127.0f0))
    b0 = reinterpret(UInt32, qi) & UInt32(0xff)
    b1 = Lava.subgroup_shuffle_xor(b0, 1)
    b2 = Lava.subgroup_shuffle_xor(b0, 2)
    b3 = Lava.subgroup_shuffle_xor(b0, 3)

    if (lane & 3) == 0
        packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        p = (lane >> 2) + 1
        @inbounds q81_q[p, blk, t] = packed
    end
    if lane == 0
        @inbounds begin
            q81_ds[1, blk, t] = dx
            q81_ds[2, blk, t] = sum_x
        end
    end
end

# ---------------------------------------------------------------------------
# T = 1 OpSDot Kernels (L1-cached Q8_1 global reads, zero @localmem)
# ---------------------------------------------------------------------------

@kernel cpu=false function _lqf_q4k_q81_t1_kernel!(
    Y, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int,
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
        j = lane >> 3; p = lane & 7
        blk_off = j << 1
        sb = 0
        @inbounds while sb < nsb
            dl0, m0, dl1, m1, qw_lo, qw_hi = _lqf_q4k_q81_lane_unpack(W32, row32 + sb * 36, j, lane)
            blo = (sb << 3) + blk_off + 1
            bhi = blo + 1
            d_lo = Float32(Lava.sdot4(qw_lo, q81_q[p + 1, blo, 1]))
            d_hi = Float32(Lava.sdot4(qw_hi, q81_q[p + 1, bhi, 1]))
            a1 += (dl0 * q81_ds[1, blo, 1]) * d_lo + (dl1 * q81_ds[1, bhi, 1]) * d_hi
            if p == 0
                a1 -= m0 * q81_ds[2, blo, 1] + m1 * q81_ds[2, bhi, 1]
            end
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

@kernel cpu=false function _lqf_q4k_gateup_q81_t1_kernel!(
    Act, @Const(WG32), @Const(WU32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int,
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    ag = 0.0f0; au = 0.0f0
    if valid
        nsb = ne0 >> 8; row32 = (r - 1) * nsb * 36
        j = lane >> 3; p = lane & 7
        blk_off = j << 1
        sb = 0
        @inbounds while sb < nsb
            b32 = row32 + sb * 36
            dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi = _lqf_q4k_q81_lane_unpack(WG32, b32, j, lane)
            dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi = _lqf_q4k_q81_lane_unpack(WU32, b32, j, lane)
            blo = (sb << 3) + blk_off + 1
            bhi = blo + 1
            qx_lo = q81_q[p + 1, blo, 1]
            qx_hi = q81_q[p + 1, bhi, 1]
            dx_lo = q81_ds[1, blo, 1]
            dx_hi = q81_ds[1, bhi, 1]
            ag += (dlg0 * dx_lo) * Float32(Lava.sdot4(qwg_lo, qx_lo)) +
                  (dlg1 * dx_hi) * Float32(Lava.sdot4(qwg_hi, qx_hi))
            au += (dlu0 * dx_lo) * Float32(Lava.sdot4(qwu_lo, qx_lo)) +
                  (dlu1 * dx_hi) * Float32(Lava.sdot4(qwu_hi, qx_hi))
            if p == 0
                sx_lo = q81_ds[2, blo, 1]
                sx_hi = q81_ds[2, bhi, 1]
                ag -= mg0 * sx_lo + mg1 * sx_hi
                au -= mu0 * sx_lo + mu1 * sx_hi
            end
            sb += 1
        end
    end
    rg = Lava.subgroup_add(ag); ru = Lava.subgroup_add(au)
    if valid && lane == 0; @inbounds Act[r] = _lqf_silu(rg) * ru; end
end

@kernel cpu=false function _lqf_q6k_q81_t1_kernel!(
    Y, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, row_bytes::Int,
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1; valid = r <= nrows
    a1 = 0.0f0
    if valid
        nsb = ne0 >> 8; rowoff = (r - 1) * row_bytes
        h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
        blk_off = (h << 2) + qp
        widx = l4 + 1
        sb = 0
        @inbounds while sb < nsb
            sc_lo, sc_hi, w_lo_s, w_hi_s = _lqf_q6k_q81_lane_unpack(
                W32, rowoff + sb * 210, h, qp, l4, s_off,
            )
            blo = (sb << 3) + blk_off + 1
            bhi = blo + 2
            a1 += (sc_lo * q81_ds[1, blo, 1]) * Float32(Lava.sdot4(w_lo_s, q81_q[widx, blo, 1])) +
                  (sc_hi * q81_ds[1, bhi, 1]) * Float32(Lava.sdot4(w_hi_s, q81_q[widx, bhi, 1]))
            sb += 1
        end
    end
    r1 = Lava.subgroup_add(a1)
    if valid && lane == 0; @inbounds Y[r] = r1; end
end

# ---------------------------------------------------------------------------
# T in (4, 8, 16) Coalesced Shared-Memory Q8_1 OpSDot Kernels
# ---------------------------------------------------------------------------

@inline function _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl::Int, sb::Int, nsb::Int, nblk::Int, T::Int)
    qstride = nsb << 6
    total_q = T << 6
    u = tl - 1
    @inbounds while u < total_q
        t_ld = (u >> 6) + 1
        idx64 = u & 63
        sq[u + 1] = q81_q[(t_ld - 1) * qstride + (sb << 6) + idx64 + 1]
        u += 256
    end
    if tl <= (T << 3)
        u2 = tl - 1
        t_ld = (u2 >> 3) + 1
        b_ld = u2 & 7
        blk = (sb << 3) + b_ld + 1
        @inbounds begin
            sdx[tl] = q81_ds[1, blk, t_ld]
            ssx[tl] = q81_ds[2, blk, t_ld]
        end
    end
    return nothing
end

@inline function _lqf_q81_load_sb_ds_dx!(sq, sdx, q81_q, q81_ds, tl::Int, sb::Int, nsb::Int, nblk::Int, T::Int)
    qstride = nsb << 6
    total_q = T << 6
    u = tl - 1
    @inbounds while u < total_q
        t_ld = (u >> 6) + 1
        idx64 = u & 63
        sq[u + 1] = q81_q[(t_ld - 1) * qstride + (sb << 6) + idx64 + 1]
        u += 256
    end
    if tl <= (T << 3)
        u2 = tl - 1
        t_ld = (u2 >> 3) + 1
        b_ld = u2 & 7
        blk = (sb << 3) + b_ld + 1
        @inbounds sdx[tl] = q81_ds[1, blk, t_ld]
    end
    return nothing
end

@inline function _lqf_q4k_q81_shmem_step(
    a::Float32, sq, sdx, ssx,
    dl0::Float32, m0::Float32, dl1::Float32, m1::Float32,
    qw_lo::UInt32, qw_hi::UInt32,
    blo_l::Int, idx64_lo::Int, p::Int, t::Int,
)
    t_q = (t - 1) << 6
    t_b = (t - 1) << 3
    @inbounds begin
        qx_lo = sq[t_q + idx64_lo + 1]
        qx_hi = sq[t_q + idx64_lo + 9]
        dx_lo = sdx[t_b + blo_l + 1]
        dx_hi = sdx[t_b + blo_l + 2]
        v = a + ((dl0 * dx_lo) * Float32(Lava.sdot4(qw_lo, qx_lo)) +
                 (dl1 * dx_hi) * Float32(Lava.sdot4(qw_hi, qx_hi)))
        if p == 0
            v -= m0 * ssx[t_b + blo_l + 1] + m1 * ssx[t_b + blo_l + 2]
        end
        return v
    end
end

@inline function _lqf_q6k_q81_shmem_step(
    a::Float32, sq, sdx,
    sc_lo::Float32, sc_hi::Float32, w_lo_s::UInt32, w_hi_s::UInt32,
    blo_l::Int, idx64_lo::Int, t::Int,
)
    t_q = (t - 1) << 6
    t_b = (t - 1) << 3
    @inbounds begin
        qx_lo = sq[t_q + idx64_lo + 1]
        qx_hi = sq[t_q + idx64_lo + 17]
        dx_lo = sdx[t_b + blo_l + 1]
        dx_hi = sdx[t_b + blo_l + 3]
        return a + ((sc_lo * dx_lo) * Float32(Lava.sdot4(w_lo_s, qx_lo)) +
                    (sc_hi * dx_hi) * Float32(Lava.sdot4(w_hi_s, qx_hi)))
    end
end

@kernel cpu=false function _lqf_q4k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (256,); sdx = @localmem Float32 (32,); ssx = @localmem Float32 (32,)
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 4)
        @synchronize()
        if valid
            dl0, m0, dl1, m1, qw_lo, qw_hi = _lqf_q4k_q81_lane_unpack(W32, row32 + sb * 36, j, lane)
            a1 = _lqf_q4k_q81_shmem_step(a1, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 1)
            a2 = _lqf_q4k_q81_shmem_step(a2, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 2)
            a3 = _lqf_q4k_q81_shmem_step(a3, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 3)
            a4 = _lqf_q4k_q81_shmem_step(a4, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 4)
        end
        @synchronize()
        sb += 1
    end
    r1 = Lava.subgroup_add(a1); r2 = Lava.subgroup_add(a2)
    r3 = Lava.subgroup_add(a3); r4 = Lava.subgroup_add(a4)
    if valid && lane == 0
        @inbounds begin Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4; end
    end
end

@kernel cpu=false function _lqf_q4k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (512,); sdx = @localmem Float32 (64,); ssx = @localmem Float32 (64,)
    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0; a4 = 0.0f0; a5 = 0.0f0; a6 = 0.0f0; a7 = 0.0f0; a8 = 0.0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 8)
        @synchronize()
        if valid
            dl0, m0, dl1, m1, qw_lo, qw_hi = _lqf_q4k_q81_lane_unpack(W32, row32 + sb * 36, j, lane)
            a1 = _lqf_q4k_q81_shmem_step(a1, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 1)
            a2 = _lqf_q4k_q81_shmem_step(a2, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 2)
            a3 = _lqf_q4k_q81_shmem_step(a3, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 3)
            a4 = _lqf_q4k_q81_shmem_step(a4, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 4)
            a5 = _lqf_q4k_q81_shmem_step(a5, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 5)
            a6 = _lqf_q4k_q81_shmem_step(a6, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 6)
            a7 = _lqf_q4k_q81_shmem_step(a7, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 7)
            a8 = _lqf_q4k_q81_shmem_step(a8, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 8)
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

@kernel cpu=false function _lqf_q4k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{16},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (1024,); sdx = @localmem Float32 (128,); ssx = @localmem Float32 (128,)
    a1=0f0; a2=0f0; a3=0f0; a4=0f0; a5=0f0; a6=0f0; a7=0f0; a8=0f0
    a9=0f0; a10=0f0; a11=0f0; a12=0f0; a13=0f0; a14=0f0; a15=0f0; a16=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 16)
        @synchronize()
        if valid
            dl0, m0, dl1, m1, qw_lo, qw_hi = _lqf_q4k_q81_lane_unpack(W32, row32 + sb * 36, j, lane)
            a1  = _lqf_q4k_q81_shmem_step(a1,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 1)
            a2  = _lqf_q4k_q81_shmem_step(a2,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 2)
            a3  = _lqf_q4k_q81_shmem_step(a3,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 3)
            a4  = _lqf_q4k_q81_shmem_step(a4,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 4)
            a5  = _lqf_q4k_q81_shmem_step(a5,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 5)
            a6  = _lqf_q4k_q81_shmem_step(a6,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 6)
            a7  = _lqf_q4k_q81_shmem_step(a7,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 7)
            a8  = _lqf_q4k_q81_shmem_step(a8,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 8)
            a9  = _lqf_q4k_q81_shmem_step(a9,  sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 9)
            a10 = _lqf_q4k_q81_shmem_step(a10, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 10)
            a11 = _lqf_q4k_q81_shmem_step(a11, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 11)
            a12 = _lqf_q4k_q81_shmem_step(a12, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 12)
            a13 = _lqf_q4k_q81_shmem_step(a13, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 13)
            a14 = _lqf_q4k_q81_shmem_step(a14, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 14)
            a15 = _lqf_q4k_q81_shmem_step(a15, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 15)
            a16 = _lqf_q4k_q81_shmem_step(a16, sq, sdx, ssx, dl0, m0, dl1, m1, qw_lo, qw_hi, blo_l, idx64_lo, p, 16)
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

@kernel cpu=false function _lqf_q6k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, row_bytes::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (256,); sdx = @localmem Float32 (32,)
    a1=0f0; a2=0f0; a3=0f0; a4=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; rowoff = (r - 1) * row_bytes
    h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
    blo_l = (h << 2) + qp; idx64_lo = (blo_l << 3) + l4
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb_ds_dx!(sq, sdx, q81_q, q81_ds, tl, sb, nsb, nblk, 4)
        @synchronize()
        if valid
            sc_lo, sc_hi, w_lo_s, w_hi_s = _lqf_q6k_q81_lane_unpack(W32, rowoff + sb * 210, h, qp, l4, s_off)
            a1 = _lqf_q6k_q81_shmem_step(a1, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 1)
            a2 = _lqf_q6k_q81_shmem_step(a2, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 2)
            a3 = _lqf_q6k_q81_shmem_step(a3, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 3)
            a4 = _lqf_q6k_q81_shmem_step(a4, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 4)
        end
        @synchronize()
        sb += 1
    end
    r1=Lava.subgroup_add(a1); r2=Lava.subgroup_add(a2); r3=Lava.subgroup_add(a3); r4=Lava.subgroup_add(a4)
    if valid && lane == 0
        @inbounds begin Y_nt[r]=r1; Y_nt[r+nrows]=r2; Y_nt[r+2*nrows]=r3; Y_nt[r+3*nrows]=r4; end
    end
end

@kernel cpu=false function _lqf_q6k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, row_bytes::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (512,); sdx = @localmem Float32 (64,)
    a1=0f0; a2=0f0; a3=0f0; a4=0f0; a5=0f0; a6=0f0; a7=0f0; a8=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; rowoff = (r - 1) * row_bytes
    h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
    blo_l = (h << 2) + qp; idx64_lo = (blo_l << 3) + l4
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb_ds_dx!(sq, sdx, q81_q, q81_ds, tl, sb, nsb, nblk, 8)
        @synchronize()
        if valid
            sc_lo, sc_hi, w_lo_s, w_hi_s = _lqf_q6k_q81_lane_unpack(W32, rowoff + sb * 210, h, qp, l4, s_off)
            a1 = _lqf_q6k_q81_shmem_step(a1, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 1)
            a2 = _lqf_q6k_q81_shmem_step(a2, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 2)
            a3 = _lqf_q6k_q81_shmem_step(a3, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 3)
            a4 = _lqf_q6k_q81_shmem_step(a4, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 4)
            a5 = _lqf_q6k_q81_shmem_step(a5, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 5)
            a6 = _lqf_q6k_q81_shmem_step(a6, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 6)
            a7 = _lqf_q6k_q81_shmem_step(a7, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 7)
            a8 = _lqf_q6k_q81_shmem_step(a8, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 8)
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

@kernel cpu=false function _lqf_q6k_q81_nt_shmem_kernel!(
    Y_nt, @Const(W32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, row_bytes::Int, ::Val{16},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (1024,); sdx = @localmem Float32 (128,)
    a1=0f0; a2=0f0; a3=0f0; a4=0f0; a5=0f0; a6=0f0; a7=0f0; a8=0f0
    a9=0f0; a10=0f0; a11=0f0; a12=0f0; a13=0f0; a14=0f0; a15=0f0; a16=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; rowoff = (r - 1) * row_bytes
    h = lane >> 4; qp = (lane >> 3) & 1; l4 = lane & 7; s_off = l4 >> 2
    blo_l = (h << 2) + qp; idx64_lo = (blo_l << 3) + l4
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb_ds_dx!(sq, sdx, q81_q, q81_ds, tl, sb, nsb, nblk, 16)
        @synchronize()
        if valid
            sc_lo, sc_hi, w_lo_s, w_hi_s = _lqf_q6k_q81_lane_unpack(W32, rowoff + sb * 210, h, qp, l4, s_off)
            a1  = _lqf_q6k_q81_shmem_step(a1,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 1)
            a2  = _lqf_q6k_q81_shmem_step(a2,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 2)
            a3  = _lqf_q6k_q81_shmem_step(a3,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 3)
            a4  = _lqf_q6k_q81_shmem_step(a4,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 4)
            a5  = _lqf_q6k_q81_shmem_step(a5,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 5)
            a6  = _lqf_q6k_q81_shmem_step(a6,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 6)
            a7  = _lqf_q6k_q81_shmem_step(a7,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 7)
            a8  = _lqf_q6k_q81_shmem_step(a8,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 8)
            a9  = _lqf_q6k_q81_shmem_step(a9,  sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 9)
            a10 = _lqf_q6k_q81_shmem_step(a10, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 10)
            a11 = _lqf_q6k_q81_shmem_step(a11, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 11)
            a12 = _lqf_q6k_q81_shmem_step(a12, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 12)
            a13 = _lqf_q6k_q81_shmem_step(a13, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 13)
            a14 = _lqf_q6k_q81_shmem_step(a14, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 14)
            a15 = _lqf_q6k_q81_shmem_step(a15, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 15)
            a16 = _lqf_q6k_q81_shmem_step(a16, sq, sdx, sc_lo, sc_hi, w_lo_s, w_hi_s, blo_l, idx64_lo, 16)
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

@kernel cpu=false function _lqf_q4k_gateup_q81_nt_shmem_kernel!(
    Act_nt, @Const(WG32), @Const(WU32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{4},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (256,); sdx = @localmem Float32 (32,); ssx = @localmem Float32 (32,)
    g1=0f0; g2=0f0; g3=0f0; g4=0f0; u1=0f0; u2=0f0; u3=0f0; u4=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 4)
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi = _lqf_q4k_q81_lane_unpack(WG32, b32, j, lane)
            dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi = _lqf_q4k_q81_lane_unpack(WU32, b32, j, lane)
            g1 = _lqf_q4k_q81_shmem_step(g1, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 1)
            g2 = _lqf_q4k_q81_shmem_step(g2, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 2)
            g3 = _lqf_q4k_q81_shmem_step(g3, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 3)
            g4 = _lqf_q4k_q81_shmem_step(g4, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 4)
            u1 = _lqf_q4k_q81_shmem_step(u1, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 1)
            u2 = _lqf_q4k_q81_shmem_step(u2, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 2)
            u3 = _lqf_q4k_q81_shmem_step(u3, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 3)
            u4 = _lqf_q4k_q81_shmem_step(u4, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 4)
        end
        @synchronize()
        sb += 1
    end
    rg1=Lava.subgroup_add(g1); rg2=Lava.subgroup_add(g2); rg3=Lava.subgroup_add(g3); rg4=Lava.subgroup_add(g4)
    ru1=Lava.subgroup_add(u1); ru2=Lava.subgroup_add(u2); ru3=Lava.subgroup_add(u3); ru4=Lava.subgroup_add(u4)
    if valid && lane == 0
        @inbounds begin
            Act_nt[r] = _lqf_silu(rg1) * ru1; Act_nt[r + nrows] = _lqf_silu(rg2) * ru2
            Act_nt[r + 2 * nrows] = _lqf_silu(rg3) * ru3; Act_nt[r + 3 * nrows] = _lqf_silu(rg4) * ru4
        end
    end
end

@kernel cpu=false function _lqf_q4k_gateup_q81_nt_shmem_kernel!(
    Act_nt, @Const(WG32), @Const(WU32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{8},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (512,); sdx = @localmem Float32 (64,); ssx = @localmem Float32 (64,)
    g1=0f0; g2=0f0; g3=0f0; g4=0f0; g5=0f0; g6=0f0; g7=0f0; g8=0f0
    u1=0f0; u2=0f0; u3=0f0; u4=0f0; u5=0f0; u6=0f0; u7=0f0; u8=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 8)
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi = _lqf_q4k_q81_lane_unpack(WG32, b32, j, lane)
            dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi = _lqf_q4k_q81_lane_unpack(WU32, b32, j, lane)
            g1 = _lqf_q4k_q81_shmem_step(g1, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 1)
            g2 = _lqf_q4k_q81_shmem_step(g2, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 2)
            g3 = _lqf_q4k_q81_shmem_step(g3, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 3)
            g4 = _lqf_q4k_q81_shmem_step(g4, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 4)
            g5 = _lqf_q4k_q81_shmem_step(g5, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 5)
            g6 = _lqf_q4k_q81_shmem_step(g6, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 6)
            g7 = _lqf_q4k_q81_shmem_step(g7, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 7)
            g8 = _lqf_q4k_q81_shmem_step(g8, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 8)
            u1 = _lqf_q4k_q81_shmem_step(u1, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 1)
            u2 = _lqf_q4k_q81_shmem_step(u2, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 2)
            u3 = _lqf_q4k_q81_shmem_step(u3, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 3)
            u4 = _lqf_q4k_q81_shmem_step(u4, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 4)
            u5 = _lqf_q4k_q81_shmem_step(u5, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 5)
            u6 = _lqf_q4k_q81_shmem_step(u6, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 6)
            u7 = _lqf_q4k_q81_shmem_step(u7, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 7)
            u8 = _lqf_q4k_q81_shmem_step(u8, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 8)
        end
        @synchronize()
        sb += 1
    end
    rg1=Lava.subgroup_add(g1); rg2=Lava.subgroup_add(g2); rg3=Lava.subgroup_add(g3); rg4=Lava.subgroup_add(g4)
    rg5=Lava.subgroup_add(g5); rg6=Lava.subgroup_add(g6); rg7=Lava.subgroup_add(g7); rg8=Lava.subgroup_add(g8)
    ru1=Lava.subgroup_add(u1); ru2=Lava.subgroup_add(u2); ru3=Lava.subgroup_add(u3); ru4=Lava.subgroup_add(u4)
    ru5=Lava.subgroup_add(u5); ru6=Lava.subgroup_add(u6); ru7=Lava.subgroup_add(u7); ru8=Lava.subgroup_add(u8)
    if valid && lane == 0
        @inbounds begin
            Act_nt[r]=_lqf_silu(rg1)*ru1; Act_nt[r+nrows]=_lqf_silu(rg2)*ru2
            Act_nt[r+2*nrows]=_lqf_silu(rg3)*ru3; Act_nt[r+3*nrows]=_lqf_silu(rg4)*ru4
            Act_nt[r+4*nrows]=_lqf_silu(rg5)*ru5; Act_nt[r+5*nrows]=_lqf_silu(rg6)*ru6
            Act_nt[r+6*nrows]=_lqf_silu(rg7)*ru7; Act_nt[r+7*nrows]=_lqf_silu(rg8)*ru8
        end
    end
end

@kernel cpu=false function _lqf_q4k_gateup_q81_nt_shmem_kernel!(
    Act_nt, @Const(WG32), @Const(WU32), @Const(q81_q), @Const(q81_ds), ne0::Int, nrows::Int, ::Val{16},
)
    tl = @index(Local, Linear); g = @index(Group, Linear)
    wid = (tl - 1) >> 5; lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1; valid = r <= nrows
    sq = @localmem UInt32 (1024,); sdx = @localmem Float32 (128,); ssx = @localmem Float32 (128,)
    g1=0f0; g2=0f0; g3=0f0; g4=0f0; g5=0f0; g6=0f0; g7=0f0; g8=0f0
    g9=0f0; g10=0f0; g11=0f0; g12=0f0; g13=0f0; g14=0f0; g15=0f0; g16=0f0
    u1=0f0; u2=0f0; u3=0f0; u4=0f0; u5=0f0; u6=0f0; u7=0f0; u8=0f0
    u9=0f0; u10=0f0; u11=0f0; u12=0f0; u13=0f0; u14=0f0; u15=0f0; u16=0f0
    nsb = ne0 >> 8; nblk = ne0 >> 5; row32 = (r - 1) * nsb * 36
    j = lane >> 3; p = lane & 7; blo_l = j << 1; idx64_lo = (blo_l << 3) + p
    sb = 0
    while sb < nsb
        _lqf_q81_load_sb!(sq, sdx, ssx, q81_q, q81_ds, tl, sb, nsb, nblk, 16)
        @synchronize()
        if valid
            b32 = row32 + sb * 36
            dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi = _lqf_q4k_q81_lane_unpack(WG32, b32, j, lane)
            dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi = _lqf_q4k_q81_lane_unpack(WU32, b32, j, lane)
            g1  = _lqf_q4k_q81_shmem_step(g1,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 1)
            g2  = _lqf_q4k_q81_shmem_step(g2,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 2)
            g3  = _lqf_q4k_q81_shmem_step(g3,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 3)
            g4  = _lqf_q4k_q81_shmem_step(g4,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 4)
            g5  = _lqf_q4k_q81_shmem_step(g5,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 5)
            g6  = _lqf_q4k_q81_shmem_step(g6,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 6)
            g7  = _lqf_q4k_q81_shmem_step(g7,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 7)
            g8  = _lqf_q4k_q81_shmem_step(g8,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 8)
            g9  = _lqf_q4k_q81_shmem_step(g9,  sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 9)
            g10 = _lqf_q4k_q81_shmem_step(g10, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 10)
            g11 = _lqf_q4k_q81_shmem_step(g11, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 11)
            g12 = _lqf_q4k_q81_shmem_step(g12, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 12)
            g13 = _lqf_q4k_q81_shmem_step(g13, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 13)
            g14 = _lqf_q4k_q81_shmem_step(g14, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 14)
            g15 = _lqf_q4k_q81_shmem_step(g15, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 15)
            g16 = _lqf_q4k_q81_shmem_step(g16, sq, sdx, ssx, dlg0, mg0, dlg1, mg1, qwg_lo, qwg_hi, blo_l, idx64_lo, p, 16)
            u1  = _lqf_q4k_q81_shmem_step(u1,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 1)
            u2  = _lqf_q4k_q81_shmem_step(u2,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 2)
            u3  = _lqf_q4k_q81_shmem_step(u3,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 3)
            u4  = _lqf_q4k_q81_shmem_step(u4,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 4)
            u5  = _lqf_q4k_q81_shmem_step(u5,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 5)
            u6  = _lqf_q4k_q81_shmem_step(u6,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 6)
            u7  = _lqf_q4k_q81_shmem_step(u7,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 7)
            u8  = _lqf_q4k_q81_shmem_step(u8,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 8)
            u9  = _lqf_q4k_q81_shmem_step(u9,  sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 9)
            u10 = _lqf_q4k_q81_shmem_step(u10, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 10)
            u11 = _lqf_q4k_q81_shmem_step(u11, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 11)
            u12 = _lqf_q4k_q81_shmem_step(u12, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 12)
            u13 = _lqf_q4k_q81_shmem_step(u13, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 13)
            u14 = _lqf_q4k_q81_shmem_step(u14, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 14)
            u15 = _lqf_q4k_q81_shmem_step(u15, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 15)
            u16 = _lqf_q4k_q81_shmem_step(u16, sq, sdx, ssx, dlu0, mu0, dlu1, mu1, qwu_lo, qwu_hi, blo_l, idx64_lo, p, 16)
        end
        @synchronize()
        sb += 1
    end
    rg1=Lava.subgroup_add(g1); rg2=Lava.subgroup_add(g2); rg3=Lava.subgroup_add(g3); rg4=Lava.subgroup_add(g4)
    rg5=Lava.subgroup_add(g5); rg6=Lava.subgroup_add(g6); rg7=Lava.subgroup_add(g7); rg8=Lava.subgroup_add(g8)
    rg9=Lava.subgroup_add(g9); rg10=Lava.subgroup_add(g10); rg11=Lava.subgroup_add(g11); rg12=Lava.subgroup_add(g12)
    rg13=Lava.subgroup_add(g13); rg14=Lava.subgroup_add(g14); rg15=Lava.subgroup_add(g15); rg16=Lava.subgroup_add(g16)
    ru1=Lava.subgroup_add(u1); ru2=Lava.subgroup_add(u2); ru3=Lava.subgroup_add(u3); ru4=Lava.subgroup_add(u4)
    ru5=Lava.subgroup_add(u5); ru6=Lava.subgroup_add(u6); ru7=Lava.subgroup_add(u7); ru8=Lava.subgroup_add(u8)
    ru9=Lava.subgroup_add(u9); ru10=Lava.subgroup_add(u10); ru11=Lava.subgroup_add(u11); ru12=Lava.subgroup_add(u12)
    ru13=Lava.subgroup_add(u13); ru14=Lava.subgroup_add(u14); ru15=Lava.subgroup_add(u15); ru16=Lava.subgroup_add(u16)
    if valid && lane == 0
        @inbounds begin
            Act_nt[r]=_lqf_silu(rg1)*ru1; Act_nt[r+nrows]=_lqf_silu(rg2)*ru2
            Act_nt[r+2*nrows]=_lqf_silu(rg3)*ru3; Act_nt[r+3*nrows]=_lqf_silu(rg4)*ru4
            Act_nt[r+4*nrows]=_lqf_silu(rg5)*ru5; Act_nt[r+5*nrows]=_lqf_silu(rg6)*ru6
            Act_nt[r+6*nrows]=_lqf_silu(rg7)*ru7; Act_nt[r+7*nrows]=_lqf_silu(rg8)*ru8
            Act_nt[r+8*nrows]=_lqf_silu(rg9)*ru9; Act_nt[r+9*nrows]=_lqf_silu(rg10)*ru10
            Act_nt[r+10*nrows]=_lqf_silu(rg11)*ru11; Act_nt[r+11*nrows]=_lqf_silu(rg12)*ru12
            Act_nt[r+12*nrows]=_lqf_silu(rg13)*ru13; Act_nt[r+13*nrows]=_lqf_silu(rg14)*ru14
            Act_nt[r+14*nrows]=_lqf_silu(rg15)*ru15; Act_nt[r+15*nrows]=_lqf_silu(rg16)*ru16
        end
    end
end

# ---------------------------------------------------------------------------
# Public Launchers for Fast Runners
# ---------------------------------------------------------------------------

function _lqf_quantize_q81!(q81_q_buf, q81_ds_buf, X_nt)
    ne0, ntok = size(X_nt)
    nblk = ne0 >> 5
    drv = Lava.GPUArrays.derive
    q81_q = drv(UInt32, q81_q_buf, (8, nblk, ntok), 0)
    q81_ds = drv(Float32, q81_ds_buf, (2, nblk, ntok), 0)
    be = Lava.KernelAbstractions.get_backend(X_nt)
    ng = cld(nblk * ntok, 8)
    _lqf_quantize_q81_nt_kernel!(be)(
        q81_q, q81_ds, X_nt, ne0, nblk, ntok;
        ndrange=ng * 256, workgroupsize=(256,),
    )
    return (q81_q, q81_ds)
end

function _lqf_matmul_q81_nt!(
    Y_nt, X_nt, q81_q_buf, q81_ds_buf, q::LavaBlockQuant; prequantized::Bool=false,
)
    ntok = size(X_nt, 2)
    (_lqf_can_warp() &&
     ntok in (1, 4, 8, 16) &&
     (q.ne0 & 255) == 0 &&
     q.data_u32 !== nothing &&
     (q.kind == _LQ_KIND_Q4_K || q.kind == _LQ_KIND_Q6_K)) ||
        return _lqf_matmul_nt!(Y_nt, X_nt, q)

    nblk = q.ne0 >> 5
    drv = Lava.GPUArrays.derive
    q81_q = drv(UInt32, q81_q_buf, (8, nblk, ntok), 0)
    q81_ds = drv(Float32, q81_ds_buf, (2, nblk, ntok), 0)
    prequantized || _lqf_quantize_q81!(q81_q_buf, q81_ds_buf, X_nt)

    be = Lava.KernelAbstractions.get_backend(X_nt)
    w32 = q.data_u32::Lava.LavaArray{UInt32, 1}
    if ntok == 1
        ng = cld(q.nrows, _LQF_WARPS)
        if q.kind == _LQ_KIND_Q4_K
            _lqf_q4k_q81_t1_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
        else
            _lqf_q6k_q81_t1_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, q.row_bytes;
                ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
        end
        return true
    end

    ng8 = cld(q.nrows, 8)
    if q.kind == _LQ_KIND_Q4_K
        if ntok == 4
            _lqf_q4k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
        elseif ntok == 8
            _lqf_q4k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
        else
            _lqf_q4k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, Val(16);
                ndrange=ng8 * 256, workgroupsize=(256,))
        end
    else
        if ntok == 4
            _lqf_q6k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, q.row_bytes, Val(4);
                ndrange=ng8 * 256, workgroupsize=(256,))
        elseif ntok == 8
            _lqf_q6k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, q.row_bytes, Val(8);
                ndrange=ng8 * 256, workgroupsize=(256,))
        else
            _lqf_q6k_q81_nt_shmem_kernel!(be)(Y_nt, w32, q81_q, q81_ds, q.ne0, q.nrows, q.row_bytes, Val(16);
                ndrange=ng8 * 256, workgroupsize=(256,))
        end
    end
    return true
end

function _lqf_gateup_swiglu_q81_nt!(
    Act_nt, X_nt, q81_q_buf, q81_ds_buf, wg::LavaBlockQuant, wu::LavaBlockQuant;
    prequantized::Bool=false,
)
    ntok = size(X_nt, 2)
    (_lqf_can_warp() &&
     wg.kind == _LQ_KIND_Q4_K && wu.kind == _LQ_KIND_Q4_K &&
     wg.data_u32 !== nothing && wu.data_u32 !== nothing &&
     wg.nrows == wu.nrows && wg.ne0 == wu.ne0 &&
     (wg.ne0 & 255) == 0 && ntok in (1, 4, 8, 16)) ||
        return _lqf_gateup_swiglu_nt!(Act_nt, X_nt, wg, wu)

    nblk = wg.ne0 >> 5
    drv = Lava.GPUArrays.derive
    q81_q = drv(UInt32, q81_q_buf, (8, nblk, ntok), 0)
    q81_ds = drv(Float32, q81_ds_buf, (2, nblk, ntok), 0)
    prequantized || _lqf_quantize_q81!(q81_q_buf, q81_ds_buf, X_nt)

    be = Lava.KernelAbstractions.get_backend(X_nt)
    wg32 = wg.data_u32::Lava.LavaArray{UInt32, 1}
    wu32 = wu.data_u32::Lava.LavaArray{UInt32, 1}
    if ntok == 1
        ng = cld(wg.nrows, _LQF_WARPS)
        _lqf_q4k_gateup_q81_t1_kernel!(be)(Act_nt, wg32, wu32, q81_q, q81_ds, wg.ne0, wg.nrows;
            ndrange=ng * _LQF_LANES, workgroupsize=(_LQF_LANES,))
        return true
    end
    ng8 = cld(wg.nrows, 8)
    if ntok == 4
        _lqf_q4k_gateup_q81_nt_shmem_kernel!(be)(Act_nt, wg32, wu32, q81_q, q81_ds, wg.ne0, wg.nrows, Val(4);
            ndrange=ng8 * 256, workgroupsize=(256,))
    elseif ntok == 8
        _lqf_q4k_gateup_q81_nt_shmem_kernel!(be)(Act_nt, wg32, wu32, q81_q, q81_ds, wg.ne0, wg.nrows, Val(8);
            ndrange=ng8 * 256, workgroupsize=(256,))
    else
        _lqf_q4k_gateup_q81_nt_shmem_kernel!(be)(Act_nt, wg32, wu32, q81_q, q81_ds, wg.ne0, wg.nrows, Val(16);
            ndrange=ng8 * 256, workgroupsize=(256,))
    end
    return true
end
