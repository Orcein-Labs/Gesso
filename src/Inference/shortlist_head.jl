# Zero-allocation Int8 column-major shortlist readout head for NAR / MTP drafters.
#
# Only the drafter reads `ShortlistHead`; target verification in `verify_window.jl`
# always reads full `target.lm_head`, preserving 100% bit-exact greedy target parity.

mutable struct ShortlistHead
    ids::Vector{Int32}              # (V_short,) 0-based vocab token IDs
    w_i8::Matrix{Int8}              # (dim, V_short) column-major quantized weight rows
    scales::Vector{Float32}         # (V_short,) symmetric row-wise scale = max_abs / 127
    logits_short::Matrix{Float32}   # (max_rows, V_short) preallocated output buffer
    x_T::Matrix{Float32}            # (dim, max_rows) preallocated transposed input buffer
    vocab_size::Int
end

function _extract_lm_head_row!(row_buf::Vector{Float32}, storage::QuantMatrix, tok0::Int, dim::Int)
    off = storage.offset0 + tok0 * storage.row_bytes
    _ggml_dequant!(row_buf, storage.data, off, storage.ggml_type, dim)
    return row_buf
end

function _extract_lm_head_row!(row_buf::Vector{Float32}, storage::AbstractMatrix, tok0::Int, dim::Int)
    r = tok0 + 1
    @inbounds for d in 1:dim
        row_buf[d] = Float32(storage[r, d])
    end
    return row_buf
end

"""
    build_shortlist_head(lm_head; ids=nothing, v_short::Int=8192, max_rows::Int=8) -> ShortlistHead

Build a column-major symmetric `Int8` shortlist readout matrix over `V_short`
rows of `lm_head` (`ProjectionWeight`, `EmbeddingTable`, `QuantMatrix`, or
`AbstractMatrix`). Row-wise symmetric quantization (`scale = max(|w|) / 127`)
and column-major `(dim, V_short)` storage keep drafter readout zero-allocation
and SIMD-contiguous while the target model continues verifying against full `lm_head`.
"""
function build_shortlist_head(
    lm_head;
    ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
    v_short::Int=8192,
    max_rows::Int=8,
)
    max_rows >= 1 || error("build_shortlist_head: max_rows must be >= 1, got $max_rows")
    storage = hasproperty(lm_head, :storage) ? lm_head.storage : lm_head
    vocab, dim = storage isa QuantMatrix ? (storage.nrows, storage.ne0) : size(storage)
    vocab >= 1 && dim >= 1 || error("build_shortlist_head: empty lm_head ($(vocab)x$(dim))")
    if storage isa QuantMatrix
        0 <= storage.offset0 &&
            storage.offset0 + storage.nrows * storage.row_bytes <= length(storage.data) ||
            error("build_shortlist_head: QuantMatrix payload out of bounds")
    end

    ids_vec = if ids === nothing
        v_short >= 1 || error("build_shortlist_head: v_short must be >= 1, got $v_short")
        k = min(v_short, vocab)
        Int32[Int32(i - 1) for i in 1:k]
    else
        !isempty(ids) || error("build_shortlist_head: ids must be non-empty")
        out = Vector{Int32}(undef, length(ids))
        for (j, id) in enumerate(ids)
            0 <= id < vocab || error("build_shortlist_head: token id $id out of 0:$(vocab - 1)")
            out[j] = Int32(id)
        end
        out
    end

    v = length(ids_vec)
    w_i8 = Matrix{Int8}(undef, dim, v)
    scales = Vector{Float32}(undef, v)
    row_buf = Vector{Float32}(undef, dim)
    for j in 1:v
        _extract_lm_head_row!(row_buf, storage, Int(ids_vec[j]), dim)
        max_abs = 0.0f0
        @inbounds for d in 1:dim
            a = abs(row_buf[d])
            a > max_abs && (max_abs = a)
        end
        if max_abs > 0.0f0
            scale = max_abs / 127.0f0
            inv_s = 127.0f0 / max_abs
            scales[j] = scale
            @inbounds for d in 1:dim
                w_i8[d, j] = Int8(clamp(round(Int, row_buf[d] * inv_s), -127, 127))
            end
        else
            scales[j] = 0.0f0
            @inbounds for d in 1:dim
                w_i8[d, j] = Int8(0)
            end
        end
    end

    return ShortlistHead(
        ids_vec,
        w_i8,
        scales,
        zeros(Float32, max_rows, v),
        zeros(Float32, dim, max_rows),
        vocab,
    )
end

function _resolve_shortlist(
    lm_head;
    shortlist::Union{Nothing, ShortlistHead}=nothing,
    shortlist_k::Int=0,
    shortlist_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
    max_rows::Int=8,
)
    shortlist !== nothing && return shortlist
    if shortlist_ids !== nothing || shortlist_k > 0
        return build_shortlist_head(
            lm_head;
            ids=shortlist_ids,
            v_short=shortlist_k > 0 ? shortlist_k : 8192,
            max_rows,
        )
    end
    return nothing
end

struct _ShortlistMatmulChunk
    logits::Matrix{Float32}
    x_T::Matrix{Float32}
    w_i8::Matrix{Int8}
    scales::Vector{Float32}
    n_rows::Int
    dim::Int
    v_short::Int
    nc::Int
end

function (c::_ShortlistMatmulChunk)(chunk_id::Int)
    j0 = div((chunk_id - 1) * c.v_short, c.nc) + 1
    j1 = div(chunk_id * c.v_short, c.nc)
    j1 >= j0 || return nothing
    logits = c.logits
    x_T = c.x_T
    w_i8 = c.w_i8
    scales = c.scales
    dim = c.dim
    n_rows = c.n_rows

    if n_rows == 1
        @inbounds for j in j0:j1
            acc = 0.0f0
            @simd ivdep for d in 1:dim
                acc += Float32(w_i8[d, j]) * x_T[d, 1]
            end
            logits[1, j] = acc * scales[j]
        end
        return nothing
    end

    @inbounds for j in j0:j1
        sc = scales[j]
        r0 = 1
        while r0 + 3 <= n_rows
            a1 = 0.0f0
            a2 = 0.0f0
            a3 = 0.0f0
            a4 = 0.0f0
            r2 = r0 + 1
            r3 = r0 + 2
            r4 = r0 + 3
            @simd ivdep for d in 1:dim
                w = Float32(w_i8[d, j])
                a1 += w * x_T[d, r0]
                a2 += w * x_T[d, r2]
                a3 += w * x_T[d, r3]
                a4 += w * x_T[d, r4]
            end
            logits[r0, j] = a1 * sc
            logits[r2, j] = a2 * sc
            logits[r3, j] = a3 * sc
            logits[r4, j] = a4 * sc
            r0 += 4
        end
        while r0 <= n_rows
            acc = 0.0f0
            @simd ivdep for d in 1:dim
                acc += Float32(w_i8[d, j]) * x_T[d, r0]
            end
            logits[r0, j] = acc * sc
            r0 += 1
        end
    end
    return nothing
end

function _shortlist_logits!(sh::ShortlistHead, X::AbstractMatrix)
    n_rows, dim = size(X)
    dim == size(sh.w_i8, 1) ||
        error("ShortlistHead: input width $dim ≠ expected $(size(sh.w_i8, 1))")
    v_short = length(sh.ids)
    if n_rows > size(sh.logits_short, 1)
        sh.logits_short = zeros(Float32, n_rows, v_short)
        sh.x_T = zeros(Float32, dim, n_rows)
    end
    x_T = sh.x_T
    @inbounds for r in 1:n_rows, d in 1:dim
        x_T[d, r] = Float32(X[r, d])
    end
    work = n_rows * dim * v_short
    nc = work >= 65_536 ? _qgemv_nchunks(v_short) : 1
    chunk = _ShortlistMatmulChunk(sh.logits_short, x_T, sh.w_i8, sh.scales, n_rows, dim, v_short, nc)
    if nc == 1
        chunk(1)
    else
        _run_row_chunks!(chunk, nc, work)
    end
    return view(sh.logits_short, 1:n_rows, :)
end

@inline _logit_better(v::Real, tok::Int, best_v::Real, best_tok::Int) =
    v > best_v || (v == best_v && tok < best_tok)

function _topk_logits_row!(
    out_ids::AbstractVector{Int},
    out_vals::AbstractVector{T},
    row::AbstractVector{<:Real},
    vocab_ids::Union{Nothing, AbstractVector{Int32}},
    k::Int,
) where {T <: AbstractFloat}
    n = min(k, length(row))
    n <= 0 && return 0
    fill_len = 0
    @inbounds for j in eachindex(row)
        v = T(row[j])
        tok = vocab_ids === nothing ? (j - 1) : Int(vocab_ids[j])
        if fill_len == n && !_logit_better(v, tok, out_vals[n], out_ids[n])
            continue
        end
        p = fill_len < n ? (fill_len += 1) : n
        while p > 1 && _logit_better(v, tok, out_vals[p - 1], out_ids[p - 1])
            out_vals[p] = out_vals[p - 1]
            out_ids[p] = out_ids[p - 1]
            p -= 1
        end
        out_vals[p] = v
        out_ids[p] = tok
    end
    return n
end

function _topk_pick_greedy_prob!(
    top_ids::AbstractVector{Int},
    top_vals::AbstractVector{<:AbstractFloat},
    row::AbstractVector{<:Real},
    vocab_ids::Union{Nothing, AbstractVector{Int32}};
    k::Int=10,
)
    n = _topk_logits_row!(top_ids, top_vals, row, vocab_ids, k)
    hi = Float64(top_vals[1])
    total = 0.0
    @inbounds for i in 1:n
        total += exp(Float64(top_vals[i]) - hi)
    end
    return top_ids[1], 1.0 / total
end
