# Zero-VRAM Suffix-Ngram Prompt Lookahead Decoding (PLD) + ORCEGRAM draft hook
# for LavaLFMFastRunner and LavaNanbeigeFastRunner.
#
# Uses flat preallocated open-addressed 2/3/4-gram tables (`0 B` allocation
# after construction, `0 MiB` VRAM) feeding lossless `fast_verify_window!`.

mutable struct FastNgramPLD
    mask::UInt64
    k2::Vector{UInt64}
    v2::Vector{Int32}
    k3::Vector{UInt64}
    v3::Vector{Int32}
    k4::Vector{UInt64}
    v4::Vector{Int32}
    history::Vector{Int}
    len::Int
    draft_buf::Vector{Int}
    win_buf::Vector{Int}
end

function FastNgramPLD(max_history::Int=8192; table_pow2::Int=16384)
    cap = nextpow(2, max(table_pow2, 2 * max_history))
    return FastNgramPLD(
        UInt64(cap - 1),
        zeros(UInt64, cap), zeros(Int32, cap),
        zeros(UInt64, cap), zeros(Int32, cap),
        zeros(UInt64, cap), zeros(Int32, cap),
        zeros(Int, max_history), 0,
        zeros(Int, 16), zeros(Int, 16),
    )
end

@inline function _pld_mix64(x::UInt64)::UInt64
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

@inline function _pld_h2(a::Int, b::Int)::UInt64
    h = _pld_mix64(reinterpret(UInt64, Int64(a)))
    h = _pld_mix64(h ⊻ reinterpret(UInt64, Int64(b)))
    return h == UInt64(0) ? UInt64(1) : h
end

@inline function _pld_h3(a::Int, b::Int, c::Int)::UInt64
    h = _pld_mix64(_pld_h2(a, b) ⊻ reinterpret(UInt64, Int64(c)))
    return h == UInt64(0) ? UInt64(1) : h
end

@inline function _pld_h4(a::Int, b::Int, c::Int, d::Int)::UInt64
    h = _pld_mix64(_pld_h3(a, b, c) ⊻ reinterpret(UInt64, Int64(d)))
    return h == UInt64(0) ? UInt64(1) : h
end

@inline function _pld_put!(ks::Vector{UInt64}, vs::Vector{Int32}, mask::UInt64, key::UInt64, pos::Int32)
    slot = Int(key & mask) + 1
    cap = Int(mask) + 1
    @inbounds for _ in 1:8
        k = ks[slot]
        if k == UInt64(0) || k == key
            ks[slot] = key
            vs[slot] = pos
            return nothing
        end
        slot = slot == cap ? 1 : slot + 1
    end
    @inbounds begin
        slot0 = Int(key & mask) + 1
        ks[slot0] = key
        vs[slot0] = pos
    end
    return nothing
end

@inline function _pld_get(ks::Vector{UInt64}, vs::Vector{Int32}, mask::UInt64, key::UInt64)::Int
    slot = Int(key & mask) + 1
    cap = Int(mask) + 1
    @inbounds for _ in 1:8
        k = ks[slot]
        k == UInt64(0) && return 0
        k == key && return Int(vs[slot])
        slot = slot == cap ? 1 : slot + 1
    end
    return 0
end

function pld_reset!(p::FastNgramPLD)
    fill!(p.k2, UInt64(0))
    fill!(p.k3, UInt64(0))
    fill!(p.k4, UInt64(0))
    p.len = 0
    return p
end

function pld_push!(p::FastNgramPLD, tok::Int)::Int
    n = p.len + 1
    n <= length(p.history) || return p.len
    p.len = n
    h = p.history
    m = p.mask
    pos32 = Int32(n)
    @inbounds begin
        h[n] = tok
        n >= 2 && _pld_put!(p.k2, p.v2, m, _pld_h2(h[n - 1], tok), pos32)
        n >= 3 && _pld_put!(p.k3, p.v3, m, _pld_h3(h[n - 2], h[n - 1], tok), pos32)
        n >= 4 && _pld_put!(p.k4, p.v4, m, _pld_h4(h[n - 3], h[n - 2], h[n - 1], tok), pos32)
    end
    return n
end

function pld_seed!(p::FastNgramPLD, toks::AbstractVector{<:Integer})
    pld_reset!(p)
    for t in toks
        pld_push!(p, Int(t))
    end
    return p
end

function pld_draft!(p::FastNgramPLD, anchor::Int; max_draft::Int=7)::Int
    n = p.len
    h = p.history
    m = p.mask
    j = 0
    @inbounds begin
        if n >= 3
            j4 = _pld_get(p.k4, p.v4, m, _pld_h4(h[n - 2], h[n - 1], h[n], anchor))
            if j4 >= 4 && j4 < n && h[j4] == anchor && h[j4 - 1] == h[n] && h[j4 - 2] == h[n - 1] && h[j4 - 3] == h[n - 2]
                j = j4
            end
        end
        if j == 0 && n >= 2
            j3 = _pld_get(p.k3, p.v3, m, _pld_h3(h[n - 1], h[n], anchor))
            if j3 >= 3 && j3 < n && h[j3] == anchor && h[j3 - 1] == h[n] && h[j3 - 2] == h[n - 1]
                j = j3
            end
        end
        if j == 0 && n >= 1
            j2 = _pld_get(p.k2, p.v2, m, _pld_h2(h[n], anchor))
            if j2 >= 2 && j2 < n && h[j2] == anchor && h[j2 - 1] == h[n]
                j = j2
            end
        end
        j == 0 && return 0
        avail = min(max_draft, n - j)
        avail <= 0 && return 0
        db = p.draft_buf
        for k in 1:avail
            db[k] = h[j + k]
        end
        return avail
    end
end

@inline function _pld_choose_window(ndraft::Int, rem::Int, window::Int, adaptive::Bool)::Int
    (ndraft == 0 || rem < 4 || window == 1) && return 1
    if !adaptive
        return rem >= window ? window : (rem >= 8 ? 8 : 4)
    end
    if ndraft <= 3 || window == 4 || rem < 8
        return 4
    elseif ndraft <= 7 || window == 8 || rem < 16
        return 8
    else
        return 16
    end
end

"""
    fast_generate_pld!(r, prompt_toks; max_new_tokens=128, eos_ids=(), window=8,
                       adaptive=true, pld=FastNgramPLD(...), draft_hook=nothing,
                       on_token=nothing)

Lossless greedy generation using zero-VRAM prompt/output suffix n-gram lookup
(and optional `"ORCEGRAM"` `draft_hook`) verified in parallel via `fast_verify_window!`.
Returns `(gen_tokens, stats)`.
"""
function fast_generate_pld!(
    r,
    prompt_toks::AbstractVector{<:Integer};
    max_new_tokens::Int=128,
    eos_ids=(),
    window::Int=8,
    adaptive::Bool=true,
    pld::FastNgramPLD=FastNgramPLD(max(8192, r.max_ctx)),
    draft_hook=nothing,
    on_token=nothing,
)
    window in (1, 4, 8, 16) || error("fast_generate_pld!: window must be 1, 4, 8, or 16, got $window")
    np = length(prompt_toks)
    np >= 1 || error("fast_generate_pld!: empty prompt_toks")
    max_new_tokens >= 1 || error("fast_generate_pld!: max_new_tokens must be >= 1")

    reset!(r)
    if np > 1
        head_slice = @view prompt_toks[1:(np - 1)]
        _fast_feed_headless!(r, Int.(head_slice))
        pld_seed!(pld, head_slice)
    else
        pld_reset!(pld)
    end

    last_ptok = Int(prompt_toks[np])
    tok = fast_step!(r, last_ptok; with_head=true)
    pld_push!(pld, last_ptok)

    gen = Int[tok]
    sizehint!(gen, max_new_tokens)
    on_token !== nothing && on_token(tok)

    verify_steps = 0
    w1_steps = 0
    w4_steps = 0
    w8_steps = 0
    w16_steps = 0
    hit_eos = tok in eos_ids

    while !hit_eos && length(gen) < max_new_tokens
        rem = max_new_tokens - length(gen)
        max_d = min(window - 1, rem)
        ndraft = (window > 1 && rem >= 4) ? pld_draft!(pld, tok; max_draft=max_d) : 0
        if ndraft == 0 && draft_hook !== nothing && window > 1 && rem >= 4
            ndraft = clamp(
                Int(draft_hook(pld.draft_buf, @view(pld.history[1:pld.len]), tok, max_d)),
                0,
                max_d,
            )
        end
        Tw = _pld_choose_window(ndraft, rem, window, adaptive)
        verify_steps += 1
        if Tw == 1
            w1_steps += 1
            nxt = fast_step!(r, tok; with_head=true)
            pld_push!(pld, tok)
            tok = nxt
            push!(gen, tok)
            on_token !== nothing && on_token(tok)
            tok in eos_ids && (hit_eos = true)
        else
            if Tw == 4
                w4_steps += 1
            elseif Tw == 8
                w8_steps += 1
            else
                w16_steps += 1
            end
            wb = pld.win_buf
            wb[1] = tok
            @inbounds for k in 1:ndraft
                wb[1 + k] = pld.draft_buf[k]
            end
            @inbounds for k in (ndraft + 2):Tw
                wb[k] = tok
            end
            _, m, corr = fast_verify_window!(r, @view(wb[1:Tw]))
            @inbounds for j in 1:m
                pld_push!(pld, wb[j])
            end
            @inbounds for j in 2:m
                tj = wb[j]
                if length(gen) < max_new_tokens
                    push!(gen, tj)
                    on_token !== nothing && on_token(tj)
                    if tj in eos_ids
                        hit_eos = true
                        break
                    end
                end
            end
            if !hit_eos && length(gen) < max_new_tokens
                tok = corr
                push!(gen, tok)
                on_token !== nothing && on_token(tok)
                tok in eos_ids && (hit_eos = true)
            end
        end
    end

    stats = (
        verify_steps=verify_steps,
        accepted_tokens=length(gen) - 1,
        mean_accept=(length(gen) - 1) / max(1, verify_steps),
        w1_steps=w1_steps,
        w4_steps=w4_steps,
        w8_steps=w8_steps,
        w16_steps=w16_steps,
    )
    return gen, stats
end
