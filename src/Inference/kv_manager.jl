# Phase 5 (§LXXVIII item A): paged KV manager — Magenta §9.5 step 1, nothing
# further (§XXXI: KV is a semantic object).
#
# Physical unit: a PAGE of `page_size` token-rows, shape
# (page_size, n_kv_heads, d_head), allocated with `similar` off the session's
# tensor storage (CPU Array{Float64}, CUDA CuArray{Float32} — §LXXVII
# discipline). The logical cache per (layer, kind) is an ordered list of pages;
# append writes the NEXT row into the last page (or allocates exactly one more
# page when it is full); the whole cache is never realloc-copied.
#
# OWNERSHIP OF TRUTH (gate-tested): the filled length of each cache is DERIVED
# from its pages (Σ page.filled) — the manager keeps no shadow counters, so a
# cache's reported shape can never drift from its storage. The SEQUENCE length
# (one counter for the whole token stream, §XXXI "sequence position") is the
# SESSION's concern: the engine advances every (layer, kind) in lockstep, one
# row per token, and reports progress itself. At the manager level `kv_len` is
# the derived filled length of the canonical cache (layer 1, K side) — under
# engine lockstep all caches agree with it; per-cache counts are available via
# `filled_len(mgr, layer, kind)`. Tests that append to a single kind/layer
# exercise the manager in isolation; they see exactly what they wrote.
#
# DESIGN DECISIONS (goal-mandated picks, pinned by test_kv_manager.jl):
#   * KVCache.shape is the LOGICAL FILLED shape (filled, n_kv_heads, d_head),
#     derived from the pages. The fixed-capacity alternative was rejected:
#     filled length is the quantity every consumer wants.
#   * K and V are independent logical caches (Magenta: "K and V separately");
#     the engine appends them as a pair per token via the paired `append_kv!`.
#   * Phase 7 pick (§LXXX, PINNED): `KVPage` gains `shared::Bool` (default
#     false); `KVCache` gains NOTHING. CoW copies only the dirty page; full
#     shared pages are never written.
#   * Pages are the cache; reads GATHER into contiguous scratch. There is no
#     second contiguous buffer to keep coherent (locked decision, 2026-09-30).
#
# The manager owns storage and append. It does NOT own a kernel (§LXXVIII):
# attention this sprint reuses the existing score/softmax/value contraction
# over the gathered scratch.
#
# `KVCache` is the SEMANTIC IDENTITY of a layer's K or V (§CIX family type,
# unused until this phase). The page table lives in its `storage` field — the
# type gains NO new fields (a packet would be required; it is not). Each page
# records provenance, per Magenta §12.2, even though nothing consumes it yet:
#
#     layer::Int      1-based layer index
#     kind::Symbol    :k or :v
#     start_pos::Int  0-based first token-row this page covers
#     filled::Int     rows written in this page, 0 ≤ filled ≤ page_size
#     shared::Bool    §LXXX pick, PINNED: true once `_alias_pages!` (Session
#                     `fork`) marks the page aliased by another manager; the
#                     flag gates copy-on-write in `append_kv!`
#
# Magenta §9.5 steps 2–3 landed in Phase 7 (§LXXX): COPY-ON-WRITE and DECLARED
# identity prefix share. Declaration, not discovery: pages become shared ONLY
# through `_alias_pages!` (Session `fork` is the caller) — two managers that
# fill the same tokens independently NEVER share (pinned by test).
# `append_kv!` into a shared last page copies THAT PAGE ONLY (fresh storage,
# filled rows, shared=false, this manager's list entry replaced); the other
# manager keeps the original page object untouched — `filled` and `storage`
# of a shared page are never mutated, and the original is never un-shared
# (conservative: no refcount, a fork-of-fork must stay correct). A FULL
# shared page is never written: the append takes the allocation branch and
# the complete prefix page stays aliased forever. Steps 4–7 (span classes,
# tiering, eviction, remat) still do not exist. `KVCache` gains NO fields —
# the pick lives on `KVPage`.
#
# Exceeding `context_length` on a cache throws typed ERR_RESOURCE_LIMIT: no
# silent drop, no wraparound (§LXX).

mutable struct KVPage{S}
    layer::Int
    kind::Symbol
    start_pos::Int
    filled::Int
    storage::S                         # (page_size, n_kv_heads, d_head)
    shared::Bool                       # §LXXX: aliased by another manager
end

# 5-arg form keeps every pre-Phase-7 construction site shared=false.
KVPage(layer::Int, kind::Symbol, start_pos::Int, filled::Int, storage::S) where {S} =
    KVPage{S}(layer, kind, start_pos, filled, storage, false)

mutable struct PagedKVManager{S, P}
    n_layers::Int
    n_kv_heads::Int
    d_head::Int
    page_size::Int
    context_length::Int
    k_pages::Vector{Vector{KVPage{S}}}    # [layer] => ordered pages
    v_pages::Vector{Vector{KVPage{S}}}
    prototype::P                          # allocation source (similar), §LXXVII
    page_bytes::Int                       # bytes of ONE page buffer (10D item C:
    # runtime METADATA, §XIII — the manager
    # already knows its page geometry, so
    # byte accounting is Int math, not
    # `sizeof` over `storage`)
end

_kind_str(kind::Symbol) = kind === :k ? "K" : kind === :v ? "V" : string(kind)

function _pages(mgr::PagedKVManager, layer::Int, kind::Symbol)
    1 <= layer <= mgr.n_layers || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "paged KV: layer $layer out of range 1:$(mgr.n_layers)";
            layer=layer,
        ),
    )
    kind === :k ||
        kind === :v ||
        throw(
            gesso_error(
                ERR_INVALID_PLAN,
                "paged KV: kind must be :k or :v (got $kind)";
                kind=kind,
            ),
        )
    return kind === :k ? mgr.k_pages[layer] : mgr.v_pages[layer]
end

# the one source of truth for a cache's filled length: its pages
_pages_filled(pages::Vector{<:KVPage}) =
    isempty(pages) ? 0 : pages[end].start_pos + pages[end].filled

"""
    PagedKVManager(prototype; n_layers, n_kv_heads, d_head, page_size=16, context_length)

Allocate an empty paged KV manager. `prototype` is an (empty is fine) array
whose storage kind + eltype page allocation mirrors via `similar` — pass the
session's tensor storage (CPU `Array{Float64}`, CUDA `CuArray{Float32}`,
§LXXVII). `page_size < 1` and non-positive extents throw `ERR_INVALID_PLAN`.
"""
function PagedKVManager(
    prototype;
    n_layers::Int,
    n_kv_heads::Int,
    d_head::Int,
    page_size::Int=16,
    context_length::Int,
)
    n_layers >= 1 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "PagedKVManager: n_layers must be ≥ 1";
            n_layers=n_layers,
        ),
    )
    n_kv_heads >= 1 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "PagedKVManager: n_kv_heads must be ≥ 1";
            n_kv_heads=n_kv_heads,
        ),
    )
    d_head >= 1 || throw(
        gesso_error(ERR_INVALID_PLAN, "PagedKVManager: d_head must be ≥ 1"; d_head=d_head),
    )
    page_size >= 1 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "PagedKVManager: page_size must be ≥ 1 (got $page_size)";
            page_size=page_size,
        ),
    )
    context_length >= 1 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "PagedKVManager: context_length must be ≥ 1";
            context_length=context_length,
        ),
    )
    S = typeof(similar(prototype, 0, 0, 0))
    return PagedKVManager{S, typeof(prototype)}(
        n_layers,
        n_kv_heads,
        d_head,
        page_size,
        context_length,
        [KVPage{S}[] for _ in 1:n_layers],
        [KVPage{S}[] for _ in 1:n_layers],
        prototype,
        page_size * n_kv_heads * d_head * sizeof(eltype(prototype)),
    )
end

"""
    filled_len(mgr, layer, kind) -> Int

Filled token-rows of ONE cache, derived from its pages (Σ page.filled) —
the single source of truth; nothing else can drift from it.
"""
filled_len(mgr::PagedKVManager, layer::Int, kind::Symbol) =
    _pages_filled(_pages(mgr, layer, kind))

"""
    kv_len(mgr) -> Int

Sequence length as the engine sees it: the derived filled length of the
canonical cache (layer 1, K side). The engine appends every (layer, kind)
in lockstep — one row per token — so all caches agree with this count; tests
that drive a single cache in isolation see exactly what they wrote.
"""
kv_len(mgr::PagedKVManager) = filled_len(mgr, 1, :k)

"""
    kv_cache(mgr, layer, kind) -> KVCache

The §CIX semantic identity of this layer's K or V: `shape` is the logical
FILLED shape `(filled_len, n_kv_heads, d_head)` (derived from the pages —
it cannot lie); `storage` holds the page table (`Vector{KVPage}`,
provenance per Magenta §12.2). Rebuilt per call — the KVCache struct is
immutable (§CIX); the page table CONTENT is what mutates (same discipline
as Activation in the interpreter).
"""
function kv_cache(mgr::PagedKVManager, layer::Int, kind::Symbol)
    pages = _pages(mgr, layer, kind)
    n = _pages_filled(pages)
    return KVCache(; shape=(n, mgr.n_kv_heads, mgr.d_head), storage=pages)
end

"""
    append_kv!(mgr, layer, kind, row)

Write one token-row — shape `(n_kv_heads, d_head)`, post-RoPE (the oracle
caches post-RoPE K/V, §LXXV) — into the next row of the cache's last page,
allocating exactly one new page when it is full. If that last page is
SHARED (marked by `_alias_pages!` under Session `fork`, §LXXX), it is
copied first — that page only; the aliasing manager keeps the original.
Appending past `context_length` throws `ERR_RESOURCE_LIMIT`; the cache is
never realloc-copied and tokens are never silently dropped or wrapped
(§LXX).

    append_kv!(mgr, layer, k_row, v_row)

Paired form: appends K and V for the SAME token (the engine's unit of work).
"""
function append_kv!(mgr::PagedKVManager, layer::Int, kind::Symbol, row)
    pages = _pages(mgr, layer, kind)
    size(row) == (mgr.n_kv_heads, mgr.d_head) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "append_kv!: row must be ($(_kind_str(kind))) (n_kv_heads, d_head) = " *
            "($(mgr.n_kv_heads), $(mgr.d_head)), got $(size(row))";
            layer=layer,
            kind=kind,
        ),
    )
    filled = _pages_filled(pages)
    filled < mgr.context_length || throw(
        gesso_error(
            ERR_RESOURCE_LIMIT,
            "append_kv!: context_length $(mgr.context_length) exhausted — " *
            "refusing to append $(_kind_str(kind)) token-row $(filled + 1) " *
            "(no silent drop, no wraparound)";
            context_length=mgr.context_length,
            filled=filled,
            layer=layer,
            kind=kind,
        ),
    )

    page = isempty(pages) || pages[end].filled >= mgr.page_size ? nothing : pages[end]
    if page === nothing
        # allocate ONE page off the prototype (CPU Array{Float64} or device
        # CuArray{Float32}, §LXXVII). start_pos is 0-based (§LXXV positions).
        # A FULL shared page takes THIS branch, never the write below: the
        # complete prefix page stays aliased forever (§LXXX).
        page = KVPage(
            layer,
            kind,
            filled,
            0,
            similar(mgr.prototype, mgr.page_size, mgr.n_kv_heads, mgr.d_head),
        )
        push!(pages, page)
    elseif page.shared
        # COPY-ON-WRITE (§LXXX item A, Magenta §9.5 step 2): this manager is
        # about to dirty a page whose storage another manager also holds.
        # Copy the filled rows into fresh storage, mark the copy unshared, and
        # replace THIS manager's list entry only — the other manager's page
        # object is never touched (its `filled`/`storage` are frozen; it is
        # not un-shared either: no refcount, a fork-of-fork must stay
        # correct). Allocation is `similar` off the page's own storage, so
        # device pages copy on device (§LXXVII: no host copy).
        fresh = similar(page.storage)
        @views fresh[1:page.filled, :, :] .= page.storage[1:page.filled, :, :]
        page = KVPage(layer, kind, page.start_pos, page.filled, fresh, false)
        pages[end] = page
    end
    i = page.filled + 1
    _copy_row_storage!(page.storage, row, i)
    page.filled = i
    return mgr
end

function append_kv!(mgr::PagedKVManager, layer::Int, k_row, v_row)
    append_kv!(mgr, layer, :k, k_row)
    append_kv!(mgr, layer, :v, v_row)
    return mgr
end

# COPY-ON-WRITE ALIASING (§LXXX item A, Magenta §9.5 step 2) — internal.
#
# Make `dst`'s (layer, kind) page lists alias `src`'s CURRENT pages: new
# Vector objects holding the SAME KVPage objects, every one marked
# `shared=true`. This is the ONLY share constructor in Gesso — Session
# `fork` is the intended caller, and two managers that fill the same tokens
# independently never reach it (declaration, not discovery). dst must be a
# fresh, compatible manager (empty caches, same geometry): anything else is
# ERR_INVALID_PLAN, not a silent merge. Page `filled`/`storage` are never
# touched here; only the `shared` flag flips (KVPage is mutable, §CIX
# discipline — identity mutates, semantics do not).
function _alias_pages!(dst::PagedKVManager, src::PagedKVManager)
    (
        dst.n_layers == src.n_layers &&
        dst.n_kv_heads == src.n_kv_heads &&
        dst.d_head == src.d_head &&
        dst.page_size == src.page_size &&
        dst.context_length == src.context_length
    ) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "_alias_pages!: managers are incompatible — " *
            "dst (layers=$(dst.n_layers), kv_heads=$(dst.n_kv_heads), " *
            "d_head=$(dst.d_head), page_size=$(dst.page_size), " *
            "context_length=$(dst.context_length)) vs " *
            "src (layers=$(src.n_layers), kv_heads=$(src.n_kv_heads), " *
            "d_head=$(src.d_head), page_size=$(src.page_size), " *
            "context_length=$(src.context_length))";
        ),
    )
    for pages in (dst.k_pages, dst.v_pages), layer_pages in pages
        isempty(layer_pages) || throw(
            gesso_error(
                ERR_INVALID_PLAN,
                "_alias_pages!: dst manager already holds pages — " *
                "aliasing is only defined into a fresh manager";
            ),
        )
    end
    for (dst_lists, src_lists) in ((dst.k_pages, src.k_pages), (dst.v_pages, src.v_pages))
        for l in 1:src.n_layers
            for p in src_lists[l]
                p.shared = true
            end
            dst_lists[l] = copy(src_lists[l])
        end
    end
    return dst
end

"""
    gather_kv!(dest, mgr, layer, kind; len=filled_len(mgr, layer, kind))

Copy the first `len` filled token-rows into the contiguous `dest`, same
storage kind. Pure row copies — bit-identical on CPU by construction
(§LXXVIII: the manager owns storage, not a kernel; attention contracts
run over the gathered scratch).

**Phase 10E item B — the dest may be LONGER than `len`.** `size(dest, 1)
>= len` is legal and the write is `dest[1:len, :, :]`; trailing rows are
left UNTOUCHED (there is no `fill!` of the tail), so a caller can gather
into a `context_length`-sized Session workspace and read a length-`K`
prefix of it without a per-token reallocation. `size(dest, 2)` /
`size(dest, 3)` must still equal `n_kv_heads` / `d_head`, and a `dest`
shorter than `len` still throws `ERR_INVALID_PLAN`.

This is the one behavior change from Phase 5 item A, when `dest` had to
match `(len, n_kv_heads, d_head)` EXACTLY. Callers that relied on that
exact-size check to validate their own buffer must now check
`size(dest, 1) >= len` themselves.
"""
function gather_kv!(dest, mgr::PagedKVManager, layer::Int, kind::Symbol; len::Int=-1)
    n = filled_len(mgr, layer, kind)
    len = len < 0 ? n : len
    0 <= len <= n ||
        throw(gesso_error(ERR_INVALID_PLAN, "gather_kv!: len $len outside 0:$n"; len=len))
    size(dest, 1) >= len || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "gather_kv!: dest has $(size(dest, 1)) rows, need at least len=$len",
            len=len,
        ),
    )
    (size(dest, 2) == mgr.n_kv_heads && size(dest, 3) == mgr.d_head) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "gather_kv!: dest must be (>= $len, $(mgr.n_kv_heads), $(mgr.d_head)), " *
            "got $(size(dest))",
        ),
    )
    pages = _pages(mgr, layer, kind)
    remaining = len
    for page in pages
        remaining <= 0 && break
        take = min(page.filled, remaining)
        take == 0 && continue
        r1 = page.start_pos + 1          # 0-based page origin → 1-based rows
        _copy_rows_storage!(dest, page.storage, r1, take)
        remaining -= take
    end
    return dest
end

"""
    gather_kv(mgr, layer, kind; len=filled_len(mgr, layer, kind)) -> contiguous scratch

Allocating form of `gather_kv!` — a fresh contiguous `(len, n_kv_heads,
d_head)` array of the prototype's storage kind.
"""
function gather_kv(mgr::PagedKVManager, layer::Int, kind::Symbol; len::Int=-1)
    n = len < 0 ? filled_len(mgr, layer, kind) : len
    dest = similar(mgr.prototype, n, mgr.n_kv_heads, mgr.d_head)
    return gather_kv!(dest, mgr, layer, kind; len=n)
end

# --- Phase 10E fence expansion: KV row copies, over STORAGE ------------------
#
# `KVPage.storage` and the caller's `dest` / `row` are all untyped at the
# append/gather call sites, so those broadcasts dispatched dynamically once per
# page and built their `@views` index objects through `Any`. The two helpers
# below take `AbstractArray` arguments, which moves the dispatch to the call
# and specializes the body on the concrete storage type (Array / CuArray /
# LavaArray) — the same expansion BREADTH-0 applied in Inference.jl. The bytes
# written and their order are unchanged.

# one token-row copy into a page (the append unit of work)
function _copy_row_storage!(dst::AbstractArray, src::AbstractArray, i::Int)
    @views dst[i, :, :] .= src
    return dst
end

# `take` token-rows from a page's origin into `dest` at 1-based row `r1`
function _copy_rows_storage!(dest::AbstractArray, src::AbstractArray, r1::Int, take::Int)
    @views dest[r1:(r1+take-1), :, :] .= src[1:take, :, :]
    return dest
end

# --- derived footprint (§LXXIX: memory accounting trustworthy) ----------------

"""
    kv_bytes(mgr) -> Int

KV cache footprint in bytes, DERIVED from the page table — never estimated:
the sum of `sizeof` over every allocated page storage, K and V, all layers
(a live page's unused rows count — they are allocated). A test reconstructs
this number from the page arrays; if the two ever disagree, that is a bug.
"""
function kv_bytes(mgr::PagedKVManager)
    # every page of this manager has the same element count (pages allocate
    # at (page_size, n_kv_heads, d_head); CoW `similar` copies those dims),
    # so bytes are the pinned per-page size — Int arithmetic that infers
    # concretely (10D item C), NOT `sizeof` over the `storage::Any` field.
    total = 0
    for pages in (mgr.k_pages, mgr.v_pages), layer_pages in pages, _ in layer_pages
        total += mgr.page_bytes
    end
    return total
end

"""
    page_count(mgr) -> Int

Number of allocated pages across all layers, K and V combined.
"""
function page_count(mgr::PagedKVManager)
    total = 0
    for pages in (mgr.k_pages, mgr.v_pages), layer_pages in pages
        total += length(layer_pages)
    end
    return total
end

export PagedKVManager,
    append_kv!, filled_len, gather_kv, gather_kv!, kv_bytes, kv_cache, kv_len, page_count
