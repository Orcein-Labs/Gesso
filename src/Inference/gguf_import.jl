# GGUF transport for qwen35 (dense) and qwen35moe (Ornith-1.5-35B-A3B). Header
# parse and dequant are pure Julia (gguf_dequant.jl); libggml is loaded only
# as a test oracle. Experts stay mmap'd and dequant per selected expert. Large
# 2-D projections and the embedding/head stay quantized as `QuantMatrix`
# (gguf_quant_matrix.jl); small and 1-D tensors materialize as Float32 in
# Gesso `(out, in)` layout.

using Mmap
using Libdl
using LinearAlgebra

const _GGUF_MAGIC = (UInt8('G'), UInt8('G'), UInt8('U'), UInt8('F'))

"""
Quantized expert slab. GGUF stores ggml `(ne0, ne1, n_exp)` with `ne0`
innermost; Gesso's 3D expert layout is `(n_exp, ne1, ne0)` after the
reverse-perm applied to each expert's 2D matrix.
"""
mutable struct GgufQuantSlice
    data::Vector{UInt8}
    offset0::Int                 # 0-based byte offset into `data`
    ggml_type::Int32
    n_exp::Int
    ne0::Int                     # GGUF innermost
    ne1::Int
    bytes_per_expert::Int
    blck_size::Int64
    cache::Dict{Int, Matrix{Float32}}
    cache_order::Vector{Int}
    function GgufQuantSlice(
        data::Vector{UInt8},
        offset0::Int,
        ggml_type::Int32,
        n_exp::Int,
        ne0::Int,
        ne1::Int,
        bytes_per_expert::Int,
        blck_size::Int64,
    )
        return new(
            data,
            offset0,
            ggml_type,
            n_exp,
            ne0,
            ne1,
            bytes_per_expert,
            blck_size,
            Dict{Int, Matrix{Float32}}(),
            Int[],
        )
    end
end

Base.size(s::GgufQuantSlice) = (s.n_exp, s.ne1, s.ne0)
Base.size(s::GgufQuantSlice, d::Int) = size(s)[d]
Base.ndims(::GgufQuantSlice) = 3
Base.eltype(::GgufQuantSlice) = Float32
Base.length(s::GgufQuantSlice) = prod(size(s))

_is_host_float_storage(::GgufQuantSlice) = true

"""
Host-resident weight wrapper produced by `to_device` when a tensor does not
fit the GPU budget. Distinct from a raw `Array` so a forgotten transfer
still fails the CUDA storage check (§LXX). Experts in `GgufQuantSlice`
are already this kind of offload and stay unwrapped.
"""
struct HostOffload{T, N}
    data::Array{T, N}
end
HostOffload(data::AbstractArray{T, N}) where {T, N} =
    HostOffload{T, N}(convert(Array{T, N}, data))
Base.size(s::HostOffload) = size(s.data)
Base.size(s::HostOffload, d::Int) = size(s.data, d)
Base.ndims(s::HostOffload) = ndims(s.data)
Base.eltype(::HostOffload{T}) where {T} = T
Base.length(s::HostOffload) = length(s.data)
Base.sizeof(s::HostOffload) = sizeof(s.data)
_is_host_float_storage(s::HostOffload) = _is_host_float_storage(s.data)
_offload_host_array(s::HostOffload) = s.data
_offload_host_array(s::AbstractArray) = s

# libggml from a llama.cpp build, loaded only by the oracle tests that compare
# Gesso's kernels and dequant against ggml's (_ggml_lib_traits, _ggml_lib_dequant).
const _GGML_LIBS = Ref{Tuple{Ptr{Cvoid}, Ptr{Cvoid}}}((C_NULL, C_NULL))
const _GGML_GET_TRAITS = Ref{Ptr{Cvoid}}(C_NULL)

function _ggml_dir()
    dir = get(ENV, "GESSO_GGML_DIR", "")
    isempty(dir) && error(
        "gguf_import: GESSO_GGML_DIR is not set — point it at a directory " *
        "containing libggml-base.so (e.g. a llama.cpp build/bin)",
    )
    return dir
end

function _ensure_ggml!()
    _GGML_LIBS[][1] != C_NULL && return nothing
    dir = _ggml_dir()
    base = joinpath(dir, "libggml-base.so")
    cpu = joinpath(dir, "libggml-cpu.so")
    isfile(base) || error("gguf_import: GESSO_GGML_DIR has no libggml-base.so: $base")
    # cpu's DT_NEEDED is libggml-base.so.0; load base globally first.
    hbase = Libdl.dlopen(base, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
    hcpu = C_NULL
    if isfile(cpu)
        hcpu = Libdl.dlopen(cpu, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        init = Libdl.dlsym(hcpu, :ggml_cpu_init; throw_error=false)
        init != C_NULL && ccall(init, Cvoid, ())
    end
    traits = Libdl.dlsym(hbase, :ggml_get_type_traits)
    _GGML_LIBS[] = (hbase, hcpu)
    _GGML_GET_TRAITS[] = traits
    return nothing
end

# Block size and bytes per block of the ggml types Gesso reads, from ggml's own
# type table (the same sizes as _iq_block_bytes). Also the allow-list: a type
# missing here is refused, every type here has a decoder in gguf_dequant.jl,
# and a libggml whose traits struct no longer has the layout _ggml_lib_traits
# reads is caught against these sizes.
const _GGML_KNOWN_BLOCKS = Dict{Int32, Tuple{Int, Int}}(
    0 => (1, 4),        # F32
    1 => (1, 2),        # F16
    30 => (1, 2),       # BF16
    2 => (32, 18),      # Q4_0
    3 => (32, 20),      # Q4_1
    6 => (32, 22),      # Q5_0
    7 => (32, 24),      # Q5_1
    8 => (32, 34),      # Q8_0
    10 => (256, 84),    # Q2_K
    11 => (256, 110),   # Q3_K
    12 => (256, 144),   # Q4_K
    13 => (256, 176),   # Q5_K
    14 => (256, 210),   # Q6_K
    16 => (256, 66),    # IQ2_XXS
    17 => (256, 74),    # IQ2_XS
    18 => (256, 98),    # IQ3_XXS
    19 => (256, 50),    # IQ1_S
    20 => (32, 18),     # IQ4_NL
    21 => (256, 110),   # IQ3_S
    22 => (256, 82),    # IQ2_S
    23 => (256, 136),   # IQ4_XS
    29 => (256, 56),    # IQ1_M
    42 => (64, 18),     # Q2_0
)

# Throws unless the traits read for `ggml_type` equal Gesso's table. Wrong
# values here would size every row and dequant call wrongly, so they must not
# pass silently.
function _check_ggml_traits(ggml_type::Integer, blck::Integer, tsize::Integer)
    known = _GGML_KNOWN_BLOCKS[Int32(ggml_type)]
    (blck, tsize) == known && return nothing
    want = "block size $(known[1]) and type size $(known[2])"
    throw(
        gesso_error(
            ERR_RUNTIME,
            "gguf_import: libggml reports block size $blck and type size $tsize for ggml " *
            "type $ggml_type, expected $want. The ggml_type_traits layout read here " *
            "(blck_size@8, type_size@24, to_float@40) does not match the libggml in " *
            "GESSO_GGML_DIR; use a llama.cpp build this layout matches.";
            ggml_type=Int(ggml_type),
            blck_size=Int(blck),
            type_size=Int(tsize),
            ggml_dir=get(ENV, "GESSO_GGML_DIR", ""),
        ),
    )
end

function _ggml_traits(ggml_type::Integer; tensor=nothing)
    ggml_type in keys(_GGML_KNOWN_BLOCKS) || throw(
        gesso_error(
            ERR_RUNTIME,
            "gguf_import: ggml type $ggml_type" * (tensor === nothing ? "" : " (tensor $tensor)") *
            " has no reader in Gesso";
            reason=:unsupported_ggml_type,
            ggml_type=Int(ggml_type),
            tensor=something(tensor, ""),
        ),
    )
    blck, tsize = _GGML_KNOWN_BLOCKS[Int32(ggml_type)]
    return (blck_size=Int64(blck), type_size=tsize)
end

# libggml's traits for a type, checked against the table. Oracle tests only.
function _ggml_lib_traits(ggml_type::Integer)
    # ggml_get_type_traits indexes its table unchecked in release builds, so a
    # type outside Gesso's table is refused before it is asked.
    _ggml_traits(ggml_type)
    _ensure_ggml!()
    p = ccall(_GGML_GET_TRAITS[], Ptr{Cvoid}, (Cint,), Int32(ggml_type))
    p == C_NULL && error("gguf_import: ggml_get_type_traits($ggml_type) is null")
    # ggml_type_traits on x86-64: type_name@0, blck_size@8,
    # blck_size_interleave@16, type_size@24, is_quantized@32 + pad, to_float@40.
    # Nothing in the library states this layout, so the values are checked.
    blck = Int64(unsafe_load(Ptr{Int64}(p + 8)))
    tsize = Int(unsafe_load(Ptr{Csize_t}(p + 24)))
    _check_ggml_traits(ggml_type, blck, tsize)
    to_float = unsafe_load(Ptr{Ptr{Cvoid}}(p + 40))
    return (blck_size=blck, type_size=tsize, to_float=to_float)
end

# ggml's own dequant of n_elem values at 0-based offset0. Oracle tests only.
function _ggml_lib_dequant(data::AbstractVector{UInt8}, offset0::Int, ggml_type::Integer, n_elem::Int)
    tr = _ggml_lib_traits(ggml_type)
    tr.to_float == C_NULL && error("gguf_import: libggml has no to_float for ggml type $ggml_type")
    nbytes = cld(n_elem, Int(tr.blck_size)) * tr.type_size
    0 <= offset0 && offset0 + nbytes <= length(data) || error("ggml oracle: read past the end of data")
    y = Vector{Float32}(undef, n_elem)
    GC.@preserve data y ccall(
        tr.to_float,
        Cvoid,
        (Ptr{Cvoid}, Ptr{Float32}, Int64),
        pointer(data, offset0 + 1),
        pointer(y),
        Int64(n_elem),
    )
    return y
end

# --- tiny cursor --------------------------------------------------------------

mutable struct _Cur
    data::Vector{UInt8}
    pos::Int
end

# Raised by the cursor when a length or count read from the file cannot fit in
# what is left of it; gguf_header turns it into a GessoError naming the file.
struct _GgufOverrun <: Exception end

# A metadata value type GGUF does not define: the type field itself is damaged.
struct _GgufBadValueType <: Exception
    t::UInt32
end

_remaining(c::_Cur) = length(c.data) - c.pos + 1

# A length or element count read from the file, checked against the bytes left
# (each element takes at least `min_bytes`). Without this a corrupt count
# allocates, or loops, on a number the file never backs.
function _count(c::_Cur, min_bytes::Int=1)
    n = _u64(c)
    n <= UInt64(max(_remaining(c), 0) ÷ min_bytes) || throw(_GgufOverrun())
    return Int(n)
end

# Bytes per element of the fixed-width GGUF metadata value types; 0 for string
# (8) and array (9).
_gguf_value_width(t::UInt32) =
    t in (0, 1, 7) ? 1 : t in (2, 3) ? 2 : t in (4, 5, 6) ? 4 : t in (10, 11, 12) ? 8 : 0
_u8(c::_Cur) = (v=c.data[c.pos]; c.pos += 1; v)
function _u32(c::_Cur)
    p = c.pos
    v =
        UInt32(c.data[p]) | UInt32(c.data[p+1]) << 8 | UInt32(c.data[p+2]) << 16 |
        UInt32(c.data[p+3]) << 24
    c.pos = p + 4
    return v
end
function _u64(c::_Cur)
    p = c.pos
    v = UInt64(0)
    for i in 0:7
        v |= UInt64(c.data[p+i]) << (8 * i)
    end
    c.pos = p + 8
    return v
end
function _f32(c::_Cur)
    return reinterpret(Float32, _u32(c))
end
function _f64(c::_Cur)
    return reinterpret(Float64, _u64(c))
end
function _str(c::_Cur)
    n = _count(c)
    s = String(c.data[c.pos:(c.pos+n-1)])
    c.pos += n
    return s
end
function _read_u16!(c::_Cur)
    p = c.pos
    v = UInt16(c.data[p]) | UInt16(c.data[p+1]) << 8
    c.pos = p + 2
    return v
end

function _skip_value!(c::_Cur, t::UInt32)
    w = _gguf_value_width(t)
    if w > 0
        c.pos += w
    elseif t == 8
        n = _count(c)
        c.pos += n
    elseif t == 9
        at = _u32(c)
        aw = _gguf_value_width(at)
        if aw > 0
            n = _count(c, aw)
            c.pos += n * aw
        else
            for _ in 1:_count(c, 8)
                _skip_value!(c, at)
            end
        end
    else
        throw(_GgufBadValueType(t))
    end
    _remaining(c) >= 0 || throw(_GgufOverrun())
    return nothing
end

function _read_value(c::_Cur, t::UInt32)
    t == 0 && return UInt8(_u8(c))
    t == 1 && return Int8(_u8(c))
    t == 2 && return _read_u16!(c)
    t == 3 && return reinterpret(Int16, _read_u16!(c))
    t == 4 && return _u32(c)
    t == 5 && return reinterpret(Int32, _u32(c))
    t == 6 && return _f32(c)
    t == 7 && return _u8(c) != 0
    t == 8 && return _str(c)
    t == 10 && return _u64(c)
    t == 11 && return reinterpret(Int64, _u64(c))
    t == 12 && return _f64(c)
    if t == 9
        at = _u32(c)
        n = _count(c, max(_gguf_value_width(at), 1))
        return [_read_value(c, at) for _ in 1:n]
    end
    throw(_GgufBadValueType(t))
end

struct GgufTensorInfo
    name::String
    dims::Vector{Int}
    ggml_type::Int32
    offset::UInt64
end

# A key the architecture needs is absent: the bytes are fine, the export is not.
_missing_metadata(key::AbstractString) = gesso_error(
    ERR_RUNTIME,
    "spec_from_gguf_kv: GGUF metadata has no $key, which this architecture needs. " *
    "The file was not written by a converter Gesso supports.";
    reason=:missing_metadata,
    key=String(key),
)

function _malformed_gguf(path::AbstractString, msg::AbstractString; kw...)
    return gesso_error(
        ERR_RUNTIME,
        "gguf_header: $path: $msg. The file is truncated or corrupt; download it again.";
        reason=:malformed_gguf,
        path=String(path),
        kw...,
    )
end

# Linux 5.14+: map pages now instead of on first touch.
const _MADV_POPULATE_READ = Cint(22)

# The largest share of MemAvailable a whole-file prefault may take.
const _PREFAULT_MEM_FRACTION = 0.7

# 0 when /proc/meminfo is missing or unreadable, which skips the prefault.
function _mem_available_bytes()::Int
    try
        for line in eachline("/proc/meminfo")
            startswith(line, "MemAvailable:") && return parse(Int, split(line)[2]) * 1024
        end
    catch
    end
    return 0
end

"""
    _prefault_gguf_data!(hdr; avail=_mem_available_bytes()) -> Symbol

Fault in the tensor bytes of an mmap'd GGUF with one sequential
`MADV_POPULATE_READ`. Dense CPU weights are views into the mapping; left lazy,
decode demand-faults them a page at a time from the model disk. On the
spinning model disk that ran at ~1 MB/s, and a dense 9 GB model never became
resident (RssFile 1.2 of 9 GB, 4.2 s per step). Read in one pass, the file
streams at disk speed and is resident before the first token.

Skipped, leaving decode to fault lazily as before: off Linux, with
`GESSO_DISABLE=prefault`, when the data does not fit in `_PREFAULT_MEM_FRACTION` of
MemAvailable, or when madvise fails. The bytes are not touched, so output is
unchanged. Returns `:done`, `:off`, `:too_big` or `:failed`.
"""
function _prefault_gguf_data!(hdr; avail::Integer=_mem_available_bytes())::Symbol
    Sys.islinux() || return :off
    env_disabled(:prefault) && return :off
    data = hdr.data
    length(data) > hdr.data_start || return :off
    length(data) - hdr.data_start <= _PREFAULT_MEM_FRACTION * avail || return :too_big
    page = UInt(ccall(:getpagesize, Cint, ()))
    rc = GC.@preserve data begin
        base = UInt(pointer(data))
        lo = (base + UInt(hdr.data_start)) & ~(page - 1)
        hi = base + UInt(length(data))
        ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(lo), hi - lo, _MADV_POPULATE_READ)
    end
    if rc != 0
        @debug "gguf prefault skipped" path=hdr.path errno=Libc.errno()
        return :failed
    end
    return :done
end

const _SLOW_FSTYPES = ("fuseblk", "fuse", "nfs", "nfs4", "cifs", "smb3", "sshfs", "9p")

"""
    _slow_model_disk(path; mountinfo="/proc/self/mountinfo", sysblock="/sys/class/block") -> Bool

True when `path` lives on a disk where refaulting dropped pages is slow: a
FUSE, network or 9p mount, or a block device whose `queue/rotational` is 1.
Uses the mount with the longest mount point that contains the resolved path.
When the device cannot be identified (not Linux, a missing sysfs entry, a
device-mapper stack without a rotational flag) it answers true, so the
behaviour that was measured stays the default.
"""
function _slow_model_disk(path::AbstractString; mountinfo::AbstractString="/proc/self/mountinfo",
                          sysblock::AbstractString="/sys/class/block")
    Sys.islinux() || return true
    p = try realpath(path) catch; return true end
    best, fstype, src = "", "", ""
    for line in eachline(mountinfo)
        f = split(line, ' ')
        sep = findfirst(==("-"), f)
        (sep === nothing || length(f) < sep + 2 || length(f) < 5) && continue
        mp = replace(f[5], "\\040" => " ")
        inside = mp == "/" || p == mp || startswith(p, mp * "/")
        (inside && length(mp) >= length(best)) || continue
        best, fstype, src = mp, f[sep + 1], f[sep + 2]
    end
    isempty(best) && return true
    (fstype in _SLOW_FSTYPES || startswith(fstype, "fuse.")) && return true
    startswith(src, "/dev/") || return true
    dev = basename(try realpath(src) catch; src end)
    d = joinpath(sysblock, dev)
    isdir(d) || return true
    q = joinpath(d, "queue", "rotational")
    isfile(q) || (q = joinpath(dirname(realpath(d)), "queue", "rotational"))  # a partition: the parent disk's queue
    isfile(q) || return true
    return strip(read(q, String)) != "0"
end

"""
    _gguf_read_resident(hdr; avail=_mem_available_bytes()) -> (hdr, status::Symbol)

Copy the whole GGUF into a private anonymous mapping and return `hdr` with
that buffer as `data`. The header offsets are unchanged and the bytes are the
file's, so every reader sees the same weights.

Host-run weights read through the mmap stay file pages. Reclaim can drop them
even with plenty of memory free, and decode then faults them back from the
model disk, which on a spinning disk collapses decode. Anonymous pages are
never dropped; at worst they swap, and swap-in from zram runs at memory speed.
The buffer is mapped, not a `Vector{UInt8}` from the GC: a heap that counts
10 GB of weights stays near its target, and every small allocation in decode
then starts a full collection (Gemma 26B: ~530 ms decode stalls).

The copy only pays on a slow model disk, so by default it runs only when the
file sits on one (`_slow_model_disk`): a rotational disk, or a FUSE or network
mount. On an SSD a dropped page faults back cheaply and the mmap avoids holding
a second copy of the weights. `GESSO_TUNE=gguf_read=1` forces the copy on any
disk; `slow` overrides the detection (tests).

Skipped, so the mmap stays: with `GESSO_DISABLE=gguf_read`, on a fast disk,
when the file does not fit in `_PREFAULT_MEM_FRACTION` of MemAvailable, when
NUMA weight localization is on (it copies dense weights per node and drops
their file range, which on anonymous memory would zero it), or when the read
comes up short. The result carries `mapped=false`. Returns `:read`, `:off`,
`:fast_disk`, `:numa`, `:too_big` or `:failed`.
"""
function _gguf_read_resident(hdr; avail::Integer=_mem_available_bytes(),
                             slow::Union{Nothing, Bool}=nothing)
    env_disabled(:gguf_read) && return hdr, :off
    if !env_tune(:gguf_read, false)
        something(slow, _slow_model_disk(hdr.path)) || return hdr, :fast_disk
    end
    _numa_localize_enabled(_NUMA_LOCALIZE_MIN_BYTES) && return hdr, :numa
    n = length(hdr.data)
    n <= _PREFAULT_MEM_FRACTION * avail || return hdr, :too_big
    buf = Mmap.mmap(Mmap.Anonymous(), Vector{UInt8}, (n,), 0; shared=false)
    got = open(hdr.path, "r") do io
        readbytes!(io, buf, n)
    end
    if got != n
        @debug "gguf read skipped" path=hdr.path got n
        return hdr, :failed
    end
    return merge(hdr, (data=buf, mapped=false)), :read
end

"""
    gguf_header(path) -> (; data, kv, tensors, data_start)

Parse a GGUF header and check it against the file before anything reads
tensor bytes. A file that ends early, a count or length the file cannot hold,
a bad alignment, or a tensor whose bytes run past the end throws a
`GessoError` with `detail[:reason] == :malformed_gguf`. Tensors of a ggml type
missing from `_GGML_KNOWN_BLOCKS` are not sized here; loading one throws with
reason `:unsupported_ggml_type`.
"""
function gguf_header(path::AbstractString)
    isfile(path) || error("gguf_header: no such file: $path")
    data = open(path, "r") do io
        Mmap.mmap(io, Vector{UInt8}; grow=false, shared=false)
    end
    length(data) >= 24 || throw(_malformed_gguf(path, "$(length(data)) bytes is too short for a GGUF header"))
    hdr = try
        _gguf_header_parse(path, data)
    catch e
        e isa _GgufBadValueType &&
            throw(_malformed_gguf(path, "metadata value type $(e.t) is not a GGUF type"; value_type=Int(e.t)))
        e isa Union{_GgufOverrun, BoundsError, InexactError} || rethrow()
        throw(_malformed_gguf(path, "the metadata runs past the end of the file or holds an impossible length"))
    end
    _check_tensor_extents(path, hdr)
    return hdr
end

function _gguf_header_parse(path::AbstractString, data::Vector{UInt8})
    c = _Cur(data, 1)
    magic = (_u8(c), _u8(c), _u8(c), _u8(c))
    magic == _GGUF_MAGIC || error("gguf_header: not a GGUF file: $path")
    version = _u32(c)
    version >= 2 || error("gguf_header: GGUF version $version is too old")
    # A tensor info is at least 24 bytes and a key/value at least 13.
    n_tensors = _count(c, 24)
    n_kv = _count(c, 13)
    kv = Dict{String, Any}()
    for _ in 1:n_kv
        k = _str(c)
        t = _u32(c)
        # tokenizer arrays are hundreds of thousands of strings; keep counts.
        if t == UInt32(9) && startswith(k, "tokenizer.ggml.")
            at = _u32(c)
            n = _count(c, max(_gguf_value_width(at), 1))
            kv[k] = n
            for _ in 1:n
                _skip_value!(c, at)
            end
        elseif k == "tokenizer.chat_template"
            _skip_value!(c, t)
        else
            kv[k] = _read_value(c, t)
        end
    end
    infos = Vector{GgufTensorInfo}(undef, n_tensors)
    for i in 1:n_tensors
        name = _str(c)
        nd = Int(_u32(c))
        1 <= nd <= 4 || throw(_malformed_gguf(path, "tensor $name has $nd dimensions"; tensor=name))
        dims = Vector{Int}(undef, nd)
        for d in 1:nd
            dims[d] = Int(_u64(c))
        end
        t = Int32(_u32(c))
        off = _u64(c)
        infos[i] = GgufTensorInfo(name, dims, t, off)
    end
    alignment = Int(get(kv, "general.alignment", 32))
    alignment > 0 && ispow2(alignment) ||
        throw(_malformed_gguf(path, "general.alignment is $alignment"; alignment))
    pad = alignment - ((c.pos - 1) % alignment)
    pad == alignment && (pad = 0)
    data_start = (c.pos - 1) + pad
    return (data=data, kv=kv, tensors=infos, data_start=data_start, alignment=alignment, path=String(path))
end

# Bytes of a tensor of `ggml_type` with ggml dims `dims`, or `nothing` when the
# type is not in _GGML_KNOWN_BLOCKS. Throws on a row length that is not whole
# blocks or an element count that overflows.
function _known_tensor_nbytes(path, name, dims::Vector{Int}, ggml_type::Int32)
    blk = get(_GGML_KNOWN_BLOCKS, ggml_type, nothing)
    blk === nothing && return nothing
    blck, tsize = blk
    rem(dims[1], blck) == 0 || throw(
        _malformed_gguf(path, "tensor $name row length $(dims[1]) is not whole blocks of $blck"; tensor=name),
    )
    n = 1
    for d in dims
        n = Base.checked_mul(n, d)
    end
    return Base.checked_mul(n ÷ blck, tsize)
end

function _check_tensor_extents(path::AbstractString, hdr)
    len = length(hdr.data)
    # A metadata-only file (the first shard of a gguf-split model) has no data
    # section, and writers may omit the alignment padding after the header.
    isempty(hdr.tensors) || hdr.data_start <= len ||
        throw(_malformed_gguf(path, "the tensor data would start at byte $(hdr.data_start) of $len"))
    for info in hdr.tensors
        name = info.name
        any(<(0), info.dims) && throw(_malformed_gguf(path, "tensor $name has dims $(info.dims)"; tensor=name))
        info.offset % UInt64(hdr.alignment) == 0 ||
            throw(_malformed_gguf(path, "tensor $name offset $(info.offset) is not aligned"; tensor=name))
        nbytes = try
            _known_tensor_nbytes(path, name, info.dims, info.ggml_type)
        catch e
            e isa OverflowError || rethrow()
            throw(_malformed_gguf(path, "tensor $name dims $(info.dims) overflow"; tensor=name))
        end
        nbytes === nothing && continue
        _check_extent(path, hdr, info, nbytes)
    end
    return nothing
end

# The one bounds check every raw tensor read goes through: `nbytes` from the
# tensor's start must lie inside the mapped file.
function _check_extent(path, hdr, info::GgufTensorInfo, nbytes::Integer)
    len = length(hdr.data)
    start = Int128(hdr.data_start) + Int128(info.offset)
    start + nbytes <= len && return nothing
    throw(
        _malformed_gguf(
            path,
            "tensor $(info.name) needs bytes $start:$(start + nbytes) but the file has $len";
            tensor=info.name,
            file_bytes=len,
        ),
    )
end

"""
    spec_from_gguf_kv(kv; tensor_names=nothing) -> ArchitectureSpec

Derive the spec from GGUF metadata. Nine arches are supported: qwen35, qwen35moe,
llama, spark2_5, qwen4exp, deepseek41, lfm2, lfm2moe, lfm3 and gemma4. Any other
`general.architecture` is an error. The two Qwen3.5 arches are described here;
the others have their own readers in this file:

* `qwen35`: dense Gated DeltaNet hybrid, `moe = nothing`, FFN width from
  `feed_forward_length`. `block_count` includes `nextn_predict_layers` MTP
  blocks at the end; those are not main layers, so `num_layers` excludes them.
* `qwen35moe`: the same hybrid mixer with routed experts (`expert_count` and
  friends are required).

Every head count, width and SSM dimension is read from the file. Nothing
defaults to a particular checkpoint's shape, except `full_attention_interval`
(4) and `rope.freq_base` (10000), which the GGUF may omit.
"""
function spec_from_gguf_kv(kv::AbstractDict; tensor_names=nothing)
    arch = String(get(kv, "general.architecture", "qwen35moe"))
    arch in ("qwen35", "qwen35moe", "llama", "nanbeige", "spark2_5", "qwen4exp", "deepseek41", "lfm2", "lfm2moe", "lfm3", "gemma4") || throw(
        gesso_error(
            ERR_RUNTIME,
            "spec_from_gguf_kv: unsupported general.architecture $(repr(arch)) " *
            "(supported: qwen35 dense, qwen35moe, llama, nanbeige, spark2_5, qwen4exp, deepseek41, lfm2, lfm2moe, lfm3, gemma4)";
            reason=:unsupported_architecture,
            architecture=arch,
        ),
    )
    arch == "gemma4" && return _spec_from_gguf_gemma4(kv, tensor_names)
    arch == "llama" && return _spec_from_gguf_llama(kv, tensor_names)
    arch == "nanbeige" && return _spec_from_gguf_nanbeige(kv, tensor_names)
    arch == "spark2_5" && return _spec_from_gguf_spark(kv, tensor_names)
    arch == "qwen4exp" && return _spec_from_gguf_qwen4exp(kv, tensor_names)
    arch == "deepseek41" && return _spec_from_gguf_deepseek41(kv, tensor_names)
    arch in ("lfm2", "lfm2moe", "lfm3") && return _spec_from_gguf_lfm(kv, tensor_names)
    p(key, default=nothing) = get(kv, "$arch.$key", default)
    req(key) =
        (v=p(key); v === nothing ? throw(_missing_metadata("$arch.$key")) : v)
    nextn = Int(p("nextn_predict_layers", 0))
    block_count = Int(req("block_count"))
    n_layers = block_count - nextn
    n_layers > 0 || error(
        "spec_from_gguf_kv: block_count $block_count minus nextn_predict_layers $nextn leaves no main layers",
    )
    hidden = Int(req("embedding_length"))
    n_heads = Int(req("attention.head_count"))
    n_kv = Int(p("attention.head_count_kv", n_heads))
    head_dim = Int(p("attention.key_length", p("attention.head_dim", 0)))
    is_moe = arch == "qwen35moe"
    if is_moe
        n_exp = Int(req("expert_count"))
        n_used = Int(req("expert_used_count"))
        expert_ff = Int(req("expert_feed_forward_length"))
        shared_ff = Int(p("expert_shared_feed_forward_length", expert_ff))
        moe = MoeSpec(; n_experts=n_exp, n_expert_used=n_used, expert_ff, shared_ff)
        intermediate = expert_ff
        family = :qwen3_5_moe
    else
        p("expert_count") === nothing || error(
            "spec_from_gguf_kv: arch qwen35 is dense but the file carries expert keys",
        )
        moe = nothing
        intermediate = Int(req("feed_forward_length"))
        family = :qwen3_5
    end
    toks = get(kv, "tokenizer.ggml.tokens", nothing)
    vocab = if toks isa Integer
        Int(toks)
    elseif toks === nothing
        Int(p("vocab_size", 0))
    else
        length(toks)
    end
    vocab > 0 || throw(_missing_metadata("tokenizer.ggml.tokens"))
    interval = Int(p("full_attention_interval", 4))
    # llama.cpp: is_recr[i] = ((i+1) % interval != 0) with 0-based i, so
    # 1-based layers interval, 2*interval, … are full attention.
    layer_types =
        [(i % interval == 0 ? :full_attention : :linear_attention) for i in 1:n_layers]
    has_linear = any(!=(:full_attention), layer_types)
    mixer = nothing
    feats = Set{Symbol}([:qk_norm, :attn_output_gate, :mrope])
    if has_linear
        ssm_group = Int(req("ssm.group_count"))
        ssm_state = Int(req("ssm.state_size"))
        ssm_dt = Int(req("ssm.time_step_rank"))
        ssm_inner = Int(req("ssm.inner_size"))
        conv_k = Int(req("ssm.conv_kernel"))
        value_head_dim = ssm_state
        ssm_inner == ssm_dt * value_head_dim || error(
            "spec_from_gguf_kv: ssm.inner_size $ssm_inner ≠ time_step_rank $ssm_dt × state $ssm_state",
        )
        mixer = LinearMixerSpec(;
            layer_types,
            num_key_heads=ssm_group,
            key_head_dim=ssm_state,
            num_value_heads=ssm_dt,
            value_head_dim,
            conv_kernel_dim=conv_k,
            v_head_tiled=true,
        )
        push!(feats, :linear_attention)
    end
    theta = Float64(p("rope.freq_base", 10000.0))
    rotary_dim = Int(p("rope.dimension_count", 0))
    section = Int[Int(x) for x in p("rope.dimension_sections", Int[])]
    isempty(section) || (section = filter(>(0), section))
    tied = tensor_names !== nothing && !("output.weight" in tensor_names)
    # GGUF already bakes RMSNorm +1 except ssm_norm; do not set :rms_unit_offset.
    return ArchitectureSpec(;
        family,
        hidden_size=hidden,
        num_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        vocab_size=vocab,
        intermediate_size=intermediate,
        head_dim=head_dim > 0 ? head_dim : nothing,
        rope=RoPEPolicy(; theta, rotary_dim, interleaved=false, mrope_section=section),
        tie_word_embeddings=tied,
        features=feats,
        mixer,
        rms_norm_eps=Float64(p("attention.layer_norm_rms_epsilon", 1e-6)),
        moe,
    )
end

"""
`qwen4exp` (Flash-Next) GGUF spec. The spec records the shape and the
features (hyper-connection streams, per-layer embeddings) so the import report
can describe the file; the forward is `qwen4exp_forward!`, not the generic
block runner. MTP layers are excluded from `num_layers`.
"""
function _spec_from_gguf_qwen4exp(kv::AbstractDict, tensor_names)
    cfg = qwen4exp_config(kv)
    cfg.vocab > 0 || throw(_missing_metadata("tokenizer.ggml.tokens"))
    p(key) = kv["qwen4exp.$key"]
    layer_types = [a ? :full_attention : :linear_attention for a in cfg.attn_layer]
    mixer = LinearMixerSpec(;
        layer_types,
        num_key_heads=cfg.ssm_nk,
        key_head_dim=cfg.ssm_dk,
        num_value_heads=cfg.ssm_nv,
        value_head_dim=cfg.ssm_dv,
        conv_kernel_dim=cfg.conv_kernel,
        v_head_tiled=true,
    )
    expert_ff = Int(p("expert_feed_forward_length"))
    moe = MoeSpec(;
        n_experts=cfg.n_exp,
        n_expert_used=cfg.n_used,
        expert_ff,
        shared_ff=Int(p("expert_shared_feed_forward_length")),
    )
    section = filter(>(0), Int[Int(x) for x in p("rope.dimension_sections")])
    return ArchitectureSpec(;
        family=:qwen4exp,
        hidden_size=cfg.n_embd,
        num_layers=cfg.n_layer,
        n_heads=cfg.n_head,
        n_kv_heads=cfg.n_head_kv,
        vocab_size=cfg.vocab,
        intermediate_size=expert_ff,
        head_dim=cfg.head_dim,
        rope=RoPEPolicy(;
            theta=cfg.rope_base, rotary_dim=cfg.n_rot, interleaved=false, mrope_section=section),
        tie_word_embeddings=tensor_names !== nothing && !("output.weight" in tensor_names),
        features=Set{Symbol}([:qk_norm, :attn_output_gate, :mrope, :linear_attention,
            :hyper_connections, :ple]),
        mixer,
        rms_norm_eps=cfg.eps,
        moe,
    )
end

"""
`llama` GGUF spec. Tied embeddings are read from the tensor list, not from
metadata: converters drop `output.weight` when the head is tied. Without
`tensor_names` the head is assumed present.

llama.cpp's converter permutes `attn_q` and `attn_k` rows into adjacent-pair
order for ggml's NORMAL rope. The weights are kept as stored and the rope is
declared `interleaved`, which gives the same attention scores as HF's
half-split rope on the unpermuted weights. Rope scaling beyond `linear`, and
the `rope_freqs.weight` tensor that carries llama3 scaling, are refused rather
than dropped.
"""
function _spec_from_gguf_llama(kv::AbstractDict, tensor_names)
    p(key, default=nothing) = get(kv, "llama.$key", default)
    req(key) =
        (v=p(key); v === nothing ? throw(_missing_metadata("llama.$key")) : v)
    hidden = Int(req("embedding_length"))
    n_heads = Int(req("attention.head_count"))
    head_dim = Int(p("attention.key_length", 0))
    toks = get(kv, "tokenizer.ggml.tokens", nothing)
    vocab =
        toks isa Integer ? Int(toks) :
        toks === nothing ? Int(p("vocab_size", 0)) : length(toks)
    vocab > 0 || throw(_missing_metadata("tokenizer.ggml.tokens"))
    scaling = String(p("rope.scaling.type", "none"))
    (kind, factor) = if scaling in ("none", "")
        (:none, 1.0)
    elseif scaling == "linear"
        (:linear, Float64(req("rope.scaling.factor")))
    else
        throw(LoweringNotImplemented(:rope_scaling, :llama))
    end
    tensor_names !== nothing &&
        "rope_freqs.weight" in tensor_names &&
        error(
            "spec_from_gguf_kv: llama rope_freqs.weight present (llama3 scaling baked into per-dim factors); not supported",
        )
    tied = tensor_names !== nothing && !("output.weight" in tensor_names)
    return ArchitectureSpec(;
        family=:llama,
        hidden_size=hidden,
        num_layers=Int(req("block_count")),
        n_heads,
        n_kv_heads=Int(p("attention.head_count_kv", n_heads)),
        vocab_size=vocab,
        intermediate_size=Int(req("feed_forward_length")),
        head_dim=head_dim > 0 ? head_dim : nothing,
        rope=RoPEPolicy(;
            theta=Float64(p("rope.freq_base", 10000.0)),
            kind,
            factor,
            rotary_dim=Int(p("rope.dimension_count", 0)),
            interleaved=true,
        ),
        tie_word_embeddings=tied,
        rms_norm_eps=Float64(p("attention.layer_norm_rms_epsilon", 1e-6)),
    )
end

"""
`nanbeige` GGUF spec (Nanbeige4.2-3B / Nanbeige4.3-3B looped transformer).
Runs `block_count` physical Llama-style RMSNorm + SwiGLU + GQA layers
sequentially `num_loops` times with independent per-pass KV cache slots
(`num_layers = block_count * num_loops`), Llama-permuted NORMAL RoPE (`interleaved=true`),
and optional intermediate loop normalization (`!skip_loop_final_norm`).
"""
function _spec_from_gguf_nanbeige(kv::AbstractDict, tensor_names)
    p(key, default=nothing) = get(kv, "nanbeige.$key", default)
    req(key) =
        (v=p(key); v === nothing ? throw(_missing_metadata("nanbeige.$key")) : v)
    hidden = Int(req("embedding_length"))
    n_heads = Int(req("attention.head_count"))
    head_dim = Int(p("attention.key_length", p("attention.head_dim", 0)))
    block_count = Int(req("block_count"))
    n_loops = Int(p("num_loops", 1))
    n_loops >= 1 || error("spec_from_gguf_kv: nanbeige.num_loops must be >= 1 (got $n_loops)")
    skip_norm = Bool(p("skip_loop_final_norm", false))
    toks = get(kv, "tokenizer.ggml.tokens", nothing)
    vocab =
        toks isa Integer ? Int(toks) :
        toks === nothing ? Int(p("vocab_size", 0)) : length(toks)
    vocab > 0 || throw(_missing_metadata("tokenizer.ggml.tokens"))
    scaling = String(p("rope.scaling.type", "none"))
    (kind, factor) = if scaling in ("none", "")
        (:none, 1.0)
    elseif scaling == "linear"
        (:linear, Float64(req("rope.scaling.factor")))
    else
        throw(LoweringNotImplemented(:rope_scaling, :nanbeige))
    end
    rdim_raw = Int(p("rope.dimension_count", 0))
    eff_hd = head_dim > 0 ? head_dim : div(hidden, n_heads)
    rdim = rdim_raw == eff_hd ? 0 : rdim_raw
    tied = tensor_names !== nothing && !("output.weight" in tensor_names)
    return ArchitectureSpec(;
        family=:nanbeige,
        hidden_size=hidden,
        num_layers=block_count * n_loops,
        n_heads,
        n_kv_heads=Int(p("attention.head_count_kv", n_heads)),
        vocab_size=vocab,
        intermediate_size=Int(req("feed_forward_length")),
        head_dim=head_dim > 0 ? head_dim : nothing,
        rope=RoPEPolicy(;
            theta=Float64(p("rope.freq_base", 10000.0)),
            kind,
            factor,
            rotary_dim=rdim,
            interleaved=true,
        ),
        tie_word_embeddings=tied,
        rms_norm_eps=Float64(p("attention.layer_norm_rms_epsilon", 1e-5)),
        num_loops=n_loops,
        skip_loop_final_norm=skip_norm,
    )
end

"""
`spark2_5` GGUF spec (Spark-X2.6). Dense GQA attention with a fused Q|K|V
tensor, one sigmoid output gate per head, and a GELU-gated FFN. Layers follow
`attention.sliding_window_pattern` (true = windowed). Windowed layers rotate
the whole head at `rope.freq_base_swa`; full layers rotate the first
`rope.dimension_count` dims at `rope.freq_base`. Both use the half-split (NEOX)
layout, and llama.cpp does not permute Q/K for it.
"""
function _spec_from_gguf_spark(kv::AbstractDict, tensor_names)
    p(key, default=nothing) = get(kv, "spark2_5.$key", default)
    req(key) =
        (v=p(key); v === nothing ? throw(_missing_metadata("spark2_5.$key")) : v)
    n_layers = Int(req("block_count"))
    n_heads = Int(req("attention.head_count"))
    head_dim = Int(req("attention.key_length"))
    Int(p("attention.value_length", head_dim)) == head_dim ||
        error("spec_from_gguf_kv: spark2_5 key_length != value_length is not supported")
    toks = get(kv, "tokenizer.ggml.tokens", nothing)
    vocab =
        toks isa Integer ? Int(toks) :
        toks === nothing ? Int(p("vocab_size", 0)) : length(toks)
    vocab > 0 || throw(_missing_metadata("tokenizer.ggml.tokens"))
    pattern = collect(Bool, req("attention.sliding_window_pattern"))
    length(pattern) == n_layers || error(
        "spec_from_gguf_kv: spark2_5 sliding_window_pattern has $(length(pattern)) entries for $n_layers layers",
    )
    rot(key) = (r=Int(p(key, head_dim)); r == head_dim ? 0 : r)
    tied = tensor_names !== nothing && !("output.weight" in tensor_names)
    return ArchitectureSpec(;
        family=:spark2_5,
        hidden_size=Int(req("embedding_length")),
        num_layers=n_layers,
        n_heads,
        n_kv_heads=Int(p("attention.head_count_kv", n_heads)),
        vocab_size=vocab,
        intermediate_size=Int(req("feed_forward_length")),
        head_dim,
        activation_kind=:geglu,
        rope=RoPEPolicy(;
            theta=Float64(req("rope.freq_base")),
            rotary_dim=rot("rope.dimension_count"),
            interleaved=false,
        ),
        rope_swa=RoPEPolicy(;
            theta=Float64(req("rope.freq_base_swa")),
            rotary_dim=rot("rope.dimension_count_swa"),
            interleaved=false,
        ),
        sliding_window=Int(req("attention.sliding_window")),
        swa_layers=pattern,
        tie_word_embeddings=tied,
        features=Set([:fused_qkv, :attn_head_gate]),
        rms_norm_eps=Float64(p("attention.layer_norm_rms_epsilon", 1e-6)),
    )
end

function gguf_architecture_spec(path::AbstractString)
    hdr = gguf_header(path)
    return spec_from_gguf_kv(hdr.kv; tensor_names=Set(t.name for t in hdr.tensors))
end

function _dequant_f32(data::Vector{UInt8}, offset0::Int, ggml_type::Int32, n_elem::Int)
    traits = _ggml_traits(ggml_type)
    blck = Int(traits.blck_size)
    rem(n_elem, blck) == 0 || error("gguf_import: $n_elem values is not a whole number of $blck-value blocks")
    # Every caller passes header-checked offsets; this is the backstop for the
    # ones that compute their own.
    nbytes = div(n_elem, blck) * traits.type_size
    0 <= offset0 && offset0 + nbytes <= length(data) || throw(
        gesso_error(
            ERR_RUNTIME,
            "gguf_import: tensor read of $nbytes bytes at $offset0 runs past the $(length(data))-byte file. The file is truncated or corrupt; download it again.";
            reason=:malformed_gguf,
        ),
    )
    return _ggml_dequant!(Vector{Float32}(undef, n_elem), data, offset0, ggml_type, n_elem)
end

function _gguf_array(hdr, info::GgufTensorInfo)
    n_elem = prod(info.dims)
    if info.ggml_type == 0
        _check_extent(hdr.path, hdr, info, 4 * n_elem)
    else
        traits = _ggml_traits(info.ggml_type; tensor=info.name)
        rem(n_elem, Int(traits.blck_size)) == 0 || error(
            "gguf_import: $(info.name) n_elem $n_elem not divisible by blck_size $(traits.blck_size)",
        )
        _check_extent(hdr.path, hdr, info, div(n_elem, Int(traits.blck_size)) * traits.type_size)
    end
    off = Int(hdr.data_start) + Int(info.offset)
    raw = _dequant_f32(hdr.data, off, info.ggml_type, n_elem)
    nd = length(info.dims)
    nd == 1 && return raw
    A = reshape(raw, info.dims...)
    return permutedims(A, nd:-1:1)
end

function _is_expert_tensor(name::AbstractString)
    endswith(name, ".scale") && return false
    return occursin("ffn_gate_exps", name) ||
           occursin("ffn_up_exps", name) ||
           occursin("ffn_down_exps", name) ||
           occursin("ffn_gate_up_exps", name)
end

function _expert_slice(hdr, info::GgufTensorInfo)
    length(info.dims) == 3 || error("gguf_import: expert tensor $(info.name) is not 3D")
    ne0, ne1, n_exp = info.dims
    traits = _ggml_traits(info.ggml_type; tensor=info.name)
    n_elem = ne0 * ne1
    nbytes = if info.ggml_type == 0
        n_elem * 4
    else
        rem(n_elem, Int(traits.blck_size)) == 0 || error(
            "gguf_import: $(info.name) n_elem $n_elem not divisible by blck_size $(traits.blck_size)",
        )
        div(n_elem, Int(traits.blck_size)) * traits.type_size
    end
    _check_extent(hdr.path, hdr, info, nbytes * n_exp)
    return GgufQuantSlice(
        hdr.data,
        Int(hdr.data_start) + Int(info.offset),
        info.ggml_type,
        n_exp,
        ne0,
        ne1,
        nbytes,
        traits.blck_size,
    )
end

function _expert_cache_cap()
    return max(0, env_tune(:expert_cache, 0))
end

function _gguf_dequant_expert_into!(
    W::AbstractMatrix{Float32},
    raw::Vector{Float32},
    s::GgufQuantSlice,
    e::Int,
)
    n_elem = s.ne0 * s.ne1
    length(raw) >= n_elem || error("gguf_dequant_expert!: raw too small")
    size(W) == (s.ne1, s.ne0) ||
        error("gguf_dequant_expert!: W $(size(W)) ≠ ($(s.ne1), $(s.ne0))")
    off = s.offset0 + (e - 1) * s.bytes_per_expert
    _ggml_dequant!(raw, s.data, off, s.ggml_type, n_elem)
    A = reshape(view(raw, 1:n_elem), s.ne0, s.ne1)
    @inbounds for j in 1:s.ne1, i in 1:s.ne0
        W[j, i] = A[i, j]
    end
    return W
end

function _gguf_dequant_expert_uncached(s::GgufQuantSlice, e::Int)
    W = Matrix{Float32}(undef, s.ne1, s.ne0)
    raw = Vector{Float32}(undef, s.ne0 * s.ne1)
    return _gguf_dequant_expert_into!(W, raw, s, e)
end

function gguf_dequant_expert(s::GgufQuantSlice, e::Int)
    1 <= e <= s.n_exp || error("gguf_dequant_expert: expert $e out of 1:$(s.n_exp)")
    cap = _expert_cache_cap()
    cap == 0 && return _gguf_dequant_expert_uncached(s, e)
    cached = get(s.cache, e, nothing)
    cached !== nothing && return cached
    while length(s.cache) >= cap
        old = popfirst!(s.cache_order)
        delete!(s.cache, old)
    end
    W = _gguf_dequant_expert_uncached(s, e)
    s.cache[e] = W
    push!(s.cache_order, e)
    return W
end

function _maybe_T(A, ::Type{T}) where {T}
    return eltype(A) === T ? A : T.(A)
end

function _required_gguf_names(pmap::FamilyParamMap, spec::ArchitectureSpec)
    names = String[pmap.embedding_external]
    pmap.final_norm_external !== nothing && push!(names, pmap.final_norm_external)
    pmap.lm_head_external !== nothing && push!(names, pmap.lm_head_external)
    pmap.rope_freqs_external !== nothing && push!(names, pmap.rope_freqs_external)
    n_phys = physical_layers(spec)
    for i in 0:(n_phys-1)
        refs = _layer_param_refs(pmap, spec, i)
        for ref in refs
            push!(names, external_name(pmap, ref, i))
        end
    end
    return unique(names)
end

"""
llama.cpp `_LinearAttentionVReorderBase` stores V heads in tiled order
(`[G0_v0, G1_v0, …]`) so ggml can broadcast. HuggingFace safetensors group
them (`[G0_v0..v{r-1}, G1_…]`). `_v_head_perm(nk, r, hd)` maps tiled →
grouped. The inverse is `_v_head_perm(r, nk, hd)` — an involution only
when `nk == r`. Gesso GDN on GGUF uses tiled pairing instead, so this
gather stays behind `GESSO_TUNE=gguf_unreorder_v=1`.
"""
function _v_head_perm(nk::Int, r::Int, hd::Int)
    n = nk * r * hd
    p = Vector{Int}(undef, n)
    for j in 0:(n-1)
        v = div(j, nk * hd)
        k = rem(div(j, hd), nk)
        d = rem(j, hd)
        i = k * (r * hd) + v * hd + d
        p[j+1] = i + 1
    end
    return p
end

function _gather_axis(A::AbstractArray, dim::Int, p::Vector{Int})
    if dim == 1
        ndims(A) == 1 && return A[p]
        rest = ntuple(_ -> Colon(), ndims(A) - 1)
        return A[p, rest...]
    elseif dim == 2
        rest = ntuple(_ -> Colon(), ndims(A) - 2)
        return A[:, p, rest...]
    end
    error("gguf_import: V-head unreorder dim $dim")
end

function _gguf_unreorder_linear(A, name::AbstractString, spec::ArchitectureSpec)
    mx = spec.mixer
    mx isa LinearMixerSpec || return A
    nk, nv = mx.num_key_heads, mx.num_value_heads
    nk == nv && return A
    r = div(nv, nk)
    r * nk == nv || return A
    dk, dv = mx.key_head_dim, mx.value_head_dim
    qk = 2 * nk * dk
    if endswith(name, ".attn_qkv.weight")
        size(A, 1) == qk + nv * dv || error("gguf_import: attn_qkv rows $(size(A,1))")
        p = _v_head_perm(nk, r, dv)
        v = _gather_axis(A[(qk+1):end, :], 1, p)
        return vcat(A[1:qk, :], v)
    elseif endswith(name, ".attn_gate.weight")
        return _gather_axis(A, 1, _v_head_perm(nk, r, dv))
    elseif endswith(name, ".ssm_alpha.weight") || endswith(name, ".ssm_beta.weight")
        return _gather_axis(A, 1, _v_head_perm(nk, r, 1))
    elseif endswith(name, ".ssm_a") || endswith(name, ".ssm_dt.bias")
        return _gather_axis(A, 1, _v_head_perm(nk, r, 1))
    elseif endswith(name, ".ssm_conv1d.weight")
        size(A, 1) == qk + nv * dv || error("gguf_import: conv1d channels $(size(A,1))")
        p = _v_head_perm(nk, r, dv)
        v = _gather_axis(A[(qk+1):end, :, :], 1, p)
        return vcat(A[1:qk, :, :], v)
    elseif endswith(name, ".ssm_out.weight")
        return _gather_axis(A, 2, _v_head_perm(nk, r, dv))
    end
    return A
end

"""
Smallest 2-D tensor (in elements) that stays quantized. Below this, the
tensor is materialized as F32: norms and gates are 1-D or tiny, the bytes
saved are negligible, and router-like values feed top-k decisions where
rounding changes routing. The same 2^20 line is the GPU F16 threshold, so
the two residency decisions agree.
"""
const _QUANT_RESIDENT_MIN_ELEMS = 1 << 20

"""
A 2-D non-F32 tensor at or above `_QUANT_RESIDENT_MIN_ELEMS` stays as quant
bytes (`QuantMatrix`). `GESSO_TUNE=gguf_unreorder_v=1` is the opt-in tiled→grouped
V gather, which rewrites F32 arrays, so it keeps the all-F32 load.
"""
function _quant_resident(info::GgufTensorInfo)
    length(info.dims) == 2 || return false
    info.ggml_type == GGML_TYPE_F32 && return false
    prod(info.dims) >= _QUANT_RESIDENT_MIN_ELEMS || return false
    return !env_tune(:gguf_unreorder_v, false)
end

# Node-local weight copies. On a pinned pool that spans NUMA nodes (see
# Runtime/cpu_pool.jl lanes), a large resident QuantMatrix is copied into fresh
# anonymous memory by the lane that owns each row range, so the pages are
# first-touched on that lane's node. Its file range is then dropped from the
# page cache. Gated by Runtime.numa_weights_enabled and pin_threads_enabled.
const _NUMA_LOCALIZE_MIN_BYTES = 1 << 20
const _MADV_DONTNEED = Cint(4)          # Linux
const _POSIX_FADV_DONTNEED = Cint(4)    # Linux

function _numa_localize_enabled(nbytes::Integer)::Bool
    nbytes >= _NUMA_LOCALIZE_MIN_BYTES || return false
    R = parentmodule(@__MODULE__).Runtime
    topo = R.numa_topology()
    return R.numa_weights_enabled(topo) && R.pin_threads_enabled(topo)
end

# Copies rows 1:nrows of the matrix at 0-based byte offset `offset0` into a new
# buffer. Chunk c copies exactly the rows that _qgemv_chunk! gives chunk c for
# the same chunk count, so the copy and the GEMV agree on which lane owns a row.
function _numa_localize_rows(src::Vector{UInt8}, offset0::Int, nrows::Int, rb::Int)::Vector{UInt8}
    out = Vector{UInt8}(undef, nrows * rb)
    nc = _qgemv_nchunks(nrows)
    _pool_run_chunks!(nc) do c
        j0 = div((c - 1) * nrows, nc) + 1
        j1 = div(c * nrows, nc)
        j1 >= j0 || return nothing
        nb = (j1 - j0 + 1) * rb
        copyto!(out, (j0 - 1) * rb + 1, src, offset0 + (j0 - 1) * rb + 1, nb)
        return nothing
    end
    return out
end

# Drops a file range that is no longer read through the mapping: madvise
# DONTNEED on the whole pages inside the range, then posix_fadvise DONTNEED on
# the file. Both are advice. A later read of those bytes faults them back in
# from the file, so nothing is lost if the kernel ignores them.
function _release_file_range!(path::AbstractString, src::Vector{UInt8}, offset0::Int, nbytes::Int)::Bool
    Sys.islinux() || return false
    pg = UInt(ccall(:getpagesize, Cint, ()))
    addr = UInt(pointer(src, offset0 + 1))
    lo = cld(addr, pg) * pg
    hi = fld(addr + UInt(nbytes), pg) * pg
    if hi > lo
        ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(lo), Csize_t(hi - lo), _MADV_DONTNEED)
    end
    fd = ccall(:open, Cint, (Cstring, Cint), path, Cint(0))   # O_RDONLY
    fd < 0 && return false
    rc = ccall(
        :posix_fadvise,
        Cint,
        (Cint, Int64, Int64, Cint),
        fd,
        Int64(offset0),
        Int64(nbytes),
        _POSIX_FADV_DONTNEED,
    )
    ccall(:close, Cint, (Cint,), fd)
    return rc == 0
end

function _quant_matrix(hdr, info::GgufTensorInfo)
    ne0, nrows = info.dims
    traits = _ggml_traits(info.ggml_type; tensor=info.name)
    rem(ne0, Int(traits.blck_size)) == 0 || error(
        "gguf_import: $(info.name) ne0 $ne0 not divisible by blck_size $(traits.blck_size)",
    )
    rb = div(ne0, Int(traits.blck_size)) * traits.type_size
    nbytes = rb * nrows
    _check_extent(hdr.path, hdr, info, nbytes)
    offset0 = Int(hdr.data_start) + Int(info.offset)
    if _numa_localize_enabled(nbytes)
        local_bytes = _numa_localize_rows(hdr.data, offset0, nrows, rb)
        get(hdr, :mapped, true) && _release_file_range!(hdr.path, hdr.data, offset0, nbytes)
        return QuantMatrix(local_bytes, 0, info.ggml_type, ne0, nrows, rb, traits.blck_size)
    end
    return QuantMatrix(
        hdr.data,
        offset0,
        info.ggml_type,
        ne0,
        nrows,
        rb,
        traits.blck_size,
    )
end

function _materialize_gguf_tensor(
    hdr,
    info::GgufTensorInfo,
    spec::ArchitectureSpec,
    ::Type{T},
) where {T}
    if _is_expert_tensor(info.name)
        return _expert_slice(hdr, info)
    end
    _quant_resident(info) && return _quant_matrix(hdr, info)
    A = _gguf_array(hdr, info)
    if endswith(info.name, ".ssm_conv1d.weight") || info.name == "ssm_conv1d.weight"
        ndims(A) == 2 || error("gguf_import: conv1d $(info.name) not 2D")
        A = reshape(A, size(A, 1), 1, size(A, 2))
    elseif endswith(info.name, ".ssm_a") || info.name == "ssm_a"
        A = log.(-A)
    end
    # Unsloth qwen35moe GGUF is already llama.cpp tiled. Gesso GDN on this
    # path uses LinearMixerSpec.v_head_tiled, so leave weights as stored.
    # Opt in to a tiled→grouped gather with GESSO_TUNE=gguf_unreorder_v=1.
    if env_tune(:gguf_unreorder_v, false)
        A = _gguf_unreorder_linear(A, info.name, spec)
    end
    return _maybe_T(A, T)
end

_gguf_param_map(spec::ArchitectureSpec) =
    spec.family === :qwen4exp ?
    error("qwen4exp GGUFs do not load through the generic block runner; use load_qwen4exp") :
    spec.family === :deepseek41 ?
    error("deepseek41 GGUFs do not load through the generic block runner; use load_deepseek41") :
    spec.family === :llama || spec.family === :nanbeige ? gguf_param_map(LlamaAdapter(), spec) :
    spec.family === :spark2_5 ? _gguf_spark_param_map(spec) :
    spec.family in (:lfm2, :lfm2moe, :lfm3) ? _gguf_lfm_param_map(spec) :
    spec.family === :gemma4 ? _gguf_gemma4_param_map(spec) :
    spec.moe === nothing ? gguf_param_map(Qwen35Adapter(), spec) :
    gguf_param_map(Qwen35MoeAdapter(), spec)

"""
llama.cpp `spark2_5` tensor spellings. `attn_qkv` packs Q, K and V
contiguously (rows Q | K | V); `attn_gate` is the per-head output gate. The
head is tied, so there is no `output.weight`.
"""
function _gguf_spark_param_map(spec::ArchitectureSpec)
    qd = spec.n_heads * spec.head_dim
    kvd = spec.n_kv_heads * spec.head_dim
    refs = ParamRef[
        ParamRef(SemanticParamId(ROLE_NORM_PRE_ATTN, 0, :frozen), "attn_norm.weight"),
        ParamRef(SemanticParamId(ROLE_Q, 0, :projection), "attn_qkv.weight", 1:qd),
        ParamRef(
            SemanticParamId(ROLE_K, 0, :projection),
            "attn_qkv.weight",
            (qd+1):(qd+kvd),
        ),
        ParamRef(
            SemanticParamId(ROLE_V, 0, :projection),
            "attn_qkv.weight",
            (qd+kvd+1):(qd+2kvd),
        ),
        ParamRef(SemanticParamId(ROLE_ATTN_HEAD_GATE, 0, :projection), "attn_gate.weight"),
        ParamRef(SemanticParamId(ROLE_O, 0, :projection), "attn_output.weight"),
        ParamRef(SemanticParamId(ROLE_NORM_POST_ATTN, 0, :frozen), "ffn_norm.weight"),
        ParamRef(SemanticParamId(ROLE_GATE, 0, :projection), "ffn_gate.weight"),
        ParamRef(SemanticParamId(ROLE_UP, 0, :projection), "ffn_up.weight"),
        ParamRef(SemanticParamId(ROLE_DOWN, 0, :projection), "ffn_down.weight"),
    ]
    return FamilyParamMap(
        :spark2_5,
        "blk.",
        refs,
        "token_embd.weight",
        "output_norm.weight",
        spec.tie_word_embeddings ? nothing : "output.weight",
    )
end

"""
Record the MTP (nextn) blocks that `spec_from_gguf_kv` excludes from
`num_layers`. They are not loaded and not executed. The record is what a
later draft-source path needs: the layer index, the count, and every tensor
name in those blocks. `nothing` when the file has no MTP blocks.
"""
function _gguf_mtp_record(hdr, spec::ArchitectureSpec)
    arch = String(get(hdr.kv, "general.architecture", "qwen35moe"))
    nextn = Int(get(hdr.kv, "$arch.nextn_predict_layers", 0))
    nextn == 0 && return nothing
    first_blk = spec.num_layers
    prefixes = ["blk.$(first_blk + k)." for k in 0:(nextn-1)]
    names =
        sort!([t.name for t in hdr.tensors if any(p -> startswith(t.name, p), prefixes)])
    isempty(names) &&
        error("load_gguf: nextn_predict_layers=$nextn but no tensors under $(prefixes)")
    return (layer=first_blk, n_predict=nextn, tensor_names=names)
end

"""
    load_gguf(path; T=Float32) -> (model, tensors, spec)

Load a GGUF of any architecture `spec_from_gguf_kv` accepts (qwen35,
qwen35moe, llama, spark2_5, qwen4exp, deepseek41, lfm2, lfm2moe, lfm3, gemma4). Dense 2-D projection weights and
the embedding and output head stay as quant bytes (`QuantMatrix`), not F32.
Small and 1-D tensors materialize to `T` (Float32 by default; F64 cannot hold
these checkpoints). The file is read into memory when it fits (`_gguf_read_resident`), else
mmap'd. Routed experts stay byte views (`GgufQuantSlice`) and dequant one
selected expert at a time. `tensors.mtp` records the MTP blocks (not run).
"""
function load_gguf(path::AbstractString; T::Type=Float32, verbose::Bool=false)
    hdr, how = _gguf_read_resident(gguf_header(path))
    how === :read || _prefault_gguf_data!(hdr)
    spec = spec_from_gguf_kv(hdr.kv; tensor_names=Set(t.name for t in hdr.tensors))
    pmap = _gguf_param_map(spec)
    info_by = Dict{String, GgufTensorInfo}(info.name => info for info in hdr.tensors)
    required = _required_gguf_names(pmap, spec)
    by = Dict{String, Any}()
    nreq = length(required)
    for (i, name) in enumerate(required)
        haskey(info_by, name) || error("load_gguf: missing required tensor: $name")
        verbose && i % 50 == 0 && @info "load_gguf" i nreq name
        by[name] = _materialize_gguf_tensor(hdr, info_by[name], spec, T)
    end
    bound = if spec.num_loops > 1
        n_phys = physical_layers(spec)
        phys_spec = ArchitectureSpec(;
            family=spec.family,
            hidden_size=spec.hidden_size,
            num_layers=n_phys,
            n_heads=spec.n_heads,
            n_kv_heads=spec.n_kv_heads,
            head_dim=spec.head_dim,
            vocab_size=spec.vocab_size,
            intermediate_size=spec.intermediate_size,
            norm_kind=spec.norm_kind,
            activation_kind=spec.activation_kind,
            rope=spec.rope,
            tie_word_embeddings=spec.tie_word_embeddings,
            attention_bias=spec.attention_bias,
            mlp_bias=spec.mlp_bias,
            sliding_window=spec.sliding_window,
            features=spec.features,
            mixer=spec.mixer,
            rms_norm_eps=spec.rms_norm_eps,
            moe=spec.moe,
            swa_layers=isempty(spec.swa_layers) ? Bool[] : spec.swa_layers[1:n_phys],
            rope_swa=spec.rope_swa,
            head_dim_swa=spec.head_dim_swa,
            layer_kv_heads=isempty(spec.layer_kv_heads) ? Int[] : spec.layer_kv_heads[1:n_phys],
            embedding_scale=spec.embedding_scale,
            final_logit_softcap=spec.final_logit_softcap,
        )
        b_phys = materialize_architecture(phys_spec, pmap, by)
        phys_blocks = b_phys.blocks
        first_b = merge(phys_blocks[1], (loop_end_rms=false,))
        expanded = Vector{typeof(first_b)}(undef, spec.num_layers)
        for lp in 1:spec.num_loops
            inter_loop = (lp < spec.num_loops) && !spec.skip_loop_final_norm
            for k in 1:n_phys
                bi = (lp - 1) * n_phys + k
                expanded[bi] = merge(phys_blocks[k], (loop_end_rms=(inter_loop && k == n_phys),))
            end
        end
        (
            embedding=b_phys.embedding,
            blocks=expanded,
            lm_head=b_phys.lm_head,
            final_rms=b_phys.final_rms,
            rope=b_phys.rope,
            bindings=b_phys.bindings,
            spec=spec,
        )
    else
        materialize_architecture(spec, pmap, by)
    end
    model = spec_to_model(spec)
    tensors = (
        embedding=bound.embedding,
        blocks=bound.blocks,
        lm_head=bound.lm_head,
        final_rms=bound.final_rms,
        rope=bound.rope,
        bindings=bound.bindings,
        spec=spec,
        gguf_path=String(path),
        mtp=_gguf_mtp_record(hdr, spec),
    )
    return (model, tensors, spec)
end

"""
Softmax top-k SwiGLU over mmap'd GGUF experts. Dequants only the `n_used`
selected experts per token (cached within the call).
"""
function _cpu_moe_topk_swiglu_gguf!(
    y::AbstractMatrix,
    x::AbstractMatrix,
    router::AbstractMatrix,
    gate_s,
    up_s,
    down_s,
    n_used::Int,
)
    seq, h = size(x)
    n_exp = size(router, 1)
    ff = gate_s.ne1
    0 < n_used <= n_exp ||
        error("_cpu_moe_topk_swiglu_gguf!: n_used $n_used out of 1..$n_exp")
    size(y) == (seq, h) ||
        error("_cpu_moe_topk_swiglu_gguf!: y shape $(size(y)) ≠ ($seq, $h)")
    size(router) == (n_exp, h) ||
        error("_cpu_moe_topk_swiglu_gguf!: router $(size(router)) ≠ ($n_exp, $h)")
    size(gate_s) == (n_exp, ff, h) ||
        error("_cpu_moe_topk_swiglu_gguf!: gate $(size(gate_s)) ≠ ($n_exp, $ff, $h)")
    size(up_s) == (n_exp, ff, h) ||
        error("_cpu_moe_topk_swiglu_gguf!: up $(size(up_s)) ≠ ($n_exp, $ff, $h)")
    size(down_s) == (n_exp, h, ff) ||
        error("_cpu_moe_topk_swiglu_gguf!: down $(size(down_s)) ≠ ($n_exp, $h, $ff)")
    T = eltype(y)
    fill!(y, zero(T))
    logits = Vector{T}(undef, n_exp)
    order = Vector{Int}(undef, n_exp)
    # K-quant slabs take the batched Q8_K kernels the CUDA host route uses (x
    # quantized once per token, every selected expert in one pool dispatch).
    # They make the same _dot_q8k calls and sum in k order, so the result is
    # bit-identical to the per-expert loop below. On the GSQ 35B the loop
    # below was about half of CPU decode, and Lava's host experts run here too.
    # Prefill also groups tokens by expert for slabs only the grouped prefill
    # takes (a 32-value block down such as Flash-Next's Q2_0, or ff not a
    # multiple of 256). Types the pieces path dots against float x take float
    # columns there too (IQ2_XS and IQ4_NL have a kernel; the rest are refused),
    # and every other activation is quantized the same way per call, so both make
    # the same dots; grouping streams each expert's rows once per batch instead of
    # once per token that picked it.
    if T === Float32 &&
       gate_s isa GgufQuantSlice &&
       up_s isa GgufQuantSlice &&
       down_s isa GgufQuantSlice &&
       (_moe_host_batchable(gate_s, up_s, down_s, h, ff) ||
        (seq > 1 && _moe_host_prefill_ok(gate_s, up_s, down_s, h, ff)))
        return _cpu_moe_topk_swiglu_batched!(
            y,
            x,
            router,
            gate_s,
            up_s,
            down_s,
            n_used,
            logits,
            order,
        )
    end
    return _cpu_moe_gguf_pieces!(y, x, router, gate_s, up_s, down_s, n_used, h, ff)
end

# Fallback for slabs the batched route does not take: decode (one token) on a
# slab only the grouped prefill takes (a 32- or 64-value block down such as
# Q2_0, or ff not a multiple of 256), and any slab neither route takes. Tokens
# go in blocks; each
# block is routed, then gate/up and down are split into (token, expert slot,
# row range) pieces handed out by the pool. Every output element comes from
# one kernel call over its own rows with the single-call summation order, and
# each token adds its expert slots in k order, so y matches the per-expert
# loop bit for bit for any thread count. Decode (one token, n_used experts)
# was bound by n_used whole-expert tasks on nthreads workers; splitting rows
# keeps every worker busy.
const _MOE_TOKEN_BLOCK = 16

# Router logits rows e0:e1 for tokens t0 .. t0+nt-1 into logits[:, 1:nt]. Every
# logit sums over i in order with the ops of `_cpu_router_logits!`.
function _moe_router_rows!(logits::AbstractMatrix{T}, x, t0::Int, nt::Int, router, e0::Int, e1::Int) where {T}
    h = size(router, 2)
    @inbounds for j in 1:nt, e in e0:e1
        logits[e, j] = zero(T)
    end
    @inbounds for i in 1:h, j in 1:nt
        xi = T(x[t0 + j - 1, i])
        @simd for e in e0:e1
            logits[e, j] += xi * router[e, i]
        end
    end
    return nothing
end

_moe_piece_rows(r::Int, rows::Int, nc::Int) = (div(r * rows, nc) + 1, div((r + 1) * rows, nc))

function _moe_row_chunks(npieces::Int, rows::Int)
    nth = Threads.nthreads()
    nth == 1 && return 1
    return clamp(cld(4 * nth, npieces), 1, max(1, div(rows, 32)))
end

function _moe_run_pieces!(f, n::Int)
    if Threads.nthreads() == 1 || n == 1
        for p in 1:n
            f(p)
        end
        return nothing
    end
    return _run_row_chunks!(f, n, 0)
end

function _cpu_moe_gguf_pieces!(y, x, router, gate_s, up_s, down_s, n_used::Int, h::Int, ff::Int)
    T = eltype(y)
    seq = size(x, 1)
    n_exp = size(router, 1)
    tb = min(seq, _MOE_TOKEN_BLOCK)
    nslot = tb * n_used
    sel = Matrix{Int}(undef, n_used, tb)
    wts = Matrix{Float32}(undef, n_used, tb)
    live = Vector{Bool}(undef, tb)
    xf = Matrix{Float32}(undef, h, tb)
    logits = Matrix{T}(undef, n_exp, tb)
    order = Matrix{Int}(undef, n_exp, tb)
    G = Matrix{Float32}(undef, ff, nslot)
    U = Matrix{Float32}(undef, ff, nslot)
    A = Matrix{Float32}(undef, ff, nslot)
    Y = Matrix{Float32}(undef, h, nslot)
    gt, ut, dt = gate_s.ggml_type, up_s.ggml_type, down_s.ggml_type
    grb, urb, drb = _qrow_bytes(gt, h), _qrow_bytes(ut, h), _qrow_bytes(dt, ff)
    # Router logits split by expert rows over the whole token block: one pass
    # over the router serves every token, and decode (one token) no longer
    # streams it on a single thread. Each logit still sums over i in order with
    # the ops of `_cpu_router_logits!`, so the routing is bit-identical.
    rcr = Threads.nthreads() == 1 ? 1 : clamp(2 * Threads.nthreads(), 1, max(1, div(n_exp, 16)))
    for t0 in 1:tb:seq
        nt = min(tb, seq - t0 + 1)
        _moe_run_pieces!(rcr) do r
            e0, e1 = _moe_piece_rows(r - 1, n_exp, rcr)
            _moe_router_rows!(logits, x, t0, nt, router, e0, e1)
        end
        _moe_run_pieces!(nt) do i
            t = t0 + i - 1
            lg = view(logits, :, i)
            od = view(order, :, i)
            m = maximum(lg)
            s = zero(T)
            for e in 1:n_exp
                v = exp(lg[e] - m)
                lg[e] = v
                s += v
            end
            invs = one(T) / s
            for e in 1:n_exp
                lg[e] *= invs
                od[e] = e
            end
            sort!(od; by=e -> (-lg[e], e))
            wsum = zero(T)
            for k in 1:n_used
                wsum += lg[od[k]]
            end
            live[i] = wsum > 0
            invw = one(T) / wsum
            @inbounds for k in 1:n_used
                sel[k, i] = od[k]
                wts[k, i] = Float32(lg[od[k]] * invw)
            end
            @inbounds for j in 1:h
                xf[j, i] = Float32(x[t, j])
            end
        end
        np = nt * n_used
        rca = _moe_row_chunks(np, ff)
        _moe_run_pieces!(np * rca) do p
            sl, r = divrem(p - 1, rca)
            i, k = divrem(sl, n_used)
            i += 1
            k += 1
            sl += 1
            live[i] || return nothing
            e = sel[k, i]
            j0, j1 = _moe_piece_rows(r, ff, rca)
            j0 <= j1 || return nothing
            nr = j1 - j0 + 1
            xs = view(xf, :, i)
            gq = _quant_expert_bytes(gate_s, e)
            uq = _quant_expert_bytes(up_s, e)
            _qgemv_bytes!(view(G, j0:j1, sl), xs, view(gq, ((j0-1)*grb+1):(j1*grb)), gt, h, nr, 1.0f0, 0.0f0)
            _qgemv_bytes!(view(U, j0:j1, sl), xs, view(uq, ((j0-1)*urb+1):(j1*urb)), ut, h, nr, 1.0f0, 0.0f0)
            @inbounds for j in j0:j1
                A[j, sl] = _cpu_silu(G[j, sl]) * U[j, sl]
            end
            return nothing
        end
        rcb = _moe_row_chunks(np, h)
        _moe_run_pieces!(np * rcb) do p
            sl, r = divrem(p - 1, rcb)
            i, k = divrem(sl, n_used)
            i += 1
            k += 1
            sl += 1
            live[i] || return nothing
            e = sel[k, i]
            j0, j1 = _moe_piece_rows(r, h, rcb)
            j0 <= j1 || return nothing
            dq = _quant_expert_bytes(down_s, e)
            _qgemv_bytes!(
                view(Y, j0:j1, sl),
                view(A, :, sl),
                view(dq, ((j0-1)*drb+1):(j1*drb)),
                dt,
                ff,
                j1 - j0 + 1,
                wts[k, i],
                0.0f0,
            )
            return nothing
        end
        @inbounds for i in 1:nt
            live[i] || continue
            t = t0 + i - 1
            for k in 1:n_used
                sl = (i - 1) * n_used + k
                for j in 1:h
                    y[t, j] += Y[j, sl]
                end
            end
        end
    end
    return y
end

# One token's top-k routing: softmax over the router logits, then the top
# n_used experts renormalised. Shared by the batched host route and the device
# hot-expert route, so both select the same experts with the same weights.
# Returns false when the token routes nothing (weights sum to zero).
function _moe_route_token!(experts, wts, t::Int, x, router, logits, order, n_used::Int)
    m = _router_logits_dec!(logits, x, t, router)
    return _moe_route_logits!(experts, wts, t, logits, m, order, n_used)
end

# Decode router logits on the CPU pool. The serial `_cpu_router_logits!` reads
# the router from DRAM on one core: on the Ornith 35B (F32 256 x 2048, 40
# layers) that was 181 us per layer on Rome, and it ran long enough for the pool
# workers to park before the expert driver. Splitting the experts across chunks
# in the stored layout reads 64-256 B out of every 1 KB column, which is slower
# than serial, so the router is repacked once into panels
# P[j, i, p] = router[(p - 1) * w + j, i] and chunk p reads one contiguous
# w x h panel. Each logit is the same products summed over i in order, so the
# logits are bit-identical to `_cpu_router_logits!`. The panels are cached per
# router array (weights are not mutated after load).
const _ROUTER_PANEL_W = 32
const _ROUTER_PANEL_MIN_BYTES = 1 << 19

struct _RouterPanels
    P::Array{Float32,3}
    n_exp::Int
end

# Keyed by identity (a WeakKeyDict would hash and compare the 2 MB router by
# content on every lookup). The router is held weakly; entries whose router was
# collected are dropped whenever a new router is packed.
const _ROUTER_PANELS = Tuple{WeakRef,_RouterPanels}[]
const _ROUTER_PANELS_LOCK = ReentrantLock()

function _pack_router_panels(router::AbstractMatrix{Float32})
    n_exp, h = size(router)
    w = _ROUTER_PANEL_W
    np = cld(n_exp, w)
    P = zeros(Float32, w, h, np)
    @inbounds for p in 1:np, i in 1:h
        e0 = (p - 1) * w
        for j in 1:min(w, n_exp - e0)
            P[j, i, p] = router[e0 + j, i]
        end
    end
    return _RouterPanels(P, n_exp)
end

function _router_panels(router::AbstractMatrix{Float32})
    lock(_ROUTER_PANELS_LOCK) do
        for (wr, rp) in _ROUTER_PANELS
            wr.value === router && return rp
        end
        filter!(e -> e[1].value !== nothing, _ROUTER_PANELS)
        rp = _pack_router_panels(router)
        push!(_ROUTER_PANELS, (WeakRef(router), rp))
        return rp
    end
end

# Chunk p accumulates its w logits in its own column of A (stride w + 16 floats,
# so no cache line is shared between chunks) and writes them to L once.
struct _RouterPanelChunk{X}
    L::Vector{Float32}
    A::Matrix{Float32}
    P::Array{Float32,3}
    x::X
    t::Int
    n_exp::Int
end

function (c::_RouterPanelChunk)(p::Int)
    w, h, _ = size(c.P)
    P = c.P
    x = c.x
    A = c.A
    t = c.t
    e0 = (p - 1) * w
    nv = min(w, c.n_exp - e0)
    @inbounds for j in 1:nv
        A[j, p] = 0.0f0
    end
    @inbounds for i in 1:h
        xi = Float32(x[t, i])
        @simd for j in 1:nv
            A[j, p] += xi * P[j, i, p]
        end
    end
    @inbounds for j in 1:nv
        c.L[e0 + j] = A[j, p]
    end
    return nothing
end

function _router_logits_dec!(logits, x, t::Int, router)
    (logits isa Vector{Float32} &&
     router isa Matrix{Float32} &&
     Threads.nthreads() > 1 &&
     sizeof(router) >= _ROUTER_PANEL_MIN_BYTES) || return _cpu_router_logits!(logits, x, t, router)
    rp = _router_panels(router)
    w, _, np = size(rp.P)
    A = Matrix{Float32}(undef, w + 16, np)
    _run_row_chunks!(_RouterPanelChunk(logits, A, rp.P, x, t, rp.n_exp), np, length(rp.P))
    return maximum(logits)
end

# The routing above, from logits already computed for token t (m is their max).
function _moe_route_logits!(experts, wts, t::Int, logits, m, order, n_used::Int)
    n_exp = length(logits)
    s = 0.0f0
    for e in 1:n_exp
        v = exp(logits[e] - m)
        logits[e] = v
        s += v
    end
    invs = 1.0f0 / s
    for e in 1:n_exp
        logits[e] *= invs
        order[e] = e
    end
    # (-logit, e) under isless is a total order, so the first n_used entries
    # match a full sort exactly; only those are read below.
    partialsort!(order, 1:n_used; by=e -> (-logits[e], e))
    wsum = 0.0f0
    for k in 1:n_used
        wsum += logits[order[k]]
    end
    wsum > 0 || return false
    invw = 1.0f0 / wsum
    for k in 1:n_used
        experts[k, t] = order[k]
        wts[k, t] = logits[order[k]] * invw
    end
    return true
end

# Prefill routing on the CPU pool. The serial token loop held the pool idle for
# most of an Ornith 35B prefill (62% of main-thread samples). Each chunk routes
# its tokens in blocks of `_MOE_ROUTE_BLOCK`, so one pass over the router (2 MB
# on the 35B) serves the whole block. Every logit still sums over i in order
# with the same ops as `_cpu_router_logits!`, so the routing is bit-identical.
const _MOE_ROUTE_BLOCK = 8

function _moe_route_tokens!(experts, wts, live, x, router, n_used::Int, ::Type{T}) where {T}
    seq = size(x, 1)
    n_exp, h = size(router)
    nc = min(Threads.nthreads(), cld(seq, _MOE_ROUTE_BLOCK))
    _run_row_chunks!(nc, seq * n_exp * h) do c
        t0 = div((c - 1) * seq, nc) + 1
        t1 = div(c * seq, nc)
        L = Matrix{T}(undef, n_exp, _MOE_ROUTE_BLOCK)
        order = Vector{Int}(undef, n_exp)
        for b0 in t0:_MOE_ROUTE_BLOCK:t1
            nb = min(_MOE_ROUTE_BLOCK, t1 - b0 + 1)
            fill!(L, zero(T))
            @inbounds for i in 1:h, j in 1:nb
                xi = T(x[b0 + j - 1, i])
                @simd for e in 1:n_exp
                    L[e, j] += xi * router[e, i]
                end
            end
            for j in 1:nb
                lj = view(L, :, j)
                live[b0 + j - 1] = _moe_route_logits!(experts, wts, b0 + j - 1, lj, maximum(lj), order, n_used)
            end
        end
    end
    return live
end

# Routing is the per-expert loop's, op for op, so the selected experts and
# their weights match it exactly.
function _cpu_moe_topk_swiglu_batched!(
    y,
    x,
    router,
    gate_s,
    up_s,
    down_s,
    n_used,
    logits,
    order,
)
    seq, h = size(x)
    n_exp = length(logits)
    experts = Matrix{Int}(undef, n_used, seq)
    wts = Matrix{Float32}(undef, n_used, seq)
    live = fill(false, seq)
    if seq == 1
        live[1] = _moe_route_token!(experts, wts, 1, x, router, logits, order, n_used)
    else
        _moe_route_tokens!(experts, wts, live, x, router, n_used, eltype(logits))
    end
    if seq == 1
        live[1] || return y
        xf = Vector{Float32}(undef, h)
        yrow = Vector{Float32}(undef, h)
        @inbounds for i in 1:h
            xf[i] = x[1, i]
        end
        _moe_host_experts_auto!(
            yrow,
            xf,
            view(experts, :, 1),
            view(wts, :, 1),
            n_used,
            gate_s,
            up_s,
            down_s,
        )
        @inbounds for i in 1:h
            y[1, i] = yrow[i]
        end
        return y
    end
    X = x isa Matrix{Float32} ? x : Matrix{Float32}(x)
    Y = y isa Matrix{Float32} ? y : Matrix{Float32}(undef, seq, h)
    _moe_host_prefill!(Y, X, experts, wts, live, n_exp, gate_s, up_s, down_s)
    Y === y || copyto!(y, Y)
    return y
end

export gguf_header,
    gguf_architecture_spec,
    spec_from_gguf_kv,
    load_gguf,
    QuantMatrix,
    GgufQuantSlice,
    GpuQuantSlice,
    HostOffload,
    gguf_dequant_expert
