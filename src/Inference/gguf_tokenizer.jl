# GGUF byte-level BPE tokenizer for the qwen35 (Ornith-35B), spark2_5
# (Spark-X2.6), and LFM2 pre-tokenizers.
#
# The tokenizer section of a GGUF header (tokens, token types, merges, special
# ids, chat template) is read by its own scan. gguf_header and load_gguf are
# untouched, so loading weights costs nothing extra.
#
# The behaviour is pinned to llama.cpp, not to the published regex:
#   * pre-tokenizer: unicode_regex_split_custom_qwen35 (src/unicode.cpp). The
#     PCRE string in llama-vocab.cpp is only its documentation; the custom
#     splitter is what runs. Its \s is the explicit unicode_set_whitespace set,
#     because Julia's \s is ASCII-only.
#   * spark2_5 has no custom splitter in llama.cpp. It runs the generic path
#     in unicode_regex_split: four regexes in sequence, each over every chunk
#     the previous one left, on the "collapsed" text where each codepoint is
#     one byte (see _spark25_split).
#   * specials: the CONTROL, USER_DEFINED and UNKNOWN tokens, longest text
#     first. Each one splits every raw fragment left by the ones before it
#     (tokenizer_st_partition). parse_special=false leaves CONTROL and UNKNOWN
#     as plain text; USER_DEFINED is still split.
#   * merges: the lowest-rank adjacent pair merges first. Every occurrence of
#     that pair merges left to right without overlap, then the next rank.
#   * decode: NORMAL tokens map back through bytes_to_unicode. CONTROL,
#     USER_DEFINED and UNKNOWN tokens emit their text verbatim. UNUSED tokens
#     are an error.

const _Q35_OUT = typemax(UInt32)
const _Q35_N = UInt8(0x01)    # \p{N}
const _Q35_L = UInt8(0x02)    # \p{L}
const _Q35_M = UInt8(0x04)    # \p{M}
const _Q35_WS = UInt8(0x08)   # \s, unicode_set_whitespace
# Set on every in-range codepoint. llama.cpp flags are never all-zero for a
# table entry (an unassigned one still carries UNDEFINED), so its
# `flags.as_uint()` test only fails outside the fragment.
const _Q35_ANY = UInt8(0x10)

const _GGUF_TOK_NORMAL = Int32(1)
const _GGUF_TOK_UNKNOWN = Int32(2)
const _GGUF_TOK_CONTROL = Int32(3)
const _GGUF_TOK_USER = Int32(4)
const _GGUF_TOK_UNUSED = Int32(5)
const _GGUF_TOK_BYTE = Int32(6)

struct _GGUFSpecial
    text::String
    id::Int
    control::Bool        # skipped when parse_special=false
end

"""
    GGUFBPE

Byte-level BPE built from a GGUF tokenizer section. Ids are 0-based. The
merge table is keyed by the packed pair of token ids, so encoding never builds
a string per symbol. `specials` holds every CONTROL, USER_DEFINED and UNKNOWN
token with non-empty text, longest first.
"""
struct GGUFBPE <: Tokenizer
    tokens::Vector{String}                  # id + 1 → token text as stored in GGUF
    token_type::Vector{Int32}
    vocab::Dict{String, Int}                # token text → 0-based id
    byte_id::Vector{Int}                    # byte b (index b + 1) → id of its single-char token
    merge_rank::Dict{UInt64, Int}           # packed (left, right) → rank (1-based)
    merge_left::Vector{Int}                 # rank → left id
    merge_right::Vector{Int}                # rank → right id
    merge_target::Vector{Int}               # rank → merged id
    specials::Vector{_GGUFSpecial}
    bos_token_id::Union{Nothing, Int}
    eos_token_id::Union{Nothing, Int}
    pad_token_id::Union{Nothing, Int}
    chat_template::Union{Nothing, String}
    add_bos::Bool                           # tokenizer.ggml.add_bos_token: llama.cpp prepends BOS to raw text
    pre::Symbol                             # :qwen35, :spark2_5, or :lfm2
end

# The qwen35 tokenizer, for callers that predate the `pre` field.
GGUFBPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    merge_left,
    merge_right,
    merge_target,
    specials,
    bos,
    eos,
    pad,
    chat_template,
) = GGUFBPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    merge_left,
    merge_right,
    merge_target,
    specials,
    bos,
    eos,
    pad,
    chat_template,
    false,
    :qwen35,
)

# Callers that name `pre` but predate `add_bos` keep raw text BOS-free.
GGUFBPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    merge_left,
    merge_right,
    merge_target,
    specials,
    bos,
    eos,
    pad,
    chat_template,
    pre::Symbol,
) = GGUFBPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    merge_left,
    merge_right,
    merge_target,
    specials,
    bos,
    eos,
    pad,
    chat_template,
    false,
    pre,
)

"""
    GGUFGemma4BPE

SPM-style BPE built from a GGUF tokenizer section with tokenizer.ggml.model
"gemma4". Ids are 0-based.
"""
struct GGUFGemma4BPE <: Tokenizer
    tokens::Vector{String}
    token_type::Vector{Int32}
    vocab::Dict{String, Int}
    byte_id::Vector{Int}
    merge_rank::Dict{Tuple{String, String}, Int}
    specials::Vector{_GGUFSpecial}
    bos_token_id::Union{Nothing, Int}
    eos_token_id::Union{Nothing, Int}
    pad_token_id::Union{Nothing, Int}
    chat_template::Union{Nothing, String}
    add_bos::Bool
end

GGUFGemma4BPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    specials,
    bos,
    eos,
    pad,
    chat_template,
) = GGUFGemma4BPE(
    tokens,
    token_type,
    vocab,
    byte_id,
    merge_rank,
    specials,
    bos,
    eos,
    pad,
    chat_template,
    true,
)

"""
    GGUFLlamaSPM

SentencePiece tokenizer built from a GGUF tokenizer section with
`tokenizer.ggml.model == "llama"` (e.g. Nanbeige4.2 / Llama-1/2 SPM). Ids are
0-based and match llama.cpp `llm_tokenizer_spm_session` score-merge ordering.
"""
struct GGUFLlamaSPM <: Tokenizer
    tokens::Vector{String}
    scores::Vector{Float32}
    token_type::Vector{Int32}
    vocab::Dict{String, Int}
    byte_id::Vector{Int}
    specials::Vector{_GGUFSpecial}
    bos_token_id::Union{Nothing, Int}
    eos_token_id::Union{Nothing, Int}
    unk_token_id::Int
    pad_token_id::Union{Nothing, Int}
    chat_template::Union{Nothing, String}
    add_bos::Bool
    add_space_prefix::Bool
end

const _GGUF_PRE = Dict("qwen35" => :qwen35, "qwen4" => :qwen35, "spark2_5" => :spark2_5, "lfm2" => :lfm2)

# --- the GGUF tokenizer section ------------------------------------------------

# Token text to 0-based id. A repeated text keeps the id that is not UNUSED;
# two non-UNUSED entries with one text are an error.
function _gguf_vocab(tokens::Vector{String}, types::Vector{Int32})
    vocab = Dict{String, Int}()
    sizehint!(vocab, length(tokens))
    for i in eachindex(tokens)
        t = tokens[i]
        j = get(vocab, t, nothing)
        if j === nothing
            vocab[t] = i - 1
        elseif types[j+1] == _GGUF_TOK_UNUSED && types[i] != _GGUF_TOK_UNUSED
            vocab[t] = i - 1
        elseif types[j+1] != _GGUF_TOK_UNUSED && types[i] != _GGUF_TOK_UNUSED
            error(
                "load_gguf_tokenizer: duplicate token text $(repr(t)) at ids $j and $(i - 1)",
            )
        end
    end
    return vocab
end

# CONTROL, USER_DEFINED and UNKNOWN tokens with text, longest first.
function _gguf_specials(tokens::Vector{String}, types::Vector{Int32})
    specials = _GGUFSpecial[]
    for i in eachindex(tokens)
        ty = types[i]
        if ty == _GGUF_TOK_CONTROL || ty == _GGUF_TOK_USER || ty == _GGUF_TOK_UNKNOWN
            isempty(tokens[i]) && continue
            push!(specials, _GGUFSpecial(tokens[i], i - 1, ty != _GGUF_TOK_USER))
        end
    end
    sort!(specials; by=s -> (-ncodeunits(s.text), s.id))
    return specials
end

function _scan_gguf_tokenizer_kv(path::AbstractString)
    isfile(path) || error("load_gguf_tokenizer: no such file: $path")
    data = open(path, "r") do io
        Mmap.mmap(io, Vector{UInt8}; grow=false, shared=false)
    end
    c = _Cur(data, 1)
    magic = (_u8(c), _u8(c), _u8(c), _u8(c))
    magic == _GGUF_MAGIC || error("load_gguf_tokenizer: not a GGUF file: $path")
    version = _u32(c)
    version >= 2 || error("load_gguf_tokenizer: GGUF version $version is too old")
    _u64(c)
    n_kv = Int(_u64(c))
    kv = Dict{String, Any}()
    for _ in 1:n_kv
        k = _str(c)
        t = _u32(c)
        if !startswith(k, "tokenizer.")
            _skip_value!(c, t)
        elseif k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.merges"
            t == UInt32(9) || error("load_gguf_tokenizer: $k is not an array")
            at = _u32(c)
            at == UInt32(8) || error("load_gguf_tokenizer: $k elements are not strings")
            n = Int(_u64(c))
            arr = Vector{String}(undef, n)
            for i in 1:n
                arr[i] = _str(c)
            end
            kv[k] = arr
        elseif k == "tokenizer.ggml.token_type"
            t == UInt32(9) || error("load_gguf_tokenizer: $k is not an array")
            at = _u32(c)
            at == UInt32(5) || error("load_gguf_tokenizer: $k elements are not int32")
            n = Int(_u64(c))
            arr = Vector{Int32}(undef, n)
            for i in 1:n
                arr[i] = reinterpret(Int32, _u32(c))
            end
            kv[k] = arr
        elseif k == "tokenizer.ggml.scores"
            t == UInt32(9) || error("load_gguf_tokenizer: $k is not an array")
            at = _u32(c)
            at == UInt32(6) || error("load_gguf_tokenizer: $k elements are not float32")
            n = Int(_u64(c))
            arr = Vector{Float32}(undef, n)
            for i in 1:n
                arr[i] = _f32(c)
            end
            kv[k] = arr
        elseif t == UInt32(9)
            _skip_value!(c, t)
        else
            kv[k] = _read_value(c, t)
        end
    end

    return kv
end

function _load_gguf_tokenizer_impl(path::AbstractString)
    kv = _scan_gguf_tokenizer_kv(path)
    model = get(kv, "tokenizer.ggml.model", nothing)
    model == "gemma4" && return _build_gemma4_bpe(kv, path)
    model == "llama" && return _build_llama_spm(kv, path)
    model == "gpt2" ||
        error("load_gguf_tokenizer: tokenizer.ggml.model is $(repr(model)), want \"gpt2\", \"gemma4\", or \"llama\"")
    pre = get(kv, "tokenizer.ggml.pre", nothing)
    haskey(_GGUF_PRE, pre) || error(
        "load_gguf_tokenizer: tokenizer.ggml.pre is $(repr(pre)), want one of $(join(repr.(sort!(collect(keys(_GGUF_PRE)))), ", "))",
    )
    haskey(kv, "tokenizer.ggml.tokens") ||
        error("load_gguf_tokenizer: no tokenizer.ggml.tokens in $path")
    haskey(kv, "tokenizer.ggml.token_type") ||
        error("load_gguf_tokenizer: no tokenizer.ggml.token_type in $path")
    haskey(kv, "tokenizer.ggml.merges") ||
        error("load_gguf_tokenizer: no tokenizer.ggml.merges in $path")

    tokens = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    length(types) == length(tokens) || error(
        "load_gguf_tokenizer: token_type has $(length(types)) entries, tokens has $(length(tokens))",
    )
    isempty(tokens) && error("load_gguf_tokenizer: tokenizer.ggml.tokens is empty")

    vocab = _gguf_vocab(tokens, types)

    byte_id = Vector{Int}(undef, 256)
    for b in 0:255
        s = string(_BYTES_TO_UNICODE[UInt8(b)])
        id = get(vocab, s, nothing)
        # 0xC0, 0xC1 and 0xF5-0xFF never occur in valid UTF-8, and some
        # vocabularies (Spark-X2.6) leave them out. Mark them -1; encode
        # rejects them if invalid UTF-8 ever reaches it.
        if id === nothing
            (b == 0xc0 || b == 0xc1 || b >= 0xf5) || error(
                "load_gguf_tokenizer: byte $b has no single-character token $(repr(s))",
            )
            id = -1
        end
        byte_id[b+1] = id
    end

    merge_rank = Dict{UInt64, Int}()
    merge_left = Int[]
    merge_right = Int[]
    merge_target = Int[]
    for line in kv["tokenizer.ggml.merges"]
        parts = split(line, ' ')
        length(parts) == 2 || error("load_gguf_tokenizer: malformed merge $(repr(line))")
        a_s, b_s = String(parts[1]), String(parts[2])
        a = get(vocab, a_s, nothing)
        b = get(vocab, b_s, nothing)
        m = get(vocab, a_s * b_s, nothing)
        (a === nothing || b === nothing || m === nothing) && error(
            "load_gguf_tokenizer: merge $(repr(line)) names a token missing from the vocabulary",
        )
        key = (UInt64(a) << 32) | UInt64(b)
        haskey(merge_rank, key) &&
            error("load_gguf_tokenizer: duplicate merge $(repr(line))")
        push!(merge_left, a)
        push!(merge_right, b)
        push!(merge_target, m)
        merge_rank[key] = length(merge_left)
    end

    specials = _gguf_specials(tokens, types)

    _special_id(key) = begin
        v = get(kv, key, nothing)
        v === nothing ? nothing : Int(v)
    end
    return GGUFBPE(
        tokens,
        types,
        vocab,
        byte_id,
        merge_rank,
        merge_left,
        merge_right,
        merge_target,
        specials,
        _special_id("tokenizer.ggml.bos_token_id"),
        _special_id("tokenizer.ggml.eos_token_id"),
        _special_id("tokenizer.ggml.padding_token_id"),
        get(kv, "tokenizer.chat_template", nothing),
        # llama.cpp turns BOS on for the lfm2 pre-tokenizer; the key overrides it.
        Bool(get(kv, "tokenizer.ggml.add_bos_token", pre == "lfm2")),
        _GGUF_PRE[pre],
    )
end

# --- qwen35 pre-tokenizer ------------------------------------------------------

function _q35_is_ws(c::UInt32)
    (0x09 <= c <= 0x0d) ||
        c == 0x20 ||
        c == 0x85 ||
        c == 0xa0 ||
        c == 0x1680 ||
        (0x2000 <= c <= 0x200a) ||
        c == 0x2028 ||
        c == 0x2029 ||
        c == 0x202f ||
        c == 0x205f ||
        c == 0x3000
end

function _q35_flags(c::UInt32)::UInt8
    f = _Q35_ANY
    _q35_is_ws(c) && (f |= _Q35_WS)
    cat = Base.Unicode.category_code(Char(c))
    if 1 <= cat <= 5
        f |= _Q35_L
    elseif 6 <= cat <= 8
        f |= _Q35_M
    elseif 9 <= cat <= 11
        f |= _Q35_N
    end
    return f
end

_q35_lower(c::UInt32) = (0x41 <= c <= 0x5a) ? c + 0x20 : c

# Port of unicode_regex_split_custom_qwen35 for one segment (the whole fragment).
# Returns half-open codepoint ranges (0-based) in order.
function _qwen35_split(cp::Vector{UInt32}; llama3::Bool=false)
    n = length(cp)
    fl = Vector{UInt8}(undef, n)
    for i in 1:n
        fl[i] = _q35_flags(cp[i])
    end
    getc(p) = (0 <= p < n) ? cp[p+1] : _Q35_OUT
    getf(p) = (0 <= p < n) ? fl[p+1] : 0x00
    LM = llama3 ? _Q35_L : _Q35_L | _Q35_M
    WLMN = _Q35_WS | LM | _Q35_N
    out = Tuple{Int, Int}[]
    prev = 0
    pos = 0
    while pos < n
        c = getc(pos)
        f = getf(pos)

        # (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == 0x27 && pos + 1 < n
            c1 = _q35_lower(getc(pos + 1))
            if c1 == 0x73 || c1 == 0x74 || c1 == 0x6d || c1 == 0x64   # s t m d
                pos += 2
                push!(out, (prev, pos))
                prev = pos
                continue
            end
            if pos + 2 < n
                c2 = _q35_lower(getc(pos + 2))
                if ((c1 == 0x72 || c1 == 0x76) && c2 == 0x65) || (c1 == 0x6c && c2 == 0x6c)   # re ve ll
                    pos += 3
                    push!(out, (prev, pos))
                    prev = pos
                    continue
                end
            end
        end

        # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(c == 0x0d || c == 0x0a || (f & _Q35_N) != 0)
            if (f & LM) != 0 || (getf(pos + 1) & LM) != 0
                pos += 1
                while (getf(pos) & LM) != 0
                    pos += 1
                end
                push!(out, (prev, pos))
                prev = pos
                continue
            end
        end

        # \p{N}
        if (f & _Q35_N) != 0
            pos += 1
            if llama3
                for _ in 1:2
                    (getf(pos) & _Q35_N) != 0 || break
                    pos += 1
                end
            end
            push!(out, (prev, pos))
            prev = pos
            continue
        end

        # ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        f2 = (c == 0x20) ? getf(pos + 1) : f
        if (f2 & WLMN) == 0 && f != 0
            if c == 0x20
                pos += 1
            end
            f2 = getf(pos)
            while (f2 & WLMN) == 0 && f2 != 0
                pos += 1
                f2 = getf(pos)
            end
            c2 = getc(pos)
            while c2 == 0x0d || c2 == 0x0a
                pos += 1
                c2 = getc(pos)
            end
            push!(out, (prev, pos))
            prev = pos
            continue
        end

        # whitespace: `\s*[\r\n]+`, then `\s+(?!\S)`, then `\s+`
        nws = 0
        last_nl = 0
        while (getf(pos + nws) & _Q35_WS) != 0
            cc = getc(pos + nws)
            if cc == 0x0d || cc == 0x0a
                last_nl = pos + nws + 1
            end
            nws += 1
        end
        if last_nl > 0
            pos = last_nl
        elseif nws > 1 && getc(pos + nws) != _Q35_OUT
            pos += nws - 1
        elseif nws > 0
            pos += nws
        else
            pos += 1
        end
        push!(out, (prev, pos))
        prev = pos
    end
    return out
end

# --- spark2_5 pre-tokenizer ----------------------------------------------------
#
# llama.cpp (llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_SPARK2_5) runs, in order:
#   1. \p{N}{1,3}
#   2. [一-龥぀-ゟ゠-ヿ]+
#   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+
#   4. \p{N}
# Each regex runs over each chunk on its own, so a lookahead stops at the chunk
# end; both the matches and the gaps between them become chunks. Regexes that
# use \p{..} run on the collapsed text: an ASCII codepoint stays itself, other
# whitespace becomes 0x0B, and other codepoints become one byte per category
# (N 0xD1, L 0xD2, P 0xD3, M 0xD4, S 0xD5, anything else 0xD0). Each \p{X} in
# the pattern becomes [that byte + the ASCII members of X]. PCRE without the
# UTF flag works on bytes, so byte offsets are codepoint offsets. Regex 2 has
# no \p{..} and runs on the codepoints, which is a plain range test here.

const _SP_N = "\\xd10-9"
const _SP_L = "\\xd2A-Za-z"
const _SP_P = "\\xd3!-#%-*,-/:-;?-@\\[-\\]_\\{\\}"
const _SP_M = "\\xd4"
const _SP_S = "\\xd5\\\$\\+<->\\^`\\|~"

_sp_regex(p::String) = Regex(p, Base.PCRE.ALT_BSUX, UInt32(0))

const _SP_RE1 = _sp_regex("[$(_SP_N)]{1,3}")
const _SP_RE3 = _sp_regex(
    "[!\"#\\\$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+" *
    "|[^\\r\\n$(_SP_L)$(_SP_P)$(_SP_S)]?[$(_SP_L)$(_SP_M)]+" *
    "| ?[$(_SP_P)$(_SP_S)]+|[\\r\\n]|\\s+(?!\\S)|\\s+",
)
const _SP_RE4 = _sp_regex("[$(_SP_N)]")

function _sp_collapse(c::UInt32)::UInt8
    c < 0x80 && return UInt8(c)
    _q35_is_ws(c) && return 0x0b
    cat = Base.Unicode.category_code(Char(c))
    1 <= cat <= 5 && return 0xd2
    6 <= cat <= 8 && return 0xd4
    9 <= cat <= 11 && return 0xd1
    12 <= cat <= 18 && return 0xd3
    19 <= cat <= 22 && return 0xd5
    return 0xd0
end

_sp_cjk(c::UInt32) =
    (0x4e00 <= c <= 0x9fa5) || (0x3040 <= c <= 0x309f) || (0x30a0 <= c <= 0x30ff)

# unicode_regex_split_stl over the collapsed bytes: chunk lengths in, chunk
# lengths out.
function _sp_regex_split(col::Vector{UInt8}, re::Regex, lens::Vector{Int})
    out = Int[]
    start = 0
    for len in lens
        sub = String(col[(start+1):(start+len)])
        pos = 0
        while pos < len
            m = match(re, sub, pos + 1)
            m === nothing && break
            a = m.offset - 1
            n = ncodeunits(m.match)
            a > pos && push!(out, a - pos)
            push!(out, n)
            pos = a + n
        end
        pos < len && push!(out, len - pos)
        start += len
    end
    return out
end

function _sp_cjk_split(cp::Vector{UInt32}, lens::Vector{Int})
    out = Int[]
    start = 0
    for len in lens
        i = start
        stop = start + len
        while i < stop
            j = i
            k = _sp_cjk(cp[i+1])
            while j < stop && _sp_cjk(cp[j+1]) == k
                j += 1
            end
            push!(out, j - i)
            i = j
        end
        start = stop
    end
    return out
end

# Same contract as _qwen35_split: 0-based half-open codepoint ranges in order.
function _spark25_split(cp::Vector{UInt32})
    isempty(cp) && return Tuple{Int, Int}[]
    col = UInt8[_sp_collapse(c) for c in cp]
    lens = [length(cp)]
    lens = _sp_regex_split(col, _SP_RE1, lens)
    lens = _sp_cjk_split(cp, lens)
    lens = _sp_regex_split(col, _SP_RE3, lens)
    lens = _sp_regex_split(col, _SP_RE4, lens)
    out = Vector{Tuple{Int, Int}}(undef, length(lens))
    a = 0
    for (i, n) in enumerate(lens)
        out[i] = (a, a + n)
        a += n
    end
    return out
end

# --- encode ---------------------------------------------------------------------

_pair_key(a::Int, b::Int) = (UInt64(a) << 32) | UInt64(b)

# Lowest-rank-first merge over one pre-token's symbol ids, in place.
function _merge_ids!(syms::Vector{Int}, tk::GGUFBPE)
    n = length(syms)
    while n > 1
        best = typemax(Int)
        for i in 1:(n-1)
            r = get(tk.merge_rank, _pair_key(syms[i], syms[i+1]), typemax(Int))
            r < best && (best = r)
        end
        best == typemax(Int) && break
        a = tk.merge_left[best]
        b = tk.merge_right[best]
        t = tk.merge_target[best]
        w = 0
        i = 1
        while i <= n
            if i < n && syms[i] == a && syms[i+1] == b
                w += 1
                syms[w] = t
                i += 2
            else
                w += 1
                syms[w] = syms[i]
                i += 1
            end
        end
        resize!(syms, w)
        n = w
    end
    return syms
end

function _encode_raw!(ids::Vector{Int}, tk::GGUFBPE, s::String)
    cps = UInt32[]
    boff = Int[]
    for (i, ch) in pairs(s)
        push!(cps, UInt32(ch))
        push!(boff, i)
    end
    push!(boff, ncodeunits(s) + 1)
    cu = codeunits(s)
    ranges = tk.pre === :spark2_5 ? _spark25_split(cps) : _qwen35_split(cps; llama3=tk.pre === :lfm2)
    for (a, b) in ranges
        if tk.pre === :lfm2
            # llama.cpp's Llama-3 path keeps an existing whole-word token before BPE.
            word = String([_BYTES_TO_UNICODE[cu[k]] for k in boff[a+1]:(boff[b+1]-1)])
            id = get(tk.vocab, word, -1)
            if id >= 0
                push!(ids, id)
                continue
            end
        end
        syms = Int[]
        for k in boff[a+1]:(boff[b+1]-1)
            id = tk.byte_id[Int(cu[k])+1]
            id >= 0 || error(
                "encode: byte 0x$(string(cu[k]; base=16)) is not valid UTF-8 and has no token",
            )
            push!(syms, id)
        end
        _merge_ids!(syms, tk)
        append!(ids, syms)
    end
    return ids
end

# Bytes a..b of s as a String. Match boundaries from findnext always fall on
# character boundaries, so the slice is valid UTF-8; string range indexing
# is avoided because it rejects an end byte that is mid-character.
_bytes_slice(s::String, a::Int, b::Int) =
    a > b ? "" : String(collect(view(codeunits(s), a:b)))

# Partition the text into raw fragments and special ids, in the order llama.cpp uses.
function _partition_specials(tk, s::String, parse_special::Bool)
    frags = Tuple{Int, String}[(-1, s)]
    for sp in tk.specials
        (!parse_special && sp.control) && continue
        nf = Tuple{Int, String}[]
        for (id, t) in frags
            if id >= 0 || isempty(t)
                push!(nf, (id, t))
                continue
            end
            pos = 1
            while true
                m = findnext(sp.text, t, pos)
                m === nothing && break
                if first(m) > pos
                    push!(nf, (-1, _bytes_slice(t, pos, first(m) - 1)))
                end
                push!(nf, (sp.id, ""))
                pos = last(m) + 1
            end
            pos <= ncodeunits(t) && push!(nf, (-1, _bytes_slice(t, pos, ncodeunits(t))))
        end
        frags = nf
    end
    return frags
end

"""
    encode(tk::GGUFBPE, text; parse_special=true) -> Vector{Int}

Encode `text` to 0-based ids the way llama.cpp does with add_special=false.
With `parse_special=true` (the server default), CONTROL and USER_DEFINED
tokens in the text become their ids. With `parse_special=false`, CONTROL
tokens are plain text; USER_DEFINED tokens are still recognised.
"""
function encode(tk::GGUFBPE, text::AbstractString; parse_special::Bool=true)
    ids = Int[]
    for (id, t) in _partition_specials(tk, String(text), parse_special)
        if id >= 0
            push!(ids, id)
        else
            _encode_raw!(ids, tk, t)
        end
    end
    return ids
end

function _prompt_ids(tk::GGUFBPE, text::AbstractString)
    ids = encode(tk, text)
    tk.add_bos && tk.bos_token_id !== nothing && pushfirst!(ids, tk.bos_token_id)
    return ids
end

# --- decode and streaming ---------------------------------------------------------

function _token_bytes!(buf::Vector{UInt8}, tk::GGUFBPE, id::Integer)
    0 <= id < length(tk.tokens) || error(
        "decode: token id $id is outside the vocabulary of $(length(tk.tokens)) tokens",
    )
    i = Int(id) + 1
    ty = tk.token_type[i]
    text = tk.tokens[i]
    if ty == _GGUF_TOK_NORMAL
        for ch in text
            haskey(_UNICODE_TO_BYTE, ch) || error(
                "decode: token id $id maps to character $(repr(ch)), outside the bytes_to_unicode image",
            )
            push!(buf, _UNICODE_TO_BYTE[ch])
        end
    elseif ty == _GGUF_TOK_CONTROL || ty == _GGUF_TOK_USER || ty == _GGUF_TOK_UNKNOWN
        append!(buf, codeunits(text))
    else
        error("decode: token id $id has type $ty (unused), which has no text")
    end
    return buf
end

"""
    decode(tk::GGUFBPE, ids) -> String

Concatenate the text of `ids`. NORMAL tokens are mapped back to bytes through
bytes_to_unicode; special tokens emit their text verbatim.
"""
function decode(tk::GGUFBPE, ids::AbstractVector{<:Integer})
    buf = UInt8[]
    for id in ids
        _token_bytes!(buf, tk, id)
    end
    return String(buf)
end

tokenizer_metadata(tk::GGUFBPE) = (
    kind=tk.pre === :spark2_5 ? :gguf_spark25_bpe : tk.pre === :lfm2 ? :gguf_lfm2_bpe : :gguf_qwen35_bpe,
    vocab_size=length(tk.tokens),
    bos_token_id=tk.bos_token_id,
    eos_token_id=tk.eos_token_id,
    pad_token_id=tk.pad_token_id,
)

"""
    StreamDetokenizer(tk::Union{GGUFBPE, GGUFGemma4BPE, GGUFLlamaSPM})

Turns ids into text as they arrive. `push!(dec, id)` returns the text that is
complete so far. A UTF-8 sequence split across ids is held back until its
last byte arrives. `finish!(dec)` returns whatever bytes are still held. The
concatenation of every push and the finish equals `decode` of the same ids.
"""
mutable struct StreamDetokenizer
    tk::Union{GGUFBPE, GGUFGemma4BPE, GGUFLlamaSPM}
    pending::Vector{UInt8}
end
StreamDetokenizer(tk::Union{GGUFBPE, GGUFGemma4BPE, GGUFLlamaSPM}) = StreamDetokenizer(tk, UInt8[])

# Length of the longest prefix of `buf` that ends on a UTF-8 character boundary.
# A stray continuation byte is treated as complete so it cannot stall the stream.
function _complete_utf8_prefix(buf::Vector{UInt8})
    n = length(buf)
    j = n
    while j >= 1 && n - j < 3 && (buf[j] & 0xc0) == 0x80
        j -= 1
    end
    j < 1 && return n
    lead = buf[j]
    (lead & 0xc0) == 0x80 && return n
    need = lead < 0xc0 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : lead < 0xf8 ? 4 : 1
    return (n - j + 1 >= need) ? n : j - 1
end

function Base.push!(dec::StreamDetokenizer, id::Integer)::String
    if dec.tk isa GGUFGemma4BPE
        _gemma4_token_bytes!(dec.pending, dec.tk, id)
    elseif dec.tk isa GGUFLlamaSPM
        _spm_token_bytes!(dec.pending, dec.tk, id)
    else
        _token_bytes!(dec.pending, dec.tk, id)
    end
    n = _complete_utf8_prefix(dec.pending)
    out = String(dec.pending[1:n])
    deleteat!(dec.pending, 1:n)
    return out
end

function finish!(dec::StreamDetokenizer)::String
    out = String(copy(dec.pending))
    empty!(dec.pending)
    return out
end

# --- gemma4 (SPM-style BPE) ------------------------------------------------------
#
# tokenizer.ggml.model = "gemma4". Pinned to llm_tokenizer_bpe_session and
# gemma4 detokenize in src/llama-vocab.cpp:
#   * symbols are raw UTF-8 characters (no byte-level encoding). Spaces in each
#     raw fragment become U+2581 before the split.
#   * the split is `[^\n]+|\n+`: each run of non-newlines and each run of
#     newlines is one word. A newline-only word that is itself a token stays
#     one symbol.
#   * merges: lowest merge_rank first; ties break to the leftmost pair. Merges
#     operate on string symbols directly (the merge table has (left, right)
#     text pairs and its rank is the 1-based line number in tokenizer.ggml.merges).
#   * a final symbol missing from the vocabulary becomes one <0xXX> token per
#     byte. A byte with no such token is dropped.
#   * decode: NORMAL tokens map U+2581 back to a space; BYTE tokens are one raw
#     byte; CONTROL, USER_DEFINED and UNKNOWN tokens emit their text; UNUSED is
#     an error.
#   * BOS is added with add_special (add_bos is forced on for gemma4).

const _GEMMA4_SPACE = "▁"
const _GEMMA4_SPLIT = r"[^\n]+|\n+"

_gemma4_byte_text(b::Integer) = "<0x" * uppercase(lpad(string(b, base=16), 2, '0')) * ">"

function _build_gemma4_bpe(kv::Dict{String, Any}, path::AbstractString)
    # llama.cpp sets the pre-tokenizer from the model name for gemma4; the key may be absent.
    pre = get(kv, "tokenizer.ggml.pre", "gemma4")
    pre == "gemma4" || error("load_gguf_tokenizer: tokenizer.ggml.pre is $(repr(pre)), want \"gemma4\"")
    haskey(kv, "tokenizer.ggml.tokens") || error("load_gguf_tokenizer: no tokenizer.ggml.tokens in $path")
    haskey(kv, "tokenizer.ggml.token_type") || error("load_gguf_tokenizer: no tokenizer.ggml.token_type in $path")
    haskey(kv, "tokenizer.ggml.merges") || error("load_gguf_tokenizer: no tokenizer.ggml.merges in $path")

    tokens = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    length(types) == length(tokens) ||
        error("load_gguf_tokenizer: token_type has $(length(types)) entries, tokens has $(length(tokens))")
    isempty(tokens) && error("load_gguf_tokenizer: tokenizer.ggml.tokens is empty")

    vocab = _gguf_vocab(tokens, types)

    byte_id = fill(-1, 256)
    for b in 0:255
        id = get(vocab, _gemma4_byte_text(b), nothing)
        id === nothing || (byte_id[b+1] = id)
    end

    merge_rank = Dict{Tuple{String, String}, Int}()
    for (i, line) in enumerate(kv["tokenizer.ggml.merges"])
        # llama.cpp: word.find(' ', 1), so a space in the first character is not a separator
        pos = ncodeunits(line) >= 2 ? findnext(' ', line, nextind(line, 1)) : nothing
        pos === nothing && continue
        key = (_bytes_slice(line, 1, pos - 1), _bytes_slice(line, pos + 1, ncodeunits(line)))
        haskey(merge_rank, key) || (merge_rank[key] = i)
    end

    _special_id(key) = begin
        v = get(kv, key, nothing)
        v === nothing ? nothing : Int(v)
    end
    return GGUFGemma4BPE(
        tokens, types, vocab, byte_id, merge_rank,
        _gguf_specials(tokens, types),
        _special_id("tokenizer.ggml.bos_token_id"),
        _special_id("tokenizer.ggml.eos_token_id"),
        _special_id("tokenizer.ggml.padding_token_id"),
        get(kv, "tokenizer.chat_template", nothing),
        Bool(get(kv, "tokenizer.ggml.add_bos_token", true)),
    )
end
const _load_gemma4_tokenizer = _build_gemma4_bpe

# Lowest-rank-first merge over one word's symbols, in place. Ties go to the leftmost pair.
function _gemma4_merge!(syms::Vector{String}, tk::GGUFGemma4BPE)
    while length(syms) > 1
        best = 0
        best_rank = typemax(Int)
        for i in 1:(length(syms) - 1)
            r = get(tk.merge_rank, (syms[i], syms[i+1]), typemax(Int))
            if r < best_rank
                best_rank = r
                best = i
            end
        end
        best == 0 && break
        syms[best] = syms[best] * syms[best+1]
        deleteat!(syms, best+1)
    end
    return syms
end

function _gemma4_encode_raw!(ids::Vector{Int}, tk::GGUFGemma4BPE, s::AbstractString)
    for m in eachmatch(_GEMMA4_SPLIT, s)
        word = m.match
        if all(c -> c == '\n', word)
            id = get(tk.vocab, word, nothing)
            if id !== nothing
                push!(ids, id)
                continue
            end
        end
        syms = String[string(c) for c in word]
        _gemma4_merge!(syms, tk)
        for sym in syms
            id = get(tk.vocab, sym, nothing)
            if id !== nothing
                push!(ids, id)
            else
                for b in codeunits(sym)
                    bid = tk.byte_id[Int(b) + 1]
                    bid >= 0 && push!(ids, bid)
                end
            end
        end
    end
    return ids
end

"""
    encode(tk::GGUFGemma4BPE, text; parse_special=true, add_special=false) -> Vector{Int}

Encode `text` to 0-based ids the way llama.cpp does for tokenizer.ggml.model
"gemma4" with the same flags as /tokenize. `add_special` prepends BOS.
"""
function encode(tk::GGUFGemma4BPE, text::AbstractString; parse_special::Bool=true, add_special::Bool=false)
    ids = Int[]
    if add_special && tk.bos_token_id !== nothing
        push!(ids, tk.bos_token_id)
    end
    for (id, t) in _partition_specials(tk, String(text), parse_special)
        if id >= 0
            push!(ids, id)
        else
            _gemma4_encode_raw!(ids, tk, replace(t, ' ' => _GEMMA4_SPACE))
        end
    end
    return ids
end

function _gemma4_byte_value(id::Integer, text::AbstractString)
    (length(text) == 6 && startswith(text, "<0x") && endswith(text, ">")) ||
        error("decode: byte token $id has text $(repr(text)), want <0xXX>")
    return parse(UInt8, text[4:5]; base=16)
end

function _gemma4_token_bytes!(buf::Vector{UInt8}, tk::GGUFGemma4BPE, id::Integer)
    0 <= id < length(tk.tokens) ||
        error("decode: token id $id is outside the vocabulary of $(length(tk.tokens)) tokens")
    i = Int(id) + 1
    ty = tk.token_type[i]
    text = tk.tokens[i]
    if ty == _GGUF_TOK_NORMAL
        append!(buf, codeunits(replace(text, _GEMMA4_SPACE => " ")))
    elseif ty == _GGUF_TOK_CONTROL || ty == _GGUF_TOK_USER || ty == _GGUF_TOK_UNKNOWN
        append!(buf, codeunits(text))
    elseif ty == _GGUF_TOK_BYTE
        push!(buf, _gemma4_byte_value(id, text))
    else
        error("decode: token id $id has type $ty (unused), which has no text")
    end
    return buf
end

"""
    decode(tk::GGUFGemma4BPE, ids) -> String

Concatenate the text of `ids` as llama.cpp detokenizes gemma4: U+2581 becomes a
space, BYTE tokens become their raw byte, special tokens emit their text.
"""
function decode(tk::GGUFGemma4BPE, ids::AbstractVector{<:Integer})
    buf = UInt8[]
    for id in ids
        _gemma4_token_bytes!(buf, tk, id)
    end
    return String(buf)
end

tokenizer_metadata(tk::GGUFGemma4BPE) = (
    kind=:gguf_gemma4_spm_bpe,
    vocab_size=length(tk.tokens),
    bos_token_id=tk.bos_token_id,
    eos_token_id=tk.eos_token_id,
    pad_token_id=tk.pad_token_id,
)

function _prompt_ids(tk::GGUFGemma4BPE, text::AbstractString)
    ids = encode(tk, text)
    if tk.add_bos && tk.bos_token_id !== nothing && (isempty(ids) || first(ids) != tk.bos_token_id)
        pushfirst!(ids, tk.bos_token_id)
    end
    return ids
end

# --- llama SentencePiece (tokenizer.ggml.model == "llama") --------------------

const _SPM_SPACE_STR = "▁"

mutable struct _SpmSym
    start_b::Int
    len_b::Int
    prev::Int
    next::Int
end

struct _SpmBigram
    left::Int
    right::Int
    score::Float32
    size::Int
end

@inline function _spm_higher(a::_SpmBigram, b::_SpmBigram)::Bool
    return (a.score > b.score) || (a.score == b.score && a.left < b.left)
end

function _spm_heap_push!(h::Vector{_SpmBigram}, x::_SpmBigram)
    push!(h, x)
    i = length(h)
    @inbounds while i > 1
        p = i >> 1
        if _spm_higher(h[i], h[p])
            h[i], h[p] = h[p], h[i]
            i = p
        else
            break
        end
    end
    return h
end

function _spm_heap_pop!(h::Vector{_SpmBigram})::_SpmBigram
    @inbounds begin
        top = h[1]
        last_item = pop!(h)
        if !isempty(h)
            h[1] = last_item
            n = length(h)
            i = 1
            while true
                l = i << 1
                l > n && break
                r = l + 1
                best = (r <= n && _spm_higher(h[r], h[l])) ? r : l
                if _spm_higher(h[best], h[i])
                    h[i], h[best] = h[best], h[i]
                    i = best
                else
                    break
                end
            end
        end
        return top
    end
end

@inline _spm_rev_key(start_b::Int, len_b::Int)::UInt64 = (UInt64(start_b) << 32) | UInt64(len_b)

function _gguf_spm_vocab(tokens::Vector{String}, types::Vector{Int32})
    vocab = Dict{String, Int}()
    sizehint!(vocab, length(tokens))
    for i in eachindex(tokens)
        t = tokens[i]
        j = get(vocab, t, nothing)
        if j === nothing
            vocab[t] = i - 1
        elseif types[j+1] == _GGUF_TOK_UNUSED && types[i] != _GGUF_TOK_UNUSED
            vocab[t] = i - 1
        end
    end
    return vocab
end

function _build_llama_spm(kv::Dict{String, Any}, path::AbstractString)
    haskey(kv, "tokenizer.ggml.tokens") || error("load_gguf_tokenizer: no tokenizer.ggml.tokens in $path")
    tokens = kv["tokenizer.ggml.tokens"]::Vector{String}
    isempty(tokens) && error("load_gguf_tokenizer: tokenizer.ggml.tokens is empty")
    types = haskey(kv, "tokenizer.ggml.token_type") ?
        (kv["tokenizer.ggml.token_type"]::Vector{Int32}) : fill(_GGUF_TOK_NORMAL, length(tokens))
    length(types) == length(tokens) || error(
        "load_gguf_tokenizer: token_type has $(length(types)) entries, tokens has $(length(tokens))",
    )
    scores = haskey(kv, "tokenizer.ggml.scores") ?
        (kv["tokenizer.ggml.scores"]::Vector{Float32}) : zeros(Float32, length(tokens))
    length(scores) == length(tokens) || error(
        "load_gguf_tokenizer: scores has $(length(scores)) entries, tokens has $(length(tokens))",
    )
    vocab = _gguf_spm_vocab(tokens, types)
    specials = _gguf_specials(tokens, types)
    byte_id = fill(-1, 256)
    hex_chars = ('0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F')
    for b in 0:255
        hi = hex_chars[(b >> 4) + 1]
        lo = hex_chars[(b & 0x0f) + 1]
        byte_id[b + 1] = get(vocab, string("<0x", hi, lo, ">"), -1)
    end
    _special_id(key) = begin
        v = get(kv, key, nothing)
        v === nothing ? nothing : Int(v)
    end
    unk = something(_special_id("tokenizer.ggml.unknown_token_id"), 0)
    return GGUFLlamaSPM(
        tokens,
        scores,
        types,
        vocab,
        byte_id,
        specials,
        _special_id("tokenizer.ggml.bos_token_id"),
        _special_id("tokenizer.ggml.eos_token_id"),
        unk,
        _special_id("tokenizer.ggml.padding_token_id"),
        get(kv, "tokenizer.chat_template", nothing),
        Bool(get(kv, "tokenizer.ggml.add_bos_token", true)),
        Bool(get(kv, "tokenizer.ggml.add_space_prefix", true)),
    )
end

function _spm_resegment!(
    out::Vector{Int},
    text::String,
    syms::Vector{_SpmSym},
    sym_idx::Int,
    tk::GGUFLlamaSPM,
    rev_merge::Dict{UInt64, Tuple{Int, Int}},
)
    s = @inbounds syms[sym_idx]
    sub = SubString(text, s.start_b, prevind(text, s.start_b + s.len_b))
    tid = get(tk.vocab, sub, -1)
    if tid >= 0
        push!(out, tid)
        return
    end
    pair = get(rev_merge, _spm_rev_key(s.start_b, s.len_b), nothing)
    if pair === nothing
        cu = codeunits(text)
        @inbounds for j in s.start_b:(s.start_b + s.len_b - 1)
            bid = tk.byte_id[Int(cu[j]) + 1]
            push!(out, bid >= 0 ? bid : tk.unk_token_id)
        end
        return
    end
    _spm_resegment!(out, text, syms, pair[1], tk, rev_merge)
    _spm_resegment!(out, text, syms, pair[2], tk, rev_merge)
    return
end

function _spm_try_add_bigram!(
    heap::Vector{_SpmBigram},
    rev_merge::Dict{UInt64, Tuple{Int, Int}},
    text::String,
    syms::Vector{_SpmSym},
    left::Int,
    right::Int,
    tk::GGUFLlamaSPM,
)
    (left <= 0 || right <= 0) && return
    @inbounds begin
        ls = syms[left]
        rs = syms[right]
        tot_b = ls.len_b + rs.len_b
        sub = SubString(text, ls.start_b, prevind(text, ls.start_b + tot_b))
        tid = get(tk.vocab, sub, -1)
        tid >= 0 || return
        sc = tk.scores[tid + 1]
        _spm_heap_push!(heap, _SpmBigram(left, right, sc, tot_b))
        rev_merge[_spm_rev_key(ls.start_b, tot_b)] = (left, right)
    end
    return
end

function _spm_tokenize_fragment!(out::Vector{Int}, tk::GGUFLlamaSPM, raw_text::String)
    isempty(raw_text) && return out
    text = replace(raw_text, ' ' => '▁')
    cu = codeunits(text)
    nc = length(cu)
    syms = _SpmSym[]
    offs = 1
    idx = 0
    while offs <= nc
        b = @inbounds cu[offs]
        clen = b < 0x80 ? 1 : b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4
        al = min(clen, nc - offs + 1)
        idx += 1
        next_off = offs + al
        push!(syms, _SpmSym(offs, al, idx - 1, next_off > nc ? 0 : idx + 1))
        offs = next_off
    end
    isempty(syms) && return out

    heap = _SpmBigram[]
    rev_merge = Dict{UInt64, Tuple{Int, Int}}()
    for i in 1:(length(syms) - 1)
        _spm_try_add_bigram!(heap, rev_merge, text, syms, i, i + 1, tk)
    end
    while !isempty(heap)
        bg = _spm_heap_pop!(heap)
        ls = syms[bg.left]
        rs = syms[bg.right]
        if ls.len_b == 0 || rs.len_b == 0 || (ls.len_b + rs.len_b != bg.size)
            continue
        end
        ls.len_b += rs.len_b
        rs.len_b = 0
        ls.next = rs.next
        rs.next > 0 && (syms[rs.next].prev = bg.left)
        _spm_try_add_bigram!(heap, rev_merge, text, syms, ls.prev, bg.left, tk)
        _spm_try_add_bigram!(heap, rev_merge, text, syms, bg.left, ls.next, tk)
    end
    cur = 1
    while cur > 0
        _spm_resegment!(out, text, syms, cur, tk, rev_merge)
        cur = syms[cur].next
    end
    return out
end

"""
    encode(tk::GGUFLlamaSPM, text; parse_special=true, add_special=false) -> Vector{Int}

Encode `text` to 0-based ids matching llama.cpp `llm_tokenizer_spm_session`
for `tokenizer.ggml.model == "llama"`.
"""
function encode(tk::GGUFLlamaSPM, raw_text::AbstractString; parse_special::Bool=true, add_special::Bool=false)::Vector{Int}
    ids = Int[]
    is_prev_special = true
    if add_special && tk.add_bos && tk.bos_token_id !== nothing
        push!(ids, tk.bos_token_id)
    end
    s = String(raw_text)
    isempty(s) && return ids
    for (id, frag) in _partition_specials(tk, s, parse_special)
        if id >= 0
            push!(ids, id)
            is_prev_special = true
        else
            t = (tk.add_space_prefix && is_prev_special) ? (" " * frag) : frag
            _spm_tokenize_fragment!(ids, tk, t)
            is_prev_special = false
        end
    end
    return ids
end

function _spm_token_bytes!(buf::Vector{UInt8}, tk::GGUFLlamaSPM, id::Integer)
    0 <= id < length(tk.tokens) ||
        error("decode: token id $id is outside the vocabulary of $(length(tk.tokens)) tokens")
    i = Int(id) + 1
    ty = tk.token_type[i]
    text = tk.tokens[i]
    if ty == _GGUF_TOK_BYTE
        push!(buf, _gemma4_byte_value(id, text))
    elseif ty == _GGUF_TOK_NORMAL || ty == _GGUF_TOK_USER || ty == _GGUF_TOK_CONTROL || ty == _GGUF_TOK_UNKNOWN
        append!(buf, codeunits(replace(text, _SPM_SPACE_STR => " ")))
    else
        error("decode: token id $id has type $ty (unused), which has no text")
    end
    return buf
end

"""
    decode(tk::GGUFLlamaSPM, ids) -> String

Concatenate text of `ids` as llama.cpp detokenizes SPM vocabularies: `▁` becomes
a space, BYTE tokens `<0xXX>` emit raw bytes, and special tokens emit verbatim.
"""
function decode(tk::GGUFLlamaSPM, ids::AbstractVector{<:Integer})::String
    buf = UInt8[]
    for id in ids
        _spm_token_bytes!(buf, tk, id)
    end
    return String(buf)
end

tokenizer_metadata(tk::GGUFLlamaSPM) = (
    kind=:gguf_llama_spm,
    vocab_size=length(tk.tokens),
    bos_token_id=tk.bos_token_id,
    eos_token_id=tk.eos_token_id,
    pad_token_id=tk.pad_token_id,
)

function _prompt_ids(tk::GGUFLlamaSPM, text::AbstractString)
    ids = encode(tk, text)
    if tk.add_bos && tk.bos_token_id !== nothing && (isempty(ids) || first(ids) != tk.bos_token_id)
        pushfirst!(ids, tk.bos_token_id)
    end
    return ids
end

export GGUFBPE, GGUFGemma4BPE, GGUFLlamaSPM, load_gguf_tokenizer, StreamDetokenizer, finish!

load_gguf_tokenizer(path::AbstractString) =
    _load_boundary(() -> _load_gguf_tokenizer_impl(path), :load_gguf_tokenizer)
