#include "common.h"
#include "dequantize.h"

#define MW_Q4K_BYTES 144
#define MW_Q6K_BYTES 210
#define MW_QK_K      256

#define MW_NCOLS 8
#define MW_KT    16
#define MW_TW    (MW_NCOLS*8)            // 64 columns per wave
#define MW_NV4   (MW_KT*MW_NCOLS/32)     // 4 float4 per lane on the B side
#define MW_KGRP  (MW_KT/4)               // 4 lanes share a B column
#define MW_CSTEP (MW_TW/MW_NV4)          // 16 columns apart
#define MW_BUF   (MW_KT*(64 + MW_TW))    // 2048 floats

// 16 bytes at an arbitrary byte offset: read the two aligned words that cover it and shift
static inline void mw_span16(device const uchar * p, uint al,
                             thread uint & w0, thread uint & w1,
                             thread uint & w2, thread uint & w3) {
    const device uint4 * q = (const device uint4 *) (p - al);
    const uint4 a = q[0], b = q[1];
    const ulong u0 = ((ulong) a.y << 32) | (ulong) a.x;
    const ulong u1 = ((ulong) a.w << 32) | (ulong) a.z;
    const ulong u2 = ((ulong) b.y << 32) | (ulong) b.x;
    const ulong u3 = ((ulong) b.w << 32) | (ulong) b.z;
    ulong lo, hi;
    if (al < 8u) {
        const uint s = al*8u;
        lo = s ? ((u0 >> s) | (u1 << (64u - s))) : u0;
        hi = s ? ((u1 >> s) | (u2 << (64u - s))) : u1;
    } else {
        const uint s = (al - 8u)*8u;
        lo = s ? ((u1 >> s) | (u2 << (64u - s))) : u1;
        hi = s ? ((u2 >> s) | (u3 << (64u - s))) : u2;
    }
    w0 = (uint) lo;         w1 = (uint) (lo >> 32);
    w2 = (uint) hi;         w3 = (uint) (hi >> 32);
}

// one 16-k panel of a q4_K row: nibbles into q[], the panel's (scale, min) into dsc/dbia
// q4_K panel split into issue and decode: the two 16-byte loads for panel i+1 are put on the bus
// before the fma loop of panel i and only turned into floats after it, so the wait sits behind a
// thousand fmas instead of in front of them. Measured 12288x1228x4096 q4_K, with the tile order
// already fixed: 2789 GFLOPS split, 2555 unsplit.
// fresh = the panel starts a 256-k super-block, so its 16-byte header has to be read; otherwise the
// header in registers is still the right one.  The header is a third of what a lane fetches per
// panel and it lives in the same 128-byte line as the value window, so this saves four bytes of
// instruction stream rather than four bytes of traffic -- measured +2.6% wide, +1.6% deep.
static inline void mw_issue_a4(device const char * wrow, int loop_k, bool fresh,
                               thread uint4 & h, thread uint4 & v) {
    const int bi = loop_k / MW_QK_K;
    const int j  = (loop_k % MW_QK_K) / 32;
    const int ko = loop_k % 32;
    device const uchar * blk = (device const uchar *) (wrow + (uint64_t) bi*MW_Q4K_BYTES);
    if (fresh) h = *(device const uint4 *) blk;
    v = *(device const uint4 *) (blk + 16 + 32*(j/2) + ko);
}

static inline void mw_decode_a4(uint4 h, uint4 v, int loop_k, bool rowok,
                                thread float & dsc, thread float & dbia, thread uchar * q) {
    const int j = (loop_k % MW_QK_K) / 32;

    const float d  = (float) as_type<half>((ushort) (h.x & 0xFFFFu));
    const float dm = (float) as_type<half>((ushort) (h.x >> 16));

    float sc, mn;
    if (j < 4) {
        const uint sj  = (h.y >> (8*j)) & 0xFFu;
        const uint sj4 = (h.z >> (8*j)) & 0xFFu;
        sc = (float) (sj  & 63u);
        mn = (float) (sj4 & 63u);
    } else {
        const int  o   = j - 4;
        const uint sj4 = (h.w >> (8*o)) & 0xFFu;
        const uint sjm = (h.y >> (8*o)) & 0xFFu;
        const uint sj  = (h.z >> (8*o)) & 0xFFu;
        sc = (float) ((sj4 & 0x0Fu) | ((sjm >> 6) << 4));
        mn = (float) ((sj4 >>    4) | ((sj  >> 6) << 4));
    }
    dsc  = rowok ? d*sc    : 0.f;
    dbia = rowok ? -dm*mn  : 0.f;

    const uint sh = (j & 1) ? 4u : 0u;
    v.x >>= sh; v.y >>= sh; v.z >>= sh; v.w >>= sh;
    q[ 0] = (uchar) (v.x & 0xFu);          q[ 1] = (uchar) ((v.x >>  8) & 0xFu);
    q[ 2] = (uchar) ((v.x >> 16) & 0xFu);  q[ 3] = (uchar) ((v.x >> 24) & 0xFu);
    q[ 4] = (uchar) (v.y & 0xFu);          q[ 5] = (uchar) ((v.y >>  8) & 0xFu);
    q[ 6] = (uchar) ((v.y >> 16) & 0xFu);  q[ 7] = (uchar) ((v.y >> 24) & 0xFu);
    q[ 8] = (uchar) (v.z & 0xFu);          q[ 9] = (uchar) ((v.z >>  8) & 0xFu);
    q[10] = (uchar) ((v.z >> 16) & 0xFu);  q[11] = (uchar) ((v.z >> 24) & 0xFu);
    q[12] = (uchar) (v.w & 0xFu);          q[13] = (uchar) ((v.w >>  8) & 0xFu);
    q[14] = (uchar) ((v.w >> 16) & 0xFu);  q[15] = (uchar) ((v.w >> 24) & 0xFu);
}

static inline void mw_load_a4(device const char * wrow, int loop_k, bool rowok,
                              thread float & dsc, thread float & dbia, thread uchar * q) {
    const int bi = loop_k / MW_QK_K;
    const int j  = (loop_k % MW_QK_K) / 32;   // 32-value group inside the super-block
    const int ko = loop_k % 32;               // half of that group
    device const uchar * blk = (device const uchar *) (wrow + (uint64_t) bi*MW_Q4K_BYTES);

    const uint4 h = *(device const uint4 *) blk;
    const float d  = (float) as_type<half>((ushort) (h.x & 0xFFFFu));
    const float dm = (float) as_type<half>((ushort) (h.x >> 16));

    float sc, mn;
    if (j < 4) {
        const uint sj  = (h.y >> (8*j)) & 0xFFu;
        const uint sj4 = (h.z >> (8*j)) & 0xFFu;
        sc = (float) (sj  & 63u);
        mn = (float) (sj4 & 63u);
    } else {
        const int  o   = j - 4;
        const uint sj4 = (h.w >> (8*o)) & 0xFFu;
        const uint sjm = (h.y >> (8*o)) & 0xFFu;
        const uint sj  = (h.z >> (8*o)) & 0xFFu;
        sc = (float) ((sj4 & 0x0Fu) | ((sjm >> 6) << 4));
        mn = (float) ((sj4 >>    4) | ((sj  >> 6) << 4));
    }
    dsc  = rowok ? d*sc    : 0.f;
    dbia = rowok ? -dm*mn  : 0.f;

    // 32 bytes carry 64 values: the low nibbles are the first 32, the high nibbles the next 32
    const int base = 16 + 32*(j/2) + ko;
    const uint sh  = (j & 1) ? 4u : 0u;

    uint4 v = *(device const uint4 *) (blk + base);
    v.x >>= sh; v.y >>= sh; v.z >>= sh; v.w >>= sh;
    q[ 0] = (uchar) (v.x & 0xFu);          q[ 1] = (uchar) ((v.x >>  8) & 0xFu);
    q[ 2] = (uchar) ((v.x >> 16) & 0xFu);  q[ 3] = (uchar) ((v.x >> 24) & 0xFu);
    q[ 4] = (uchar) (v.y & 0xFu);          q[ 5] = (uchar) ((v.y >>  8) & 0xFu);
    q[ 6] = (uchar) ((v.y >> 16) & 0xFu);  q[ 7] = (uchar) ((v.y >> 24) & 0xFu);
    q[ 8] = (uchar) (v.z & 0xFu);          q[ 9] = (uchar) ((v.z >>  8) & 0xFu);
    q[10] = (uchar) ((v.z >> 16) & 0xFu);  q[11] = (uchar) ((v.z >> 24) & 0xFu);
    q[12] = (uchar) (v.w & 0xFu);          q[13] = (uchar) ((v.w >>  8) & 0xFu);
    q[14] = (uchar) ((v.w >> 16) & 0xFu);  q[15] = (uchar) ((v.w >> 24) & 0xFu);
}

// the same panel of a q6_K row. Its 6-bit values live in two 128-byte halves that a 16-value
// span reaches through a byte-aligned window, and the value carries a +32 bias.
static inline void mw_load_a6(device const char * wrow, int loop_k, bool rowok,
                              thread float & dsc, thread float & dbia, thread uchar * q) {
    const int bi = loop_k / MW_QK_K;
    const int j  = (loop_k % MW_QK_K) / 32;
    const int ko = loop_k % 32;
    device const uchar * blk = (device const uchar *) (wrow + (uint64_t) bi*MW_Q6K_BYTES);

    const int gp = j >> 2;
    const int kk = ko;
    const int h  = ((j & 3) << 1) | (kk >> 4);
    const int qlo = 64*gp + 32*((h >> 1) & 1) + 16*(h & 1) + (kk & 15);
    const int qho = 128 + 32*gp + 16*(h & 1) + (kk & 15);
    const int qs  = 2*(h >> 1);
    const int nib = (h & 4) ? 4 : 0;

    const float d  = (float) *(device const half *) (blk + 208);
    const float sc = (float) *(device const char *) (blk + 192 + 8*gp + h);
    dsc  = rowok ? d*sc    : 0.f;
    dbia = rowok ? -32.f*dsc : 0.f;

    uint l0, l1, l2, l3, h0, h1, h2, h3;
    const uint al = (uint) ((uint64_t) blk & 15u);
    mw_span16(blk + qlo, al, l0, l1, l2, l3);
    mw_span16(blk + qho, al, h0, h1, h2, h3);
    const uint lw[4] = { l0, l1, l2, l3 };
    const uint hw[4] = { h0, h1, h2, h3 };
    #pragma unroll
    for (int i = 0; i < MW_KT; i++) {
        const uint qlb = (lw[i >> 2] >> (8*(i & 3))) & 0xFFu;
        const uint qhb = (hw[i >> 2] >> (8*(i & 3))) & 0xFFu;
        q[i] = (uchar) (((qlb >> nib) & 0xFu) | (((qhb >> qs) & 3u) << 4));
    }
}

template<int QT>
static inline void mw_load_a(device const char * wrow, int loop_k, bool rowok,
                             thread float & dsc, thread float & dbia, thread uchar * q) {
    if (QT == 1) mw_load_a6(wrow, loop_k, rowok, dsc, dbia, q);
    else         mw_load_a4(wrow, loop_k, rowok, dsc, dbia, q);
}

static inline void mw_store_a(threadgroup float * sa, const thread uchar * q, int arow,
                              float dsc, float dbia) {
    #pragma unroll
    for (int i = 0; i < MW_KT; i++) sa[i*64 + arow] = dsc*(float) q[i] + dbia;
}

static inline void mw_load_b(device const char * abase, uint64_t nb11, int r1, int loop_k,
                             int bcol0, int bkg, int ne1, thread float4 * bq) {
    #pragma unroll
    for (int i = 0; i < MW_NV4; i++) {
        const int col  = r1 + bcol0 + MW_CSTEP*i;
        const int acol = min(col, ne1 - 1);
        const float z  = col < ne1 ? 1.f : 0.f;
        device const float * src = (device const float *) (abase + nb11*(uint64_t) acol) + loop_k + bkg;
        bq[i] = *(device const float4 *) src * z;
    }
}

static inline void mw_store_b(threadgroup float * sb, const thread float4 * bq, int bkg,
                              int bcol0) {
    #pragma unroll
    for (int i = 0; i < MW_NV4; i++) {
        const int col = bcol0 + MW_CSTEP*i;
        sb[(bkg + 0)*MW_TW + col] = bq[i].x;
        sb[(bkg + 1)*MW_TW + col] = bq[i].y;
        sb[(bkg + 2)*MW_TW + col] = bq[i].z;
        sb[(bkg + 3)*MW_TW + col] = bq[i].w;
    }
}

template<int QT>
static inline void mw_tile(
        const constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup float * shmem,
        uint3 tgpig,
        uint3 tgpg,
        int tiitg) {

    const int ne00 = args.ne00;
    const int ne0  = args.ne0;
    const int ne1  = args.ne1;

    // same tile order as kernel_mul_mm_w64: row tiles in the inner loop, so one column tile's
    // activation panel is the thing that stays resident.
    int tg_x = tgpig.x;
    int tg_y = tgpig.y;
    {
        const uint blocks_x = tgpg.x;
        const uint blocks_y = tgpg.y;
        if (blocks_x > 1 && blocks_x < blocks_y) {
            const uint lin = tgpig.y*blocks_x + tgpig.x;
            tg_x = lin / blocks_y;
            tg_y = lin % blocks_y;
        }
    }

    const int r0 = tg_y*64;
    const int r1 = tg_x*MW_TW;

    const int im = tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t off0 = (uint64_t) (i12/args.r2)*args.nb02 + (uint64_t) (i13/args.r3)*args.nb03;
    device const char * wbase = src0 + off0;
    device const char * abase = src1 + (uint64_t) args.nb13*i13 + (uint64_t) args.nb12*i12;

    const int lane  = tiitg;
    const int row0  = 8*(lane >> 3);
    const int col0  = MW_NCOLS*(lane & 7);
    const int bkg   = 4*(lane & (MW_KGRP - 1));
    const int bcol0 = lane / MW_KGRP;

    const int  grow  = min(r0 + lane, ne0 - 1);
    const bool rowok = (r0 + lane) < ne0;
    device const char * wrow = wbase + (uint64_t) grow*args.nb01;

    threadgroup float * sa = shmem;
    threadgroup float * sb = sa + MW_KT*64;

    vec<float, 8> acc[MW_NCOLS];
    #pragma unroll
    for (int c = 0; c < MW_NCOLS; c++) acc[c] = 0.f;

    float dsc, dbia;
    uchar qa[MW_KT];
    float4 bq[MW_NV4];
    const int nb = ne00 / MW_KT;

    // q6_K keeps the one-piece load: its panel needs two byte-aligned windows plus the int8 scale,
    // which does not fit the same issue/decode split without costing more than it saves.
    constexpr bool SP = (QT == 0);
    uint4 rawH, rawV;

    if (SP) mw_issue_a4(wrow, 0, true, rawH, rawV);
    else    mw_load_a<QT>(wrow, 0, rowok, dsc, dbia, qa);
    mw_load_b(abase, args.nb11, r1, 0, bcol0, bkg, ne1, bq);
    if (SP) mw_decode_a4(rawH, rawV, 0, rowok, dsc, dbia, qa);
    mw_store_a(sa, qa, lane, dsc, dbia);
    mw_store_b(sb, bq, bkg, bcol0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < nb; i++) {
        const bool more = (i + 1) < nb;

        // the next panel's loads are issued before the fma loop below and decoded after it, so the
        // memory wait lands behind the arithmetic instead of in front of it
        if (more) {
            if (SP) mw_issue_a4(wrow, (i + 1)*MW_KT, (((i + 1) & (MW_QK_K/MW_KT - 1)) == 0), rawH, rawV);
            else    mw_load_a<QT>(wrow, (i + 1)*MW_KT, rowok, dsc, dbia, qa);
            mw_load_b(abase, args.nb11, r1, (i + 1)*MW_KT, bcol0, bkg, ne1, bq);
        }

        #pragma unroll
        for (int k = 0; k < MW_KT; k++) {
            const vec<float, 8> av = *(threadgroup const vec<float, 8> *) (sa + k*64 + row0);
            #pragma unroll
            for (int g = 0; g < MW_NCOLS/4; g++) {
                const float4 b = *(threadgroup const float4 *) (sb + k*MW_TW + col0 + 4*g);
                acc[4*g + 0] += av*b.x;
                acc[4*g + 1] += av*b.y;
                acc[4*g + 2] += av*b.z;
                acc[4*g + 3] += av*b.w;
            }
        }

        if (more) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (SP) mw_decode_a4(rawH, rawV, (i + 1)*MW_KT, rowok, dsc, dbia, qa);
            mw_store_a(sa, qa, lane, dsc, dbia);
            mw_store_b(sb, bq, bkg, bcol0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float * D = (device float *) dst + (int64_t) im*ne1*ne0 + r0;
    #pragma unroll
    for (int c = 0; c < MW_NCOLS; c++) {
        const int col = r1 + col0 + c;
        if (col >= ne1) continue;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int row = row0 + r;
            if (r0 + row < ne0) D[row + (int64_t) col*ne0] = acc[c][r];
        }
    }
}

#define MW_KERNEL(NAME, QT)                                                         \
kernel void NAME(                                                                   \
        constant ggml_metal_kargs_mul_mm & args,                                    \
        device const char * src0,                                                   \
        device const char * src1,                                                   \
        device       char * dst,                                                    \
        threadgroup  char * shmem [[threadgroup(0)]],                               \
        uint3  tgpig[[threadgroup_position_in_grid]],                               \
        uint3  tgpg[[threadgroups_per_grid]],                                       \
        ushort tiitg[[thread_index_in_threadgroup]]) {                              \
    if (tiitg >= 64) return;                                                        \
    mw_tile<QT>(args, src0, src1, dst, (threadgroup float *) shmem,                  \
                tgpig, tgpg, (int) tiitg);                                          \
}

MW_KERNEL(kernel_mul_mm_mw,  0)
MW_KERNEL(kernel_mul_mm_mw6, 1)
