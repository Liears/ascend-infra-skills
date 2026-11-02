/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_decode_csa_fast_kernel.h
 * \brief Fast decode-only CSA kernel for DeepSeek V4.1 DSA on ascend910b (arch22).
 *
 * v5：2×MM1(N=320) + 1×MM2(K=640)，MM 调用 10→3、握手 20→5。
 * 背景：v4 的单次 MM1(N=640) 在本栈不可靠（wsMm1 跨构建漂移为噪声、构建内确定，
 * diag7/8/9 实证）；N=128（v2.1）已证稳定。v5 取 N=320 中间档验证 N 上限。
 * gather/wsKv 复用 v4 已证代码（640 列全物化，双 AIV 列 320/320 分工）。
 */

#ifndef SPARSE_FLASH_MLA_DECODE_CSA_FAST_KERNEL_H
#define SPARSE_FLASH_MLA_DECODE_CSA_FAST_KERNEL_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "sparse_flash_mla_decode_common_arch22.h"

using namespace AscendC;

namespace SMLADKernel {

constexpr uint32_t SMLAD_FAST_D = 512;
constexpr uint32_t SMLAD_FAST_H = 16;
constexpr uint32_t SMLAD_FAST_HH = 8;
constexpr uint32_t SMLAD_FAST_W = 128;
constexpr uint32_t SMLAD_FAST_K = 512;
constexpr uint32_t SMLAD_FAST_COLS = 640;
constexpr uint32_t SMLAD_FAST_COLSH = 320;              // 每 AIV 列数
constexpr uint32_t SMLAD_FAST_GB = 64;                  // gather 批大小
constexpr uint32_t SMLAD_FAST_NGB = SMLAD_FAST_COLSH / SMLAD_FAST_GB; // 5
constexpr uint32_t SMLAD_FAST_NCH = 2;                  // MM1 分块数
constexpr uint32_t SMLAD_FAST_BC = SMLAD_FAST_COLS / SMLAD_FAST_NCH;  // 320
constexpr uint32_t SMLAD_FAST_ROWE = SMLAD_FAST_H * SMLAD_FAST_COLS;     // 10240
constexpr uint32_t SMLAD_FAST_ROWEH = SMLAD_FAST_HH * SMLAD_FAST_COLS;   // 5120
constexpr uint32_t SMLAD_FAST_BCE = SMLAD_FAST_H * SMLAD_FAST_BC;        // 5120
constexpr uint32_t SMLAD_FAST_BCEH = SMLAD_FAST_HH * SMLAD_FAST_BC;      // 2560
constexpr uint32_t SMLAD_FAST_ACCE = SMLAD_FAST_H * SMLAD_FAST_D;        // 8192
constexpr uint32_t SMLAD_FAST_ACCEH = SMLAD_FAST_HH * SMLAD_FAST_D;      // 4096
constexpr uint32_t SMLAD_FAST_KVE = SMLAD_FAST_COLS * SMLAD_FAST_D;      // 327680
constexpr uint32_t SMLAD_FAST_KVGB = SMLAD_FAST_GB * SMLAD_FAST_D;       // 32768
constexpr float SMLAD_FAST_NEG_MAX = -3.402823466e+38F;

// 跨核旗标（tag 2..9）
constexpr uint32_t SMLAD_FAST_F_KV_READY = 2;
constexpr uint32_t SMLAD_FAST_F_MM1_DONE = 4;           // AIC 已写 wsMm1（两块都完成）
constexpr uint32_t SMLAD_FAST_F_P_READY = 6;
constexpr uint32_t SMLAD_FAST_F_MM2_DONE = 8;

template <typename SMLADT>
class SparseFlashMlaDecodeCsaFast {
public:
    using Q_T = typename SMLADT::queryType;
    using KV_T = typename SMLADT::kvType;
    using OUT_T = typename SMLADT::outputType;
    using T = float;

    __aicore__ inline SparseFlashMlaDecodeCsaFast() {}

    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *oriKV, __gm__ uint8_t *cmpKV,
                                __gm__ uint8_t *oriSparseIndices, __gm__ uint8_t *cmpSparseIndices,
                                __gm__ uint8_t *oriBlockTable, __gm__ uint8_t *cmpBlockTable,
                                __gm__ uint8_t *cuSeqlensQ, __gm__ uint8_t *cuSeqlensOriKv,
                                __gm__ uint8_t *cuSeqlensCmpKv, __gm__ uint8_t *seqUsedQ,
                                __gm__ uint8_t *seqUsedKV, __gm__ uint8_t *seqUsedCmpKV,
                                __gm__ uint8_t *cmpResidualKV, __gm__ uint8_t *oriTopkLength,
                                __gm__ uint8_t *cmpTopkLength, __gm__ uint8_t *sinks, __gm__ uint8_t *metadata,
                                __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                                const SparseFlashMlaDecodeTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
                                TPipe *tPipe);

    __aicore__ inline void Process();

private:
    using ATypeNd = matmul::MatmulType<TPosition::GM, CubeFormat::ND, Q_T, false>;
    using BTypeMm1 = matmul::MatmulType<TPosition::GM, CubeFormat::ND, KV_T, true>;    // KV^T
    using BTypeMm2 = matmul::MatmulType<TPosition::GM, CubeFormat::ND, KV_T, false>;
    using CTypeF32 = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>;
    static constexpr MatmulConfig smladFastMmCfg{false, false, true, 0, 0, 0, false, false, false, false, false, 0,
                                                 0, 0, 0, 0, 0, 0, true};
    using Mm1T = matmul::MatmulImpl<ATypeNd, BTypeMm1, CTypeF32, CTypeF32, smladFastMmCfg>;
    using Mm2T = matmul::MatmulImpl<ATypeNd, BTypeMm2, CTypeF32, CTypeF32, smladFastMmCfg>;
    Mm1T mm1;
    Mm2T mm2;

    __aicore__ inline void RunCube(uint32_t token);
    __aicore__ inline void RunVector(uint32_t token);
    __aicore__ inline uint32_t ReqOfToken(uint32_t token);
    __aicore__ inline void GatherAll(uint32_t token);
    __aicore__ inline void SoftmaxFull();
    __aicore__ inline void Finalize(uint32_t token);

    const SparseFlashMlaDecodeTilingData *__restrict tilingData = nullptr;
    TPipe *pipe = nullptr;
    uint32_t aiCoreIdx = 0;
    uint32_t subBlk = 0;
    uint32_t numAic = 1;
    uint32_t bSize = 1;
    float smScale = 1.0f;
    int64_t oriKvStride0 = 0;
    int64_t cmpKvStride0 = 0;
    uint32_t oriMaxBlk = 0;
    uint32_t cmpMaxBlk = 0;
    bool hasSinks = false;
    event_t evM2V;
    event_t evV3;
    event_t ev23;
    event_t ev32;
    event_t evV2;
    event_t evFixM;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> oriKvGm;
    GlobalTensor<KV_T> cmpKvGm;
    GlobalTensor<int32_t> obtGm;
    GlobalTensor<int32_t> cbtGm;
    GlobalTensor<int32_t> topkGm;
    GlobalTensor<int32_t> cuQGm;
    GlobalTensor<int32_t> seqOriGm;
    GlobalTensor<int32_t> seqCmpGm;
    GlobalTensor<T> sinksGm;
    GlobalTensor<OUT_T> outGm;

    GlobalTensor<KV_T> wsKvGm;   // [COLS*D]
    GlobalTensor<T> wsMm1Gm;     // [H*COLS]（两块拼接写入）
    GlobalTensor<KV_T> wsPGm;    // [H*COLS]
    GlobalTensor<T> wsMm2Gm;     // [H*D]

    // AIV UB（Init 一次性分配）
    TBuf<> kvBuf;
    TBuf<> mm1Buf;
    TBuf<> pBuf;
    TBuf<> mm2Buf;
    TBuf<> maskBuf;
    TBuf<> mask2dBuf;
    TBuf<> tmpBuf;
    LocalTensor<KV_T> kvUb;      // 64KB：gather 批缓冲
    LocalTensor<T> mm1Ub;        // 20KB+尾
    LocalTensor<KV_T> pUb;       // 10KB
    LocalTensor<T> mm2Ub;        // 16KB：mm2 读回 / out 复用
    LocalTensor<T> maskBatchUb;  // 64 f32
    LocalTensor<T> mask2dUb;     // 20KB：列屏蔽→行移位复用
    LocalTensor<T> tmpUb;        // 2KB
    LocalTensor<T> sinkUb;       // 8 f32（mm1 尾部）
};

// ============================================================ Init
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *oriKV, __gm__ uint8_t *cmpKV, __gm__ uint8_t *oriSparseIndices,
    __gm__ uint8_t *cmpSparseIndices, __gm__ uint8_t *oriBlockTable, __gm__ uint8_t *cmpBlockTable,
    __gm__ uint8_t *cuSeqlensQ, __gm__ uint8_t *cuSeqlensOriKv, __gm__ uint8_t *cuSeqlensCmpKv,
    __gm__ uint8_t *seqUsedQ, __gm__ uint8_t *seqUsedKV, __gm__ uint8_t *seqUsedCmpKV,
    __gm__ uint8_t *cmpResidualKV, __gm__ uint8_t *oriTopkLength, __gm__ uint8_t *cmpTopkLength,
    __gm__ uint8_t *sinks, __gm__ uint8_t *metadata, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse,
    __gm__ uint8_t *workspace, const SparseFlashMlaDecodeTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
    TPipe *tPipe)
{
    tilingData = tiling;
    pipe = tPipe;
    if ASCEND_IS_AIV {
        const uint32_t idx = GetBlockIdx();
        subBlk = idx & 1U;
        aiCoreIdx = idx / 2;
    } else {
        subBlk = 0;
        aiCoreIdx = GetBlockIdx();
    }
    numAic = tiling->fastParams.numAic;
    bSize = tiling->baseParams.batchSize;
    smScale = tiling->baseParams.softmaxScale;
    oriKvStride0 = tiling->baseParams.oriKvStride0;
    cmpKvStride0 = tiling->cmpParams.cmpKvStride0;
    oriMaxBlk = tiling->baseParams.oriMaxBlockNumPerBatch;
    cmpMaxBlk = tiling->cmpParams.cmpMaxBlockNumPerBatch;
    hasSinks = (sinks != nullptr);

    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    oriKvGm.SetGlobalBuffer((__gm__ KV_T *)oriKV);
    cmpKvGm.SetGlobalBuffer((__gm__ KV_T *)cmpKV);
    obtGm.SetGlobalBuffer((__gm__ int32_t *)oriBlockTable);
    cbtGm.SetGlobalBuffer((__gm__ int32_t *)cmpBlockTable);
    topkGm.SetGlobalBuffer((__gm__ int32_t *)cmpSparseIndices);
    cuQGm.SetGlobalBuffer((__gm__ int32_t *)cuSeqlensQ, bSize + 1);
    seqOriGm.SetGlobalBuffer((__gm__ int32_t *)seqUsedKV, bSize);
    seqCmpGm.SetGlobalBuffer((__gm__ int32_t *)seqUsedCmpKV, bSize);
    if (hasSinks) {
        sinksGm.SetGlobalBuffer((__gm__ T *)sinks, SMLAD_FAST_H);
    }
    outGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);

    __gm__ uint8_t *user = GetUserWorkspace(workspace);
    const uint32_t totalQ = tiling->fastParams.totalQTokens;
    constexpr uint64_t kvB = (uint64_t)SMLAD_FAST_KVE * sizeof(KV_T);      // 640KB
    constexpr uint64_t mm1B = (uint64_t)SMLAD_FAST_ROWE * sizeof(T);       // 40KB
    constexpr uint64_t pB = (uint64_t)SMLAD_FAST_ROWE * sizeof(KV_T);      // 20KB
    constexpr uint64_t mm2B = (uint64_t)SMLAD_FAST_ACCE * sizeof(T);       // 32KB
    const uint64_t mm1Base = (uint64_t)totalQ * kvB;
    const uint64_t pBase = mm1Base + (uint64_t)totalQ * mm1B;
    const uint64_t mm2Base = pBase + (uint64_t)totalQ * pB;
    wsKvGm.SetGlobalBuffer((__gm__ KV_T *)(user), (uint64_t)totalQ * SMLAD_FAST_KVE);
    wsMm1Gm.SetGlobalBuffer((__gm__ T *)(user + mm1Base), (uint64_t)totalQ * SMLAD_FAST_ROWE);
    wsPGm.SetGlobalBuffer((__gm__ KV_T *)(user + pBase), (uint64_t)totalQ * SMLAD_FAST_ROWE);
    wsMm2Gm.SetGlobalBuffer((__gm__ T *)(user + mm2Base), (uint64_t)totalQ * SMLAD_FAST_ACCE);

    if ASCEND_IS_AIC {
        mm1.Init(&tiling->fastParams.mm1Tiling, tPipe);
        mm2.Init(&tiling->fastParams.mm2Tiling, tPipe);
        evFixM = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_M));
    } else {
        pipe->InitBuffer(kvBuf, SMLAD_FAST_KVGB * sizeof(KV_T));
        pipe->InitBuffer(mm1Buf, (SMLAD_FAST_ROWEH + 64) * sizeof(T));
        pipe->InitBuffer(pBuf, SMLAD_FAST_ROWEH * sizeof(KV_T));
        pipe->InitBuffer(mm2Buf, SMLAD_FAST_ACCEH * sizeof(T));
        pipe->InitBuffer(maskBuf, SMLAD_FAST_GB * sizeof(T) + 32);
        pipe->InitBuffer(mask2dBuf, SMLAD_FAST_ROWEH * sizeof(T));
        pipe->InitBuffer(tmpBuf, 2048);
        kvUb = kvBuf.Get<KV_T>();
        mm1Ub = mm1Buf.Get<T>();
        pUb = pBuf.Get<KV_T>();
        mm2Ub = mm2Buf.Get<T>();
        maskBatchUb = maskBuf.Get<T>();
        mask2dUb = mask2dBuf.Get<T>();
        tmpUb = tmpBuf.Get<T>();
        sinkUb = mm1Ub[SMLAD_FAST_ROWEH];
    }
}

template <typename SMLADT>
__aicore__ inline uint32_t SparseFlashMlaDecodeCsaFast<SMLADT>::ReqOfToken(uint32_t token)
{
    for (uint32_t b = 0; b < bSize; b++) {
        int32_t lo = cuQGm.GetValue(b);
        int32_t hi = cuQGm.GetValue(b + 1);
        if ((int32_t)token >= lo && (int32_t)token < hi) {
            return b;
        }
    }
    return bSize - 1;
}

// ============================================================ AIC：2×MM1 + 1×MM2
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::RunCube(uint32_t token)
{
    const uint64_t qOff = (uint64_t)token * SMLAD_FAST_ACCE;
    const uint64_t kvOff = (uint64_t)token * SMLAD_FAST_KVE;

    CrossCoreWaitFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_MTE3>(SMLAD_FAST_F_KV_READY);
    for (uint32_t c = 0; c < SMLAD_FAST_NCH; c++) {
        mm1.SetOrgShape(SMLAD_FAST_H, SMLAD_FAST_BC, SMLAD_FAST_D);
        mm1.SetSingleShape(SMLAD_FAST_H, SMLAD_FAST_BC, SMLAD_FAST_D);
        mm1.SetTensorA(queryGm[qOff], false);
        mm1.SetTensorB(wsKvGm[kvOff + (uint64_t)c * SMLAD_FAST_BC * SMLAD_FAST_D], true);
        mm1.template IterateAll<false>(wsMm1Gm[(uint64_t)token * SMLAD_FAST_ROWE + (uint64_t)c * SMLAD_FAST_BCE], 0);
        SetFlag<HardEvent::FIX_M>(evFixM);   // 等 fixpipe 落盘（官方 ComputeMm1 同款握手）
        WaitFlag<HardEvent::FIX_M>(evFixM);
    }
    CrossCoreSetFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_FIX>(SMLAD_FAST_F_MM1_DONE);

    CrossCoreWaitFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_MTE3>(SMLAD_FAST_F_P_READY);
    mm2.SetOrgShape(SMLAD_FAST_H, SMLAD_FAST_D, SMLAD_FAST_COLS);
    mm2.SetSingleShape(SMLAD_FAST_H, SMLAD_FAST_D, SMLAD_FAST_COLS);
    mm2.SetTensorA(wsPGm[(uint64_t)token * SMLAD_FAST_ROWE], false);
    mm2.SetTensorB(wsKvGm[kvOff], false);
    mm2.template IterateAll<false>(wsMm2Gm[(uint64_t)token * SMLAD_FAST_ACCE], 0);
    SetFlag<HardEvent::FIX_M>(evFixM);
    WaitFlag<HardEvent::FIX_M>(evFixM);
    CrossCoreSetFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_FIX>(SMLAD_FAST_F_MM2_DONE);
}

// ============================================================ AIV: gather 320 列（5 批过 UB）
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::GatherAll(uint32_t token)
{
    const uint32_t b = ReqOfToken(token);
    const int32_t cuLo = cuQGm.GetValue(b);
    const int32_t actS1 = cuQGm.GetValue(b + 1) - cuLo;
    const int32_t actS2 = seqOriGm.GetValue(b);
    const int32_t actCmpS2 = seqCmpGm.GetValue(b);
    const int32_t tokenInReq = (int32_t)token - cuLo;
    const uint64_t kvBase = (uint64_t)token * SMLAD_FAST_KVE + (uint64_t)subBlk * SMLAD_FAST_COLSH * SMLAD_FAST_D;

    DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen = SMLAD_FAST_D * sizeof(KV_T);
    cp.srcStride = 0;
    cp.dstStride = 0;
    DataCopyPadExtParams<KV_T> pad{false, 0, 0, 0};

    Duplicate(mask2dUb, (T)0, SMLAD_FAST_ROWEH);
    SetFlag<HardEvent::V_MTE2>(evV2);
    WaitFlag<HardEvent::V_MTE2>(evV2);

    for (uint32_t g = 0; g < SMLAD_FAST_NGB; g++) {
        if (g > 0) {
            SetFlag<HardEvent::MTE3_MTE2>(ev32); // 前批拷出完成 → 本批 gather 复用 kvUb
            WaitFlag<HardEvent::MTE3_MTE2>(ev32);
        }
        Duplicate(maskBatchUb, (T)0, SMLAD_FAST_GB);
        SetFlag<HardEvent::V_MTE2>(evV2);
        WaitFlag<HardEvent::V_MTE2>(evV2);
        uint32_t nInvalid = 0;
        for (uint32_t j = 0; j < SMLAD_FAST_GB; j++) {
            const uint32_t col = subBlk * SMLAD_FAST_COLSH + g * SMLAD_FAST_GB + j;
            int64_t elemOff = -1;
            if (col < SMLAD_FAST_W) {
                const int32_t pos = actS2 - actS1 + tokenInReq;
                const int32_t o = pos - (int32_t)(SMLAD_FAST_W - 1) + (int32_t)col;
                if (o >= 0 && o <= pos) {
                    const int32_t blk =
                        obtGm.GetValue((uint64_t)b * oriMaxBlk + (uint64_t)(o / (int32_t)SMLAD_FAST_W));
                    if (blk >= 0) {
                        elemOff = (int64_t)blk * oriKvStride0 + (int64_t)(o % (int32_t)SMLAD_FAST_W) * SMLAD_FAST_D;
                    }
                }
                if (elemOff >= 0) {
                    DataCopyPad(kvUb[(uint64_t)j * SMLAD_FAST_D], oriKvGm[elemOff], cp, pad);
                }
            } else {
                const int32_t idx = topkGm.GetValue((uint64_t)token * SMLAD_FAST_K + (col - SMLAD_FAST_W));
                if (idx >= 0 && idx < actCmpS2) {
                    const int32_t blk =
                        cbtGm.GetValue((uint64_t)b * cmpMaxBlk + (uint64_t)(idx / (int32_t)SMLAD_FAST_W));
                    if (blk >= 0) {
                        elemOff = (int64_t)blk * cmpKvStride0 + (int64_t)(idx % (int32_t)SMLAD_FAST_W) * SMLAD_FAST_D;
                    }
                }
                if (elemOff >= 0) {
                    DataCopyPad(kvUb[(uint64_t)j * SMLAD_FAST_D], cmpKvGm[elemOff], cp, pad);
                }
            }
            if (elemOff < 0) {
                maskBatchUb.SetValue(j, SMLAD_FAST_NEG_MAX);
                nInvalid++;
            }
        }
        if (nInvalid > 0) {
            for (uint32_t j = 0; j < SMLAD_FAST_GB; j++) {
                if (maskBatchUb.GetValue(j) < 0) {
                    Duplicate(kvUb[(uint64_t)j * SMLAD_FAST_D], (KV_T)0, SMLAD_FAST_D);
                }
            }
            SetFlag<HardEvent::V_MTE3>(evV3);
            WaitFlag<HardEvent::V_MTE3>(evV3);
        }
        SetFlag<HardEvent::MTE2_MTE3>(ev23);
        WaitFlag<HardEvent::MTE2_MTE3>(ev23);
        DataCopy(wsKvGm[kvBase + (uint64_t)g * SMLAD_FAST_KVGB], kvUb, SMLAD_FAST_KVGB);
        // 屏蔽批广播（标量 SetValue→向量 Adds 已知竞争，稀疏无效列路径挂账）
        SetFlag<HardEvent::V_MTE3>(evV3);
        WaitFlag<HardEvent::V_MTE3>(evV3);
        for (uint32_t h = 0; h < SMLAD_FAST_HH; h++) {
            Adds(mask2dUb[h * SMLAD_FAST_COLS + subBlk * SMLAD_FAST_COLSH + g * SMLAD_FAST_GB], maskBatchUb, (T)0,
                 SMLAD_FAST_GB);
        }
    }
    CrossCoreSetFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_MTE3>(SMLAD_FAST_F_KV_READY);
}

// ============================================================ AIV: 单趟 softmax（8 行 × 640 列）
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::SoftmaxFull()
{
    constexpr uint32_t nRow = SMLAD_FAST_HH;
    constexpr uint32_t nCol = SMLAD_FAST_COLS;
    LocalTensor<T> mm1 = mm1Ub;

    Muls(mm1, mm1, smScale, SMLAD_FAST_ROWEH);
    Add(mm1, mm1, mask2dUb, SMLAD_FAST_ROWEH); // 列屏蔽在此消费
    T rowMax[nRow];
    for (uint32_t h = 0; h < nRow; h++) {
        LocalTensor<T> row = mm1[h * nCol];
        Max(tmpUb, row, row[nCol / 2], nCol / 2); // 640→320（count 均 8 倍数）
        Max(tmpUb, tmpUb, tmpUb[160], 160);
        Max(tmpUb, tmpUb, tmpUb[80], 80);
        Max(tmpUb, tmpUb, tmpUb[40], 40);        // →40，余标量
        T m = tmpUb.GetValue(0);
        for (uint32_t e = 1; e < 40; e++) {
            T v = tmpUb.GetValue(e);
            if (v > m) {
                m = v;
            }
        }
        rowMax[h] = m;
        Duplicate(mask2dUb[h * nCol], -m, nCol); // mask 已消费，复用为行移位
    }
    Add(mm1, mm1, mask2dUb, SMLAD_FAST_ROWEH);
    Exp(mm1, mm1, SMLAD_FAST_ROWEH);
    for (uint32_t h = 0; h < nRow; h++) {
        LocalTensor<T> row = mm1[h * nCol];
        Add(tmpUb, row, row[nCol / 2], nCol / 2);
        Add(tmpUb, tmpUb, tmpUb[160], 160);
        Add(tmpUb, tmpUb, tmpUb[80], 80);
        Add(tmpUb, tmpUb, tmpUb[40], 40);
        T s = (T)0;
        for (uint32_t e = 0; e < 40; e++) {
            s = s + tmpUb.GetValue(e);
        }
        mask2dUb.SetValue(h * nCol, s);          // 行和暂存（标量读回）
    }
    for (uint32_t h = 0; h < nRow; h++) {
        mask2dUb.SetValue(h * nCol + 1, rowMax[h]); // 行 max 暂存
    }
    Cast(pUb, mm1, RoundMode::CAST_RINT, SMLAD_FAST_ROWEH);
}

// ============================================================ AIV: 收尾（8 行）
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::Finalize(uint32_t token)
{
    constexpr uint32_t nCol = SMLAD_FAST_COLS;
    for (uint32_t h = 0; h < SMLAD_FAST_HH; h++) {
        const T sum = mask2dUb.GetValue(h * nCol);
        const T m = mask2dUb.GetValue(h * nCol + 1);
        const T sink = sinkUb.GetValue(h);
        Duplicate(tmpUb, sink - m, 8); // 标量经立即数通道
        Exp(tmpUb, tmpUb, 8);
        const T den = sum + tmpUb.GetValue(0);
        const T inv = (den > (T)0) ? ((T)1 / den) : (T)0;
        Muls(mm2Ub[h * SMLAD_FAST_D], mm2Ub[h * SMLAD_FAST_D], inv, SMLAD_FAST_D);
    }
    LocalTensor<OUT_T> outUb = mm2Ub.template ReinterpretCast<OUT_T>(); // 前 8KB 复用
    SetFlag<HardEvent::V_MTE2>(evV2);
    WaitFlag<HardEvent::V_MTE2>(evV2);
    Cast(outUb, mm2Ub, RoundMode::CAST_RINT, SMLAD_FAST_ACCEH);
    SetFlag<HardEvent::V_MTE3>(evV3);
    WaitFlag<HardEvent::V_MTE3>(evV3);
    DataCopy(outGm[(uint64_t)token * SMLAD_FAST_ACCE + (uint64_t)subBlk * SMLAD_FAST_ACCEH], outUb,
             SMLAD_FAST_ACCEH);
}

// ============================================================ AIV 主流程
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::RunVector(uint32_t token)
{
    evM2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    evV3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    ev23 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    ev32 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    evV2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));

    if (hasSinks) {
        DataCopy(sinkUb, sinksGm[(uint64_t)subBlk * SMLAD_FAST_HH], SMLAD_FAST_HH);
        SetFlag<HardEvent::MTE2_V>(evM2V);
        WaitFlag<HardEvent::MTE2_V>(evM2V);
    } else {
        Duplicate(sinkUb, (T)0, SMLAD_FAST_HH);
    }

    GatherAll(token);
    CrossCoreWaitFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_FIX>(SMLAD_FAST_F_MM1_DONE);
    DataCopy(mm1Ub, wsMm1Gm[(uint64_t)token * SMLAD_FAST_ROWE + (uint64_t)subBlk * SMLAD_FAST_ROWEH],
             SMLAD_FAST_ROWEH);
    SetFlag<HardEvent::MTE2_V>(evM2V);
    WaitFlag<HardEvent::MTE2_V>(evM2V);
    SoftmaxFull();
    SetFlag<HardEvent::V_MTE3>(evV3);
    WaitFlag<HardEvent::V_MTE3>(evV3);
    DataCopy(wsPGm[(uint64_t)token * SMLAD_FAST_ROWE + (uint64_t)subBlk * SMLAD_FAST_ROWEH], pUb,
             SMLAD_FAST_ROWEH);
    CrossCoreSetFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_MTE3>(SMLAD_FAST_F_P_READY);

    CrossCoreWaitFlag<ConstInfo::SMLAD_SYNC_MODE2, PIPE_FIX>(SMLAD_FAST_F_MM2_DONE);
    DataCopy(mm2Ub, wsMm2Gm[(uint64_t)token * SMLAD_FAST_ACCE + (uint64_t)subBlk * SMLAD_FAST_ACCEH],
             SMLAD_FAST_ACCEH);
    SetFlag<HardEvent::MTE2_V>(evM2V);
    WaitFlag<HardEvent::MTE2_V>(evM2V);
    Finalize(token);

    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(evM2V);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(evV3);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(ev23);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(ev32);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(evV2);
}

// ============================================================ Process
template <typename SMLADT>
__aicore__ inline void SparseFlashMlaDecodeCsaFast<SMLADT>::Process()
{
    const uint32_t totalQ = tilingData->fastParams.totalQTokens;
    const uint32_t step = (numAic == 0U) ? 1U : numAic;
    if ASCEND_IS_AIV {
        for (uint32_t t = aiCoreIdx; t < totalQ; t += step) {
            RunVector(t);
        }
    } else {
        for (uint32_t t = aiCoreIdx; t < totalQ; t += step) {
            RunCube(t);
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::FIX_M>(evFixM);
    }
}

} // namespace SMLADKernel
#endif // SPARSE_FLASH_MLA_DECODE_CSA_FAST_KERNEL_H
