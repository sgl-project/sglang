def _build_rot_kernel(triton,lang):
    global tl,read_block,write_block,rotate,stripe
    tl=lang

    @triton.jit
    def read_block(p,stride,col:tl.constexpr,T:tl.constexpr,C:tl.constexpr):
        ptr=tl.make_block_ptr(p,shape=(T,128),strides=(stride,1),offsets=(0,col),
                              block_shape=(T,C),order=(1,0))
        return tl.load(ptr)

    @triton.jit
    def write_block(p,value,col:tl.constexpr,T:tl.constexpr,C:tl.constexpr):
        ptr=tl.make_block_ptr(p,shape=(T,128),strides=(256,1),offsets=(0,col),
                              block_shape=(T,C),order=(1,0))
        tl.store(ptr,value)

    @triton.jit
    def rotate(src,dst,stride,c,s,start:tl.constexpr,T:tl.constexpr,C:tl.constexpr):
        left=read_block(src,stride,start,T,C).to(tl.float32)
        right=read_block(src,stride,start+48,T,C).to(tl.float32)
        write_block(dst,(left*c+(-right)*s).to(tl.bfloat16),start,T,C)
        write_block(dst,(right*c+left*s).to(tl.bfloat16),start+48,T,C)

    @triton.jit
    def stripe(q,k,tab,oq,ok,stride,start:tl.constexpr,T:tl.constexpr,C:tl.constexpr):
        cp=tl.make_block_ptr(tab,shape=(T,96),strides=(96,1),offsets=(0,start),
                             block_shape=(T,C),order=(1,0))
        sp=tl.make_block_ptr(tab,shape=(T,96),strides=(96,1),offsets=(0,start+48),
                             block_shape=(T,C),order=(1,0))
        c=tl.load(cp).to(tl.float32)
        s=tl.load(sp).to(tl.float32)
        rotate(q,oq,stride,c,s,start,T,C)
        rotate(k,ok,stride,c,s,start,T,C)

    @triton.jit
    def kernel(q,k,table,oq,ok,rows,stride,T:tl.constexpr,WORK:tl.constexpr):
        blocks=rows//T
        for idx in range(tl.program_id(0),blocks*(stride//128),WORK):
            head=idx//blocks
            row=(idx%blocks)*T
            src=row*stride+head*128
            dst=((head//2)*rows+row)*256+(head%2)*128
            stripe(q+src,k+src,table+row*96,oq+dst,ok+dst,stride,0,T,32)
            stripe(q+src,k+src,table+row*96,oq+dst,ok+dst,stride,32,T,16)
            write_block(oq+dst,read_block(q+src,stride,96,T,32),96,T,32)
            write_block(ok+dst,read_block(k+src,stride,96,T,32),96,T,32)

    @triton.jit
    def kernel_v(q,k,v,table,oq,ok,ov,rows,stride,T:tl.constexpr,WORK:tl.constexpr):
        blocks=rows//T
        for idx in range(tl.program_id(0),blocks*(stride//128),WORK):
            head=idx//blocks
            row=(idx%blocks)*T
            src=row*stride+head*128
            dst=((head//2)*rows+row)*256+(head%2)*128
            stripe(q+src,k+src,table+row*96,oq+dst,ok+dst,stride,0,T,32)
            stripe(q+src,k+src,table+row*96,oq+dst,ok+dst,stride,32,T,16)
            write_block(oq+dst,read_block(q+src,stride,96,T,32),96,T,32)
            write_block(ok+dst,read_block(k+src,stride,96,T,32),96,T,32)
            write_block(ov+dst,read_block(v+src,stride,0,T,128),0,T,128)
    return kernel,kernel_v


_ROT = True
_LASER = os.getenv("MINIMAX_H3_LASER", "1") == "1"
_LASER_V6 = os.getenv("MINIMAX_H3_LASER_V6", "1") == "1"
_QKV_OVERLAP = os.getenv("MINIMAX_H3_QKV_OVERLAP", "0") == "1"
_XPIPE = os.getenv("MINIMAX_H3_XPIPE", "1") == "1"
_NZ = 29
_ROT_AUX_STREAMS = {}


def _get_rot_aux_stream(device):
    key = device.index
    s = _ROT_AUX_STREAMS.get(key)
    if s is None:
        try:
            from . import _minimax_equal4 as _eq4
            s = _eq4._get_aux_stream(device)
        except Exception:
            s = torch.npu.Stream(device=device)
        _ROT_AUX_STREAMS[key] = s
    return s


def _build_laser_kernels(triton, lang):
    global tl
    tl = lang

    @triton.jit
    def laser_qk_row_pack(
        x_ptr, w_ptr, tab_ptr, ox_ptr,
        row_off, n_blocks, padded, eps: tl.constexpr, qk_scale: tl.constexpr,
        T: tl.constexpr, H_GRP: tl.constexpr, WORK: tl.constexpr,
    ):
        c32 = tl.arange(0, 32)
        c16 = tl.arange(0, 16)
        w0 = tl.load(w_ptr + c32).to(tl.float32)
        w1 = tl.load(w_ptr + 32 + c16).to(tl.float32)
        w2 = tl.load(w_ptr + 48 + c32).to(tl.float32)
        w3 = tl.load(w_ptr + 80 + c16).to(tl.float32)
        w4 = tl.load(w_ptr + 96 + c32).to(tl.float32)
        n_grps = 28 // H_GRP
        total = n_blocks * n_grps
        for idx in range(tl.program_id(0), total, WORK):
            blk = idx // n_grps
            h0 = (idx % n_grps) * H_GRP
            src_row = blk * T
            dst_row = row_off + src_row
            tb = tab_ptr + dst_row * 96
            cs0 = tl.load(tl.make_block_ptr(tb, shape=(T, 96), strides=(96, 1), offsets=(0, 0), block_shape=(T, 32), order=(1, 0))).to(tl.float32) * qk_scale
            sn0 = tl.load(tl.make_block_ptr(tb, shape=(T, 96), strides=(96, 1), offsets=(0, 48), block_shape=(T, 32), order=(1, 0))).to(tl.float32) * qk_scale
            cs1 = tl.load(tl.make_block_ptr(tb, shape=(T, 96), strides=(96, 1), offsets=(0, 32), block_shape=(T, 16), order=(1, 0))).to(tl.float32) * qk_scale
            sn1 = tl.load(tl.make_block_ptr(tb, shape=(T, 96), strides=(96, 1), offsets=(0, 80), block_shape=(T, 16), order=(1, 0))).to(tl.float32) * qk_scale
            row_sb = src_row * 3584
            row_db = dst_row * 128
            for dh in range(H_GRP):
                head = h0 + dh
                sb = row_sb + head * 128
                db = head * padded * 128 + row_db
                q0 = tl.load(tl.make_block_ptr(x_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 0), block_shape=(T, 32), order=(1, 0))).to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(x_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 32), block_shape=(T, 16), order=(1, 0))).to(tl.float32)
                q2 = tl.load(tl.make_block_ptr(x_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 48), block_shape=(T, 32), order=(1, 0))).to(tl.float32)
                q3 = tl.load(tl.make_block_ptr(x_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 80), block_shape=(T, 16), order=(1, 0))).to(tl.float32)
                q4 = tl.load(tl.make_block_ptr(x_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 96), block_shape=(T, 32), order=(1, 0))).to(tl.float32)
                rs = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1) + tl.sum(q3 * q3, axis=1) + tl.sum(q4 * q4, axis=1)) / 128.0 + eps)[:, None]
                tl.store(tl.make_block_ptr(ox_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 96), block_shape=(T, 32), order=(1, 0)), ((q4 * rs * w4[None, :]).to(tl.bfloat16).to(tl.float32) * qk_scale).to(tl.float16))
                q0 = (q0 * rs * w0[None, :]).to(tl.bfloat16).to(tl.float32)
                q2 = (q2 * rs * w2[None, :]).to(tl.bfloat16).to(tl.float32)
                tl.store(tl.make_block_ptr(ox_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 0), block_shape=(T, 32), order=(1, 0)), (q0 * cs0 - q2 * sn0).to(tl.float16))
                tl.store(tl.make_block_ptr(ox_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 48), block_shape=(T, 32), order=(1, 0)), (q2 * cs0 + q0 * sn0).to(tl.float16))
                q1 = (q1 * rs * w1[None, :]).to(tl.bfloat16).to(tl.float32)
                q3 = (q3 * rs * w3[None, :]).to(tl.bfloat16).to(tl.float32)
                tl.store(tl.make_block_ptr(ox_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 32), block_shape=(T, 16), order=(1, 0)), (q1 * cs1 - q3 * sn1).to(tl.float16))
                tl.store(tl.make_block_ptr(ox_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 80), block_shape=(T, 16), order=(1, 0)), (q3 * cs1 + q1 * sn1).to(tl.float16))

    @triton.jit
    def laser_v_pack(
        v_ptr, ov_ptr,
        row_off, n_blocks, padded,
        T: tl.constexpr, WORK: tl.constexpr,
    ):
        inv256 = 0.00390625
        for idx in range(tl.program_id(0), n_blocks * 28, WORK):
            blk = idx // 28
            head = idx % 28
            src_row = blk * T
            dst_row = row_off + src_row
            sb = src_row * 3584 + head * 128
            db = head * padded * 128 + dst_row * 128
            vv = tl.load(tl.make_block_ptr(v_ptr + sb, shape=(T, 128), strides=(3584, 1), offsets=(0, 0), block_shape=(T, 128), order=(1, 0))).to(tl.float32) * inv256
            tl.store(tl.make_block_ptr(ov_ptr + db, shape=(T, 128), strides=(128, 1), offsets=(0, 0), block_shape=(T, 128), order=(1, 0)), vv.to(tl.float16))

    @triton.jit
    def laser_norm_rot_pack_tail(
        q_ptr, k_ptr, v_ptr, qw_ptr, kw_ptr, tab_ptr,
        oq_ptr, ok_ptr, ov_ptr,
        start_row, src_row_off, valid, padded, eps: tl.constexpr, qk_scale: tl.constexpr, T: tl.constexpr,
    ):
        head = tl.program_id(0)
        inv256 = 0.00390625
        c32 = tl.arange(0, 32)
        c16 = tl.arange(0, 16)
        qw0 = tl.load(qw_ptr + c32).to(tl.float32)
        qw1 = tl.load(qw_ptr + 32 + c16).to(tl.float32)
        qw2 = tl.load(qw_ptr + 48 + c32).to(tl.float32)
        qw3 = tl.load(qw_ptr + 80 + c16).to(tl.float32)
        qw4 = tl.load(qw_ptr + 96 + c32).to(tl.float32)
        kw0 = tl.load(kw_ptr + c32).to(tl.float32)
        kw1 = tl.load(kw_ptr + 32 + c16).to(tl.float32)
        kw2 = tl.load(kw_ptr + 48 + c32).to(tl.float32)
        kw3 = tl.load(kw_ptr + 80 + c16).to(tl.float32)
        kw4 = tl.load(kw_ptr + 96 + c32).to(tl.float32)
        c32m = c32[None, :]
        c16m = c16[None, :]
        c128m = tl.arange(0, 128)[None, :]
        for row in range(start_row, padded, T):
            d_base = head * padded * 128 + row * 128
            if row >= valid:
                zeros = tl.zeros((T, 128), dtype=tl.float16)
                tl.store(tl.make_block_ptr(oq_ptr + d_base, shape=(T, 128), strides=(128, 1), offsets=(0, 0), block_shape=(T, 128), order=(1, 0)), zeros)
                tl.store(tl.make_block_ptr(ok_ptr + d_base, shape=(T, 128), strides=(128, 1), offsets=(0, 0), block_shape=(T, 128), order=(1, 0)), zeros)
                tl.store(tl.make_block_ptr(ov_ptr + d_base, shape=(T, 128), strides=(128, 1), offsets=(0, 0), block_shape=(T, 128), order=(1, 0)), zeros)
            else:
                r = row + tl.arange(0, T)
                rm = r[:, None] < valid
                s_off = (r[:, None] - src_row_off) * 3584 + head * 128
                d_off = head * padded * 128 + r[:, None] * 128
                t_off = r[:, None] * 96
                q0 = tl.load(q_ptr + s_off + c32m, mask=rm, other=0.0).to(tl.float32)
                q1 = tl.load(q_ptr + s_off + 32 + c16m, mask=rm, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + s_off + 48 + c32m, mask=rm, other=0.0).to(tl.float32)
                q3 = tl.load(q_ptr + s_off + 80 + c16m, mask=rm, other=0.0).to(tl.float32)
                q4 = tl.load(q_ptr + s_off + 96 + c32m, mask=rm, other=0.0).to(tl.float32)
                q_rs = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1) + tl.sum(q3 * q3, axis=1) + tl.sum(q4 * q4, axis=1)) / 128.0 + eps)[:, None]
                q0 = (q0 * q_rs * qw0[None, :]).to(tl.bfloat16).to(tl.float32)
                q1 = (q1 * q_rs * qw1[None, :]).to(tl.bfloat16).to(tl.float32)
                q2 = (q2 * q_rs * qw2[None, :]).to(tl.bfloat16).to(tl.float32)
                q3 = (q3 * q_rs * qw3[None, :]).to(tl.bfloat16).to(tl.float32)
                q4 = (q4 * q_rs * qw4[None, :]).to(tl.bfloat16).to(tl.float32)
                cs0 = tl.load(tab_ptr + t_off + c32m, mask=rm, other=0.0).to(tl.float32)
                sn0 = tl.load(tab_ptr + t_off + 48 + c32m, mask=rm, other=0.0).to(tl.float32)
                cs1 = tl.load(tab_ptr + t_off + 32 + c16m, mask=rm, other=0.0).to(tl.float32)
                sn1 = tl.load(tab_ptr + t_off + 80 + c16m, mask=rm, other=0.0).to(tl.float32)
                tl.store(oq_ptr + d_off + c32m, tl.where(rm, (q0 * cs0 - q2 * sn0) * qk_scale, 0.0).to(tl.float16))
                tl.store(oq_ptr + d_off + 48 + c32m, tl.where(rm, (q2 * cs0 + q0 * sn0) * qk_scale, 0.0).to(tl.float16))
                tl.store(oq_ptr + d_off + 32 + c16m, tl.where(rm, (q1 * cs1 - q3 * sn1) * qk_scale, 0.0).to(tl.float16))
                tl.store(oq_ptr + d_off + 80 + c16m, tl.where(rm, (q3 * cs1 + q1 * sn1) * qk_scale, 0.0).to(tl.float16))
                tl.store(oq_ptr + d_off + 96 + c32m, tl.where(rm, q4 * qk_scale, 0.0).to(tl.float16))
                k0 = tl.load(k_ptr + s_off + c32m, mask=rm, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + s_off + 32 + c16m, mask=rm, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + s_off + 48 + c32m, mask=rm, other=0.0).to(tl.float32)
                k3 = tl.load(k_ptr + s_off + 80 + c16m, mask=rm, other=0.0).to(tl.float32)
                k4 = tl.load(k_ptr + s_off + 96 + c32m, mask=rm, other=0.0).to(tl.float32)
                k_rs = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1) + tl.sum(k3 * k3, axis=1) + tl.sum(k4 * k4, axis=1)) / 128.0 + eps)[:, None]
                k0 = (k0 * k_rs * kw0[None, :]).to(tl.bfloat16).to(tl.float32)
                k1 = (k1 * k_rs * kw1[None, :]).to(tl.bfloat16).to(tl.float32)
                k2 = (k2 * k_rs * kw2[None, :]).to(tl.bfloat16).to(tl.float32)
                k3 = (k3 * k_rs * kw3[None, :]).to(tl.bfloat16).to(tl.float32)
                k4 = (k4 * k_rs * kw4[None, :]).to(tl.bfloat16).to(tl.float32)
                tl.store(ok_ptr + d_off + c32m, tl.where(rm, (k0 * cs0 - k2 * sn0) * qk_scale, 0.0).to(tl.float16))
                tl.store(ok_ptr + d_off + 48 + c32m, tl.where(rm, (k2 * cs0 + k0 * sn0) * qk_scale, 0.0).to(tl.float16))
                tl.store(ok_ptr + d_off + 32 + c16m, tl.where(rm, (k1 * cs1 - k3 * sn1) * qk_scale, 0.0).to(tl.float16))
                tl.store(ok_ptr + d_off + 80 + c16m, tl.where(rm, (k3 * cs1 + k1 * sn1) * qk_scale, 0.0).to(tl.float16))
                tl.store(ok_ptr + d_off + 96 + c32m, tl.where(rm, k4 * qk_scale, 0.0).to(tl.float16))
                vv = tl.load(v_ptr + s_off + c128m, mask=rm, other=0.0).to(tl.float32) * inv256
                tl.store(ov_ptr + d_off + c128m, tl.where(rm, vv, 0.0).to(tl.float16))

    @triton.jit
    def laser_restore(src_ptr, dst_ptr, rows, valid, padded, T: tl.constexpr, WORK: tl.constexpr):
        blocks = (rows + T - 1) // T
        for idx in range(tl.program_id(0), blocks * 28, WORK):
            blk = idx // 28
            head = idx % 28
            row = blk * T
            if row + T <= valid:
                src = tl.make_block_ptr(src_ptr + head * padded * 128, shape=(padded, 128), strides=(128, 1),
                                        offsets=(row, 0), block_shape=(T, 128), order=(1, 0))
                dst = tl.make_block_ptr(dst_ptr + head * 128, shape=(rows, 128), strides=(3584, 1),
                                        offsets=(row, 0), block_shape=(T, 128), order=(1, 0))
                val = tl.load(src).to(tl.float32) * 256.0
                tl.store(dst, val.to(tl.bfloat16))
            else:
                r = row + tl.arange(0, T)
                in_rows = r < rows
                in_valid = r < valid
                c = tl.arange(0, 128)
                s_off = head * padded * 128 + r[:, None] * 128 + c[None, :]
                d_off = r[:, None] * 3584 + head * 128 + c[None, :]
                val = tl.load(src_ptr + s_off, mask=in_valid[:, None], other=0.0).to(tl.float32) * 256.0
                tl.store(dst_ptr + d_off, tl.where(in_valid[:, None], val, 0.0).to(tl.bfloat16), mask=in_rows[:, None])

    return laser_qk_row_pack, laser_v_pack, laser_norm_rot_pack_tail, laser_restore


_LA_V6_CUBE2 = r"""template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube2_matmul_op(
    const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
    int64_t vcore_num_per_head, int64_t roundId) {
    constexpr int64_t l1_m = 128, l1_k = 128, l1_n = 128;
    for (int32_t idx = 0; idx < src_len; ++idx) {
        auto left_start_addr = src[idx].left;
        auto right_start_addr = src[idx].right;
        int32_t Ky = src[idx].ky;
        int32_t Kx = src[idx].kx;
        int32_t line_stride = src[idx].lineStride;
        bool upper_right = src[idx].upperRight;

        auto curr_rowmax = rowmax_diag + ((roundId % 2) * MAX_SWITCH_TIME + idx) * BASE_BLOCK_SIZE * Ky;
        auto result_gm = curr_rowmax;

#define ISSUE_LOAD_I(II, PA, PB) do { \
            bool skip0_ = (upper_right && (II) == Kx - 1); \
            auto l1_a_buf_ = reinterpret_cast<__cbuf__ half *>((PA) ? l1_a_pong_ : l1_a_ping_); \
            auto l1_b_buf_ = reinterpret_cast<__cbuf__ half *>((PB) ? l1_b_pong_ : l1_b_ping_); \
            wait_flag(PIPE_MTE1, PIPE_MTE2, (PB)); \
            wait_flag(PIPE_MTE1, PIPE_MTE2, (PA) + 2); \
            if (!skip0_) { \
                copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf_, left_start_addr + (II) * l1_m * l1_k, \
                    0, vcore_num_per_head, l1_m / vcore_num_per_head, l1_k, \
                    128 / vcore_num_per_head * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE / vcore_num_per_head); \
            } \
            copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf_ + SIZE_128 * SIZE_128, left_start_addr + (II) * l1_k * l1_m + line_stride, \
                0, vcore_num_per_head, l1_m / vcore_num_per_head, l1_k, \
                128 / vcore_num_per_head * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE / vcore_num_per_head); \
            copy_gm_to_cbuf_multi_nd2nz_b16(l1_b_buf_, right_start_addr + (II) * l1_k * 128, \
                0, 1, l1_k, l1_n, 0, 128, l1_k, 1, 0); \
            set_flag(PIPE_MTE2, PIPE_MTE1, (PB)); \
            set_flag(PIPE_MTE2, PIPE_MTE1, (PA) + 2); \
        } while (0)

        if (Kx > 0) {
            ISSUE_LOAD_I(0, ping_pong_flag_l1_a_, ping_pong_flag_l1_b_);
        }

        for (int32_t i = 0; i < Kx; i++) {
            bool l1_skip_flag = (upper_right && i == Kx - 1);
            int l0_c_init_flag = (i == 0) ? 1 : 0;
            uint32_t cur_a = ping_pong_flag_l1_a_;
            uint32_t cur_b = ping_pong_flag_l1_b_;
            uint32_t nxt_a = 1 - cur_a;
            uint32_t nxt_b = 1 - cur_b;
            if (i + 1 < Kx) {
                ISSUE_LOAD_I(i + 1, nxt_a, nxt_b);
            }

            auto l1_a_buf = reinterpret_cast<__cbuf__ half *>(cur_a ? l1_a_pong_ : l1_a_ping_);
            auto l1_b_buf = reinterpret_cast<__cbuf__ half *>(cur_b ? l1_b_pong_ : l1_b_ping_);
            auto l0_b_buf = reinterpret_cast<__cb__ half *>(ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_);

            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_b);
            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            for (int nn = 0; nn < 8; nn++) {
                load_cbuf_to_cb(l0_b_buf + nn * 128 * 16, l1_b_buf + nn * 256, 0, 8, 8, 0, 0, true, inc);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, cur_b);
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_a + 2);
            for (int32_t j = 0; j < Ky; j++) {
                bool l0_skip_flag = (l1_skip_flag && j == 0);
                bool last_k = (i == Kx - 1 && j != 0) || (i == Kx - 1 && j == 0 && !upper_right) ||
                    (upper_right && i == Kx - 2 && j == 0);
                auto l0_a_buf = reinterpret_cast<__ca__ half *>(ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_);
                auto l0_c_buf = j == 0 ? l0_c_pong_ : l0_c_ping_;

                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                if (!l0_skip_flag) {
                    for (int32_t jj = 0; jj < 8; jj++) {
                        load_cbuf_to_ca(l0_a_buf + jj * 128 * 16, l1_a_buf + j * SIZE_128 * SIZE_128 + jj * 256,
                            0, 8, 8, 0, 0, false, inc);
                    }
                }
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                if (j == 0) {
                    wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
                }
                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                mad(l0_c_buf, l0_a_buf, l0_b_buf, 128, 128, 128, last_k ? 3 : 2, 0, 0, l0_c_init_flag);
                if (last_k) {
                    copy_matrix_cc_to_gm(result_gm + j * SIZE_128 * 128, l0_c_buf,
                        0, 128, 128, 128, 128, 3, NoQuant, 0, false, true);
                }
                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
                ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, cur_a + 2);
            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            ping_pong_flag_l1_a_ = nxt_a;
            ping_pong_flag_l1_b_ = nxt_b;
        }
#undef ISSUE_LOAD_I
        last_idx = src_len - 1;
    }
}

"""

_LA_V6_CUBE1 = r"""template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube1_matmul_op(
    const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len) {
    for (int32_t idx = 0; idx < src_len; ++idx) {
        auto kx = src[idx].kx;
        auto ky = src[idx].ky;
        auto line_stride = src[idx].lineStride;
        int32_t n_loop = kx;
        auto l1_m_size_ = ky * 128;
        auto l1_k_size_ = 128;
        auto l1_n_size_ = 128;
        auto gm_a = src[idx].left;
        auto gm_b = src[idx].right;
        auto gm_c = src[idx].out;
        bool upper_right = src[idx].upperRight;

        auto l1_a = ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1_a, gm_a, 0, 1, l1_m_size_, l1_k_size_, 0, l1_k_size_, l1_m_size_, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);

        uint32_t cur_b = ping_pong_flag_l1_b_;
        auto l1_b_cur = cur_b ? l1_b_pong_ : l1_b_ping_;
        if (n_loop > 0) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, cur_b);
            copy_gm_to_cbuf_multi_nd2nz_b16(l1_b_cur, gm_b, 0, 1, l1_k_size_, l1_n_size_, 0, l1_n_size_, l1_k_size_, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, cur_b);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        for (int32_t i = 0; i < 8; i++) {
            load_cbuf_to_ca(l0_a_ping_ + i * 128 * 16, l1_a + i * 256, 0, 8, l1_m_size_ / 16, 0, 0, false, inc);
        }
        if (ky > 1) {
            for (int32_t i = 0; i < 8; i++) {
                load_cbuf_to_ca(l0_a_pong_ + i * 128 * 16, l1_a + 128 * 16 + i * 256, 0, 8, l1_m_size_ / 16, 0, 0, false, inc);
            }
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
        ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        for (int n_index = 0; n_index < n_loop; n_index++) {
            bool upper_right_flag = (upper_right && n_index == n_loop - 1);
            uint32_t next_b = 1 - cur_b;
            if (n_index + 1 < n_loop) {
                auto l1_b_next = next_b ? l1_b_pong_ : l1_b_ping_;
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_b);
                copy_gm_to_cbuf_multi_nd2nz_b16(l1_b_next, gm_b + (n_index + 1) * l1_n_size_ * 128,
                    0, 1, l1_k_size_, l1_n_size_, 0, l1_n_size_, l1_k_size_, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, next_b);
            }

            auto l1_b = cur_b ? l1_b_pong_ : l1_b_ping_;
            auto l0_b = ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_;
            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_b);
            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            load_cbuf_to_cb(l0_b, l1_b, 0, 64, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_MTE2, cur_b);
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
            wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

            if (!upper_right_flag) {
                auto l0_c0 = ping_pong_flag_l0_c_ ? l0_c_pong_ : l0_c_ping_;
                mad(l0_c0, l0_a_ping_, l0_b, 128, 128, 128, 3, 0, 0, 1);
                copy_matrix_cc_to_gm(gm_c, l0_c0, 0, 128, 128, 128, 128, 3, F322F16, 0, false, true);
                ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            }
            if (ky > 1) {
                auto l0_c1 = ping_pong_flag_l0_c_ ? l0_c_pong_ : l0_c_ping_;
                mad(l0_c1, l0_a_pong_, l0_b, 128, 128, 128, 3, 0, 0, 1);
                copy_matrix_cc_to_gm(gm_c + line_stride, l0_c1, 0, 128, 128, 128, 128, 3, F322F16, 0, false, true);
                ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            }
            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            cur_b = next_b;
            gm_c += SIZE_128 * SIZE_128;
        }
        ping_pong_flag_l1_b_ = cur_b;
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}

"""

_LA_V6_CUBE_EPI = r"""        /**** (cube2) * 2 + post-cube2 AIC2AIV signals for AIV accum_O(Z-2) and accum_O(Z-1) ****/
        for (int64_t roundId = 0; roundId < 2; roundId++) {
            if (is_syn) {
                wait_flag_dev(AIV2AICFLAGID);
                if (roundId == 0) {
                    mode = 2;
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
            }
            if (address.is_running(roundId + Z - 2)) {
                Address::PhyAddrForwardCube2Online<WORKSPACE_TYPE, half, float> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube2(gm_S, gm_V, gm_O, src, src_len, roundId + Z - 2);
                cube2_matmul_op(src, src_len, 1, roundId + Z - 2);
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);
            }
        }
    }

    """

_LA_V6_VEC_ALLOC = r"""    int32_t offset = 512;
    int32_t section_num = 2;

    ub_attn_score -> buf_for_cacl_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += MAX_LENG_PER_UB_PROC * SIZE_FP16;

    ub_attn_score -> buf_for_vbrcb_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * SIZE_FP16 * rowPerTime * 2;

    ub_attn_score -> buf_for_cacl_final_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * 2 * rowPerTime * SIZE_FP16 * 2;

    ub_attn_score -> buf_for_record_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * ROUND_UP_8(rowPerTime) * SIZE_FP32 * 2;

    ub_attn_score -> cur_buf_for_vbrcb_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * rowPerTime * SIZE_FP32;

    offset = 46 * 1024;
    ub_attn_score -> buf_for_load_attn_score_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += MAX_LENG_PER_UB_PROC * SIZE_FP16 * 2;

    ub_attn_score -> buf_for_diag_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * SIZE_FP32 * 2;

    ub_attn_score -> buf_for_load_one_block_tri_mask_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * rowPerTime * 2 * SIZE_FP16;

    ub_attn_score -> maxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * 4 * SIZE_FP16;
    ub_attn_score -> lastMaxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * section_num * 4 * SIZE_FP16;
    ub_attn_score -> subMaxValueResultVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * 4 * SIZE_FP16;
    ub_attn_score -> subMaxValueResultVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * 4 * SIZE_FP32;
    ub_attn_score -> ljVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * 2 * SIZE_FP16;
    ub_attn_score -> ljVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * SIZE_FP32;
    ub_attn_score -> lastLjVectorUbAddr = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN / 2 * section_num * SIZE_FP32;
    ub_attn_score -> diagExpMaxJMatPingUbAddr = reinterpret_cast<__ubuf__ float *>((uintptr_t)(120 * 1024));
    ub_attn_score -> diagExpMaxJMatPongUbAddr = reinterpret_cast<__ubuf__ float *>((uintptr_t)(152 * 1024));

    ub_attn_score -> pp_buf_for_attn_score_fp16[1] = ub_attn_score -> buf_for_load_attn_score_fp16 + MAX_LENG_PER_UB_PROC;
    ub_attn_score -> pp_buf_for_attn_score_fp16[0] = ub_attn_score -> buf_for_load_attn_score_fp16;
    ub_attn_score -> pp_buf_for_load_one_block_tri_mask_fp16[1] = ub_attn_score -> buf_for_load_one_block_tri_mask_fp16 + BASE_BLOCK_SIDE_LEN * rowPerTime;
    ub_attn_score -> pp_buf_for_load_one_block_tri_mask_fp16[0] = ub_attn_score -> buf_for_load_one_block_tri_mask_fp16;
}
"""

_LA_V6_VEC_RUN = r"""    int32_t total_r = address.get_total_round();
    int32_t core_idx = get_block_idx();
    int32_t vec_id = get_subblockid();
    rowPerTime = 4;
    allocate_ubuf_for_short_seq_attn_score(&ub_short_seq_attn);
    diagExpMaxJMatUbAddr = ub_short_seq_attn.diagExpMaxJMatPingUbAddr;
    __ubuf__ float *pv_pp[2] = {
        reinterpret_cast<__ubuf__ float *>(ub_short_seq_attn.pp_buf_for_attn_score_fp16[0]),
        reinterpret_cast<__ubuf__ float *>(ub_short_seq_attn.pp_buf_for_attn_score_fp16[1]),
    };
    __ubuf__ float *o_acc[2] = {
        ub_short_seq_attn.diagExpMaxJMatPingUbAddr,
        ub_short_seq_attn.diagExpMaxJMatPongUbAddr,
    };
    __ubuf__ float *ub_ring = reinterpret_cast<__ubuf__ float *>((uintptr_t)(184 * 1024));

    for (int times_sync_cube = 0; times_sync_cube < total_r + 2; times_sync_cube++) {
        wait_flag_dev(AIC2AIVFLAGID);

        if (times_sync_cube >= 2 && address.is_running(times_sync_cube - 2)) {
            int32_t r_o = times_sync_cube - 2;
            Address::FORWARD_SECTION_INFO sec_o;
            address.get_section_info(r_o, sec_o);
            for (int32_t sl = 0; sl < sec_o.sectionNum; sl++) {
                bool is_head = sec_o.isHeadSection[sl];
                bool is_tail = sec_o.isTailSection[sl];
                int32_t o_slot = sl & 1;
                __ubuf__ float *o_dst = o_acc[o_slot];
                __ubuf__ float *pv_buf = pv_pp[o_slot];
                __gm__ float *pv_ptr = diag_rowmax_gm + sec_o.diagOffset[sl];
                __gm__ float *o_ptr = gm_c_cube2 + (int64_t)sec_o.rowmaxOffset[sl] * 128;
                __ubuf__ float *a_ub_base = ub_ring + (((r_o & 3) * 2 + o_slot) * 128);

                if (is_head) {
                    copy_gm_to_ubuf(o_dst, pv_ptr, 0, 1, 1024, 0, 0);
                } else {
                    copy_gm_to_ubuf(pv_buf, pv_ptr, 0, 1, 1024, 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                if (!is_head || is_tail) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                }

                if (!is_head) {
                    for (int32_t r = 0; r < 64; r++) {
                        float sc = a_ub_base[r];
                        vmuls(o_dst + r * 128, o_dst + r * 128, sc, 2, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(o_dst, o_dst, pv_buf, 128, 1, 1, 1, 8, 8, 8);
                }
                if (is_tail) {
                    if (out_valid_rows > 0) {
                        int64_t row_off = sec_o.rowmaxOffset[sl];
                        int64_t h_idx = row_off / q_seq_len;
                        int64_t r_start = row_off - h_idx * q_seq_len;
                        int64_t n_tot = out_total_rows - r_start;
                        if (n_tot > 0) {
                            if (n_tot > 64) n_tot = 64;
                            int64_t n_val = out_valid_rows - r_start;
                            if (n_val < 0) n_val = 0;
                            if (n_val > n_tot) n_val = n_tot;
                            pipe_barrier(PIPE_V);
                            for (int32_t r = 0; r < (int32_t)n_val; r++) {
                                float inv = a_ub_base[64 + r];
                                vmuls(o_dst + r * 128, o_dst + r * 128, inv, 2, 1, 1, 8, 8);
                            }
                            if (n_val < n_tot) {
                                vector_dup(o_dst + n_val * 128, (float)0.0f, (int32_t)((n_tot - n_val) * 2), 1, 1, 8, 1);
                            }
                            pipe_barrier(PIPE_V);
                            __ubuf__ bfloat16_t *bf_ub = reinterpret_cast<__ubuf__ bfloat16_t *>(pv_buf);
                            vconv_f322bf16r(bf_ub, o_dst, (int32_t)(n_tot * 2), 1, 1, 4, 8);
                            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                            __gm__ bfloat16_t *bsnd_ptr = reinterpret_cast<__gm__ bfloat16_t *>(gm_c_cube2)
                                + (r_start * head_num + h_idx) * 128;
                            copy_ubuf_to_gm(bsnd_ptr, bf_ub, 0, (uint16_t)n_tot, 8, 0, (uint16_t)((head_num - 1) * 8));
                            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        } else {
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        }
                    } else {
                        pipe_barrier(PIPE_V);
                        for (int32_t r = 0; r < 64; r++) {
                            float inv = a_ub_base[64 + r];
                            vmuls(o_dst + r * 128, o_dst + r * 128, inv, 2, 1, 1, 8, 8);
                        }
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        copy_ubuf_to_gm(o_ptr, o_dst, 0, 1, 1024, 0, 0);
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    }
                } else {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                }
                if (!is_head || is_tail) {
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
                }
            }
        }

        if (times_sync_cube < total_r) {
            Address::FORWARD_SECTION_INFO section;
            address.get_section_info(times_sync_cube, section);
            if (!address.is_running(times_sync_cube))
                section.sectionNum = 0;
            for (int32_t sectionLoop = 0; sectionLoop < section.sectionNum; sectionLoop++) {
                int32_t slot_ub_off = (((times_sync_cube & 3) * 2 + (sectionLoop & 1)) * 128);
                attention_score_short_double_line_one(sectionLoop, section.sectionNum, section.isTriangle,
                    section.sectionBlockNums[sectionLoop], section.matrixMaskOffset, section.processLineNum,
                    section.sectionBlockOffset[sectionLoop], section.isHeadSection[sectionLoop],
                    section.isTailSection[sectionLoop], slot_ub_off,
                    attn_score_gm + section.attentionScoreOffset, attn_mask_gm, ub_short_seq_attn, section.sparseFlag);

                if (section.isTailSection[sectionLoop]) {
                    __ubuf__ float * ljVectorUbAddr = ub_short_seq_attn.ljVectorUbAddr_fp32;
                    __ubuf__ float * a_ring_slot = ub_ring + slot_ub_off;
                    __ubuf__ float * tempUb = ub_short_seq_attn.buf_for_record_rowmax_fp32;
                    __set_mask(64);
                    vector_dup(tempUb, out_scale_val, 1, 1, 1, 8, 1);
                    pipe_barrier(PIPE_V);
                    vdiv(a_ring_slot + 64, tempUb, ljVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
            }
            uint64_t mode4 = 2;
            uint64_t config4 = 1 | (mode4 << 4) | (AIV2AICFLAGID << 8);
            ffts_cross_core_sync(PIPE_MTE3, config4);
        }
    }
}
"""

_LA_V6_VEC_SOFTMAX = r"""template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T>
__aicore__ __inline__ void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T>::attention_score_short_double_line_one(
    int32_t sectionLoop, int32_t sectionNum,
    int32_t qk_triangle,
    int32_t section_block_nums,
    int32_t tri_matrix_mask_offset,
    int32_t each_vector_proc_line_num,
    int32_t local_section_start_line_offset,
    bool is_head_section,
    bool is_tail_section,
    int32_t diag_offset,
    __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
    __gm__ INPUT_T * __restrict__ attn_mask_gm,
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag)
{
    constexpr int32_t RPT = 4;
    constexpr int32_t BLK_ELEMS = RPT * 128;
    constexpr int32_t BURST_LEN = BLK_ELEMS / 16;
    constexpr int32_t GM_GAP = (BASE_BLOCK_DATA_NUM - BLK_ELEMS) / 16;

    __ubuf__ INPUT_T *tmp_ub   = ub_attn.buf_for_cacl_rowmax_fp16;
    __ubuf__ INPUT_T *vbrcb16  = ub_attn.buf_for_vbrcb_rowmax_fp16;
    __ubuf__ float   *rec32    = ub_attn.buf_for_record_rowmax_fp32;
    __ubuf__ float   *vbrcb32  = ub_attn.cur_buf_for_vbrcb_rowmax_fp32;

    __ubuf__ INPUT_T *maxJ      = ub_attn.maxJVectorUbAddr;
    __ubuf__ INPUT_T *lastMaxJ  = ub_attn.lastMaxJVectorUbAddr + (sectionLoop & 1) * 256;
    __ubuf__ INPUT_T *subMax    = ub_attn.subMaxValueResultVectorUbAddr;
    __ubuf__ float   *subMax32  = ub_attn.subMaxValueResultVectorUbAddr_fp32;
    __ubuf__ INPUT_T *lj16      = ub_attn.ljVectorUbAddr;
    __ubuf__ float   *lj32      = ub_attn.ljVectorUbAddr_fp32;
    __ubuf__ float   *lastLj32  = ub_attn.lastLjVectorUbAddr + (sectionLoop & 1) * 64;

    const int32_t nblk = section_block_nums;
    const int32_t total_reps = nblk * RPT;
    const bool do_scale = (SCALE != 1.0f);
    INPUT_T scale_h = (INPUT_T)SCALE;
    const bool do_tail_mask = (is_tail_section && windowLen != 0);

    int32_t gm_off = local_section_start_line_offset;

    copy_gm_to_ubuf(ub_attn.pp_buf_for_attn_score_fp16[0], attn_score_gm + gm_off, 0, nblk, BURST_LEN, GM_GAP, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    for (int32_t g = 0; g < 16; g++) {
        int32_t pp = g & 1;
        int32_t nxt = 1 - pp;
        auto cur_ev = (pp == 0 ? EVENT_ID0 : EVENT_ID1);
        auto nxt_ev = (nxt == 0 ? EVENT_ID0 : EVENT_ID1);
        __ubuf__ INPUT_T *score_ub = ub_attn.pp_buf_for_attn_score_fp16[pp];

        wait_flag(PIPE_MTE2, PIPE_V, cur_ev);

        if (g + 1 < 16) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, nxt_ev);
            wait_flag(PIPE_V, PIPE_MTE2, nxt_ev);
            copy_gm_to_ubuf(ub_attn.pp_buf_for_attn_score_fp16[nxt],
                            attn_score_gm + gm_off + BLK_ELEMS, 0, nblk, BURST_LEN, GM_GAP, 0);
            set_flag(PIPE_MTE2, PIPE_V, nxt_ev);
        }

        if (do_scale) {
            vmuls(score_ub, score_ub, scale_h, total_reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        if (do_tail_mask) {
            int32_t tailLen = (256 - windowLen) % BASE_BLOCK_SIDE_LEN;
            int32_t pad_block_num = 1;
            INPUT_T pad_val = (INPUT_T)(-60000);
            if (windowLen >= 128) {
                vector_dup(score_ub + RPT * (nblk - 1) * BASE_BLOCK_SIDE_LEN, pad_val, RPT, 1, 1, 8, 1);
                pad_block_num = 2;
            }
            if (tailLen != 0) {
                __set_reverse_mask(tailLen);
                vector_dup(score_ub + RPT * (nblk - pad_block_num) * BASE_BLOCK_SIDE_LEN, pad_val, RPT, 1, 1, 8, 1);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
            }
            pipe_barrier(PIPE_V);
        }

        __ubuf__ INPUT_T *red_max = score_ub;
        if (nblk > 1) {
            int32_t h = nblk >> 1;
            vmax(tmp_ub, score_ub, score_ub + h * BLK_ELEMS, h * RPT, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if (nblk & 1) {
                vmax(tmp_ub, tmp_ub, score_ub + (nblk - 1) * BLK_ELEMS, RPT, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            int32_t rem = h;
            while (rem > 1) {
                int32_t hh = rem >> 1;
                vmax(tmp_ub, tmp_ub, tmp_ub + hh * BLK_ELEMS, hh * RPT, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (rem & 1) {
                    vmax(tmp_ub, tmp_ub, tmp_ub + (rem - 1) * BLK_ELEMS, RPT, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                rem = hh;
            }
            red_max = tmp_ub;
        }

        __ubuf__ INPUT_T *m_cur = maxJ + g * 16;
        __ubuf__ INPUT_T *m_old = lastMaxJ + g * 16;
        vcmax(m_cur, red_max, RPT, 1, 1, 8, (Order_t)0b10);
        pipe_barrier(PIPE_V);

        if (!is_head_section) {
            __set_mask(RPT);
            vmax(m_cur, m_cur, m_old, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        }

        __set_mask(RPT);
        vconv_f162f32(rec32, m_cur, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vbrcb((__ubuf__ uint32_t *)vbrcb32,     (__ubuf__ uint32_t *)rec32, 2, 8, 1);
        vbrcb((__ubuf__ uint32_t *)vbrcb32 + 8, (__ubuf__ uint32_t *)rec32, 2, 8, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vconv_f322f16(vbrcb16, vbrcb32, 1, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);

        for (int32_t i = 0; i < RPT; i++) {
            vsub(score_ub + i * 128, score_ub + i * 128, vbrcb16 + i * 16,
                 nblk, 1, 1, 0, RPT * 8, RPT * 8, 0);
        }
        pipe_barrier(PIPE_V);

        vexp(score_ub, score_ub, total_reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_MTE3, cur_ev);
        wait_flag(PIPE_V, PIPE_MTE3, cur_ev);
        copy_ubuf_to_gm((__gm__ half *)(attn_score_gm + gm_off), (__ubuf__ half *)score_ub,
                        0, nblk, BURST_LEN, 0, GM_GAP);

        __ubuf__ INPUT_T *red_sum = score_ub;
        if (nblk > 1) {
            int32_t h = nblk >> 1;
            vadd(tmp_ub, score_ub, score_ub + h * BLK_ELEMS, h * RPT, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if (nblk & 1) {
                vadd(tmp_ub, tmp_ub, score_ub + (nblk - 1) * BLK_ELEMS, RPT, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            int32_t rem = h;
            while (rem > 1) {
                int32_t hh = rem >> 1;
                vadd(tmp_ub, tmp_ub, tmp_ub + hh * BLK_ELEMS, hh * RPT, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (rem & 1) {
                    vadd(tmp_ub, tmp_ub, tmp_ub + (rem - 1) * BLK_ELEMS, RPT, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                rem = hh;
            }
            red_sum = tmp_ub;
        }
        vcadd(lj16 + g * 16, red_sum, RPT, 1, 1, 8, false);
        pipe_barrier(PIPE_V);

        set_flag(PIPE_MTE3, PIPE_MTE2, cur_ev);
        set_flag(PIPE_V, PIPE_MTE2, cur_ev);
        gm_off += BLK_ELEMS;
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    if (!is_head_section) {
        vsub(subMax, lastMaxJ, maxJ, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vexp(subMax, subMax, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(subMax, subMax, FP16_SMALL_NUM, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    for (int32_t g = 1; g < 16; g++) {
        for (int32_t k = 0; k < 4; k++) {
            lj16[g * 4 + k] = lj16[g * 16 + k];
        }
    }
    if (!is_head_section) {
        for (int32_t g = 1; g < 16; g++) {
            for (int32_t k = 0; k < 4; k++) {
                subMax[g * 4 + k] = subMax[g * 16 + k];
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

    __set_mask(64);
    vconv_f162f32(lj32, lj16, 1, 1, 1, 8, 4);
    if (!is_head_section) {
        vconv_f162f32(subMax32, subMax, 1, 1, 1, 8, 4);
    }
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    pipe_barrier(PIPE_V);

    if (!is_head_section) {
        __ubuf__ float *a_ring_slot = reinterpret_cast<__ubuf__ float *>((uintptr_t)(184 * 1024)) + diag_offset;
        copy_ubuf_to_ubuf(a_ring_slot, subMax32, 0, 1, 8, 0, 0);
        updateRowsum(lj32, lastLj32, subMax32, rec32);
        pipe_barrier(PIPE_V);
    }

    if (!is_tail_section) {
        copy_ubuf_to_ubuf(lastLj32, lj32, 0, 1, 8, 0, 0);
        copy_ubuf_to_ubuf(lastMaxJ, maxJ, 0, 1, 16, 0, 0);
        pipe_barrier(PIPE_V);
    }
}
"""

_LA_V6_CPP = r"""#include "kernel_operator.h"
#include "CubeForward_v6.h"
#include "VectorForward_v6.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void laser_v6_kernel(
    __gm__ uint8_t *__restrict__ q_gm,
    __gm__ uint8_t *__restrict__ k_gm,
    __gm__ uint8_t *__restrict__ v_gm,
    __gm__ uint8_t *__restrict__ softmax_log_max_sum_gm,
    __gm__ uint8_t *__restrict__ attention_out_gm,
    __gm__ uint8_t *__restrict__ workspace,
    int32_t y, int32_t f, int32_t b, int32_t n, int32_t s1, int32_t s2,
    int32_t d, int32_t g, int32_t qkTriangle, int32_t sparseMode,
    int32_t windowLen, int32_t maskSeqLength, float scale,
    int32_t validRows, int32_t totalRows, float outScale) {

    auto aicNum = y * f;
    __gm__ float *__restrict__ gm_attention_out = (__gm__ float *__restrict__)attention_out_gm;
    __gm__ float *__restrict__ softmax_log_max_sum = (__gm__ float *__restrict__)softmax_log_max_sum_gm;
    __gm__ float *__restrict__ gm_rowmax_diag = (__gm__ float *__restrict__)workspace;
    __gm__ float *__restrict__ gm_rowsum_diag = nullptr;
    __gm__ uint8_t *__restrict__ score_gm =
        (__gm__ uint8_t *__restrict__)(gm_rowmax_diag + 256 * 128 * 2 * MAX_SWITCH_TIME * aicNum);

#ifdef __DAV_C220_CUBE__
    CUBE_FORWARD_ONLINE::CubeForward<half, false, half> op;
    op.Init(q_gm, k_gm, v_gm, score_gm, gm_attention_out, gm_rowsum_diag, gm_rowmax_diag, softmax_log_max_sum,
            y, f, b, n, s1, s2, d, g, qkTriangle, sparseMode, windowLen, attention_out_gm);
    op.Run();
#elif __DAV_C220_VEC__
    VectorForward<half, false, half> op;
    op.Init(q_gm, k_gm, v_gm, nullptr, score_gm, gm_attention_out, softmax_log_max_sum, gm_rowsum_diag,
            gm_rowmax_diag, s1, s2, n, b, y, qkTriangle, 0, maskSeqLength, scale, windowLen);
    op.SetHighPrecision(true);
    op.SetBsndBf16Out(validRows, totalRows, outScale);
    op.Run();
#endif
}

extern "C" void launch_laser_v6(
    void *stream, void *q, void *k, void *v, void *lse, void *out, void *ws,
    int32_t y, int32_t f, int32_t b, int32_t n, int32_t s1, int32_t s2,
    int32_t d, int32_t g, int32_t qkTriangle, int32_t sparseMode,
    int32_t windowLen, int32_t maskSeqLength, float scale,
    int32_t validRows, int32_t totalRows, float outScale) {
    laser_v6_kernel<<<y * f, nullptr, stream>>>(
        (uint8_t*)q, (uint8_t*)k, (uint8_t*)v, (uint8_t*)lse, (uint8_t*)out, (uint8_t*)ws,
        y, f, b, n, s1, s2, d, g, qkTriangle, sparseMode, windowLen, maskSeqLength, scale,
        validRows, totalRows, outScale);
}
"""


_LA_V6_OP_CPP = r"""#include <cstdint>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

typedef void (*launch_laser_v6_t)(
    void*, void*, void*, void*, void*, void*, void*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    float, int32_t, int32_t, float);

extern "C" void enqueue_laser_v6(
    void *fn_ptr, int32_t dev_idx,
    void *q, void *k, void *v, void *lse, void *out, void *ws,
    int32_t y, int32_t f, int32_t b, int32_t n, int32_t s1, int32_t s2,
    int32_t d, int32_t g, int32_t qkTriangle, int32_t sparseMode,
    int32_t windowLen, int32_t maskSeqLength, float scale,
    int32_t validRows, int32_t totalRows, float outScale) {
    auto fn = reinterpret_cast<launch_laser_v6_t>(fn_ptr);
    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("LaserV6", [=]() -> int {
        fn(stream, q, k, v, lse, out, ws,
           y, f, b, n, s1, s2, d, g, qkTriangle, sparseMode,
           windowLen, maskSeqLength, scale, validRows, totalRows, outScale);
        return 0;
    });
}
"""


@cache
def _laser_v6_fn():
    if not _LASER_V6:
        return None
    import ctypes
    import hashlib
    import logging
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    log = logging.getLogger(__name__)
    try:
        bisheng = shutil.which("bisheng")
        cxx = shutil.which("g++")
        if not bisheng or not cxx:
            return None
        import mindiesd
        import torch_npu
        la_dir = (
            Path(mindiesd.__file__).resolve().parent
            / "ops/vendors/aie_ascendc/op_impl/ai_core/tbe/aie_ascendc_impl/ascendc/laser_attention"
        )
        if not (la_dir / "CubeForward.h").is_file() or not (la_dir / "VectorForward.h").is_file():
            return None
        arch_home = None
        for cand in (
            os.environ.get("ASCEND_HOME_PATH"),
            os.environ.get("ASCEND_TOOLKIT_HOME"),
            str(Path(bisheng).resolve().parents[1]),
        ):
            if cand and (Path(cand) / "tikcpp/tikcfw").is_dir():
                arch_home = Path(cand)
                break
            if cand and (Path(cand) / "aarch64-linux/tikcpp/tikcfw").is_dir():
                arch_home = Path(cand) / "aarch64-linux"
                break
        if arch_home is None:
            return None

        cf_src = (la_dir / "CubeForward.h").read_text()
        vf_src = (la_dir / "VectorForward.h").read_text()

        # Patch CubeForward.h cleanly by function boundaries
        c2_sig = cf_src.find("::cube2_matmul_op(")
        c2_s = cf_src.rfind("template <", 0, cf_src.rfind("template <", 0, c2_sig))
        c2_e = cf_src.find("template <", cf_src.find("::matmul_fp32(", c2_sig) - 200)
        if c2_s < 0 or c2_e <= c2_s:
            return None
        cf = cf_src[:c2_s] + _LA_V6_CUBE2 + cf_src[c2_e:]

        c1_sig = cf.find("::cube1_matmul_op(")
        c1_s = cf.rfind("template <", 0, cf.rfind("template <", 0, c1_sig))
        c1_e = cf.find("template <", cf.find("::cube1_base_matmul(", c1_sig) - 200)
        if c1_s < 0 or c1_e <= c1_s:
            return None
        cf = cf[:c1_s] + _LA_V6_CUBE1 + cf[c1_e:]

        epi_s = cf.find("        /**** (cube2 + cube3) * 2 ****/")
        epi_e = cf.find("ClearFlag();", epi_s)
        if epi_s < 0 or epi_e <= epi_s:
            return None
        cf = cf[:epi_s] + _LA_V6_CUBE_EPI + cf[epi_e:]

        # Patch VectorForward.h cleanly by function boundaries
        hp_old = "    __aicore__ inline void SetHighPrecision(bool isHighPrecision)\n    {\n        this->isHighPrecision = isHighPrecision;\n    };"
        if hp_old not in vf_src:
            return None
        vf = vf_src.replace(
            hp_old,
            hp_old + "\n    int32_t out_valid_rows = 0;\n    int32_t out_total_rows = 0;\n    float out_scale_val = 1.0f;\n"
            "    __aicore__ inline void SetBsndBf16Out(int32_t valid_rows, int32_t total_rows, float out_scale)\n"
            "    {\n        this->out_valid_rows = valid_rows;\n        this->out_total_rows = total_rows;\n        this->out_scale_val = out_scale;\n    };",
            1,
        )

        run_s = vf.find("    // 大循环")
        run_e = vf.find("template <", run_s)
        if run_s < 0 or run_e <= run_s:
            return None
        vf = vf[:run_s] + _LA_V6_VEC_RUN + "\n" + vf[run_e:]

        al_sig = vf.find("::allocate_ubuf_for_short_seq_attn_score(")
        al_s = vf.find("int32_t offset = 512;", al_sig)
        al_e = vf.find("template <", al_s)
        if al_s < 0 or al_e <= al_s:
            return None
        vf = vf[:al_s] + _LA_V6_VEC_ALLOC + "\n" + vf[al_e:]

        sm_sig = vf.find("::attention_score_short_double_line_one(")
        sm_s = vf.rfind("template <", 0, sm_sig)
        sm_e = vf.find("\n#endif", sm_sig)
        if sm_s < 0 or sm_e <= sm_s:
            return None
        vf = vf[:sm_s] + _LA_V6_VEC_SOFTMAX + vf[sm_e:]

        h = hashlib.sha256((cf + vf + _LA_V6_CPP).encode()).hexdigest()[:16]
        cache_so = Path(tempfile.gettempdir()) / f"minimax_la_v6_{h}.so"
        if not cache_so.is_file():
            build_dir = Path(tempfile.mkdtemp(prefix="minimax_la_v6_"))
            try:
                for fn in ("AddressMappingForwardOnline.h", "AddressMappingVectorForwardOnline.h", "address_const.h", "matmul_const.h"):
                    shutil.copy2(la_dir / fn, build_dir / fn)
                (build_dir / "CubeForward_v6.h").write_text(cf)
                (build_dir / "VectorForward_v6.h").write_text(vf)
                cpp_path = build_dir / "laser_v6.cpp"
                cpp_path.write_text(_LA_V6_CPP)
                tmp_so = build_dir / f"libla_v6_{os.getpid()}.so"
                tik = arch_home / "tikcpp"
                cmd = [
                    bisheng, "-x", "cce", "-std=c++17", "--cce-aicore-arch=dav-c220",
                    "--cce-auto-sync=off", "-O2", "-shared", "-fPIC",
                    "-Wno-deprecated-declarations", "-fpermissive", f"-I{build_dir}",
                    f"-I{arch_home}/include", f"-I{arch_home}/include/ascendc",
                    f"-I{arch_home}/include/ascendc/basic_api",
                    f"-I{tik}", f"-I{tik}/tikcfw", f"-I{tik}/tikcfw/impl", f"-I{tik}/tikcfw/interface",
                    str(cpp_path), "-o", str(tmp_so),
                    f"-L{arch_home}/lib64", "-lruntime", "-lascendcl",
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                os.replace(tmp_so, cache_so)
            finally:
                shutil.rmtree(build_dir, ignore_errors=True)

        torch_dir = Path(torch.__file__).resolve().parent
        npu_dir = Path(torch_npu.__file__).resolve().parent
        oh = hashlib.sha256((_LA_V6_OP_CPP + str(torch_dir) + str(npu_dir)).encode()).hexdigest()[:16]
        op_so = Path(tempfile.gettempdir()) / f"minimax_la_v6_op_{oh}.so"
        if not op_so.is_file():
            build_dir = Path(tempfile.mkdtemp(prefix="minimax_la_v6_op_"))
            try:
                op_cpp = build_dir / "laser_v6_op.cpp"
                op_cpp.write_text(_LA_V6_OP_CPP)
                tmp_op = build_dir / f"libla_v6_op_{os.getpid()}.so"
                cmd = [
                    cxx, "-O2", "-std=c++17", "-shared", "-fPIC",
                    f"-I{torch_dir}/include", f"-I{torch_dir}/include/torch/csrc/api/include",
                    f"-I{npu_dir}/include", f"-I{arch_home}/include",
                    str(op_cpp), "-o", str(tmp_op),
                    f"-L{npu_dir}/lib", "-ltorch_npu", f"-Wl,-rpath,{npu_dir}/lib",
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                os.replace(tmp_op, op_so)
            finally:
                shutil.rmtree(build_dir, ignore_errors=True)

        lib = ctypes.CDLL(str(cache_so))
        op_lib = ctypes.CDLL(str(op_so))
        raw_ptr = ctypes.cast(lib.launch_laser_v6, ctypes.c_void_p).value
        enq = op_lib.enqueue_laser_v6
        enq.argtypes = (
            [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 12
            + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        )
        enq._libs = (lib, op_lib)
        enq._raw_ptr = raw_ptr
        log.info("laser_v6 AscendC kernel ready (OpCommand async): %s", cache_so)
        return enq
    except Exception as exc:
        log.warning("laser_v6 build/load failed, falling back to mindiesd: %s", exc)
        return None


@cache
def _laser_runtime():
    import triton
    import triton.language as language
    from mindiesd.layers._custom_ops import laser_attention as ops_laser
    qk_k, v_k, tail_k, restore_k = _build_laser_kernels(triton, language)
    v6_fn = _laser_v6_fn()
    return ops_laser, qk_k, v_k, tail_k, restore_k, v6_fn


def _laser_compute(owner, x, table, cu, valid, setup, state):
    rows = len(x)
    weight, ops = setup
    raw_table = table
    table = table.contiguous()
    if (rows % 16 or x.dtype != torch.bfloat16 or table.dtype != torch.bfloat16
            or ops.get_npu_format(table) != _ND or not 16384 <= valid <= rows <= 17408):
        raise ValueError("laser_shape")
    ops_laser, qk_k, v_k, tail_k, restore_k, v6_fn = _laser_runtime()
    use_v6 = v6_fn is not None
    qk_scale = 0.00390625
    if isinstance(weight, tuple):
        qkv_w = weight
    else:
        if state.rot_views is None:
            state.rot_views = {}
        cached = state.rot_views.get(id(weight))
        if cached is None or cached[0] is not weight:
            parts = weight.chunk(3)
            views = tuple([z[i * 128:(i + _WIDTH) * 128].t() for z in parts] for i in range(0, 28, _WIDTH))
            state.rot_views[id(weight)] = weight, views
        else:
            views = cached[1]
        qkv_w = views[0]
    stream = _query_stream(x)
    padded = ((valid + 255) // 256) * 256
    pre_tokens = (padded - valid) if (valid % 256 != 0) else 2147483647
    bufs = getattr(state, "_laser_bufs", None)
    if bufs is None or bufs[0] != padded or bufs[1].device != x.device:
        bufs = (
            padded,
            torch.empty((1, 28, padded, 128), device=x.device, dtype=torch.float16),
            torch.empty((1, 28, padded, 128), device=x.device, dtype=torch.float16),
            torch.empty((1, 28, padded, 128), device=x.device, dtype=torch.float16),
        )
        state._laser_bufs = bufs
    _, oq, ok, ov = bufs
    eps = float(owner.q_norm.variance_epsilon)
    n_blocks = valid // 64
    start_row = n_blocks * 64
    eq4_mod = None
    eq4_plan = None
    pend = None
    try:
        from . import _minimax_equal4 as eq4_mod
        eq4_plan = eq4_mod.ACTIVE.get()
        if eq4_plan is not None:
            pend = eq4_plan._pending_done
    except Exception:
        eq4_mod = None
    use_xpipe = _XPIPE and not _QKV_OVERLAP and rows >= 16384
    if use_xpipe:
        cut = pend[2] if (pend is not None and pend[3].data_ptr() == x.data_ptr()) else (rows - 12288)
        c0 = (cut // 64) * 64
        if c0 >= 64 and c0 + 10240 < start_row:
            xpipe_chunks = (c0, 6144, 4096, rows - c0 - 10240)
        elif c0 >= 64 and c0 + 6144 < start_row:
            xpipe_chunks = (c0, 6144, rows - c0 - 6144)
        else:
            use_xpipe = False
    if use_xpipe:
        aux = _get_rot_aux_stream(x.device)
        cur_s = torch.npu.current_stream(x.device)
        n_ch = len(xpipe_chunks)
        ev_prev_pk = None
        prev_qkv = None
        off = 0
        try:
            for ci, sz in enumerate(xpipe_chunks):
                if ci == 1 and pend is not None and eq4_mod is not None:
                    eq4_mod.flush_pending_done(eq4_plan)
                    pend = None
                q_c, k_c, v_c = ops.npu_grouped_matmul([x[off:off + sz]] * 3, list(qkv_w), split_item=0, group_type=-1)
                if any(z.shape != (sz, 28 * 128) or not z.is_contiguous() or z.dtype != x.dtype
                       or z.device != x.device or ops.get_npu_format(z) != _ND for z in (q_c, k_c, v_c)):
                    raise ValueError("laser_projection")
                if ci < n_ch - 1:
                    nb_c = sz // 64
                    ev_q = cur_s.record_event()
                    with torch.npu.stream(aux):
                        aux.wait_event(ev_q)
                        qk_k[(40,)](q_c, owner.q_norm.weight, table, oq, off, nb_c, padded, eps, qk_scale, 64, 7, 40, num_warps=8)
                        qk_k[(40,)](k_c, owner.k_norm.weight, table, ok, off, nb_c, padded, eps, qk_scale, 64, 7, 40, num_warps=8)
                        v_k[(40,)](v_c, ov, off, nb_c, padded, 64, 40, num_warps=8)
                    ev_pk = aux.record_event()
                    if ev_prev_pk is not None:
                        cur_s.wait_event(ev_prev_pk)
                        prev_qkv = None
                    ev_prev_pk = ev_pk
                    prev_qkv = (q_c, k_c, v_c)
                else:
                    nb_c = n_blocks - (off // 64)
                    qk_k[(40,)](q_c, owner.q_norm.weight, table, oq, off, nb_c, padded, eps, qk_scale, 64, 7, 40, num_warps=8)
                    qk_k[(40,)](k_c, owner.k_norm.weight, table, ok, off, nb_c, padded, eps, qk_scale, 64, 7, 40, num_warps=8)
                    v_k[(40,)](v_c, ov, off, nb_c, padded, 64, 40, num_warps=8)
                    if start_row < padded:
                        tail_k[(28,)](
                            q_c, k_c, v_c, owner.q_norm.weight, owner.k_norm.weight, table,
                            oq, ok, ov, start_row, off, valid, padded, eps, qk_scale, 32, num_warps=4,
                        )
                    if ev_prev_pk is not None:
                        cur_s.wait_event(ev_prev_pk)
                        prev_qkv = None
                    del q_c, k_c, v_c
                off += sz
        except BaseException:
            cur_s.wait_stream(aux)
            if pend is not None and eq4_mod is not None:
                eq4_mod.flush_pending_done(eq4_plan)
            raise
        stream = None
        output = x.new_empty((rows, 28, 128))
    elif _QKV_OVERLAP:
        if pend is not None and eq4_mod is not None:
            eq4_mod.flush_pending_done(eq4_plan)
        aux = _get_rot_aux_stream(x.device)
        cur_s = torch.npu.current_stream(x.device)
        q_raw = ops.npu_grouped_matmul([x], [qkv_w[0]], split_item=0, group_type=-1)[0]
        if (q_raw.shape != (rows, 28 * 128) or not q_raw.is_contiguous()
                or q_raw.dtype != x.dtype or q_raw.device != x.device or ops.get_npu_format(q_raw) != _ND):
            raise ValueError("laser_projection")
        ev_q = cur_s.record_event()
        with torch.npu.stream(aux):
            aux.wait_event(ev_q)
            qk_k[(40,)](q_raw, owner.q_norm.weight, table, oq, 0, n_blocks, padded, eps, qk_scale, 64, 14, 40, num_warps=8)
        k_raw = ops.npu_grouped_matmul([x], [qkv_w[1]], split_item=0, group_type=-1)[0]
        if (k_raw.shape != (rows, 28 * 128) or not k_raw.is_contiguous()
                or k_raw.dtype != x.dtype or k_raw.device != x.device or ops.get_npu_format(k_raw) != _ND):
            cur_s.wait_stream(aux)
            raise ValueError("laser_projection")
        ev_k = cur_s.record_event()
        with torch.npu.stream(aux):
            aux.wait_event(ev_k)
            qk_k[(40,)](k_raw, owner.k_norm.weight, table, ok, 0, n_blocks, padded, eps, qk_scale, 64, 14, 40, num_warps=8)
        v_raw = ops.npu_grouped_matmul([x], [qkv_w[2]], split_item=0, group_type=-1)[0]
        if (v_raw.shape != (rows, 28 * 128) or not v_raw.is_contiguous()
                or v_raw.dtype != x.dtype or v_raw.device != x.device or ops.get_npu_format(v_raw) != _ND):
            cur_s.wait_stream(aux)
            raise ValueError("laser_projection")
        v_k[(40,)](v_raw, ov, 0, n_blocks, padded, 64, 40, num_warps=8)
        cur_s.wait_stream(aux)
        values = [q_raw, k_raw, v_raw]
    else:
        if pend is not None and eq4_mod is not None:
            eq4_mod.flush_pending_done(eq4_plan)
        values = list(ops.npu_grouped_matmul([x] * 3, list(qkv_w), split_item=0, group_type=-1))
        if len(values) != 3 or any(
            z.shape != (rows, 28 * 128) or not z.is_contiguous() or z.dtype != x.dtype
            or z.device != x.device or ops.get_npu_format(z) != _ND for z in values
        ):
            raise ValueError("laser_projection")
        qk_k[(40,)](values[0], owner.q_norm.weight, table, oq, 0, n_blocks, padded, eps, qk_scale, 64, 14, 40, num_warps=8)
        qk_k[(40,)](values[1], owner.k_norm.weight, table, ok, 0, n_blocks, padded, eps, qk_scale, 64, 14, 40, num_warps=8)
        v_k[(40,)](values[2], ov, 0, n_blocks, padded, 64, 40, num_warps=8)
    if not use_xpipe:
        qkv = [z.view(rows, 28, 128) for z in values]
        reason = _query_guard(owner, x, table, raw_table, cu, weight, qkv, stream)
        if reason == "stream" and stream is not None:
            raise ValueError("query_stream_changed")
        if reason:
            state.query_reason = state.query_reason or reason
            stream = None
            output = x.new_empty((rows, 28, 128))
        else:
            output = qkv[0]
        if start_row < padded:
            tail_k[(28,)](
                qkv[0], qkv[1], qkv[2], owner.q_norm.weight, owner.k_norm.weight, table,
                oq, ok, ov, start_row, 0, valid, padded, eps, qk_scale, 32, num_warps=4,
            )
        del qkv, values
    if use_v6:
        n_aic = getattr(state, "_laser_v6_naic", 0)
        if not n_aic:
            n_aic = int(getattr(torch.npu.get_device_properties(x.device), "cube_core_num", 20))
            state._laser_v6_naic = n_aic
        v6_ws = getattr(state, "_laser_v6_ws", None)
        need_ws = n_aic * 7 * 1024 * 1024
        if v6_ws is None or v6_ws[0].numel() < need_ws or v6_ws[0].device != x.device:
            v6_ws = (
                torch.empty(need_ws, device=x.device, dtype=torch.uint8),
                torch.empty(256, device=x.device, dtype=torch.float32),
            )
            state._laser_v6_ws = v6_ws
        v6_fn(
            v6_fn._raw_ptr, x.device.index, oq.data_ptr(), ok.data_ptr(), ov.data_ptr(),
            v6_ws[1].data_ptr(), output.data_ptr(), v6_ws[0].data_ptr(),
            1, n_aic, 1, 28, padded, padded, 128, 1, 0, 0,
            padded - valid, 0, (128.0 ** -0.5) * 65536.0, valid, rows, 256.0,
        )
    else:
        _, lo = ops_laser(
            oq, ok, ov, None, None, None,
            (128.0 ** -0.5) * 65536.0, 28, "BNSD", 1.0, pre_tokens, 1, True,
        )
        restore_k[(40,)](lo, output, rows, valid, padded, 64, 40, num_warps=8)
        del lo
    if getattr(owner, "_prefix", "") == "blocks.49.attn":
        state._laser_bufs = None
        state._laser_v6_ws = None
    state.restore_ok = True
    state.restore_writes += 1
    lc = getattr(state, "_laser_calls", 0) + 1
    state._laser_calls = lc
    if lc in (1, 50, 300):
        import logging
        logging.getLogger(__name__).info(
            "laser_attn rank=%d calls=%d rows=%d valid=%d padded=%d pre_tokens=%d reused=%d nz=%d ov=%d xpipe=%d v6=%d",
            state.wide_rank, lc, rows, valid, padded, pre_tokens, int(stream is not None), int(isinstance(weight, tuple)), int(_QKV_OVERLAP), int(use_xpipe), int(use_v6),
        )
    return output, stream is not None

@cache
def _rot_kernel():
    import triton
    import triton.language as language
    return _build_rot_kernel(triton, language)[int(_V_PACK)]


def _rot_project(owner, x, ops, rhs, heads):
    rows = len(x)
    values = list(ops.npu_grouped_matmul([x]*3, rhs, split_item=0, group_type=-1))
    if len(values) != 3 or any(z.shape != (rows,heads*128) or not z.is_contiguous()
            or z.dtype != x.dtype or z.device != x.device for z in values):
        raise ValueError("rot_projection")
    values = [z.view(rows,heads,128) for z in values]
    for i,norm in enumerate((owner.q_norm,owner.k_norm)):
        y = ops.npu_rms_norm(values[i],norm.weight,epsilon=norm.variance_epsilon)[0]
        if (not y.is_contiguous() or y.shape != values[i].shape or y.dtype != x.dtype
                or y.device != x.device or ops.get_npu_format(y) != _ND):
            raise ValueError("rot_norm")
        values[i] = y
    if _V_PACK and ops.get_npu_format(values[2]) != _ND:
        raise ValueError("rot_value_layout")
    return values



def _query_stream(x):
    try:
        if (torch.is_grad_enabled() or x.device.type != "npu" or torch.npu.current_device() != x.device.index
                or torch.npu.is_current_stream_capturing()):
            return None
        return torch.npu.current_stream(x.device)
    except (AttributeError,RuntimeError,TypeError,ValueError):
        return None


def _query_guard(owner,x,table,raw_table,cu,weight,qkv,stream):
    # Only the fresh, full-size native RMSNorm result may be consumed as scratch.
    q,k,v = qkv
    try:
        if stream is None or _query_stream(x) != stream:
            return "stream"
        if (type(q) is not torch.Tensor or q._base is not None or q.grad_fn is not None
                or any(z.requires_grad for z in (q,k,v,x,table))
                or q.dtype != torch.bfloat16 or q.device != x.device or q.shape != (len(x),28,128)
                or q.stride() != (3584,128,1) or q.storage_offset() != 0):
            return "layout"
        storage = q.untyped_storage()
        start = q.data_ptr()
        stop = start + q.nbytes
        if not start or storage.data_ptr() != start or storage.nbytes() != q.nbytes:
            return "storage"
        weights = weight if isinstance(weight, tuple) else (weight,)
        for z in (x, *weights, k, v, table, raw_table, cu, owner.q_norm.weight, owner.k_norm.weight):
            if z.device == q.device:
                other = z.untyped_storage()
                base = other.data_ptr()
                if not base or (base < stop and start < base + other.nbytes()):
                    return "alias"
    except (AttributeError,RuntimeError,TypeError,ValueError) as exc:
        return "guard_" + type(exc).__name__
    return ""


def _query_check(stream,q):
    if stream is not None and _query_stream(q) != stream:
        raise ValueError("query_stream_changed")


def _rot_group(target, q, k, v, table, launch, attention, ends, scale, stream=None):
    rows,heads,_ = target.shape
    if stream is not None:
        _query_check(stream,q)
        if (not _V_PACK or heads != 28 or q.data_ptr() != target.data_ptr()
                or q.stride() != target.stride()):
            raise ValueError("query_route")
    src = (q,k,v) if _V_PACK else (q,k)
    out = [z.new_empty((heads//2,rows,2,128)) for z in src]
    launch[(40,)](*src,table,*out,rows,heads*128,16,40,num_warps=8)
    _query_check(stream,target)
    del q,k,src
    state = _STATE.get()
    cfg = _restore_start(state,target,stream)
    check = cfg is not None and state.restore_checked < _RESTORE_CHECKS
    restored = 0
    for j in range(0,heads,2*_PAIRS):
        count = min(_PAIRS,(heads-j)//2)
        stop = j+2*count
        blocks = [z[j//2:stop//2] for z in out]
        if not _V_PACK:
            blocks.append(v[:,j:stop].view(rows,count,2,128).transpose(0,1).contiguous())
        packed = [z.view(count*rows,2,128) for z in blocks]
        offsets = ends[count]
        value = attention(*packed,offsets,offsets,softmax_scale=scale)
        if value.shape != packed[0].shape or value.device != v.device or value.dtype != v.dtype:
            raise ValueError("rot_result")
        _query_check(stream,target)
        if cfg is not None:
            try:
                _restore_do(cfg,target,value,j)
            except Exception as exc:
                state.restore_reason="write_"+type(exc).__name__
                if check and j:
                    target[:,:j].view(rows,j//2,2,128).copy_(out[0][:j//2].transpose(0,1))
                cfg=None
            else:
                restored+=1
                state.restore_writes+=1
                if check:
                    # 此双头组的 Q 已由同流 TND 读完。余下各组读取不相交的 Q。
                    packed[0].copy_(value)
        if cfg is None:
            target[:,j:stop].view(rows,count,2,128).copy_(value.view(count,rows,2,128).transpose(0,1))
        del value,packed,blocks
    if cfg is not None and restored==7:
        _query_check(stream,target)
        if not check or _restore_finish(state,target,out[0]):
            state.restore_ok=True


def _rot_compute(owner,x,table,cu,valid,layout,segments,setup,backend,state):
    if _LASER and _WIDTH == 28 and _REUSE_QUERY and _V_PACK and _SHADOW == 0 and not getattr(state, "_laser_failed", False):
        try:
            return _laser_compute(owner, x, table, cu, valid, setup, state)
        except Exception as exc:
            state._laser_failed = True
            state._laser_bufs = None
            import logging
            logging.getLogger(__name__).warning("laser_attn fallback to TND: %s: %s", type(exc).__name__, str(exc)[:160])
    rows = len(x)
    weight,ops = setup
    raw_table = table
    table = table.contiguous()
    if rows%16 or x.dtype != torch.bfloat16 or ops.get_npu_format(table) != _ND:
        raise ValueError("rot_table")
    launch = _rot_kernel()
    if state.rot_views is None:
        state.rot_views = {}
    if isinstance(weight, tuple):
        views = (list(weight),)
    else:
        cached = state.rot_views.get(id(weight))
        if cached is None or cached[0] is not weight:
            parts = weight.chunk(3)
            views = tuple([z[i*128:(i+_WIDTH)*128].t() for z in parts] for i in range(0,28,_WIDTH))
            state.rot_views[id(weight)] = weight,views
        else:
            views = cached[1]

    stream = None
    if _REUSE_QUERY:
        stream = _query_stream(x)
        qkv = _rot_project(owner,x,ops,views[0],_WIDTH)
        reason = _query_guard(owner,x,table,raw_table,cu,weight,qkv,stream)
        if reason == "stream" and stream is not None:
            raise ValueError("query_stream_changed")
        if reason:
            state.query_reason = state.query_reason or reason
            stream = None
            output = x.new_empty((rows,28,128))
        else:
            output = qkv[0]
        target = output
    else:
        output = x.new_empty((rows,28,128))
        target = output[:,:_WIDTH]
    # The first group enters the model's normal metadata, mask and varlen path.
    # Only this layer's remaining groups share the resolved offsets and scale.
    route = []
    def first_group(attention,q,k,v,ends,scale):
        _rot_group(target,q,k,v,table,launch,attention,ends,scale,stream)
        route.extend((attention,ends,scale))

    job = [target, [valid,rows] if valid < rows else [rows], False, first_group]
    if not _REUSE_QUERY:
        qkv = _rot_project(owner,x,ops,views[0],_WIDTH)
    token = backend._MINIMAX_WIDE.set(job)
    try:
        result = _packed(owner,qkv,cu,valid,rows,layout,segments)
    finally:
        backend._MINIMAX_WIDE.reset(token)
    if (not job[2] or len(route) != 3 or result.shape != target.shape or result.dtype != x.dtype
            or result.device != x.device or result.data_ptr() != target.data_ptr()
            or result.stride() != target.stride()):
        raise ValueError("rot_route")
    del result,qkv,job
    if _WIDTH == 28:
        _query_check(stream,output)
        return output,stream is not None
    lock = backend._MINIMAX_CHUNK_GROUP_LOCK
    if not lock.acquire(blocking=False):
        raise ValueError("rot_busy")
    try:
        for i,head in enumerate(range(_WIDTH,28,_WIDTH),1):
            values = _rot_project(owner,x,ops,views[i],min(_WIDTH,28-head))
            _rot_group(output[:,head:head+_WIDTH],*values,table,launch,*route)
            del values
    finally:
        lock.release()
    return output,False


# 由构建脚本追加到原组投影模块，内核和验证使用同一请求状态。
_RESTORE_MODE = "t16n40"
_RESTORE_CHECKS = 1
_RESTORE_CONFIGS = {
    "t16n40":(16,40,False), "t16n20":(16,20,False), "t16n80":(16,80,False),
    "t32n40":(32,40,False), "zip16":(16,40,True), "zip32":(32,40,True),
}


def _build_restore(triton,lang):
    global tl
    tl=lang
    @triton.jit
    def restore(p,y,rows,pairs:tl.constexpr,T:tl.constexpr,N:tl.constexpr):
        blocks=rows//T
        for j in range(tl.program_id(0),pairs*blocks,N):
            pair=j//blocks
            row=(j%blocks)*T
            src=tl.make_block_ptr(p+pair*rows*256,shape=(rows,256),strides=(256,1),
                offsets=(row,0),block_shape=(T,256),order=(1,0))
            dst=tl.make_block_ptr(y+pair*256,shape=(rows,256),strides=(3584,1),
                offsets=(row,0),block_shape=(T,256),order=(1,0))
            tl.store(dst,tl.load(src))

    @triton.jit
    def restore_alt(p,y,rows,T:tl.constexpr,N:tl.constexpr,ZIP:tl.constexpr):
        blocks=rows//T
        for j in range(tl.program_id(0),2*blocks,N):
            if ZIP:
                pair=j%2
                row=(j//2)*T
            else:
                pair=j//blocks
                row=(j%blocks)*T
            src=tl.make_block_ptr(p+pair*rows*256,shape=(rows,256),strides=(256,1),
                offsets=(row,0),block_shape=(T,256),order=(1,0))
            dst=tl.make_block_ptr(y+pair*256,shape=(rows,256),strides=(3584,1),
                offsets=(row,0),block_shape=(T,256),order=(1,0))
            tl.store(dst,tl.load(src))
        if T==32:
            if rows%32!=0:
                i=tl.program_id(0)
                if i<2:
                    last=tl.make_block_ptr(p+i*rows*256,shape=(rows,256),strides=(256,1),
                        offsets=(rows-16,0),block_shape=(16,256),order=(1,0))
                    dest=tl.make_block_ptr(y+i*256,shape=(rows,256),strides=(3584,1),
                        offsets=(rows-16,0),block_shape=(16,256),order=(1,0))
                    tl.store(dest,tl.load(last))
    return restore,restore_alt


@cache
def _restore_kernels():
    import triton
    import triton.language as language
    return _build_restore(triton,language)


def _restore_start(state,target,stream):
    if state is None or state.restore_reason:
        return None
    try:
        rows=len(target)
        ops=_runtime(target.device.index)
        if (stream is None or _query_stream(target)!=stream or _WIDTH!=28 or _PAIRS!=2
                or not _V_PACK or not _REUSE_QUERY or type(target) is not torch.Tensor
                or not 16384<=rows<=17408 or rows%16 or target.shape!=(rows,28,128)
                or target.requires_grad or target.grad_fn is not None or target.dtype!=torch.bfloat16
                or not target.is_contiguous() or target.stride()!=(3584,128,1)
                or target.storage_offset()!=0 or ops is None or ops.get_npu_format(target)!=_ND
                or (state.restore_rows and state.restore_rows!=rows)):
            state.restore_reason="layout"
            return None
        state.restore_rows=rows
        return ops,_restore_kernels(),_RESTORE_CONFIGS[_RESTORE_MODE]
    except Exception as exc:
        state.restore_reason="setup_"+type(exc).__name__
        return None


def _restore_do(cfg,target,value,j):
    ops,kernels,config=cfg
    rows=len(target)
    if (type(value) is not torch.Tensor or value.requires_grad or value.grad_fn is not None
            or value.dtype!=torch.bfloat16 or value.device!=target.device
            or value.shape!=(2*rows,2,128) or value.stride()!=(256,128,1)
            or not value.is_contiguous() or ops.get_npu_format(value)!=_ND
            or j<0 or j>24 or j%4):
        raise ValueError("restore_layout")
    a,b=value.data_ptr(),target.data_ptr()
    if not a or not b or (a<b+target.nbytes and b<a+value.nbytes):
        raise ValueError("restore_alias")
    t,n,zipped=config
    if t==16 and not zipped:
        kernels[0][(n,)](value,target[:,j:],rows,2,t,n,num_warps=8)
    else:
        kernels[1][(n,)](value,target[:,j:],rows,t,n,zipped,num_warps=8)


def _restore_finish(state,target,reference):
    rows=len(target)
    vals=target.view(rows,14,2,128)
    original=reference.transpose(0,1)
    diff=torch.zeros((),dtype=torch.int64,device=target.device)
    for want,got in zip(original.split(512),vals.split(512),strict=True):
        diff.add_(torch.count_nonzero(want.contiguous().view(torch.int16)!=got.view(torch.int16)))
    different=int(diff.item())
    state.restore_checked+=1
    state.restore_words+=target.numel()
    state.restore_diff+=different
    if different:
        vals.copy_(original)
        state.restore_reason="difference"
        return False
    return True


_orig_projection_setup = globals().get("_projection_setup")


def _projection_setup(owner, x):
    layer = owner.qkv_proj
    nz = getattr(layer, "_opt9_nz", None)
    if nz is not None:
        state = _STATE.get()
        if state is None or not state.enabled or state.rejected:
            return None
        if (
            owner.vdn is not None
            or owner.to_gate_compress is not None
            or owner.num_heads != 28
            or owner.num_kv_heads != 28
            or owner.head_dim != 128
            or x.ndim != 2
            or not 16384 <= x.shape[0] <= 17408
            or x.shape[0] % 16
            or x.shape[1] != _INPUT
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.storage_offset() != 0
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("npu")
            or torch.compiler.is_compiling()
            or torch.npu.is_current_stream_capturing()
        ):
            state.fallback_reason = state.fallback_reason or "projection_geometry"
            return None
        npu = _runtime(x.device.index)
        method = layer.quant_method
        if (
            npu is None
            or npu.get_npu_format(x) != _ND
            or _METHODS.get(_identity(layer)) != _identity(method)
            or layer.training
            or layer.bias is not None
            or not layer.return_bias
            or layer.gather_output
            or layer.tp_size != 2
            or layer.tp_rank not in (0, 1)
            or getattr(layer, "disable_tp", False)
            or getattr(layer, "quant_config", None) is not None
            or getattr(layer, "custom_op", None) is not None
            or getattr(layer, "out_dtype", None) is not None
            or getattr(layer, "_compiled_call_impl", None) is not None
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or vars(layer).get("forward") is not getattr(layer, "_opt9_fwd", None)
            or "apply" in vars(method)
            or not isinstance(nz, tuple)
            or len(nz) != 3
            or any(
                w.requires_grad or w.shape != (_INPUT, _PARTITION) or w.device != x.device
                or w.dtype != torch.bfloat16 or npu.get_npu_format(w) != _NZ
                for w in nz
            )
        ):
            state.fallback_reason = state.fallback_reason or "nz_layout"
            return None
        return nz, npu
    return _orig_projection_setup(owner, x)
