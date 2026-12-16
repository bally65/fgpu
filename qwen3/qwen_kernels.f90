! qwen_kernels.f90 — Qwen3 推論用的 GPU 核心，全部用 FORTRAN 寫，由 fgpu 編譯到 Apple GPU
!
! fgpu 規則：第一個參數（value 傳的整數）是執行緒編號，從 0 起；其餘參數一律傳參考，依序對應 buffer(0)、buffer(1)…
! 陣列一律宣告成 (0:*)，索引從 0 起，和執行緒編號一致。
! 命名規則：全部小寫、不用單一字母的大寫，避免 FORTRAN 不分大小寫造成的撞名（見 docs/PERF_NOTES.zh-TW.md「踩過的坑」第 5 點）。

! 4-bit 矩陣乘向量，照 MLX 的 qmv_fast 設計移植（MLX：Copyright © 2023-2024 Apple Inc.，MIT 授權）
! 派工：群組數 = n_out/8，每群組 64 條執行緒（2 個 SIMD 群組 × 32），每個 SIMD 群組負責 4 列輸出
! 每條執行緒每輪讀 16 個 x 放暫存器，同時給 4 列用；32 條執行緒讀相鄰的權重，最後 simd_sum
! 權重排法 = 檔案原樣：packed (n_in/8, n_out)；scl、bia 是 bf16 (n_in/64, n_out)，每個 32 位元字裝兩個
! 需要 n_in 是 512 的倍數、n_out 是 8 的倍數。dims = [n_in, n_out]
! 小技巧（MLX）：x 事先除以 16、256、4096，解 4-bit 時只要 iand 不用移位
subroutine k_qmv(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: n_in, nw, ngrp, lane, row0, kb, xb, ig, wi, sw, bw
  integer(c_int) :: w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b
  real(c_float) :: x00, x01, x02, x03, x04, x05, x06, x07, x08, x09, x10, x11, x12, x13, x14, x15
  real(c_float) :: xsum, dot, acc0, acc1, acc2, acc3
  n_in = dims(0); nw = n_in / 8; ngrp = n_in / 64
  lane = fg_lane()
  row0 = fg_tgid_x()*8 + fg_sgid()*4
  acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0
  do kb = 0, n_in - 1, 512
     xb = kb + lane*16
     x00 = xin(xb + 0)
     x01 = xin(xb + 1)
     x02 = xin(xb + 2)
     x03 = xin(xb + 3)
     x04 = xin(xb + 4)
     x05 = xin(xb + 5)
     x06 = xin(xb + 6)
     x07 = xin(xb + 7)
     x08 = xin(xb + 8)
     x09 = xin(xb + 9)
     x10 = xin(xb + 10)
     x11 = xin(xb + 11)
     x12 = xin(xb + 12)
     x13 = xin(xb + 13)
     x14 = xin(xb + 14)
     x15 = xin(xb + 15)
     xsum = x00 + x01 + x02 + x03 + x04 + x05 + x06 + x07 + x08 + x09 + x10 + x11 + x12 + x13 + x14 + x15
     x01 = x01 / 16; x02 = x02 / 256; x03 = x03 / 4096
     x05 = x05 / 16; x06 = x06 / 256; x07 = x07 / 4096
     x09 = x09 / 16; x10 = x10 / 256; x11 = x11 / 4096
     x13 = x13 / 16; x14 = x14 / 256; x15 = x15 / 4096
     ig = xb / 64
     wi = xb / 8
     ! 4 列完全展開：先把 4 列的權重都讀進來，GPU 可以同時發出 8 個讀取
     w0a = packed((row0 + 0)*nw + wi); w0b = packed((row0 + 0)*nw + wi + 1)
     w1a = packed((row0 + 1)*nw + wi); w1b = packed((row0 + 1)*nw + wi + 1)
     w2a = packed((row0 + 2)*nw + wi); w2b = packed((row0 + 2)*nw + wi + 1)
     w3a = packed((row0 + 3)*nw + wi); w3b = packed((row0 + 3)*nw + wi + 1)
     dot = x00*real(iand(iand(w0a, 65535), 15), c_float) + x01*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02*real(iand(iand(w0a, 65535), 3840), c_float) + x03*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w0a, 16), 15), c_float) + x05*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w0a, 16), 3840), c_float) + x07*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08*real(iand(iand(w0b, 65535), 15), c_float) + x09*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10*real(iand(iand(w0b, 65535), 3840), c_float) + x11*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w0b, 16), 15), c_float) + x13*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w0b, 16), 3840), c_float) + x15*real(iand(shiftr(w0b, 16), 61440), c_float)
     sw = scl(((row0 + 0)*ngrp + ig)/2); bw = bia(((row0 + 0)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc0 = acc0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w1a, 65535), 15), c_float) + x01*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02*real(iand(iand(w1a, 65535), 3840), c_float) + x03*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w1a, 16), 15), c_float) + x05*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w1a, 16), 3840), c_float) + x07*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08*real(iand(iand(w1b, 65535), 15), c_float) + x09*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10*real(iand(iand(w1b, 65535), 3840), c_float) + x11*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w1b, 16), 15), c_float) + x13*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w1b, 16), 3840), c_float) + x15*real(iand(shiftr(w1b, 16), 61440), c_float)
     sw = scl(((row0 + 1)*ngrp + ig)/2); bw = bia(((row0 + 1)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc1 = acc1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w2a, 65535), 15), c_float) + x01*real(iand(iand(w2a, 65535), 240), c_float) &
           + x02*real(iand(iand(w2a, 65535), 3840), c_float) + x03*real(iand(iand(w2a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w2a, 16), 15), c_float) + x05*real(iand(shiftr(w2a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w2a, 16), 3840), c_float) + x07*real(iand(shiftr(w2a, 16), 61440), c_float) &
         + x08*real(iand(iand(w2b, 65535), 15), c_float) + x09*real(iand(iand(w2b, 65535), 240), c_float) &
           + x10*real(iand(iand(w2b, 65535), 3840), c_float) + x11*real(iand(iand(w2b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w2b, 16), 15), c_float) + x13*real(iand(shiftr(w2b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w2b, 16), 3840), c_float) + x15*real(iand(shiftr(w2b, 16), 61440), c_float)
     sw = scl(((row0 + 2)*ngrp + ig)/2); bw = bia(((row0 + 2)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc2 = acc2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w3a, 65535), 15), c_float) + x01*real(iand(iand(w3a, 65535), 240), c_float) &
           + x02*real(iand(iand(w3a, 65535), 3840), c_float) + x03*real(iand(iand(w3a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w3a, 16), 15), c_float) + x05*real(iand(shiftr(w3a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w3a, 16), 3840), c_float) + x07*real(iand(shiftr(w3a, 16), 61440), c_float) &
         + x08*real(iand(iand(w3b, 65535), 15), c_float) + x09*real(iand(iand(w3b, 65535), 240), c_float) &
           + x10*real(iand(iand(w3b, 65535), 3840), c_float) + x11*real(iand(iand(w3b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w3b, 16), 15), c_float) + x13*real(iand(shiftr(w3b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w3b, 16), 3840), c_float) + x15*real(iand(shiftr(w3b, 16), 61440), c_float)
     sw = scl(((row0 + 3)*ngrp + ig)/2); bw = bia(((row0 + 3)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc3 = acc3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
  end do
  acc0 = fg_simd_sum(acc0); acc1 = fg_simd_sum(acc1); acc2 = fg_simd_sum(acc2); acc3 = fg_simd_sum(acc3)
  if (lane == 0) then
     yout(row0) = acc0; yout(row0 + 1) = acc1; yout(row0 + 2) = acc2; yout(row0 + 3) = acc3
  end if
end subroutine

! 取出詞嵌入（4-bit 解壓）：執行緒 jj = 第幾個字 × n_in + 第幾維，第 t 個字是 tokv(t)。dims = [n_in, n_out]
subroutine k_embed(jj, packed, scl, bia, xout, tokv, dims) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: jj
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), tokv(0:*), dims(0:*)
  real(c_float) :: xout(0:*)
  integer(c_int) :: row, word, qv, ngrp, sw, bw, ee
  row = tokv(jj / dims(0))
  ee = mod(jj, dims(0))
  ngrp = dims(0) / 64
  word = packed(row*(dims(0)/8) + ee/8)
  qv = iand(shiftr(word, 4*mod(ee, 8)), 15)
  sw = scl((row*ngrp + ee/64)/2); bw = bia((row*ngrp + ee/64)/2)
  if (mod(ee/64, 2) == 0) then
     sw = shiftl(sw, 16); bw = shiftl(bw, 16)
  else
     sw = iand(sw, -65536); bw = iand(bw, -65536)
  end if
  xout(jj) = transfer(sw, 1.0_c_float)*real(qv, c_float) + transfer(bw, 1.0_c_float)
end subroutine

! RMSNorm 拆兩步，都平行：
! 第 1 步：每條執行緒算 64 個元素的平方和（每列長度 dim 必須是 64 的倍數）
subroutine k_sqsum(ig, xin, part) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: ig
  real(c_float) :: xin(0:*), part(0:*)
  integer(c_int) :: jj
  real(c_float) :: acc
  acc = 0
  do jj = 0, 63
     acc = acc + xin(ig*64 + jj)**2
  end do
  part(ig) = acc
end subroutine

! 第 2 步：每條執行緒一個元素，把自己那一列的部分和加起來（dim/64 個），再正規化；可以原地做
subroutine k_rmsapply(jj, xin, wt, part, yout, dim, eps) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: jj
  real(c_float) :: xin(0:*), wt(0:*), part(0:*), yout(0:*), eps
  integer(c_int) :: dim, row, npart, ip
  real(c_float) :: ss
  row = jj / dim
  npart = dim / 64
  ss = 0
  do ip = 0, npart - 1
     ss = ss + part(row*npart + ip)
  end do
  yout(jj) = xin(jj) / sqrt(ss / dim + eps) * wt(mod(jj, dim))
end subroutine

! RoPE：執行緒 it = 頭編號 × (hd/2) + 配對編號；cosv、sinv 由 CPU 依位置算好
subroutine k_rope(it, vec, cosv, sinv, hd) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: it
  real(c_float) :: vec(0:*), cosv(0:*), sinv(0:*)
  integer(c_int) :: hd, half, ih, ii
  real(c_float) :: x1, x2
  half = hd / 2
  ih = it / half
  ii = mod(it, half)
  x1 = vec(ih*hd + ii)
  x2 = vec(ih*hd + ii + half)
  vec(ih*hd + ii) = x1*cosv(ii) - x2*sinv(ii)
  vec(ih*hd + ii + half) = x2*cosv(ii) + x1*sinv(ii)
end subroutine

! 把這個位置的 K、V 存進快取；快取排法 (n_kv*hd, max_tok)
subroutine k_kvstore(jj, kvec, vvec, kcache, vcache, pos, nkvd) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: jj
  real(c_float) :: kvec(0:*), vvec(0:*), kcache(0:*), vcache(0:*)
  integer(c_int) :: pos, nkvd
  kcache(pos*nkvd + jj) = kvec(jj)
  vcache(pos*nkvd + jj) = vvec(jj)
end subroutine

! 注意力拆三步。dims = [head_dim, n_head, n_kv, 目前長度 ntok, max_tok]
! scratch 放每個頭的分數（n_head × max_tok）
! 第 1 步：每條執行緒算一個（頭, 位置）的分數 q·k / √hd
subroutine k_scores(iw, qvec, kcache, scratch, dims) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: iw
  real(c_float) :: qvec(0:*), kcache(0:*), scratch(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: hd, nhead, nkv, ntok, maxt, ih, it, ikv, jj
  real(c_float) :: sc
  hd = dims(0); nhead = dims(1); nkv = dims(2); ntok = dims(3); maxt = dims(4)
  ih = iw / ntok
  it = mod(iw, ntok)
  ikv = ih / (nhead / nkv)                ! 分組查詢：幾個查詢頭共用一組 K/V
  sc = 0
  do jj = 0, hd - 1
     sc = sc + qvec(ih*hd + jj) * kcache(it*nkv*hd + ikv*hd + jj)
  end do
  scratch(ih*maxt + it) = sc / sqrt(real(hd, c_float))
end subroutine

! 第 2 步：每條執行緒一個頭，做 softmax（只跑 ntok 個數，很短）
subroutine k_softmax(ih, scratch, dims) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: ih
  real(c_float) :: scratch(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: ntok, maxt, it
  real(c_float) :: mx, zsum
  ntok = dims(3); maxt = dims(4)
  mx = scratch(ih*maxt)
  do it = 1, ntok - 1
     mx = max(mx, scratch(ih*maxt + it))
  end do
  zsum = 0
  do it = 0, ntok - 1
     scratch(ih*maxt + it) = exp(scratch(ih*maxt + it) - mx)
     zsum = zsum + scratch(ih*maxt + it)
  end do
  do it = 0, ntok - 1
     scratch(ih*maxt + it) = scratch(ih*maxt + it) / zsum
  end do
end subroutine

! 第 3 步：每條執行緒一個（頭, 維度）的輸出 = Σ 機率 × V
subroutine k_attnout(iw, vcache, scratch, att, dims) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: iw
  real(c_float) :: vcache(0:*), scratch(0:*), att(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: hd, nhead, nkv, ntok, maxt, ih, jj, ikv, it
  real(c_float) :: acc
  hd = dims(0); nhead = dims(1); nkv = dims(2); ntok = dims(3); maxt = dims(4)
  ih = iw / hd
  jj = mod(iw, hd)
  ikv = ih / (nhead / nkv)
  acc = 0
  do it = 0, ntok - 1
     acc = acc + scratch(ih*maxt + it) * vcache(it*nkv*hd + ikv*hd + jj)
  end do
  att(iw) = acc
end subroutine

! 殘差相加：xio += yin
subroutine k_add(jj, xio, yin) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: jj
  real(c_float) :: xio(0:*), yin(0:*)
  xio(jj) = xio(jj) + yin(jj)
end subroutine

! SwiGLU：gate = silu(gate) × up
subroutine k_silu_mul(jj, gatev, upv) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: jj
  real(c_float) :: gatev(0:*), upv(0:*)
  gatev(jj) = gatev(jj) / (1 + exp(-gatev(jj))) * upv(jj)
end subroutine

! ======== 融合核心（照 MLX 的做法：一個群組處理一整列／一個頭，用 SIMD 加總與共享記憶體）========

! RMSNorm：一個群組處理一列（長度 dims(0)；第幾列 = 群組編號），執行緒數 = fg_tpg_x()（32 的倍數，最多 1024）
subroutine k_rmsnorm1(gid, xin, wt, yout, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xin(0:*), wt(0:*), yout(0:*), eps
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_p(32)
  integer(c_int) :: lid, nt, dim, jj, kk, rb
  real(c_float) :: ss, tot, inv
  lid = fg_lid_x(); nt = fg_tpg_x(); dim = dims(0); rb = fg_tgid_x()*dim   ! 一個群組一列
  ss = 0
  do jj = lid, dim - 1, nt
     ss = ss + xin(rb + jj)**2
  end do
  ss = fg_simd_sum(ss)
  if (fg_lane() == 0) tg_p(fg_sgid() + 1) = ss
  call fg_barrier()
  tot = 0
  do kk = 1, nt / 32
     tot = tot + tg_p(kk)
  end do
  inv = 1 / sqrt(tot / dim + eps)
  do jj = lid, dim - 1, nt
     yout(rb + jj) = xin(rb + jj) * inv * wt(jj)
  end do
end subroutine

! 殘差相加＋RMSNorm：xio += yin，然後 xnout = norm(xio)·wt。一個群組
subroutine k_add_norm(gid, xio, yin, wt, xnout, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xio(0:*), yin(0:*), wt(0:*), xnout(0:*), eps
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_p(32)
  integer(c_int) :: lid, nt, dim, jj, kk, rb
  real(c_float) :: ss, tot, inv, vv
  lid = fg_lid_x(); nt = fg_tpg_x(); dim = dims(0); rb = fg_tgid_x()*dim   ! 一個群組一列
  ss = 0
  do jj = lid, dim - 1, nt
     vv = xio(rb + jj) + yin(rb + jj)
     xio(rb + jj) = vv
     ss = ss + vv**2
  end do
  ss = fg_simd_sum(ss)
  if (fg_lane() == 0) tg_p(fg_sgid() + 1) = ss
  call fg_barrier()
  tot = 0
  do kk = 1, nt / 32
     tot = tot + tg_p(kk)
  end do
  inv = 1 / sqrt(tot / dim + eps)
  do jj = lid, dim - 1, nt
     xnout(rb + jj) = xio(rb + jj) * inv * wt(jj)
  end do
end subroutine

! q、k 每個頭的 RMSNorm ＋ RoPE ＋ 把 k、v 寫進 KV 快取，一次做完
! 群組數 = (n_head + n_kv) × 字數（x：前面是 q 的頭、後面是 k 的頭；y：第 t 個字），每群組 head_dim 條執行緒
! dims = [head_dim, n_head, n_kv, 第 0 個字的位置]；cosv、sinv 每個字一列（head_dim/2 個）
subroutine k_qk_prep(gid, qvec, kvec, vvec, qnw, knw, cosv, sinv, kcache, vcache, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kvec(0:*), vvec(0:*), qnw(0:*), knw(0:*), cosv(0:*), sinv(0:*)
  real(c_float) :: kcache(0:*), vcache(0:*), eps
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_p(32), tg_v(256)
  integer(c_int) :: hd, nhead, nkv, pos, grp, jj, hk, half, kk, tt, qo, ko, co
  real(c_float) :: src, wv, ss, tot, val, outv
  hd = dims(0); nhead = dims(1); nkv = dims(2)
  grp = fg_tgid_x(); jj = fg_lid_x(); tt = fg_tgid_y()
  pos = dims(3) + tt
  qo = tt*nhead*hd; ko = tt*nkv*hd; co = tt*(hd/2)
  hk = grp - nhead
  if (grp < nhead) then
     src = qvec(qo + grp*hd + jj); wv = qnw(jj)
  else
     src = kvec(ko + hk*hd + jj); wv = knw(jj)
  end if
  ss = fg_simd_sum(src*src)
  if (fg_lane() == 0) tg_p(fg_sgid() + 1) = ss
  call fg_barrier()
  tot = 0
  do kk = 1, hd / 32
     tot = tot + tg_p(kk)
  end do
  val = src / sqrt(tot / hd + eps) * wv
  tg_v(jj + 1) = val
  call fg_barrier()
  half = hd / 2
  if (jj < half) then
     outv = val*cosv(co + jj) - tg_v(jj + half + 1)*sinv(co + jj)
  else
     outv = val*cosv(co + jj - half) + tg_v(jj - half + 1)*sinv(co + jj - half)
  end if
  if (grp < nhead) then
     qvec(qo + grp*hd + jj) = outv
  else
     kcache(pos*nkv*hd + hk*hd + jj) = outv
     vcache(pos*nkv*hd + hk*hd + jj) = vvec(ko + hk*hd + jj)
  end if
end subroutine

! 注意力，照 MLX 的 sdpa_vector：一個群組處理一個查詢頭，1024 條執行緒 = 32 個 SIMD 群組
! 每個 SIMD 群組輪流處理第 sg、sg+32、… 個位置，用線上 softmax 累積；每條執行緒負責 4 個維度（head_dim = 128）
! 最後透過共享記憶體把 32 個 SIMD 群組的結果合併。群組 (頭, 第 t 個字)
! dims = [head_dim, n_head, n_kv, 第 0 個字看得到的位置數]；第 t 個字看得到 dims(3)+t 個（因果遮罩）
subroutine k_attn1(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kcache(0:*), vcache(0:*), att(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_m(32), tg_s(32), tg_o(4096)
  integer(c_int) :: hd, nhead, nkv, ntok, ih, sg, lane, lid, ikv, nkvd, qb, kb, it, gg, tt
  real(c_float) :: q0, q1, q2, q3, o0, o1, o2, o3, mx, mnew, ssum, sc, fa, eb, gmax, num, den, ff
  hd = dims(0); nhead = dims(1); nkv = dims(2)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane(); lid = fg_lid_x(); tt = fg_tgid_y()
  ntok = dims(3) + tt
  ikv = ih / (nhead / nkv)
  nkvd = nkv * hd
  qb = tt*nhead*hd + ih*hd + lane*4
  sc = 1 / sqrt(real(hd, c_float))
  q0 = qvec(qb)*sc; q1 = qvec(qb + 1)*sc; q2 = qvec(qb + 2)*sc; q3 = qvec(qb + 3)*sc
  mx = -1e30; ssum = 0
  o0 = 0; o1 = 0; o2 = 0; o3 = 0
  do it = sg, ntok - 1, 32
     kb = it*nkvd + ikv*hd + lane*4
     sc = fg_simd_sum(q0*kcache(kb) + q1*kcache(kb + 1) + q2*kcache(kb + 2) + q3*kcache(kb + 3))
     mnew = max(mx, sc)
     fa = exp(mx - mnew); eb = exp(sc - mnew)
     ssum = ssum*fa + eb
     o0 = o0*fa + eb*vcache(kb);     o1 = o1*fa + eb*vcache(kb + 1)
     o2 = o2*fa + eb*vcache(kb + 2); o3 = o3*fa + eb*vcache(kb + 3)
     mx = mnew
  end do
  if (lane == 0) then
     tg_m(sg + 1) = mx; tg_s(sg + 1) = ssum
  end if
  tg_o(sg*128 + lane*4 + 1) = o0; tg_o(sg*128 + lane*4 + 2) = o1
  tg_o(sg*128 + lane*4 + 3) = o2; tg_o(sg*128 + lane*4 + 4) = o3
  call fg_barrier()
  if (lid < hd) then
     gmax = tg_m(1)
     do gg = 2, 32
        gmax = max(gmax, tg_m(gg))
     end do
     num = 0; den = 0
     do gg = 0, 31
        ff = exp(tg_m(gg + 1) - gmax)
        num = num + ff*tg_o(gg*128 + lid + 1)
        den = den + ff*tg_s(gg + 1)
     end do
     att(tt*nhead*hd + ih*hd + lid) = num / den
  end if
end subroutine

! 4-bit 矩陣乘矩陣（整批讀 prompt 用）：Y(字, 輸出) = Σ X(字, 輸入)·W(輸入, 輸出)
! 群組 (輸出區塊, 字區塊)，每群組 256 條執行緒負責 64 個字 × 64 個輸出；每條執行緒算 4×4 個
! 每輪把 32 個輸入維度的 x（64 字）和解壓後的權重（64 輸出）搬進共享記憶體，大家共用
! X 每個字一列（n_in 個），Y 每個字一列（n_out 個）。需要 n_in 是 64 的倍數、n_out 是 64 的倍數。dims = [n_in, n_out, 字數]
subroutine k_qmm(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_x(2048), tg_w(2048)
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, tx, ty, o0, t0, k0, ee, tok, row, wsub, word, sw, bw, kk
  real(c_float) :: sv, bv, a0, a1, a2, a3, b0, b1, b2, b3
  real(c_float) :: c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); tx = mod(lid, 16); ty = lid / 16
  o0 = fg_tgid_x()*64; t0 = fg_tgid_y()*64
  c00 = 0; c01 = 0; c10 = 0; c11 = 0; c20 = 0; c21 = 0; c30 = 0; c31 = 0
  c02 = 0; c03 = 0; c12 = 0; c13 = 0; c22 = 0; c23 = 0; c32 = 0; c33 = 0
  do k0 = 0, n_in - 1, 32
     ! 搬 x：第 lid/4 個字的 8 個輸入維度
     tok = t0 + lid / 4
     do ee = 0, 7
        if (tok < ntk) then
           tg_x((mod(lid, 4)*8 + ee)*64 + lid/4 + 1) = xin(tok*n_in + k0 + mod(lid, 4)*8 + ee)
        else
           tg_x((mod(lid, 4)*8 + ee)*64 + lid/4 + 1) = 0
        end if
     end do
     ! 搬權重：第 lid/4 個輸出的第 (lid%4) 個字（8 個 4-bit），解壓成 float
     row = o0 + lid / 4
     wsub = mod(lid, 4)
     word = packed(row*nw + k0/8 + wsub)
     sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
     do ee = 0, 7
        tg_w((wsub*8 + ee)*64 + lid/4 + 1) = sv*real(iand(shiftr(word, 4*ee), 15), c_float) + bv
     end do
     call fg_barrier()
     do kk = 0, 31
        a0 = tg_x(kk*64 + ty + 0 + 1); a1 = tg_x(kk*64 + ty + 16 + 1); a2 = tg_x(kk*64 + ty + 32 + 1); a3 = tg_x(kk*64 + ty + 48 + 1)
        b0 = tg_w(kk*64 + tx + 0 + 1); b1 = tg_w(kk*64 + tx + 16 + 1); b2 = tg_w(kk*64 + tx + 32 + 1); b3 = tg_w(kk*64 + tx + 48 + 1)
        c00 = c00 + a0*b0; c01 = c01 + a0*b1; c02 = c02 + a0*b2; c03 = c03 + a0*b3
        c10 = c10 + a1*b0; c11 = c11 + a1*b1; c12 = c12 + a1*b2; c13 = c13 + a1*b3
        c20 = c20 + a2*b0; c21 = c21 + a2*b1; c22 = c22 + a2*b2; c23 = c23 + a2*b3
        c30 = c30 + a3*b0; c31 = c31 + a3*b1; c32 = c32 + a3*b2; c33 = c33 + a3*b3
     end do
     call fg_barrier()
  end do
  tok = t0 + ty + 0
  if (tok < ntk) then
     yout(tok*n_out + o0 + tx + 0) = c00; yout(tok*n_out + o0 + tx + 16) = c01
     yout(tok*n_out + o0 + tx + 32) = c02; yout(tok*n_out + o0 + tx + 48) = c03
  end if
  tok = t0 + ty + 16
  if (tok < ntk) then
     yout(tok*n_out + o0 + tx + 0) = c10; yout(tok*n_out + o0 + tx + 16) = c11
     yout(tok*n_out + o0 + tx + 32) = c12; yout(tok*n_out + o0 + tx + 48) = c13
  end if
  tok = t0 + ty + 32
  if (tok < ntk) then
     yout(tok*n_out + o0 + tx + 0) = c20; yout(tok*n_out + o0 + tx + 16) = c21
     yout(tok*n_out + o0 + tx + 32) = c22; yout(tok*n_out + o0 + tx + 48) = c23
  end if
  tok = t0 + ty + 48
  if (tok < ntk) then
     yout(tok*n_out + o0 + tx + 0) = c30; yout(tok*n_out + o0 + tx + 16) = c31
     yout(tok*n_out + o0 + tx + 32) = c32; yout(tok*n_out + o0 + tx + 48) = c33
  end if
end subroutine

! 4-bit 矩陣乘矩陣，用 GPU 的 8×8 矩陣指令（照 MLX steel GEMM 的分塊方式）［gen_qmm.py 產生：TM=32 TN=32 mode=full］
! 群組 (輸出區塊, 字區塊)，128 條執行緒 = 4 個 SIMD 群組排成 2×2，群組負責 64 字 × 64 輸出，每個 SIMD 群組 32×32
! 每輪 32 個輸入維度：x 搬進 tg_x（字 × 輸入），權重解壓後搬進 tg_w（輸出 × 輸入），每列多留 4 格避免記憶庫衝突
! 權重以轉置載入當作 B（輸入 × 輸出）。輸出列數會補到 64 的倍數（多出來的列是 0 輸入算出的值，呼叫端不用）
! dims = [n_in, n_out, 字數]
subroutine k_qmm2(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_x(2304), tg_w(2304)
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, ee, tok, kp, row, wsub, word, sw, bw, kk, ww
  real(c_float) :: sv, bv, a0, a1, a2, a3, b0, b1, b2, b3
  real(c_float) :: c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3, c2_0, c2_1, c2_2, c2_3, c3_0, c3_1, c3_2, c3_3
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); sg = fg_sgid()
  sr = (sg / 2)*32; sc = mod(sg, 2)*32
  o0 = fg_tgid_x()*64; t0 = fg_tgid_y()*64
  c0_0 = fg_mat_zero(); c0_1 = fg_mat_zero(); c0_2 = fg_mat_zero(); c0_3 = fg_mat_zero(); c1_0 = fg_mat_zero(); c1_1 = fg_mat_zero(); c1_2 = fg_mat_zero(); c1_3 = fg_mat_zero()
  c2_0 = fg_mat_zero(); c2_1 = fg_mat_zero(); c2_2 = fg_mat_zero(); c2_3 = fg_mat_zero(); c3_0 = fg_mat_zero(); c3_1 = fg_mat_zero(); c3_2 = fg_mat_zero(); c3_3 = fg_mat_zero()
  do k0 = 0, n_in - 1, 32
     ! 搬 x：第 lid/2 個字的 16 個輸入維度
     tok = t0 + lid / 2
     kp = mod(lid, 2)*16
     do ee = 0, 15
        if (tok < ntk) then
           tg_x((lid/2)*36 + kp + ee + 1) = xin(tok*n_in + k0 + kp + ee)
        else
           tg_x((lid/2)*36 + kp + ee + 1) = 0
        end if
     end do
     ! 搬權重：第 lid/2 個輸出的 2 個字（16 個 4-bit），解壓成 float
     row = o0 + lid / 2
     sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
     do ww = 0, 1
        wsub = mod(lid, 2)*2 + ww
        word = packed(row*nw + k0/8 + wsub)
        do ee = 0, 7
           tg_w((lid/2)*36 + wsub*8 + ee + 1) = sv*real(iand(shiftr(word, 4*ee), 15), c_float) + bv
        end do
     end do
     call fg_barrier()
     do kk = 0, 31, 8
        a0 = fg_mat_load(tg_x((sr + 0)*36 + kk + 1), 36)
        a1 = fg_mat_load(tg_x((sr + 8)*36 + kk + 1), 36)
        a2 = fg_mat_load(tg_x((sr + 16)*36 + kk + 1), 36)
        a3 = fg_mat_load(tg_x((sr + 24)*36 + kk + 1), 36)
        b0 = fg_mat_load_t(tg_w((sc + 0)*36 + kk + 1), 36)
        b1 = fg_mat_load_t(tg_w((sc + 8)*36 + kk + 1), 36)
        b2 = fg_mat_load_t(tg_w((sc + 16)*36 + kk + 1), 36)
        b3 = fg_mat_load_t(tg_w((sc + 24)*36 + kk + 1), 36)
        c0_0 = fg_mat_mma(a0, b0, c0_0)
        c0_1 = fg_mat_mma(a0, b1, c0_1)
        c0_2 = fg_mat_mma(a0, b2, c0_2)
        c0_3 = fg_mat_mma(a0, b3, c0_3)
        c1_0 = fg_mat_mma(a1, b0, c1_0)
        c1_1 = fg_mat_mma(a1, b1, c1_1)
        c1_2 = fg_mat_mma(a1, b2, c1_2)
        c1_3 = fg_mat_mma(a1, b3, c1_3)
        c2_0 = fg_mat_mma(a2, b0, c2_0)
        c2_1 = fg_mat_mma(a2, b1, c2_1)
        c2_2 = fg_mat_mma(a2, b2, c2_2)
        c2_3 = fg_mat_mma(a2, b3, c2_3)
        c3_0 = fg_mat_mma(a3, b0, c3_0)
        c3_1 = fg_mat_mma(a3, b1, c3_1)
        c3_2 = fg_mat_mma(a3, b2, c3_2)
        c3_3 = fg_mat_mma(a3, b3, c3_3)
     end do
     call fg_barrier()
  end do
  call fg_mat_store(c0_0, yout((t0 + sr + 0)*n_out + o0 + sc + 0), n_out)
  call fg_mat_store(c0_1, yout((t0 + sr + 0)*n_out + o0 + sc + 8), n_out)
  call fg_mat_store(c0_2, yout((t0 + sr + 0)*n_out + o0 + sc + 16), n_out)
  call fg_mat_store(c0_3, yout((t0 + sr + 0)*n_out + o0 + sc + 24), n_out)
  call fg_mat_store(c1_0, yout((t0 + sr + 8)*n_out + o0 + sc + 0), n_out)
  call fg_mat_store(c1_1, yout((t0 + sr + 8)*n_out + o0 + sc + 8), n_out)
  call fg_mat_store(c1_2, yout((t0 + sr + 8)*n_out + o0 + sc + 16), n_out)
  call fg_mat_store(c1_3, yout((t0 + sr + 8)*n_out + o0 + sc + 24), n_out)
  call fg_mat_store(c2_0, yout((t0 + sr + 16)*n_out + o0 + sc + 0), n_out)
  call fg_mat_store(c2_1, yout((t0 + sr + 16)*n_out + o0 + sc + 8), n_out)
  call fg_mat_store(c2_2, yout((t0 + sr + 16)*n_out + o0 + sc + 16), n_out)
  call fg_mat_store(c2_3, yout((t0 + sr + 16)*n_out + o0 + sc + 24), n_out)
  call fg_mat_store(c3_0, yout((t0 + sr + 24)*n_out + o0 + sc + 0), n_out)
  call fg_mat_store(c3_1, yout((t0 + sr + 24)*n_out + o0 + sc + 8), n_out)
  call fg_mat_store(c3_2, yout((t0 + sr + 24)*n_out + o0 + sc + 16), n_out)
  call fg_mat_store(c3_3, yout((t0 + sr + 24)*n_out + o0 + sc + 24), n_out)
end subroutine

! 整批注意力（flash 式，照 MLX steel attention）：群組 (頭, 32 字區塊)，128 執行緒 = 4 個 SIMD 群組，各管 8 個字
! 每次處理 32 個 key：S = Q·Kᵀ（矩陣指令）→ 存到共享記憶體做線上 softmax（因果遮罩）→ P 載回 → O = diag(縮放)·O + P·V
! 列的縮放用對角矩陣乘法做（矩陣元素不能直接存取）。head_dim 必須是 128
! dims = [head_dim, n_head, n_kv, 起始位置 pos0, 這批字數 ntk]；kcache/vcache 要多留 32 列（最後一塊會讀過頭，值被遮罩）
subroutine k_attn_flash(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kcache(0:*), vcache(0:*), att(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_s(1024), tg_d(256)
  integer(c_int) :: hd, nhead, nkv, p0, ntk, ih, ikv, sg, lane, rr, cb, qt0, qp, kend, kb0, ee, nkvd, nqd, sb, ib, db
  real(c_float) :: sc, mrow, lrow, rmax, mnew, fa, psum, vv
  real(c_float) :: zm, dm, kt, vt, s0, s1, s2, s3, p0m, p1m, p2m, p3m
  real(c_float) :: q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15
  real(c_float) :: o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15
  hd = dims(0); nhead = dims(1); nkv = dims(2); p0 = dims(3); ntk = dims(4)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane()
  ikv = ih / (nhead / nkv)
  nkvd = nkv*hd; nqd = nhead*hd
  qt0 = fg_tgid_y()*32 + sg*8
  if (qt0 >= ntk) return
  rr = lane / 4; cb = mod(lane, 4)*8
  qp = p0 + qt0 + rr
  sb = sg*256; ib = sb + rr*32 + cb + 1; db = sg*64
  sc = 1 / sqrt(real(hd, c_float))
  kend = min(p0 + qt0 + 8, p0 + ntk)
  mrow = -1e30; lrow = 0
  zm = fg_mat_zero()
  q0 = fg_mat_load(qvec(qt0*nqd + ih*hd + 0), nqd)
  q1 = fg_mat_load(qvec(qt0*nqd + ih*hd + 8), nqd)
  q2 = fg_mat_load(qvec(qt0*nqd + ih*hd + 16), nqd)
  q3 = fg_mat_load(qvec(qt0*nqd + ih*hd + 24), nqd)
  q4 = fg_mat_load(qvec(qt0*nqd + ih*hd + 32), nqd)
  q5 = fg_mat_load(qvec(qt0*nqd + ih*hd + 40), nqd)
  q6 = fg_mat_load(qvec(qt0*nqd + ih*hd + 48), nqd)
  q7 = fg_mat_load(qvec(qt0*nqd + ih*hd + 56), nqd)
  q8 = fg_mat_load(qvec(qt0*nqd + ih*hd + 64), nqd)
  q9 = fg_mat_load(qvec(qt0*nqd + ih*hd + 72), nqd)
  q10 = fg_mat_load(qvec(qt0*nqd + ih*hd + 80), nqd)
  q11 = fg_mat_load(qvec(qt0*nqd + ih*hd + 88), nqd)
  q12 = fg_mat_load(qvec(qt0*nqd + ih*hd + 96), nqd)
  q13 = fg_mat_load(qvec(qt0*nqd + ih*hd + 104), nqd)
  q14 = fg_mat_load(qvec(qt0*nqd + ih*hd + 112), nqd)
  q15 = fg_mat_load(qvec(qt0*nqd + ih*hd + 120), nqd)
  o0 = zm; o1 = zm; o2 = zm; o3 = zm; o4 = zm; o5 = zm; o6 = zm; o7 = zm
  o8 = zm; o9 = zm; o10 = zm; o11 = zm; o12 = zm; o13 = zm; o14 = zm; o15 = zm
  do kb0 = 0, kend - 1, 32
     s0 = zm; s1 = zm; s2 = zm; s3 = zm
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 0), nkvd); s0 = fg_mat_mma(q0, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 8), nkvd); s0 = fg_mat_mma(q1, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 16), nkvd); s0 = fg_mat_mma(q2, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 24), nkvd); s0 = fg_mat_mma(q3, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 32), nkvd); s0 = fg_mat_mma(q4, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 40), nkvd); s0 = fg_mat_mma(q5, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 48), nkvd); s0 = fg_mat_mma(q6, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 56), nkvd); s0 = fg_mat_mma(q7, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 64), nkvd); s0 = fg_mat_mma(q8, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 72), nkvd); s0 = fg_mat_mma(q9, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 80), nkvd); s0 = fg_mat_mma(q10, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 88), nkvd); s0 = fg_mat_mma(q11, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 96), nkvd); s0 = fg_mat_mma(q12, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 104), nkvd); s0 = fg_mat_mma(q13, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 112), nkvd); s0 = fg_mat_mma(q14, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 0)*nkvd + ikv*hd + 120), nkvd); s0 = fg_mat_mma(q15, kt, s0)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 0), nkvd); s1 = fg_mat_mma(q0, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 8), nkvd); s1 = fg_mat_mma(q1, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 16), nkvd); s1 = fg_mat_mma(q2, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 24), nkvd); s1 = fg_mat_mma(q3, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 32), nkvd); s1 = fg_mat_mma(q4, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 40), nkvd); s1 = fg_mat_mma(q5, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 48), nkvd); s1 = fg_mat_mma(q6, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 56), nkvd); s1 = fg_mat_mma(q7, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 64), nkvd); s1 = fg_mat_mma(q8, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 72), nkvd); s1 = fg_mat_mma(q9, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 80), nkvd); s1 = fg_mat_mma(q10, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 88), nkvd); s1 = fg_mat_mma(q11, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 96), nkvd); s1 = fg_mat_mma(q12, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 104), nkvd); s1 = fg_mat_mma(q13, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 112), nkvd); s1 = fg_mat_mma(q14, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 8)*nkvd + ikv*hd + 120), nkvd); s1 = fg_mat_mma(q15, kt, s1)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 0), nkvd); s2 = fg_mat_mma(q0, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 8), nkvd); s2 = fg_mat_mma(q1, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 16), nkvd); s2 = fg_mat_mma(q2, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 24), nkvd); s2 = fg_mat_mma(q3, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 32), nkvd); s2 = fg_mat_mma(q4, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 40), nkvd); s2 = fg_mat_mma(q5, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 48), nkvd); s2 = fg_mat_mma(q6, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 56), nkvd); s2 = fg_mat_mma(q7, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 64), nkvd); s2 = fg_mat_mma(q8, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 72), nkvd); s2 = fg_mat_mma(q9, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 80), nkvd); s2 = fg_mat_mma(q10, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 88), nkvd); s2 = fg_mat_mma(q11, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 96), nkvd); s2 = fg_mat_mma(q12, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 104), nkvd); s2 = fg_mat_mma(q13, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 112), nkvd); s2 = fg_mat_mma(q14, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 16)*nkvd + ikv*hd + 120), nkvd); s2 = fg_mat_mma(q15, kt, s2)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 0), nkvd); s3 = fg_mat_mma(q0, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 8), nkvd); s3 = fg_mat_mma(q1, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 16), nkvd); s3 = fg_mat_mma(q2, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 24), nkvd); s3 = fg_mat_mma(q3, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 32), nkvd); s3 = fg_mat_mma(q4, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 40), nkvd); s3 = fg_mat_mma(q5, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 48), nkvd); s3 = fg_mat_mma(q6, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 56), nkvd); s3 = fg_mat_mma(q7, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 64), nkvd); s3 = fg_mat_mma(q8, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 72), nkvd); s3 = fg_mat_mma(q9, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 80), nkvd); s3 = fg_mat_mma(q10, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 88), nkvd); s3 = fg_mat_mma(q11, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 96), nkvd); s3 = fg_mat_mma(q12, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 104), nkvd); s3 = fg_mat_mma(q13, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 112), nkvd); s3 = fg_mat_mma(q14, kt, s3)
     kt = fg_mat_load_t(kcache((kb0 + 24)*nkvd + ikv*hd + 120), nkvd); s3 = fg_mat_mma(q15, kt, s3)
     call fg_mat_store(s0, tg_s(sb + 1), 32)
     call fg_mat_store(s1, tg_s(sb + 9), 32)
     call fg_mat_store(s2, tg_s(sb + 17), 32)
     call fg_mat_store(s3, tg_s(sb + 25), 32)
     call fg_simd_barrier()
     rmax = -1e30
     do ee = 0, 7
        if (kb0 + cb + ee > qp) then
           vv = -1e30
        else
           vv = tg_s(ib + ee)*sc
        end if
        tg_s(ib + ee) = vv
        rmax = max(rmax, vv)
     end do
     rmax = max(rmax, fg_simd_shuffle_xor(rmax, 1))
     rmax = max(rmax, fg_simd_shuffle_xor(rmax, 2))
     mnew = max(mrow, rmax)
     fa = exp(mrow - mnew)
     psum = 0
     do ee = 0, 7
        vv = exp(tg_s(ib + ee) - mnew)
        tg_s(ib + ee) = vv
        psum = psum + vv
     end do
     psum = psum + fg_simd_shuffle_xor(psum, 1)
     psum = psum + fg_simd_shuffle_xor(psum, 2)
     lrow = lrow*fa + psum
     mrow = mnew
     if (mod(lane, 4) == 0) then
        do ee = 0, 7
           if (ee == rr) then
              tg_d(db + rr*8 + ee + 1) = fa
           else
              tg_d(db + rr*8 + ee + 1) = 0
           end if
        end do
     end if
     call fg_simd_barrier()
     dm = fg_mat_load(tg_d(db + 1), 8)
     p0m = fg_mat_load(tg_s(sb + 1), 32)
     p1m = fg_mat_load(tg_s(sb + 9), 32)
     p2m = fg_mat_load(tg_s(sb + 17), 32)
     p3m = fg_mat_load(tg_s(sb + 25), 32)
     o0 = fg_mat_mma(dm, o0, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 0), nkvd); o0 = fg_mat_mma(p0m, vt, o0)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 0), nkvd); o0 = fg_mat_mma(p1m, vt, o0)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 0), nkvd); o0 = fg_mat_mma(p2m, vt, o0)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 0), nkvd); o0 = fg_mat_mma(p3m, vt, o0)
     o1 = fg_mat_mma(dm, o1, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 8), nkvd); o1 = fg_mat_mma(p0m, vt, o1)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 8), nkvd); o1 = fg_mat_mma(p1m, vt, o1)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 8), nkvd); o1 = fg_mat_mma(p2m, vt, o1)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 8), nkvd); o1 = fg_mat_mma(p3m, vt, o1)
     o2 = fg_mat_mma(dm, o2, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 16), nkvd); o2 = fg_mat_mma(p0m, vt, o2)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 16), nkvd); o2 = fg_mat_mma(p1m, vt, o2)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 16), nkvd); o2 = fg_mat_mma(p2m, vt, o2)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 16), nkvd); o2 = fg_mat_mma(p3m, vt, o2)
     o3 = fg_mat_mma(dm, o3, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 24), nkvd); o3 = fg_mat_mma(p0m, vt, o3)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 24), nkvd); o3 = fg_mat_mma(p1m, vt, o3)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 24), nkvd); o3 = fg_mat_mma(p2m, vt, o3)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 24), nkvd); o3 = fg_mat_mma(p3m, vt, o3)
     o4 = fg_mat_mma(dm, o4, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 32), nkvd); o4 = fg_mat_mma(p0m, vt, o4)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 32), nkvd); o4 = fg_mat_mma(p1m, vt, o4)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 32), nkvd); o4 = fg_mat_mma(p2m, vt, o4)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 32), nkvd); o4 = fg_mat_mma(p3m, vt, o4)
     o5 = fg_mat_mma(dm, o5, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 40), nkvd); o5 = fg_mat_mma(p0m, vt, o5)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 40), nkvd); o5 = fg_mat_mma(p1m, vt, o5)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 40), nkvd); o5 = fg_mat_mma(p2m, vt, o5)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 40), nkvd); o5 = fg_mat_mma(p3m, vt, o5)
     o6 = fg_mat_mma(dm, o6, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 48), nkvd); o6 = fg_mat_mma(p0m, vt, o6)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 48), nkvd); o6 = fg_mat_mma(p1m, vt, o6)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 48), nkvd); o6 = fg_mat_mma(p2m, vt, o6)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 48), nkvd); o6 = fg_mat_mma(p3m, vt, o6)
     o7 = fg_mat_mma(dm, o7, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 56), nkvd); o7 = fg_mat_mma(p0m, vt, o7)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 56), nkvd); o7 = fg_mat_mma(p1m, vt, o7)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 56), nkvd); o7 = fg_mat_mma(p2m, vt, o7)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 56), nkvd); o7 = fg_mat_mma(p3m, vt, o7)
     o8 = fg_mat_mma(dm, o8, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 64), nkvd); o8 = fg_mat_mma(p0m, vt, o8)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 64), nkvd); o8 = fg_mat_mma(p1m, vt, o8)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 64), nkvd); o8 = fg_mat_mma(p2m, vt, o8)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 64), nkvd); o8 = fg_mat_mma(p3m, vt, o8)
     o9 = fg_mat_mma(dm, o9, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 72), nkvd); o9 = fg_mat_mma(p0m, vt, o9)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 72), nkvd); o9 = fg_mat_mma(p1m, vt, o9)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 72), nkvd); o9 = fg_mat_mma(p2m, vt, o9)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 72), nkvd); o9 = fg_mat_mma(p3m, vt, o9)
     o10 = fg_mat_mma(dm, o10, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 80), nkvd); o10 = fg_mat_mma(p0m, vt, o10)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 80), nkvd); o10 = fg_mat_mma(p1m, vt, o10)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 80), nkvd); o10 = fg_mat_mma(p2m, vt, o10)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 80), nkvd); o10 = fg_mat_mma(p3m, vt, o10)
     o11 = fg_mat_mma(dm, o11, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 88), nkvd); o11 = fg_mat_mma(p0m, vt, o11)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 88), nkvd); o11 = fg_mat_mma(p1m, vt, o11)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 88), nkvd); o11 = fg_mat_mma(p2m, vt, o11)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 88), nkvd); o11 = fg_mat_mma(p3m, vt, o11)
     o12 = fg_mat_mma(dm, o12, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 96), nkvd); o12 = fg_mat_mma(p0m, vt, o12)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 96), nkvd); o12 = fg_mat_mma(p1m, vt, o12)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 96), nkvd); o12 = fg_mat_mma(p2m, vt, o12)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 96), nkvd); o12 = fg_mat_mma(p3m, vt, o12)
     o13 = fg_mat_mma(dm, o13, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 104), nkvd); o13 = fg_mat_mma(p0m, vt, o13)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 104), nkvd); o13 = fg_mat_mma(p1m, vt, o13)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 104), nkvd); o13 = fg_mat_mma(p2m, vt, o13)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 104), nkvd); o13 = fg_mat_mma(p3m, vt, o13)
     o14 = fg_mat_mma(dm, o14, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 112), nkvd); o14 = fg_mat_mma(p0m, vt, o14)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 112), nkvd); o14 = fg_mat_mma(p1m, vt, o14)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 112), nkvd); o14 = fg_mat_mma(p2m, vt, o14)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 112), nkvd); o14 = fg_mat_mma(p3m, vt, o14)
     o15 = fg_mat_mma(dm, o15, zm)
     vt = fg_mat_load(vcache((kb0 + 0)*nkvd + ikv*hd + 120), nkvd); o15 = fg_mat_mma(p0m, vt, o15)
     vt = fg_mat_load(vcache((kb0 + 8)*nkvd + ikv*hd + 120), nkvd); o15 = fg_mat_mma(p1m, vt, o15)
     vt = fg_mat_load(vcache((kb0 + 16)*nkvd + ikv*hd + 120), nkvd); o15 = fg_mat_mma(p2m, vt, o15)
     vt = fg_mat_load(vcache((kb0 + 24)*nkvd + ikv*hd + 120), nkvd); o15 = fg_mat_mma(p3m, vt, o15)
     call fg_simd_barrier()
  end do
  if (mod(lane, 4) == 0) then
     do ee = 0, 7
        if (ee == rr) then
           tg_d(db + rr*8 + ee + 1) = 1 / lrow
        else
           tg_d(db + rr*8 + ee + 1) = 0
        end if
     end do
  end if
  call fg_simd_barrier()
  dm = fg_mat_load(tg_d(db + 1), 8)
  o0 = fg_mat_mma(dm, o0, zm); call fg_mat_store(o0, att(qt0*nqd + ih*hd + 0), nqd)
  o1 = fg_mat_mma(dm, o1, zm); call fg_mat_store(o1, att(qt0*nqd + ih*hd + 8), nqd)
  o2 = fg_mat_mma(dm, o2, zm); call fg_mat_store(o2, att(qt0*nqd + ih*hd + 16), nqd)
  o3 = fg_mat_mma(dm, o3, zm); call fg_mat_store(o3, att(qt0*nqd + ih*hd + 24), nqd)
  o4 = fg_mat_mma(dm, o4, zm); call fg_mat_store(o4, att(qt0*nqd + ih*hd + 32), nqd)
  o5 = fg_mat_mma(dm, o5, zm); call fg_mat_store(o5, att(qt0*nqd + ih*hd + 40), nqd)
  o6 = fg_mat_mma(dm, o6, zm); call fg_mat_store(o6, att(qt0*nqd + ih*hd + 48), nqd)
  o7 = fg_mat_mma(dm, o7, zm); call fg_mat_store(o7, att(qt0*nqd + ih*hd + 56), nqd)
  o8 = fg_mat_mma(dm, o8, zm); call fg_mat_store(o8, att(qt0*nqd + ih*hd + 64), nqd)
  o9 = fg_mat_mma(dm, o9, zm); call fg_mat_store(o9, att(qt0*nqd + ih*hd + 72), nqd)
  o10 = fg_mat_mma(dm, o10, zm); call fg_mat_store(o10, att(qt0*nqd + ih*hd + 80), nqd)
  o11 = fg_mat_mma(dm, o11, zm); call fg_mat_store(o11, att(qt0*nqd + ih*hd + 88), nqd)
  o12 = fg_mat_mma(dm, o12, zm); call fg_mat_store(o12, att(qt0*nqd + ih*hd + 96), nqd)
  o13 = fg_mat_mma(dm, o13, zm); call fg_mat_store(o13, att(qt0*nqd + ih*hd + 104), nqd)
  o14 = fg_mat_mma(dm, o14, zm); call fg_mat_store(o14, att(qt0*nqd + ih*hd + 112), nqd)
  o15 = fg_mat_mma(dm, o15, zm); call fg_mat_store(o15, att(qt0*nqd + ih*hd + 120), nqd)
end subroutine

! 4-bit 矩陣乘矩陣，用 M5 神經加速器（fg_nax_*，一次 16×32×16，half 入 float 累加）［gen_qmm3.py 產生：SM=32 SN=32 BK=64］
! 群組 (輸出區塊, 字區塊)，128 條執行緒 = 4 個 SIMD 群組排成 2×2，群組負責 64 字 × 64 輸出，每個 SIMD 群組 32×32
! 每輪 32 個輸入維度：x 搬進 tg_x（字 × 輸入），權重解壓後搬進 tg_w（輸出 × 輸入），每列多留 4 格；權重用轉置載入當 B
! 輸出列數會補到 64 的倍數（多出來的列是 0 輸入算出的值，呼叫端不用）。dims = [n_in, n_out, 字數]
subroutine k_qmm3(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  real(c_float), save :: tg_w(4352)
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, ee, tok, kp, row, wsub, word, sw, bw, kk, ww, rw
  real(c_float) :: sv, bv, a0, a1, b0
  real(c_float) :: c0_0, c1_0
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); sg = fg_sgid()
  sr = (sg / 2)*32; sc = mod(sg, 2)*32
  o0 = fg_tgid_x()*64; t0 = fg_tgid_y()*64
  c0_0 = fg_nax_zero(); c1_0 = fg_nax_zero()
  do k0 = 0, n_in - 1, 64
     ! 搬權重（展開版）：每條執行緒 1 列，第 lid 份的 4 個字，解壓成 float
        row = o0 + lid / 2
        sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
        if (mod(k0/64, 2) == 0) then
           sw = shiftl(sw, 16); bw = shiftl(bw, 16)
        else
           sw = iand(sw, -65536); bw = iand(bw, -65536)
        end if
        sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
        wsub = (lid / 2)*68 + mod(lid, 2)*32 + 1
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 0)
        tg_w(wsub + 0) = sv*real(iand(shiftr(word, 0), 15), c_float) + bv
        tg_w(wsub + 1) = sv*real(iand(shiftr(word, 4), 15), c_float) + bv
        tg_w(wsub + 2) = sv*real(iand(shiftr(word, 8), 15), c_float) + bv
        tg_w(wsub + 3) = sv*real(iand(shiftr(word, 12), 15), c_float) + bv
        tg_w(wsub + 4) = sv*real(iand(shiftr(word, 16), 15), c_float) + bv
        tg_w(wsub + 5) = sv*real(iand(shiftr(word, 20), 15), c_float) + bv
        tg_w(wsub + 6) = sv*real(iand(shiftr(word, 24), 15), c_float) + bv
        tg_w(wsub + 7) = sv*real(iand(shiftr(word, 28), 15), c_float) + bv
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 1)
        tg_w(wsub + 8) = sv*real(iand(shiftr(word, 0), 15), c_float) + bv
        tg_w(wsub + 9) = sv*real(iand(shiftr(word, 4), 15), c_float) + bv
        tg_w(wsub + 10) = sv*real(iand(shiftr(word, 8), 15), c_float) + bv
        tg_w(wsub + 11) = sv*real(iand(shiftr(word, 12), 15), c_float) + bv
        tg_w(wsub + 12) = sv*real(iand(shiftr(word, 16), 15), c_float) + bv
        tg_w(wsub + 13) = sv*real(iand(shiftr(word, 20), 15), c_float) + bv
        tg_w(wsub + 14) = sv*real(iand(shiftr(word, 24), 15), c_float) + bv
        tg_w(wsub + 15) = sv*real(iand(shiftr(word, 28), 15), c_float) + bv
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 2)
        tg_w(wsub + 16) = sv*real(iand(shiftr(word, 0), 15), c_float) + bv
        tg_w(wsub + 17) = sv*real(iand(shiftr(word, 4), 15), c_float) + bv
        tg_w(wsub + 18) = sv*real(iand(shiftr(word, 8), 15), c_float) + bv
        tg_w(wsub + 19) = sv*real(iand(shiftr(word, 12), 15), c_float) + bv
        tg_w(wsub + 20) = sv*real(iand(shiftr(word, 16), 15), c_float) + bv
        tg_w(wsub + 21) = sv*real(iand(shiftr(word, 20), 15), c_float) + bv
        tg_w(wsub + 22) = sv*real(iand(shiftr(word, 24), 15), c_float) + bv
        tg_w(wsub + 23) = sv*real(iand(shiftr(word, 28), 15), c_float) + bv
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 3)
        tg_w(wsub + 24) = sv*real(iand(shiftr(word, 0), 15), c_float) + bv
        tg_w(wsub + 25) = sv*real(iand(shiftr(word, 4), 15), c_float) + bv
        tg_w(wsub + 26) = sv*real(iand(shiftr(word, 8), 15), c_float) + bv
        tg_w(wsub + 27) = sv*real(iand(shiftr(word, 12), 15), c_float) + bv
        tg_w(wsub + 28) = sv*real(iand(shiftr(word, 16), 15), c_float) + bv
        tg_w(wsub + 29) = sv*real(iand(shiftr(word, 20), 15), c_float) + bv
        tg_w(wsub + 30) = sv*real(iand(shiftr(word, 24), 15), c_float) + bv
        tg_w(wsub + 31) = sv*real(iand(shiftr(word, 28), 15), c_float) + bv
     call fg_barrier()
     do kk = 0, 63, 32
        a0 = fg_nax_load_a_al(xin((t0 + sr + 0)*n_in + k0 + kk), n_in)
        a1 = fg_nax_load_a_al(xin((t0 + sr + 16)*n_in + k0 + kk), n_in)
        b0 = fg_nax_load_bt_al(tg_w((sc + 0)*68 + kk + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0)
        c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
        a0 = fg_nax_load_a_al(xin((t0 + sr + 0)*n_in + k0 + kk + 16), n_in)
        a1 = fg_nax_load_a_al(xin((t0 + sr + 16)*n_in + k0 + kk + 16), n_in)
        b0 = fg_nax_load_bt_al(tg_w((sc + 0)*68 + kk + 16 + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0)
        c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
     end do
     call fg_barrier()
  end do
  call fg_nax_store(c0_0, yout((t0 + sr + 0)*n_out + o0 + sc + 0), n_out)
  call fg_nax_store(c1_0, yout((t0 + sr + 16)*n_out + o0 + sc + 0), n_out)
end subroutine

! 整批注意力（神經加速器版）［gen_attn.py 產生］：群組 (頭, 64 字)，4 個 SIMD 群組各管 16 個字，每次 32 個 key
! S = Q·Kᵀ（神經加速器）→ tg_s 線上 softmax（因果遮罩）→ O = 按列縮放(O) + P·V。head_dim 必須是 128
! dims = [head_dim, n_head, n_kv, 起始位置 pos0, 這批字數 ntk]；kcache/vcache 要多留 32 列（最後一塊會讀過頭，值被遮罩）
subroutine k_attn_nax(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kcache(0:*), vcache(0:*), att(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_st(192)
  integer(c_int) :: hd, nhead, nkv, p0, ntk, ih, ikv, sg, lane, rr, cb, qt0, qp, kend, kb0, ee, nkvd, nqd, sb, ib, fb
  real(c_float) :: sc, mrow, lrow, rmax, mnew, fa, psum, vv, ss, kt, pa, vb
  real(c_float) :: q0, q1, q2, q3, q4, q5, q6, q7
  real(c_float) :: o0, o1, o2, o3
  hd = dims(0); nhead = dims(1); nkv = dims(2); p0 = dims(3); ntk = dims(4)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane()
  ikv = ih / (nhead / nkv)
  nkvd = nkv*hd; nqd = nhead*hd
  qt0 = fg_tgid_y()*64 + sg*16

  rr = lane / 2; cb = mod(lane, 2)*16
  qp = p0 + qt0 + rr
  sb = sg*16*36; ib = sb + rr*36 + cb + 1; fb = sg*16
  sc = 1 / sqrt(real(hd, c_float))
  kend = min(p0 + fg_tgid_y()*64 + 64, p0 + ntk)   ! 整個群組同一個終點（中途要同步）
  mrow = -1e30; lrow = 0
  q0 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 0), nqd)
  q1 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 16), nqd)
  q2 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 32), nqd)
  q3 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 48), nqd)
  q4 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 64), nqd)
  q5 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 80), nqd)
  q6 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 96), nqd)
  q7 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 112), nqd)
  o0 = fg_nax_zero(); o1 = fg_nax_zero(); o2 = fg_nax_zero(); o3 = fg_nax_zero()
  sb = sg*48
  sc = sc*1.44269504
  if (lane < 16) then
     tg_st(sb + lane + 1) = -1e30
     tg_st(sb + lane + 17) = 0
  end if
  call fg_simd_barrier()
  do kb0 = 0, kend - 1, 32
     ss = fg_nax_zero()
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 0), nkvd); ss = fg_nax_mma_bt(q0, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 16), nkvd); ss = fg_nax_mma_bt(q1, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 32), nkvd); ss = fg_nax_mma_bt(q2, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 48), nkvd); ss = fg_nax_mma_bt(q3, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 64), nkvd); ss = fg_nax_mma_bt(q4, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 80), nkvd); ss = fg_nax_mma_bt(q5, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 96), nkvd); ss = fg_nax_mma_bt(q6, kt, ss)
     kt = fg_nax_load_bt(kcache(kb0*nkvd + ikv*hd + 112), nkvd); ss = fg_nax_mma_bt(q7, kt, ss)
     ss = fg_nax_softmax(ss, tg_st(sb + 1), p0 + qt0, kb0, sc)
     o0 = fg_nax_scale_rows(o0, tg_st(sb + 33))
     o1 = fg_nax_scale_rows(o1, tg_st(sb + 33))
     o2 = fg_nax_scale_rows(o2, tg_st(sb + 33))
     o3 = fg_nax_scale_rows(o3, tg_st(sb + 33))
     pa = fg_nax_load_a_c(ss, 0)
     vb = fg_nax_load_b(vcache((kb0 + 0)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b(vcache((kb0 + 0)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     vb = fg_nax_load_b(vcache((kb0 + 0)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b(vcache((kb0 + 0)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
     pa = fg_nax_load_a_c(ss, 1)
     vb = fg_nax_load_b(vcache((kb0 + 16)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b(vcache((kb0 + 16)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     call fg_barrier()   ! 群組同步：4 個 SIMD 群組步調一致，K/V 留在快取裡共用
     vb = fg_nax_load_b(vcache((kb0 + 16)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b(vcache((kb0 + 16)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
  end do
  if (qt0 >= ntk) return
  if (lane < 16) tg_st(sb + lane + 33) = 1 / tg_st(sb + lane + 17)
  call fg_simd_barrier()
  o0 = fg_nax_scale_rows(o0, tg_st(sb + 33)); call fg_nax_store(o0, att(qt0*nqd + ih*hd + 0), nqd)
  o1 = fg_nax_scale_rows(o1, tg_st(sb + 33)); call fg_nax_store(o1, att(qt0*nqd + ih*hd + 32), nqd)
  o2 = fg_nax_scale_rows(o2, tg_st(sb + 33)); call fg_nax_store(o2, att(qt0*nqd + ih*hd + 64), nqd)
  o3 = fg_nax_scale_rows(o3, tg_st(sb + 33)); call fg_nax_store(o3, att(qt0*nqd + ih*hd + 96), nqd)
end subroutine

! 整批注意力（神經加速器版）［gen_attn.py 產生］：群組 (頭, 64 字)，4 個 SIMD 群組各管 16 個字，每次 32 個 key
! S = Q·Kᵀ（神經加速器）→ tg_s 線上 softmax（因果遮罩）→ O = 按列縮放(O) + P·V。head_dim 必須是 128
! dims = [head_dim, n_head, n_kv, 起始位置 pos0, 這批字數 ntk]；kcache/vcache 要多留 32 列（最後一塊會讀過頭，值被遮罩）
subroutine k_attn_naxh(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*)
  integer(c_short) :: kcache(0:*), vcache(0:*)
  integer(c_short) :: att(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_st(192)
  integer(c_int) :: hd, nhead, nkv, p0, ntk, ih, ikv, sg, lane, rr, cb, qt0, qp, kend, kb0, ee, nkvd, nqd, sb, ib, fb
  real(c_float) :: sc, mrow, lrow, rmax, mnew, fa, psum, vv, ss, kt, pa, vb
  real(c_float) :: q0, q1, q2, q3, q4, q5, q6, q7
  real(c_float) :: o0, o1, o2, o3
  hd = dims(0); nhead = dims(1); nkv = dims(2); p0 = dims(3); ntk = dims(4)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane()
  ikv = ih / (nhead / nkv)
  nkvd = nkv*hd; nqd = nhead*hd
  qt0 = fg_tgid_y()*64 + sg*16

  rr = lane / 2; cb = mod(lane, 2)*16
  qp = p0 + qt0 + rr
  sb = sg*16*36; ib = sb + rr*36 + cb + 1; fb = sg*16
  sc = 1 / sqrt(real(hd, c_float))
  kend = min(p0 + fg_tgid_y()*64 + 64, p0 + ntk)   ! 整個群組同一個終點（中途要同步）
  mrow = -1e30; lrow = 0
  q0 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 0), nqd)
  q1 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 16), nqd)
  q2 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 32), nqd)
  q3 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 48), nqd)
  q4 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 64), nqd)
  q5 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 80), nqd)
  q6 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 96), nqd)
  q7 = fg_nax_load_a(qvec(qt0*nqd + ih*hd + 112), nqd)
  o0 = fg_nax_zero(); o1 = fg_nax_zero(); o2 = fg_nax_zero(); o3 = fg_nax_zero()
  sb = sg*48
  sc = sc*1.44269504
  if (lane < 16) then
     tg_st(sb + lane + 1) = -1e30
     tg_st(sb + lane + 17) = 0
  end if
  call fg_simd_barrier()
  do kb0 = 0, kend - 1, 32
     ss = fg_nax_zero()
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 0), nkvd); ss = fg_nax_mma_bt(q0, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 16), nkvd); ss = fg_nax_mma_bt(q1, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 32), nkvd); ss = fg_nax_mma_bt(q2, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 48), nkvd); ss = fg_nax_mma_bt(q3, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 64), nkvd); ss = fg_nax_mma_bt(q4, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 80), nkvd); ss = fg_nax_mma_bt(q5, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 96), nkvd); ss = fg_nax_mma_bt(q6, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 112), nkvd); ss = fg_nax_mma_bt(q7, kt, ss)
     ss = fg_nax_softmax(ss, tg_st(sb + 1), p0 + qt0, kb0, sc)
     o0 = fg_nax_scale_rows(o0, tg_st(sb + 33))
     o1 = fg_nax_scale_rows(o1, tg_st(sb + 33))
     o2 = fg_nax_scale_rows(o2, tg_st(sb + 33))
     o3 = fg_nax_scale_rows(o3, tg_st(sb + 33))
     pa = fg_nax_load_a_c(ss, 0)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
     pa = fg_nax_load_a_c(ss, 1)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     call fg_barrier()   ! 群組同步：4 個 SIMD 群組步調一致，K/V 留在快取裡共用
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
  end do
  if (qt0 >= ntk) return
  if (lane < 16) tg_st(sb + lane + 33) = 1 / tg_st(sb + lane + 17)
  call fg_simd_barrier()
  o0 = fg_nax_scale_rows(o0, tg_st(sb + 33)); call fg_nax_store_h(o0, att(qt0*nqd + ih*hd + 0), nqd)
  o1 = fg_nax_scale_rows(o1, tg_st(sb + 33)); call fg_nax_store_h(o1, att(qt0*nqd + ih*hd + 32), nqd)
  o2 = fg_nax_scale_rows(o2, tg_st(sb + 33)); call fg_nax_store_h(o2, att(qt0*nqd + ih*hd + 64), nqd)
  o3 = fg_nax_scale_rows(o3, tg_st(sb + 33)); call fg_nax_store_h(o3, att(qt0*nqd + ih*hd + 96), nqd)
end subroutine

! 4-bit 矩陣乘矩陣，用 M5 神經加速器（fg_nax_*，一次 16×32×16，half 入 float 累加）［gen_qmm3.py 產生：SM=32 SN=32 BK=64 xhalf］
! 群組 (輸出區塊, 字區塊)，128 條執行緒 = 4 個 SIMD 群組排成 2×2，群組負責 64 字 × 64 輸出，每個 SIMD 群組 32×32
! 每輪 32 個輸入維度：x 搬進 tg_x（字 × 輸入），權重解壓後搬進 tg_w（輸出 × 輸入），每列多留 4 格；權重用轉置載入當 B
! 輸出列數會補到 64 的倍數（多出來的列是 0 輸入算出的值，呼叫端不用）。dims = [n_in, n_out, 字數]
subroutine k_qmm3h(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  integer(c_short) :: xin(0:*)
  real(c_float) :: yout(0:*)
  integer(c_short), save :: tg_w(4352)
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, ee, tok, kp, row, wsub, word, sw, bw, kk, ww, rw
  integer(c_int) :: ntx, nty, lin, gb, gw
  real(c_float) :: sv, bv, a0, a1, b0
  real(c_float) :: c0_0, c1_0
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); sg = fg_sgid()
  sr = (sg / 2)*32; sc = mod(sg, 2)*32
  ! 分組排序：群組編號照派工順序（x 先變）重新對應，每 4 個字區塊一組、組內字區塊先變，再換下一個輸出區塊
  ntx = fg_ntg_x(); nty = fg_ntg_y()                 ! 照實際派工的格數（不從 dims 推，兩者不一致時也不會除以零）
  lin = fg_tgid_y()*ntx + fg_tgid_x()
  gb = lin / (4*ntx); gw = min(4, nty - gb*4)
  lin = lin - gb*4*ntx
  o0 = (lin / gw)*64; t0 = (gb*4 + mod(lin, gw))*64
  c0_0 = fg_nax_zero(); c1_0 = fg_nax_zero()
  do k0 = 0, n_in - 1, 64
     ! 搬權重（展開版）：每條執行緒 1 列，第 lid 份的 4 個字，解壓成 half
        row = o0 + lid / 2
        sw = scl((row*ngrp + k0/64)/2); bw = bia((row*ngrp + k0/64)/2)
        if (mod(k0/64, 2) == 0) then
           sw = shiftl(sw, 16); bw = shiftl(bw, 16)
        else
           sw = iand(sw, -65536); bw = iand(bw, -65536)
        end if
        sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
        wsub = (lid / 2)*68 + mod(lid, 2)*32 + 1
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 0)
        tg_w(wsub + 0) = fg_f2h(sv*real(iand(shiftr(word, 0), 15), c_float) + bv)
        tg_w(wsub + 1) = fg_f2h(sv*real(iand(shiftr(word, 4), 15), c_float) + bv)
        tg_w(wsub + 2) = fg_f2h(sv*real(iand(shiftr(word, 8), 15), c_float) + bv)
        tg_w(wsub + 3) = fg_f2h(sv*real(iand(shiftr(word, 12), 15), c_float) + bv)
        tg_w(wsub + 4) = fg_f2h(sv*real(iand(shiftr(word, 16), 15), c_float) + bv)
        tg_w(wsub + 5) = fg_f2h(sv*real(iand(shiftr(word, 20), 15), c_float) + bv)
        tg_w(wsub + 6) = fg_f2h(sv*real(iand(shiftr(word, 24), 15), c_float) + bv)
        tg_w(wsub + 7) = fg_f2h(sv*real(iand(shiftr(word, 28), 15), c_float) + bv)
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 1)
        tg_w(wsub + 8) = fg_f2h(sv*real(iand(shiftr(word, 0), 15), c_float) + bv)
        tg_w(wsub + 9) = fg_f2h(sv*real(iand(shiftr(word, 4), 15), c_float) + bv)
        tg_w(wsub + 10) = fg_f2h(sv*real(iand(shiftr(word, 8), 15), c_float) + bv)
        tg_w(wsub + 11) = fg_f2h(sv*real(iand(shiftr(word, 12), 15), c_float) + bv)
        tg_w(wsub + 12) = fg_f2h(sv*real(iand(shiftr(word, 16), 15), c_float) + bv)
        tg_w(wsub + 13) = fg_f2h(sv*real(iand(shiftr(word, 20), 15), c_float) + bv)
        tg_w(wsub + 14) = fg_f2h(sv*real(iand(shiftr(word, 24), 15), c_float) + bv)
        tg_w(wsub + 15) = fg_f2h(sv*real(iand(shiftr(word, 28), 15), c_float) + bv)
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 2)
        tg_w(wsub + 16) = fg_f2h(sv*real(iand(shiftr(word, 0), 15), c_float) + bv)
        tg_w(wsub + 17) = fg_f2h(sv*real(iand(shiftr(word, 4), 15), c_float) + bv)
        tg_w(wsub + 18) = fg_f2h(sv*real(iand(shiftr(word, 8), 15), c_float) + bv)
        tg_w(wsub + 19) = fg_f2h(sv*real(iand(shiftr(word, 12), 15), c_float) + bv)
        tg_w(wsub + 20) = fg_f2h(sv*real(iand(shiftr(word, 16), 15), c_float) + bv)
        tg_w(wsub + 21) = fg_f2h(sv*real(iand(shiftr(word, 20), 15), c_float) + bv)
        tg_w(wsub + 22) = fg_f2h(sv*real(iand(shiftr(word, 24), 15), c_float) + bv)
        tg_w(wsub + 23) = fg_f2h(sv*real(iand(shiftr(word, 28), 15), c_float) + bv)
        word = packed(row*nw + k0/8 + mod(lid, 2)*4 + 3)
        tg_w(wsub + 24) = fg_f2h(sv*real(iand(shiftr(word, 0), 15), c_float) + bv)
        tg_w(wsub + 25) = fg_f2h(sv*real(iand(shiftr(word, 4), 15), c_float) + bv)
        tg_w(wsub + 26) = fg_f2h(sv*real(iand(shiftr(word, 8), 15), c_float) + bv)
        tg_w(wsub + 27) = fg_f2h(sv*real(iand(shiftr(word, 12), 15), c_float) + bv)
        tg_w(wsub + 28) = fg_f2h(sv*real(iand(shiftr(word, 16), 15), c_float) + bv)
        tg_w(wsub + 29) = fg_f2h(sv*real(iand(shiftr(word, 20), 15), c_float) + bv)
        tg_w(wsub + 30) = fg_f2h(sv*real(iand(shiftr(word, 24), 15), c_float) + bv)
        tg_w(wsub + 31) = fg_f2h(sv*real(iand(shiftr(word, 28), 15), c_float) + bv)
     call fg_barrier()
     do kk = 0, 63, 32
        a0 = fg_nax_load_a_h_al(xin((t0 + sr + 0)*n_in + k0 + kk), n_in)
        a1 = fg_nax_load_a_h_al(xin((t0 + sr + 16)*n_in + k0 + kk), n_in)
        b0 = fg_nax_load_bt_h_al(tg_w((sc + 0)*68 + kk + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0)
        c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
        a0 = fg_nax_load_a_h_al(xin((t0 + sr + 0)*n_in + k0 + kk + 16), n_in)
        a1 = fg_nax_load_a_h_al(xin((t0 + sr + 16)*n_in + k0 + kk + 16), n_in)
        b0 = fg_nax_load_bt_h_al(tg_w((sc + 0)*68 + kk + 16 + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0)
        c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
     end do
     call fg_barrier()
  end do
  call fg_nax_store(c0_0, yout((t0 + sr + 0)*n_out + o0 + sc + 0), n_out)
  call fg_nax_store(c1_0, yout((t0 + sr + 16)*n_out + o0 + sc + 0), n_out)
end subroutine

! ---- half 輸出版（整批讀 prompt 用：下一步的 k_qmm3h 讀 half，讀取量減半）----
! 同 k_rmsnorm1，結果存成 half
subroutine k_rmsnorm1h(gid, xin, wt, yh, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xin(0:*), wt(0:*), eps
  integer(c_short) :: yh(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_p(32)
  integer(c_int) :: lid, nt, dim, jj, kk, rb
  real(c_float) :: ss, tot, inv
  lid = fg_lid_x(); nt = fg_tpg_x(); dim = dims(0); rb = fg_tgid_x()*dim
  ss = 0
  do jj = lid, dim - 1, nt
     ss = ss + xin(rb + jj)**2
  end do
  ss = fg_simd_sum(ss)
  if (fg_lane() == 0) tg_p(fg_sgid() + 1) = ss
  call fg_barrier()
  tot = 0
  do kk = 1, nt / 32
     tot = tot + tg_p(kk)
  end do
  inv = 1 / sqrt(tot / dim + eps)
  do jj = lid, dim - 1, nt
     yh(rb + jj) = fg_f2h(xin(rb + jj) * inv * wt(jj))
  end do
end subroutine
! 殘差相加＋RMSNorm（整批讀 prompt，輸出 half）：一個 SIMD 群組（32 條）負責一列、一個群組 4 列，只用 SIMD 內加總、不用群組同步
! （舊版一列用 1024 條執行緒＋群組同步，實際頻寬只有約 68 GB/s）。dims = [d_model, 列數]，d_model 要是 128 的倍數
subroutine k_add_normh(gid, xio, yin, wt, xnh, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: xio(0:*), yin(0:*), wt(0:*), eps
  integer(c_short) :: xnh(0:*)
  integer(c_int) :: dims(0:*)
  integer(c_int) :: ln, dim, jj, rb, row
  real(c_float) :: ss, inv, v0, v1, v2, v3
  dim = dims(0); ln = fg_lane()
  row = fg_tgid_x()*4 + fg_sgid()
  if (row >= dims(1)) return
  rb = row*dim
  ss = 0
  do jj = rb + ln, rb + dim - 1, 128
     v0 = xio(jj) + yin(jj); v1 = xio(jj + 32) + yin(jj + 32)
     v2 = xio(jj + 64) + yin(jj + 64); v3 = xio(jj + 96) + yin(jj + 96)
     xio(jj) = v0; xio(jj + 32) = v1; xio(jj + 64) = v2; xio(jj + 96) = v3
     ss = ss + v0*v0 + v1*v1 + v2*v2 + v3*v3
  end do
  ss = fg_simd_sum(ss)
  inv = 1 / sqrt(ss / dim + eps)
  do jj = ln, dim - 1, 128
     xnh(rb + jj) = fg_f2h(xio(rb + jj) * inv * wt(jj))
     xnh(rb + jj + 32) = fg_f2h(xio(rb + jj + 32) * inv * wt(jj + 32))
     xnh(rb + jj + 64) = fg_f2h(xio(rb + jj + 64) * inv * wt(jj + 64))
     xnh(rb + jj + 96) = fg_f2h(xio(rb + jj + 96) * inv * wt(jj + 96))
  end do
end subroutine
! 同 k_silu_mul，結果存到另一個 half 陣列
subroutine k_silu_mulh(jj, gatev, upv, outh) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: jj
  real(c_float) :: gatev(0:*), upv(0:*)
  integer(c_short) :: outh(0:*)
  outh(jj) = fg_f2h(gatev(jj) / (1 + exp(-gatev(jj))) * upv(jj))
end subroutine

! ---- K、V 快取存成 half（integer(c_short)）的版本：讀取量減半，整批注意力實測 2.7 → 1.8 ms（2048 字）----
! 同 k_qk_prep，但 K、V 快取存成 half
subroutine k_qk_preph(gid, qvec, kvec, vvec, qnw, knw, cosv, sinv, kcache, vcache, dims, eps) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kvec(0:*), vvec(0:*), qnw(0:*), knw(0:*), cosv(0:*), sinv(0:*)
  integer(c_short) :: kcache(0:*), vcache(0:*)
  real(c_float) :: eps
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_p(32), tg_v(256)
  integer(c_int) :: hd, nhead, nkv, pos, grp, jj, hk, half, kk, tt, qo, ko, co
  real(c_float) :: src, wv, ss, tot, val, outv
  hd = dims(0); nhead = dims(1); nkv = dims(2)
  grp = fg_tgid_x(); jj = fg_lid_x(); tt = fg_tgid_y()
  pos = dims(3) + tt
  qo = tt*nhead*hd; ko = tt*nkv*hd; co = tt*(hd/2)
  hk = grp - nhead
  if (grp < nhead) then
     src = qvec(qo + grp*hd + jj); wv = qnw(jj)
  else
     src = kvec(ko + hk*hd + jj); wv = knw(jj)
  end if
  ss = fg_simd_sum(src*src)
  if (fg_lane() == 0) tg_p(fg_sgid() + 1) = ss
  call fg_barrier()
  tot = 0
  do kk = 1, hd / 32
     tot = tot + tg_p(kk)
  end do
  val = src / sqrt(tot / hd + eps) * wv
  tg_v(jj + 1) = val
  call fg_barrier()
  half = hd / 2
  if (jj < half) then
     outv = val*cosv(co + jj) - tg_v(jj + half + 1)*sinv(co + jj)
  else
     outv = val*cosv(co + jj - half) + tg_v(jj - half + 1)*sinv(co + jj - half)
  end if
  if (grp < nhead) then
     qvec(qo + grp*hd + jj) = outv
  else
     kcache(pos*nkv*hd + hk*hd + jj) = fg_f2h(outv)
     vcache(pos*nkv*hd + hk*hd + jj) = fg_f2h(vvec(ko + hk*hd + jj))
  end if
end subroutine
! 同 k_attn1（逐字生成的注意力），但 K、V 快取是 half
subroutine k_attn1h(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), att(0:*)
  integer(c_short) :: kcache(0:*), vcache(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_m(32), tg_s(32), tg_o(4096)
  integer(c_int) :: hd, nhead, nkv, ntok, ih, sg, lane, lid, ikv, nkvd, qb, kb, it, gg, tt
  real(c_float) :: q0, q1, q2, q3, o0, o1, o2, o3, mx, mnew, ssum, sc, fa, eb, gmax, num, den, ff
  hd = dims(0); nhead = dims(1); nkv = dims(2)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane(); lid = fg_lid_x(); tt = fg_tgid_y()
  ntok = dims(3) + tt
  ikv = ih / (nhead / nkv)
  nkvd = nkv * hd
  qb = tt*nhead*hd + ih*hd + lane*4
  sc = 1 / sqrt(real(hd, c_float))
  q0 = qvec(qb)*sc; q1 = qvec(qb + 1)*sc; q2 = qvec(qb + 2)*sc; q3 = qvec(qb + 3)*sc
  mx = -1e30; ssum = 0
  o0 = 0; o1 = 0; o2 = 0; o3 = 0
  do it = sg, ntok - 1, 32
     kb = it*nkvd + ikv*hd + lane*4
     sc = fg_simd_sum(q0*fg_h2f(kcache(kb)) + q1*fg_h2f(kcache(kb + 1)) + q2*fg_h2f(kcache(kb + 2)) + q3*fg_h2f(kcache(kb + 3)))
     mnew = max(mx, sc)
     fa = exp(mx - mnew); eb = exp(sc - mnew)
     ssum = ssum*fa + eb
     o0 = o0*fa + eb*fg_h2f(vcache(kb));     o1 = o1*fa + eb*fg_h2f(vcache(kb + 1))
     o2 = o2*fa + eb*fg_h2f(vcache(kb + 2)); o3 = o3*fa + eb*fg_h2f(vcache(kb + 3))
     mx = mnew
  end do
  if (lane == 0) then
     tg_m(sg + 1) = mx; tg_s(sg + 1) = ssum
  end if
  tg_o(sg*128 + lane*4 + 1) = o0; tg_o(sg*128 + lane*4 + 2) = o1
  tg_o(sg*128 + lane*4 + 3) = o2; tg_o(sg*128 + lane*4 + 4) = o3
  call fg_barrier()
  if (lid < hd) then
     gmax = tg_m(1)
     do gg = 2, 32
        gmax = max(gmax, tg_m(gg))
     end do
     num = 0; den = 0
     do gg = 0, 31
        ff = exp(tg_m(gg + 1) - gmax)
        num = num + ff*tg_o(gg*128 + lid + 1)
        den = den + ff*tg_s(gg + 1)
     end do
     att(tt*nhead*hd + ih*hd + lid) = num / den
  end if
end subroutine

! gate／up 4-bit 矩陣乘＋SiLU 閘門融合（神經加速器）［gen_glu.py 產生］：yout = half(silu(x·Wgᵀ)·(x·Wuᵀ))
! 群組負責 128 字 × 32 個輸出（gen_glu.py --tm 128 --tn 32 --sw 8）；tg_w 0–31 列放 gate、32–63 列放 up（half）。dims = [n_in, n_out, 字數]
! 每列由 2 條執行緒解壓，各 4 個字（32 個輸入維度）；lid < 64 讀 gate、其餘讀 up（每個 SIMD 群組內一致，不分歧）。SIMD 群組排成 4×1，各 32 字 × 32 輸出
subroutine k_qmm_gluh(gid, pkg, scg, big, pku, scu, biu, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: pkg(0:*), scg(0:*), big(0:*), pku(0:*), scu(0:*), biu(0:*), dims(0:*)
  integer(c_short) :: xin(0:*), yout(0:*)
  integer(c_short), save :: tg_w(4352)
  integer(c_int) :: n_in, n_out, ntk, nw, ngrp, lid, sg, sr, sc, o0, t0, k0, row, wsub, sw, bw, kk
  integer(c_int) :: ntx, nty, lin, gb, gw
  integer(c_int) :: w0, w1, w2, w3
  real(c_float) :: sv, bv, a0, a1, b0, b1, c0_0, c1_0, c0_1, c1_1
  n_in = dims(0); n_out = dims(1); ntk = dims(2)
  nw = n_in / 8; ngrp = n_in / 64
  lid = fg_lid_x(); sg = fg_sgid()
  sr = (sg / 1)*32; sc = mod(sg, 1)*32
  ! 分組排序：每 8 個字區塊一組、組內字區塊先變，再換下一個輸出區塊（權重比快取大時少讀幾次）
  ntx = fg_ntg_x(); nty = fg_ntg_y()                 ! 照實際派工的格數（不從 dims 推，兩者不一致時也不會除以零）
  lin = fg_tgid_y()*ntx + fg_tgid_x()
  gb = lin / (8*ntx); gw = min(8, nty - gb*8)
  lin = lin - gb*8*ntx
  o0 = (lin / gw)*32; t0 = (gb*8 + mod(lin, gw))*128
  c0_0 = fg_nax_zero(); c1_0 = fg_nax_zero(); c0_1 = fg_nax_zero(); c1_1 = fg_nax_zero()
  row = o0 + mod(lid/2, 32)
  wsub = (lid/2)*68 + mod(lid, 2)*32 + 1
  do k0 = 0, n_in - 1, 64
     ! 搬權重：第 lid 列（gate 或 up 的第 row 列），64 個 4-bit 值解壓成 half
     if (lid < 64) then
        sw = scg((row*ngrp + k0/64)/2); bw = big((row*ngrp + k0/64)/2)
        w0 = pkg(row*nw + k0/8 + mod(lid, 2)*4 + 0); w1 = pkg(row*nw + k0/8 + mod(lid, 2)*4 + 1); w2 = pkg(row*nw + k0/8 + mod(lid, 2)*4 + 2); w3 = pkg(row*nw + k0/8 + mod(lid, 2)*4 + 3)
     else
        sw = scu((row*ngrp + k0/64)/2); bw = biu((row*ngrp + k0/64)/2)
        w0 = pku(row*nw + k0/8 + mod(lid, 2)*4 + 0); w1 = pku(row*nw + k0/8 + mod(lid, 2)*4 + 1); w2 = pku(row*nw + k0/8 + mod(lid, 2)*4 + 2); w3 = pku(row*nw + k0/8 + mod(lid, 2)*4 + 3)
     end if
     if (mod(k0/64, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     sv = transfer(sw, 1.0_c_float); bv = transfer(bw, 1.0_c_float)
     tg_w(wsub + 0) = fg_f2h(sv*real(iand(shiftr(w0, 0), 15), c_float) + bv)
     tg_w(wsub + 1) = fg_f2h(sv*real(iand(shiftr(w0, 4), 15), c_float) + bv)
     tg_w(wsub + 2) = fg_f2h(sv*real(iand(shiftr(w0, 8), 15), c_float) + bv)
     tg_w(wsub + 3) = fg_f2h(sv*real(iand(shiftr(w0, 12), 15), c_float) + bv)
     tg_w(wsub + 4) = fg_f2h(sv*real(iand(shiftr(w0, 16), 15), c_float) + bv)
     tg_w(wsub + 5) = fg_f2h(sv*real(iand(shiftr(w0, 20), 15), c_float) + bv)
     tg_w(wsub + 6) = fg_f2h(sv*real(iand(shiftr(w0, 24), 15), c_float) + bv)
     tg_w(wsub + 7) = fg_f2h(sv*real(iand(shiftr(w0, 28), 15), c_float) + bv)
     tg_w(wsub + 8) = fg_f2h(sv*real(iand(shiftr(w1, 0), 15), c_float) + bv)
     tg_w(wsub + 9) = fg_f2h(sv*real(iand(shiftr(w1, 4), 15), c_float) + bv)
     tg_w(wsub + 10) = fg_f2h(sv*real(iand(shiftr(w1, 8), 15), c_float) + bv)
     tg_w(wsub + 11) = fg_f2h(sv*real(iand(shiftr(w1, 12), 15), c_float) + bv)
     tg_w(wsub + 12) = fg_f2h(sv*real(iand(shiftr(w1, 16), 15), c_float) + bv)
     tg_w(wsub + 13) = fg_f2h(sv*real(iand(shiftr(w1, 20), 15), c_float) + bv)
     tg_w(wsub + 14) = fg_f2h(sv*real(iand(shiftr(w1, 24), 15), c_float) + bv)
     tg_w(wsub + 15) = fg_f2h(sv*real(iand(shiftr(w1, 28), 15), c_float) + bv)
     tg_w(wsub + 16) = fg_f2h(sv*real(iand(shiftr(w2, 0), 15), c_float) + bv)
     tg_w(wsub + 17) = fg_f2h(sv*real(iand(shiftr(w2, 4), 15), c_float) + bv)
     tg_w(wsub + 18) = fg_f2h(sv*real(iand(shiftr(w2, 8), 15), c_float) + bv)
     tg_w(wsub + 19) = fg_f2h(sv*real(iand(shiftr(w2, 12), 15), c_float) + bv)
     tg_w(wsub + 20) = fg_f2h(sv*real(iand(shiftr(w2, 16), 15), c_float) + bv)
     tg_w(wsub + 21) = fg_f2h(sv*real(iand(shiftr(w2, 20), 15), c_float) + bv)
     tg_w(wsub + 22) = fg_f2h(sv*real(iand(shiftr(w2, 24), 15), c_float) + bv)
     tg_w(wsub + 23) = fg_f2h(sv*real(iand(shiftr(w2, 28), 15), c_float) + bv)
     tg_w(wsub + 24) = fg_f2h(sv*real(iand(shiftr(w3, 0), 15), c_float) + bv)
     tg_w(wsub + 25) = fg_f2h(sv*real(iand(shiftr(w3, 4), 15), c_float) + bv)
     tg_w(wsub + 26) = fg_f2h(sv*real(iand(shiftr(w3, 8), 15), c_float) + bv)
     tg_w(wsub + 27) = fg_f2h(sv*real(iand(shiftr(w3, 12), 15), c_float) + bv)
     tg_w(wsub + 28) = fg_f2h(sv*real(iand(shiftr(w3, 16), 15), c_float) + bv)
     tg_w(wsub + 29) = fg_f2h(sv*real(iand(shiftr(w3, 20), 15), c_float) + bv)
     tg_w(wsub + 30) = fg_f2h(sv*real(iand(shiftr(w3, 24), 15), c_float) + bv)
     tg_w(wsub + 31) = fg_f2h(sv*real(iand(shiftr(w3, 28), 15), c_float) + bv)
     call fg_barrier()
     do kk = 0, 63, 32
        a0 = fg_nax_load_a_h_al(xin((t0 + sr)*n_in + k0 + kk), n_in)
        a1 = fg_nax_load_a_h_al(xin((t0 + sr + 16)*n_in + k0 + kk), n_in)
        b0 = fg_nax_load_bt_h_al(tg_w(sc*68 + kk + 1), 68)
        b1 = fg_nax_load_bt_h_al(tg_w((32 + sc)*68 + kk + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0); c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
        c0_1 = fg_nax_mma_bt(a0, b1, c0_1); c1_1 = fg_nax_mma_bt(a1, b1, c1_1)
        a0 = fg_nax_load_a_h_al(xin((t0 + sr)*n_in + k0 + kk + 16), n_in)
        a1 = fg_nax_load_a_h_al(xin((t0 + sr + 16)*n_in + k0 + kk + 16), n_in)
        b0 = fg_nax_load_bt_h_al(tg_w(sc*68 + kk + 16 + 1), 68)
        b1 = fg_nax_load_bt_h_al(tg_w((32 + sc)*68 + kk + 16 + 1), 68)
        c0_0 = fg_nax_mma_bt(a0, b0, c0_0); c1_0 = fg_nax_mma_bt(a1, b0, c1_0)
        c0_1 = fg_nax_mma_bt(a0, b1, c0_1); c1_1 = fg_nax_mma_bt(a1, b1, c1_1)
     end do
     call fg_barrier()
  end do
  c0_0 = fg_nax_glu(c0_0, c0_1); c1_0 = fg_nax_glu(c1_0, c1_1)
  call fg_nax_store_h(c0_0, yout((t0 + sr)*n_out + o0 + sc), n_out)
  call fg_nax_store_h(c1_0, yout((t0 + sr + 16)*n_out + o0 + sc), n_out)
end subroutine

! 整批注意力（神經加速器版）［gen_attn.py 產生］：群組 (頭, 64 字)，4 個 SIMD 群組各管 16 個字，每次 32 個 key
! S = Q·Kᵀ（神經加速器）→ tg_s 線上 softmax（因果遮罩）→ O = 按列縮放(O) + P·V。head_dim 必須是 128
! dims = [head_dim, n_head, n_kv, 起始位置 pos0, 這批字數 ntk]；kcache/vcache 要多留 32 列（最後一塊會讀過頭，值被遮罩）
subroutine k_attn_naxqh(gid, qvec, kcache, vcache, att, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_short) :: qvec(0:*)
  integer(c_short) :: kcache(0:*), vcache(0:*)
  integer(c_short) :: att(0:*)
  integer(c_int) :: dims(0:*)
  real(c_float), save :: tg_st(192)
  integer(c_int) :: hd, nhead, nkv, p0, ntk, ih, ikv, sg, lane, rr, cb, qt0, qp, kend, kb0, ee, nkvd, nqd, sb, ib, fb
  real(c_float) :: sc, mrow, lrow, rmax, mnew, fa, psum, vv, ss, kt, pa, vb
  real(c_float) :: q0, q1, q2, q3, q4, q5, q6, q7
  real(c_float) :: o0, o1, o2, o3
  hd = dims(0); nhead = dims(1); nkv = dims(2); p0 = dims(3); ntk = dims(4)
  ih = fg_tgid_x(); sg = fg_sgid(); lane = fg_lane()
  ikv = ih / (nhead / nkv)
  nkvd = nkv*hd; nqd = nhead*hd
  qt0 = fg_tgid_y()*64 + sg*16

  rr = lane / 2; cb = mod(lane, 2)*16
  qp = p0 + qt0 + rr
  sb = sg*16*36; ib = sb + rr*36 + cb + 1; fb = sg*16
  sc = 1 / sqrt(real(hd, c_float))
  kend = min(p0 + fg_tgid_y()*64 + 64, p0 + ntk)   ! 整個群組同一個終點（中途要同步）
  mrow = -1e30; lrow = 0
  q0 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 0), nqd)
  q1 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 16), nqd)
  q2 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 32), nqd)
  q3 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 48), nqd)
  q4 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 64), nqd)
  q5 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 80), nqd)
  q6 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 96), nqd)
  q7 = fg_nax_load_a_h_al(qvec(qt0*nqd + ih*hd + 112), nqd)
  o0 = fg_nax_zero(); o1 = fg_nax_zero(); o2 = fg_nax_zero(); o3 = fg_nax_zero()
  sb = sg*48
  sc = sc*1.44269504
  if (lane < 16) then
     tg_st(sb + lane + 1) = -1e30
     tg_st(sb + lane + 17) = 0
  end if
  call fg_simd_barrier()
  do kb0 = 0, kend - 1, 32
     ss = fg_nax_zero()
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 0), nkvd); ss = fg_nax_mma_bt(q0, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 16), nkvd); ss = fg_nax_mma_bt(q1, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 32), nkvd); ss = fg_nax_mma_bt(q2, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 48), nkvd); ss = fg_nax_mma_bt(q3, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 64), nkvd); ss = fg_nax_mma_bt(q4, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 80), nkvd); ss = fg_nax_mma_bt(q5, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 96), nkvd); ss = fg_nax_mma_bt(q6, kt, ss)
     kt = fg_nax_load_bt_h(kcache(kb0*nkvd + ikv*hd + 112), nkvd); ss = fg_nax_mma_bt(q7, kt, ss)
     ss = fg_nax_softmax(ss, tg_st(sb + 1), p0 + qt0, kb0, sc)
     o0 = fg_nax_scale_rows(o0, tg_st(sb + 33))
     o1 = fg_nax_scale_rows(o1, tg_st(sb + 33))
     o2 = fg_nax_scale_rows(o2, tg_st(sb + 33))
     o3 = fg_nax_scale_rows(o3, tg_st(sb + 33))
     pa = fg_nax_load_a_c(ss, 0)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b_h(vcache((kb0 + 0)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
     pa = fg_nax_load_a_c(ss, 1)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 0), nkvd); o0 = fg_nax_mma(pa, vb, o0)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 32), nkvd); o1 = fg_nax_mma(pa, vb, o1)
     call fg_barrier()   ! 群組同步：4 個 SIMD 群組步調一致，K/V 留在快取裡共用
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 64), nkvd); o2 = fg_nax_mma(pa, vb, o2)
     vb = fg_nax_load_b_h(vcache((kb0 + 16)*nkvd + ikv*hd + 96), nkvd); o3 = fg_nax_mma(pa, vb, o3)
  end do
  if (qt0 >= ntk) return
  if (lane < 16) tg_st(sb + lane + 33) = 1 / tg_st(sb + lane + 17)
  call fg_simd_barrier()
  o0 = fg_nax_scale_rows(o0, tg_st(sb + 33)); call fg_nax_store_h(o0, att(qt0*nqd + ih*hd + 0), nqd)
  o1 = fg_nax_scale_rows(o1, tg_st(sb + 33)); call fg_nax_store_h(o1, att(qt0*nqd + ih*hd + 32), nqd)
  o2 = fg_nax_scale_rows(o2, tg_st(sb + 33)); call fg_nax_store_h(o2, att(qt0*nqd + ih*hd + 64), nqd)
  o3 = fg_nax_scale_rows(o3, tg_st(sb + 33)); call fg_nax_store_h(o3, att(qt0*nqd + ih*hd + 96), nqd)
end subroutine

! QK 前處理（一個 SIMD 群組管一個頭）：q、k 每個頭做 RMSNorm＋RoPE，k、v 寫進 half 快取；取代 k_qk_preph
! 群組 (每 4 個頭, 字)：128 執行緒 = 4 個 SIMD 群組，各管一頭；第 l 條 lane 管第 l、l+32、l+64、l+96 個元素，
! RoPE 的配對 (j, j+64) 都在同一條 lane 裡，不必交換、不用群組同步。head_dim 必須是 128（load_model 已檢查）
! 平方和照 k_qk_preph 的順序（四段各自 simd_sum，再從 0 依序相加），每個元素的算式也一樣 → 結果逐位元相同
! dims = [head_dim, n_head, n_kv, pos0, qhalf]：qhalf=1 時 q 寫進 half 的 qh（給 k_attn_naxqh；它本來就先轉 half 再乘），否則寫回 qvec
subroutine k_qk_prep4h(gid, qvec, kvec, vvec, qnw, knw, cosv, sinv, kcache, vcache, dims, eps, qh) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: qvec(0:*), kvec(0:*), vvec(0:*), qnw(0:*), knw(0:*), cosv(0:*), sinv(0:*)
  integer(c_short) :: kcache(0:*), vcache(0:*), qh(0:*)
  real(c_float) :: eps
  integer(c_int) :: dims(0:*)
  integer(c_int) :: hd, nhead, nkv, grp, ll, hk, tt, pos, base, co, kb
  real(c_float) :: x0, x1, x2, x3, w0, w1, w2, w3, tot, v0, v1, v2, v3, ca, cb, sa, sb
  hd = dims(0); nhead = dims(1); nkv = dims(2)
  grp = fg_tgid_x()*4 + fg_sgid(); ll = fg_lane(); tt = fg_tgid_y()
  if (grp >= nhead + nkv) return
  pos = dims(3) + tt
  hk = grp - nhead
  if (grp < nhead) then
     base = tt*nhead*128 + grp*128 + ll
     x0 = qvec(base); x1 = qvec(base + 32); x2 = qvec(base + 64); x3 = qvec(base + 96)
     w0 = qnw(ll); w1 = qnw(ll + 32); w2 = qnw(ll + 64); w3 = qnw(ll + 96)
  else
     base = tt*nkv*128 + hk*128 + ll
     x0 = kvec(base); x1 = kvec(base + 32); x2 = kvec(base + 64); x3 = kvec(base + 96)
     w0 = knw(ll); w1 = knw(ll + 32); w2 = knw(ll + 64); w3 = knw(ll + 96)
  end if
  tot = 0
  tot = tot + fg_simd_sum(x0*x0)
  tot = tot + fg_simd_sum(x1*x1)
  tot = tot + fg_simd_sum(x2*x2)
  tot = tot + fg_simd_sum(x3*x3)
  v0 = x0 / sqrt(tot / hd + eps) * w0
  v1 = x1 / sqrt(tot / hd + eps) * w1
  v2 = x2 / sqrt(tot / hd + eps) * w2
  v3 = x3 / sqrt(tot / hd + eps) * w3
  co = tt*64 + ll
  ca = cosv(co); sa = sinv(co); cb = cosv(co + 32); sb = sinv(co + 32)
  x0 = v0*ca - v2*sa
  x1 = v1*cb - v3*sb
  x2 = v2*ca + v0*sa
  x3 = v3*cb + v1*sb
  if (grp < nhead) then
     if (dims(4) == 1) then
        qh(base) = fg_f2h(x0); qh(base + 32) = fg_f2h(x1); qh(base + 64) = fg_f2h(x2); qh(base + 96) = fg_f2h(x3)
     else
        qvec(base) = x0; qvec(base + 32) = x1; qvec(base + 64) = x2; qvec(base + 96) = x3
     end if
  else
     kb = pos*nkv*128 + hk*128 + ll
     kcache(kb) = fg_f2h(x0); kcache(kb + 32) = fg_f2h(x1); kcache(kb + 64) = fg_f2h(x2); kcache(kb + 96) = fg_f2h(x3)
     vcache(kb) = fg_f2h(vvec(base)); vcache(kb + 32) = fg_f2h(vvec(base + 32))
     vcache(kb + 64) = fg_f2h(vvec(base + 64)); vcache(kb + 96) = fg_f2h(vvec(base + 96))
  end if
end subroutine

! 逐字生成的 argmax：一個 1024 執行緒的群組找 logits 最大值的位置，寫進 toks(slot)，下一步的 k_embed 直接從這裡讀
! （下一字不必回 CPU，CPU 可以先排好下一步的工作）。和 gfortran 的 maxloc 一樣：跳過 NaN、值相同取最小索引、全是 NaN 回傳 0
! bi = n 代表「還沒有非 NaN 的值」（n < 1024 時多出來的執行緒也是這個狀態）。dims = [n, slot]
subroutine k_argmax(gid, logits, toks, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  real(c_float) :: logits(0:*)
  integer(c_int) :: toks(0:*), dims(0:*)
  real(c_float), save :: tg_v(1024)
  integer(c_int), save :: tg_i(1024)
  integer(c_int) :: n, ii, jj, bi, oi, st, kk
  real(c_float) :: bv, ov
  n = dims(0); jj = fg_lid_x()
  bv = 0; bi = n                           ! 每條執行緒照索引遞增掃，嚴格大於才換 → 自己那份取最小索引
  do ii = jj, n - 1, 1024
     ov = logits(ii)
     if (ov == ov .and. (bi >= n .or. ov > bv)) then   ! ov == ov：不是 NaN
        bv = ov; bi = ii
     end if
  end do
  tg_v(jj + 1) = bv; tg_i(jj + 1) = bi
  call fg_barrier()
  do kk = 1, 10
     st = shiftr(1024, kk)
     if (jj < st) then
        ov = tg_v(jj + st + 1); oi = tg_i(jj + st + 1)
        if (oi < n .and. (bi >= n .or. ov > bv .or. (ov == bv .and. oi < bi))) then
           bv = ov; bi = oi
        end if
        tg_v(jj + 1) = bv; tg_i(jj + 1) = bi
     end if
     call fg_barrier()
  end do
  if (jj == 0) toks(dims(1)) = merge(bi, 0, bi < n)
end subroutine

! Verification: two SIMD groups per token share the same eight weight rows.
subroutine k_verify(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: t, n_in, nw, ngrp, lane, row0, kb, xb, ig, wi, sw, bw
  integer(c_int) :: w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b
  real(c_float) :: x00, x01, x02, x03, x04, x05, x06, x07, x08, x09, x10, x11, x12, x13, x14, x15
  real(c_float) :: xsum, dot, acc0, acc1, acc2, acc3
  n_in = dims(0); nw = n_in / 8; ngrp = n_in / 64
  lane = fg_lane()
  t = fg_sgid()/2
  row0 = fg_tgid_x()*8 + mod(fg_sgid(),2)*4
  acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0
  do kb = 0, n_in - 1, 512
     xb = kb + lane*16
     x00 = xin(t*n_in + xb + 0)
     x01 = xin(t*n_in + xb + 1)
     x02 = xin(t*n_in + xb + 2)
     x03 = xin(t*n_in + xb + 3)
     x04 = xin(t*n_in + xb + 4)
     x05 = xin(t*n_in + xb + 5)
     x06 = xin(t*n_in + xb + 6)
     x07 = xin(t*n_in + xb + 7)
     x08 = xin(t*n_in + xb + 8)
     x09 = xin(t*n_in + xb + 9)
     x10 = xin(t*n_in + xb + 10)
     x11 = xin(t*n_in + xb + 11)
     x12 = xin(t*n_in + xb + 12)
     x13 = xin(t*n_in + xb + 13)
     x14 = xin(t*n_in + xb + 14)
     x15 = xin(t*n_in + xb + 15)
     xsum = x00 + x01 + x02 + x03 + x04 + x05 + x06 + x07 + x08 + x09 + x10 + x11 + x12 + x13 + x14 + x15
     x01 = x01 / 16; x02 = x02 / 256; x03 = x03 / 4096
     x05 = x05 / 16; x06 = x06 / 256; x07 = x07 / 4096
     x09 = x09 / 16; x10 = x10 / 256; x11 = x11 / 4096
     x13 = x13 / 16; x14 = x14 / 256; x15 = x15 / 4096
     ig = xb / 64
     wi = xb / 8
     ! 4 列完全展開：先把 4 列的權重都讀進來，GPU 可以同時發出 8 個讀取
     w0a = packed((row0 + 0)*nw + wi); w0b = packed((row0 + 0)*nw + wi + 1)
     w1a = packed((row0 + 1)*nw + wi); w1b = packed((row0 + 1)*nw + wi + 1)
     w2a = packed((row0 + 2)*nw + wi); w2b = packed((row0 + 2)*nw + wi + 1)
     w3a = packed((row0 + 3)*nw + wi); w3b = packed((row0 + 3)*nw + wi + 1)
     dot = x00*real(iand(iand(w0a, 65535), 15), c_float) + x01*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02*real(iand(iand(w0a, 65535), 3840), c_float) + x03*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w0a, 16), 15), c_float) + x05*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w0a, 16), 3840), c_float) + x07*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08*real(iand(iand(w0b, 65535), 15), c_float) + x09*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10*real(iand(iand(w0b, 65535), 3840), c_float) + x11*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w0b, 16), 15), c_float) + x13*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w0b, 16), 3840), c_float) + x15*real(iand(shiftr(w0b, 16), 61440), c_float)
     sw = scl(((row0 + 0)*ngrp + ig)/2); bw = bia(((row0 + 0)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc0 = acc0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w1a, 65535), 15), c_float) + x01*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02*real(iand(iand(w1a, 65535), 3840), c_float) + x03*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w1a, 16), 15), c_float) + x05*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w1a, 16), 3840), c_float) + x07*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08*real(iand(iand(w1b, 65535), 15), c_float) + x09*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10*real(iand(iand(w1b, 65535), 3840), c_float) + x11*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w1b, 16), 15), c_float) + x13*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w1b, 16), 3840), c_float) + x15*real(iand(shiftr(w1b, 16), 61440), c_float)
     sw = scl(((row0 + 1)*ngrp + ig)/2); bw = bia(((row0 + 1)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc1 = acc1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w2a, 65535), 15), c_float) + x01*real(iand(iand(w2a, 65535), 240), c_float) &
           + x02*real(iand(iand(w2a, 65535), 3840), c_float) + x03*real(iand(iand(w2a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w2a, 16), 15), c_float) + x05*real(iand(shiftr(w2a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w2a, 16), 3840), c_float) + x07*real(iand(shiftr(w2a, 16), 61440), c_float) &
         + x08*real(iand(iand(w2b, 65535), 15), c_float) + x09*real(iand(iand(w2b, 65535), 240), c_float) &
           + x10*real(iand(iand(w2b, 65535), 3840), c_float) + x11*real(iand(iand(w2b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w2b, 16), 15), c_float) + x13*real(iand(shiftr(w2b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w2b, 16), 3840), c_float) + x15*real(iand(shiftr(w2b, 16), 61440), c_float)
     sw = scl(((row0 + 2)*ngrp + ig)/2); bw = bia(((row0 + 2)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc2 = acc2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
     dot = x00*real(iand(iand(w3a, 65535), 15), c_float) + x01*real(iand(iand(w3a, 65535), 240), c_float) &
           + x02*real(iand(iand(w3a, 65535), 3840), c_float) + x03*real(iand(iand(w3a, 65535), 61440), c_float) &
         + x04*real(iand(shiftr(w3a, 16), 15), c_float) + x05*real(iand(shiftr(w3a, 16), 240), c_float) &
           + x06*real(iand(shiftr(w3a, 16), 3840), c_float) + x07*real(iand(shiftr(w3a, 16), 61440), c_float) &
         + x08*real(iand(iand(w3b, 65535), 15), c_float) + x09*real(iand(iand(w3b, 65535), 240), c_float) &
           + x10*real(iand(iand(w3b, 65535), 3840), c_float) + x11*real(iand(iand(w3b, 65535), 61440), c_float) &
         + x12*real(iand(shiftr(w3b, 16), 15), c_float) + x13*real(iand(shiftr(w3b, 16), 240), c_float) &
           + x14*real(iand(shiftr(w3b, 16), 3840), c_float) + x15*real(iand(shiftr(w3b, 16), 61440), c_float)
     sw = scl(((row0 + 3)*ngrp + ig)/2); bw = bia(((row0 + 3)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     acc3 = acc3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsum
  end do
  acc0 = fg_simd_sum(acc0); acc1 = fg_simd_sum(acc1); acc2 = fg_simd_sum(acc2); acc3 = fg_simd_sum(acc3)
  if (lane == 0) then
     yout(t*dims(1) + row0) = acc0; yout(t*dims(1) + row0 + 1) = acc1; yout(t*dims(1) + row0 + 2) = acc2; yout(t*dims(1) + row0 + 3) = acc3
  end if
end subroutine

! BEGIN SHARED VERIFY
subroutine k_shared3(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: n_in, nw, ngrp, lane, row0, kb, xb, ig, wi, sw, bw
  integer(c_int) :: w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b
  real(c_float) :: dot
  real(c_float) :: x00t0, x01t0, x02t0, x03t0, x04t0, x05t0, x06t0, x07t0, x08t0, x09t0, x10t0, x11t0, x12t0, x13t0, x14t0, x15t0
  real(c_float) :: xsumt0, acc0t0, acc1t0, acc2t0, acc3t0
  real(c_float) :: x00t1, x01t1, x02t1, x03t1, x04t1, x05t1, x06t1, x07t1, x08t1, x09t1, x10t1, x11t1, x12t1, x13t1, x14t1, x15t1
  real(c_float) :: xsumt1, acc0t1, acc1t1, acc2t1, acc3t1
  real(c_float) :: x00t2, x01t2, x02t2, x03t2, x04t2, x05t2, x06t2, x07t2, x08t2, x09t2, x10t2, x11t2, x12t2, x13t2, x14t2, x15t2
  real(c_float) :: xsumt2, acc0t2, acc1t2, acc2t2, acc3t2
  n_in = dims(0); nw = n_in / 8; ngrp = n_in / 64
  lane = fg_lane()
  row0 = fg_tgid_x()*8 + fg_sgid()*2
  acc0t0 = 0; acc1t0 = 0; acc2t0 = 0; acc3t0 = 0
  acc0t1 = 0; acc1t1 = 0; acc2t1 = 0; acc3t1 = 0
  acc0t2 = 0; acc1t2 = 0; acc2t2 = 0; acc3t2 = 0
  do kb = 0, n_in - 1, 512
     xb = kb + lane*16
     ig = xb / 64
     wi = xb / 8
     x00t0 = xin(0*n_in + xb + 0)
     x01t0 = xin(0*n_in + xb + 1)
     x02t0 = xin(0*n_in + xb + 2)
     x03t0 = xin(0*n_in + xb + 3)
     x04t0 = xin(0*n_in + xb + 4)
     x05t0 = xin(0*n_in + xb + 5)
     x06t0 = xin(0*n_in + xb + 6)
     x07t0 = xin(0*n_in + xb + 7)
     x08t0 = xin(0*n_in + xb + 8)
     x09t0 = xin(0*n_in + xb + 9)
     x10t0 = xin(0*n_in + xb + 10)
     x11t0 = xin(0*n_in + xb + 11)
     x12t0 = xin(0*n_in + xb + 12)
     x13t0 = xin(0*n_in + xb + 13)
     x14t0 = xin(0*n_in + xb + 14)
     x15t0 = xin(0*n_in + xb + 15)
     xsumt0 = x00t0 + x01t0 + x02t0 + x03t0 + x04t0 + x05t0 + x06t0 + x07t0 + x08t0 + x09t0 + x10t0 + x11t0 + x12t0 + x13t0 + x14t0 + x15t0
     x01t0 = x01t0 / 16; x02t0 = x02t0 / 256; x03t0 = x03t0 / 4096
     x05t0 = x05t0 / 16; x06t0 = x06t0 / 256; x07t0 = x07t0 / 4096
     x09t0 = x09t0 / 16; x10t0 = x10t0 / 256; x11t0 = x11t0 / 4096
     x13t0 = x13t0 / 16; x14t0 = x14t0 / 256; x15t0 = x15t0 / 4096
     x00t1 = xin(1*n_in + xb + 0)
     x01t1 = xin(1*n_in + xb + 1)
     x02t1 = xin(1*n_in + xb + 2)
     x03t1 = xin(1*n_in + xb + 3)
     x04t1 = xin(1*n_in + xb + 4)
     x05t1 = xin(1*n_in + xb + 5)
     x06t1 = xin(1*n_in + xb + 6)
     x07t1 = xin(1*n_in + xb + 7)
     x08t1 = xin(1*n_in + xb + 8)
     x09t1 = xin(1*n_in + xb + 9)
     x10t1 = xin(1*n_in + xb + 10)
     x11t1 = xin(1*n_in + xb + 11)
     x12t1 = xin(1*n_in + xb + 12)
     x13t1 = xin(1*n_in + xb + 13)
     x14t1 = xin(1*n_in + xb + 14)
     x15t1 = xin(1*n_in + xb + 15)
     xsumt1 = x00t1 + x01t1 + x02t1 + x03t1 + x04t1 + x05t1 + x06t1 + x07t1 + x08t1 + x09t1 + x10t1 + x11t1 + x12t1 + x13t1 + x14t1 + x15t1
     x01t1 = x01t1 / 16; x02t1 = x02t1 / 256; x03t1 = x03t1 / 4096
     x05t1 = x05t1 / 16; x06t1 = x06t1 / 256; x07t1 = x07t1 / 4096
     x09t1 = x09t1 / 16; x10t1 = x10t1 / 256; x11t1 = x11t1 / 4096
     x13t1 = x13t1 / 16; x14t1 = x14t1 / 256; x15t1 = x15t1 / 4096
     x00t2 = xin(2*n_in + xb + 0)
     x01t2 = xin(2*n_in + xb + 1)
     x02t2 = xin(2*n_in + xb + 2)
     x03t2 = xin(2*n_in + xb + 3)
     x04t2 = xin(2*n_in + xb + 4)
     x05t2 = xin(2*n_in + xb + 5)
     x06t2 = xin(2*n_in + xb + 6)
     x07t2 = xin(2*n_in + xb + 7)
     x08t2 = xin(2*n_in + xb + 8)
     x09t2 = xin(2*n_in + xb + 9)
     x10t2 = xin(2*n_in + xb + 10)
     x11t2 = xin(2*n_in + xb + 11)
     x12t2 = xin(2*n_in + xb + 12)
     x13t2 = xin(2*n_in + xb + 13)
     x14t2 = xin(2*n_in + xb + 14)
     x15t2 = xin(2*n_in + xb + 15)
     xsumt2 = x00t2 + x01t2 + x02t2 + x03t2 + x04t2 + x05t2 + x06t2 + x07t2 + x08t2 + x09t2 + x10t2 + x11t2 + x12t2 + x13t2 + x14t2 + x15t2
     x01t2 = x01t2 / 16; x02t2 = x02t2 / 256; x03t2 = x03t2 / 4096
     x05t2 = x05t2 / 16; x06t2 = x06t2 / 256; x07t2 = x07t2 / 4096
     x09t2 = x09t2 / 16; x10t2 = x10t2 / 256; x11t2 = x11t2 / 4096
     x13t2 = x13t2 / 16; x14t2 = x14t2 / 256; x15t2 = x15t2 / 4096
     w0a = packed((row0 + 0)*nw + wi); w0b = packed((row0 + 0)*nw + wi + 1)
     sw = scl(((row0 + 0)*ngrp + ig)/2); bw = bia(((row0 + 0)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w0a, 65535), 15), c_float) + x01t0*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w0a, 65535), 3840), c_float) + x03t0*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w0a, 16), 15), c_float) + x05t0*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w0b, 65535), 15), c_float) + x09t0*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w0b, 65535), 3840), c_float) + x11t0*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w0b, 16), 15), c_float) + x13t0*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t0 = acc0t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w0a, 65535), 15), c_float) + x01t1*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w0a, 65535), 3840), c_float) + x03t1*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w0a, 16), 15), c_float) + x05t1*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w0b, 65535), 15), c_float) + x09t1*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w0b, 65535), 3840), c_float) + x11t1*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w0b, 16), 15), c_float) + x13t1*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t1 = acc0t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w0a, 65535), 15), c_float) + x01t2*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w0a, 65535), 3840), c_float) + x03t2*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w0a, 16), 15), c_float) + x05t2*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w0b, 65535), 15), c_float) + x09t2*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w0b, 65535), 3840), c_float) + x11t2*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w0b, 16), 15), c_float) + x13t2*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t2 = acc0t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
     w1a = packed((row0 + 1)*nw + wi); w1b = packed((row0 + 1)*nw + wi + 1)
     sw = scl(((row0 + 1)*ngrp + ig)/2); bw = bia(((row0 + 1)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w1a, 65535), 15), c_float) + x01t0*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w1a, 65535), 3840), c_float) + x03t0*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w1a, 16), 15), c_float) + x05t0*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w1b, 65535), 15), c_float) + x09t0*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w1b, 65535), 3840), c_float) + x11t0*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w1b, 16), 15), c_float) + x13t0*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t0 = acc1t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w1a, 65535), 15), c_float) + x01t1*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w1a, 65535), 3840), c_float) + x03t1*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w1a, 16), 15), c_float) + x05t1*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w1b, 65535), 15), c_float) + x09t1*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w1b, 65535), 3840), c_float) + x11t1*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w1b, 16), 15), c_float) + x13t1*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t1 = acc1t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w1a, 65535), 15), c_float) + x01t2*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w1a, 65535), 3840), c_float) + x03t2*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w1a, 16), 15), c_float) + x05t2*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w1b, 65535), 15), c_float) + x09t2*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w1b, 65535), 3840), c_float) + x11t2*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w1b, 16), 15), c_float) + x13t2*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t2 = acc1t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
  end do
  acc0t0 = fg_simd_sum(acc0t0)
  acc1t0 = fg_simd_sum(acc1t0)
  acc0t1 = fg_simd_sum(acc0t1)
  acc1t1 = fg_simd_sum(acc1t1)
  acc0t2 = fg_simd_sum(acc0t2)
  acc1t2 = fg_simd_sum(acc1t2)
  if (lane == 0) then
    yout(0*dims(1)+row0+0) = acc0t0
    yout(0*dims(1)+row0+1) = acc1t0
    yout(1*dims(1)+row0+0) = acc0t1
    yout(1*dims(1)+row0+1) = acc1t1
    yout(2*dims(1)+row0+0) = acc0t2
    yout(2*dims(1)+row0+1) = acc1t2
  end if
end subroutine
subroutine k_shared4(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: n_in, nw, ngrp, lane, row0, kb, xb, ig, wi, sw, bw
  integer(c_int) :: w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b
  real(c_float) :: dot
  real(c_float) :: x00t0, x01t0, x02t0, x03t0, x04t0, x05t0, x06t0, x07t0, x08t0, x09t0, x10t0, x11t0, x12t0, x13t0, x14t0, x15t0
  real(c_float) :: xsumt0, acc0t0, acc1t0, acc2t0, acc3t0
  real(c_float) :: x00t1, x01t1, x02t1, x03t1, x04t1, x05t1, x06t1, x07t1, x08t1, x09t1, x10t1, x11t1, x12t1, x13t1, x14t1, x15t1
  real(c_float) :: xsumt1, acc0t1, acc1t1, acc2t1, acc3t1
  real(c_float) :: x00t2, x01t2, x02t2, x03t2, x04t2, x05t2, x06t2, x07t2, x08t2, x09t2, x10t2, x11t2, x12t2, x13t2, x14t2, x15t2
  real(c_float) :: xsumt2, acc0t2, acc1t2, acc2t2, acc3t2
  real(c_float) :: x00t3, x01t3, x02t3, x03t3, x04t3, x05t3, x06t3, x07t3, x08t3, x09t3, x10t3, x11t3, x12t3, x13t3, x14t3, x15t3
  real(c_float) :: xsumt3, acc0t3, acc1t3, acc2t3, acc3t3
  n_in = dims(0); nw = n_in / 8; ngrp = n_in / 64
  lane = fg_lane()
  row0 = fg_tgid_x()*8 + fg_sgid()*2
  acc0t0 = 0; acc1t0 = 0; acc2t0 = 0; acc3t0 = 0
  acc0t1 = 0; acc1t1 = 0; acc2t1 = 0; acc3t1 = 0
  acc0t2 = 0; acc1t2 = 0; acc2t2 = 0; acc3t2 = 0
  acc0t3 = 0; acc1t3 = 0; acc2t3 = 0; acc3t3 = 0
  do kb = 0, n_in - 1, 512
     xb = kb + lane*16
     ig = xb / 64
     wi = xb / 8
     x00t0 = xin(0*n_in + xb + 0)
     x01t0 = xin(0*n_in + xb + 1)
     x02t0 = xin(0*n_in + xb + 2)
     x03t0 = xin(0*n_in + xb + 3)
     x04t0 = xin(0*n_in + xb + 4)
     x05t0 = xin(0*n_in + xb + 5)
     x06t0 = xin(0*n_in + xb + 6)
     x07t0 = xin(0*n_in + xb + 7)
     x08t0 = xin(0*n_in + xb + 8)
     x09t0 = xin(0*n_in + xb + 9)
     x10t0 = xin(0*n_in + xb + 10)
     x11t0 = xin(0*n_in + xb + 11)
     x12t0 = xin(0*n_in + xb + 12)
     x13t0 = xin(0*n_in + xb + 13)
     x14t0 = xin(0*n_in + xb + 14)
     x15t0 = xin(0*n_in + xb + 15)
     xsumt0 = x00t0 + x01t0 + x02t0 + x03t0 + x04t0 + x05t0 + x06t0 + x07t0 + x08t0 + x09t0 + x10t0 + x11t0 + x12t0 + x13t0 + x14t0 + x15t0
     x01t0 = x01t0 / 16; x02t0 = x02t0 / 256; x03t0 = x03t0 / 4096
     x05t0 = x05t0 / 16; x06t0 = x06t0 / 256; x07t0 = x07t0 / 4096
     x09t0 = x09t0 / 16; x10t0 = x10t0 / 256; x11t0 = x11t0 / 4096
     x13t0 = x13t0 / 16; x14t0 = x14t0 / 256; x15t0 = x15t0 / 4096
     x00t1 = xin(1*n_in + xb + 0)
     x01t1 = xin(1*n_in + xb + 1)
     x02t1 = xin(1*n_in + xb + 2)
     x03t1 = xin(1*n_in + xb + 3)
     x04t1 = xin(1*n_in + xb + 4)
     x05t1 = xin(1*n_in + xb + 5)
     x06t1 = xin(1*n_in + xb + 6)
     x07t1 = xin(1*n_in + xb + 7)
     x08t1 = xin(1*n_in + xb + 8)
     x09t1 = xin(1*n_in + xb + 9)
     x10t1 = xin(1*n_in + xb + 10)
     x11t1 = xin(1*n_in + xb + 11)
     x12t1 = xin(1*n_in + xb + 12)
     x13t1 = xin(1*n_in + xb + 13)
     x14t1 = xin(1*n_in + xb + 14)
     x15t1 = xin(1*n_in + xb + 15)
     xsumt1 = x00t1 + x01t1 + x02t1 + x03t1 + x04t1 + x05t1 + x06t1 + x07t1 + x08t1 + x09t1 + x10t1 + x11t1 + x12t1 + x13t1 + x14t1 + x15t1
     x01t1 = x01t1 / 16; x02t1 = x02t1 / 256; x03t1 = x03t1 / 4096
     x05t1 = x05t1 / 16; x06t1 = x06t1 / 256; x07t1 = x07t1 / 4096
     x09t1 = x09t1 / 16; x10t1 = x10t1 / 256; x11t1 = x11t1 / 4096
     x13t1 = x13t1 / 16; x14t1 = x14t1 / 256; x15t1 = x15t1 / 4096
     x00t2 = xin(2*n_in + xb + 0)
     x01t2 = xin(2*n_in + xb + 1)
     x02t2 = xin(2*n_in + xb + 2)
     x03t2 = xin(2*n_in + xb + 3)
     x04t2 = xin(2*n_in + xb + 4)
     x05t2 = xin(2*n_in + xb + 5)
     x06t2 = xin(2*n_in + xb + 6)
     x07t2 = xin(2*n_in + xb + 7)
     x08t2 = xin(2*n_in + xb + 8)
     x09t2 = xin(2*n_in + xb + 9)
     x10t2 = xin(2*n_in + xb + 10)
     x11t2 = xin(2*n_in + xb + 11)
     x12t2 = xin(2*n_in + xb + 12)
     x13t2 = xin(2*n_in + xb + 13)
     x14t2 = xin(2*n_in + xb + 14)
     x15t2 = xin(2*n_in + xb + 15)
     xsumt2 = x00t2 + x01t2 + x02t2 + x03t2 + x04t2 + x05t2 + x06t2 + x07t2 + x08t2 + x09t2 + x10t2 + x11t2 + x12t2 + x13t2 + x14t2 + x15t2
     x01t2 = x01t2 / 16; x02t2 = x02t2 / 256; x03t2 = x03t2 / 4096
     x05t2 = x05t2 / 16; x06t2 = x06t2 / 256; x07t2 = x07t2 / 4096
     x09t2 = x09t2 / 16; x10t2 = x10t2 / 256; x11t2 = x11t2 / 4096
     x13t2 = x13t2 / 16; x14t2 = x14t2 / 256; x15t2 = x15t2 / 4096
     x00t3 = xin(3*n_in + xb + 0)
     x01t3 = xin(3*n_in + xb + 1)
     x02t3 = xin(3*n_in + xb + 2)
     x03t3 = xin(3*n_in + xb + 3)
     x04t3 = xin(3*n_in + xb + 4)
     x05t3 = xin(3*n_in + xb + 5)
     x06t3 = xin(3*n_in + xb + 6)
     x07t3 = xin(3*n_in + xb + 7)
     x08t3 = xin(3*n_in + xb + 8)
     x09t3 = xin(3*n_in + xb + 9)
     x10t3 = xin(3*n_in + xb + 10)
     x11t3 = xin(3*n_in + xb + 11)
     x12t3 = xin(3*n_in + xb + 12)
     x13t3 = xin(3*n_in + xb + 13)
     x14t3 = xin(3*n_in + xb + 14)
     x15t3 = xin(3*n_in + xb + 15)
     xsumt3 = x00t3 + x01t3 + x02t3 + x03t3 + x04t3 + x05t3 + x06t3 + x07t3 + x08t3 + x09t3 + x10t3 + x11t3 + x12t3 + x13t3 + x14t3 + x15t3
     x01t3 = x01t3 / 16; x02t3 = x02t3 / 256; x03t3 = x03t3 / 4096
     x05t3 = x05t3 / 16; x06t3 = x06t3 / 256; x07t3 = x07t3 / 4096
     x09t3 = x09t3 / 16; x10t3 = x10t3 / 256; x11t3 = x11t3 / 4096
     x13t3 = x13t3 / 16; x14t3 = x14t3 / 256; x15t3 = x15t3 / 4096
     w0a = packed((row0 + 0)*nw + wi); w0b = packed((row0 + 0)*nw + wi + 1)
     sw = scl(((row0 + 0)*ngrp + ig)/2); bw = bia(((row0 + 0)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w0a, 65535), 15), c_float) + x01t0*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w0a, 65535), 3840), c_float) + x03t0*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w0a, 16), 15), c_float) + x05t0*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w0b, 65535), 15), c_float) + x09t0*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w0b, 65535), 3840), c_float) + x11t0*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w0b, 16), 15), c_float) + x13t0*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t0 = acc0t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w0a, 65535), 15), c_float) + x01t1*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w0a, 65535), 3840), c_float) + x03t1*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w0a, 16), 15), c_float) + x05t1*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w0b, 65535), 15), c_float) + x09t1*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w0b, 65535), 3840), c_float) + x11t1*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w0b, 16), 15), c_float) + x13t1*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t1 = acc0t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w0a, 65535), 15), c_float) + x01t2*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w0a, 65535), 3840), c_float) + x03t2*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w0a, 16), 15), c_float) + x05t2*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w0b, 65535), 15), c_float) + x09t2*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w0b, 65535), 3840), c_float) + x11t2*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w0b, 16), 15), c_float) + x13t2*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t2 = acc0t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
     dot = x00t3*real(iand(iand(w0a, 65535), 15), c_float) + x01t3*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t3*real(iand(iand(w0a, 65535), 3840), c_float) + x03t3*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t3*real(iand(shiftr(w0a, 16), 15), c_float) + x05t3*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t3*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t3*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t3*real(iand(iand(w0b, 65535), 15), c_float) + x09t3*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t3*real(iand(iand(w0b, 65535), 3840), c_float) + x11t3*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t3*real(iand(shiftr(w0b, 16), 15), c_float) + x13t3*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t3*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t3*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t3 = acc0t3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt3
     w1a = packed((row0 + 1)*nw + wi); w1b = packed((row0 + 1)*nw + wi + 1)
     sw = scl(((row0 + 1)*ngrp + ig)/2); bw = bia(((row0 + 1)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w1a, 65535), 15), c_float) + x01t0*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w1a, 65535), 3840), c_float) + x03t0*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w1a, 16), 15), c_float) + x05t0*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w1b, 65535), 15), c_float) + x09t0*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w1b, 65535), 3840), c_float) + x11t0*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w1b, 16), 15), c_float) + x13t0*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t0 = acc1t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w1a, 65535), 15), c_float) + x01t1*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w1a, 65535), 3840), c_float) + x03t1*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w1a, 16), 15), c_float) + x05t1*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w1b, 65535), 15), c_float) + x09t1*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w1b, 65535), 3840), c_float) + x11t1*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w1b, 16), 15), c_float) + x13t1*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t1 = acc1t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w1a, 65535), 15), c_float) + x01t2*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w1a, 65535), 3840), c_float) + x03t2*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w1a, 16), 15), c_float) + x05t2*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w1b, 65535), 15), c_float) + x09t2*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w1b, 65535), 3840), c_float) + x11t2*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w1b, 16), 15), c_float) + x13t2*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t2 = acc1t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
     dot = x00t3*real(iand(iand(w1a, 65535), 15), c_float) + x01t3*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t3*real(iand(iand(w1a, 65535), 3840), c_float) + x03t3*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t3*real(iand(shiftr(w1a, 16), 15), c_float) + x05t3*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t3*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t3*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t3*real(iand(iand(w1b, 65535), 15), c_float) + x09t3*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t3*real(iand(iand(w1b, 65535), 3840), c_float) + x11t3*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t3*real(iand(shiftr(w1b, 16), 15), c_float) + x13t3*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t3*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t3*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t3 = acc1t3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt3
  end do
  acc0t0 = fg_simd_sum(acc0t0)
  acc1t0 = fg_simd_sum(acc1t0)
  acc0t1 = fg_simd_sum(acc0t1)
  acc1t1 = fg_simd_sum(acc1t1)
  acc0t2 = fg_simd_sum(acc0t2)
  acc1t2 = fg_simd_sum(acc1t2)
  acc0t3 = fg_simd_sum(acc0t3)
  acc1t3 = fg_simd_sum(acc1t3)
  if (lane == 0) then
    yout(0*dims(1)+row0+0) = acc0t0
    yout(0*dims(1)+row0+1) = acc1t0
    yout(1*dims(1)+row0+0) = acc0t1
    yout(1*dims(1)+row0+1) = acc1t1
    yout(2*dims(1)+row0+0) = acc0t2
    yout(2*dims(1)+row0+1) = acc1t2
    yout(3*dims(1)+row0+0) = acc0t3
    yout(3*dims(1)+row0+1) = acc1t3
  end if
end subroutine
subroutine k_shared5(gid, packed, scl, bia, xin, yout, dims) bind(C)
  use iso_c_binding
  implicit none
  include 'fgpu.inc'
  integer(c_int), value :: gid
  integer(c_int) :: packed(0:*), scl(0:*), bia(0:*), dims(0:*)
  real(c_float) :: xin(0:*), yout(0:*)
  integer(c_int) :: n_in, nw, ngrp, lane, row0, kb, xb, ig, wi, sw, bw
  integer(c_int) :: w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b
  real(c_float) :: dot
  real(c_float) :: x00t0, x01t0, x02t0, x03t0, x04t0, x05t0, x06t0, x07t0, x08t0, x09t0, x10t0, x11t0, x12t0, x13t0, x14t0, x15t0
  real(c_float) :: xsumt0, acc0t0, acc1t0, acc2t0, acc3t0
  real(c_float) :: x00t1, x01t1, x02t1, x03t1, x04t1, x05t1, x06t1, x07t1, x08t1, x09t1, x10t1, x11t1, x12t1, x13t1, x14t1, x15t1
  real(c_float) :: xsumt1, acc0t1, acc1t1, acc2t1, acc3t1
  real(c_float) :: x00t2, x01t2, x02t2, x03t2, x04t2, x05t2, x06t2, x07t2, x08t2, x09t2, x10t2, x11t2, x12t2, x13t2, x14t2, x15t2
  real(c_float) :: xsumt2, acc0t2, acc1t2, acc2t2, acc3t2
  real(c_float) :: x00t3, x01t3, x02t3, x03t3, x04t3, x05t3, x06t3, x07t3, x08t3, x09t3, x10t3, x11t3, x12t3, x13t3, x14t3, x15t3
  real(c_float) :: xsumt3, acc0t3, acc1t3, acc2t3, acc3t3
  real(c_float) :: x00t4, x01t4, x02t4, x03t4, x04t4, x05t4, x06t4, x07t4, x08t4, x09t4, x10t4, x11t4, x12t4, x13t4, x14t4, x15t4
  real(c_float) :: xsumt4, acc0t4, acc1t4, acc2t4, acc3t4
  n_in = dims(0); nw = n_in / 8; ngrp = n_in / 64
  lane = fg_lane()
  row0 = fg_tgid_x()*8 + fg_sgid()*2
  acc0t0 = 0; acc1t0 = 0; acc2t0 = 0; acc3t0 = 0
  acc0t1 = 0; acc1t1 = 0; acc2t1 = 0; acc3t1 = 0
  acc0t2 = 0; acc1t2 = 0; acc2t2 = 0; acc3t2 = 0
  acc0t3 = 0; acc1t3 = 0; acc2t3 = 0; acc3t3 = 0
  acc0t4 = 0; acc1t4 = 0; acc2t4 = 0; acc3t4 = 0
  do kb = 0, n_in - 1, 512
     xb = kb + lane*16
     ig = xb / 64
     wi = xb / 8
     x00t0 = xin(0*n_in + xb + 0)
     x01t0 = xin(0*n_in + xb + 1)
     x02t0 = xin(0*n_in + xb + 2)
     x03t0 = xin(0*n_in + xb + 3)
     x04t0 = xin(0*n_in + xb + 4)
     x05t0 = xin(0*n_in + xb + 5)
     x06t0 = xin(0*n_in + xb + 6)
     x07t0 = xin(0*n_in + xb + 7)
     x08t0 = xin(0*n_in + xb + 8)
     x09t0 = xin(0*n_in + xb + 9)
     x10t0 = xin(0*n_in + xb + 10)
     x11t0 = xin(0*n_in + xb + 11)
     x12t0 = xin(0*n_in + xb + 12)
     x13t0 = xin(0*n_in + xb + 13)
     x14t0 = xin(0*n_in + xb + 14)
     x15t0 = xin(0*n_in + xb + 15)
     xsumt0 = x00t0 + x01t0 + x02t0 + x03t0 + x04t0 + x05t0 + x06t0 + x07t0 + x08t0 + x09t0 + x10t0 + x11t0 + x12t0 + x13t0 + x14t0 + x15t0
     x01t0 = x01t0 / 16; x02t0 = x02t0 / 256; x03t0 = x03t0 / 4096
     x05t0 = x05t0 / 16; x06t0 = x06t0 / 256; x07t0 = x07t0 / 4096
     x09t0 = x09t0 / 16; x10t0 = x10t0 / 256; x11t0 = x11t0 / 4096
     x13t0 = x13t0 / 16; x14t0 = x14t0 / 256; x15t0 = x15t0 / 4096
     x00t1 = xin(1*n_in + xb + 0)
     x01t1 = xin(1*n_in + xb + 1)
     x02t1 = xin(1*n_in + xb + 2)
     x03t1 = xin(1*n_in + xb + 3)
     x04t1 = xin(1*n_in + xb + 4)
     x05t1 = xin(1*n_in + xb + 5)
     x06t1 = xin(1*n_in + xb + 6)
     x07t1 = xin(1*n_in + xb + 7)
     x08t1 = xin(1*n_in + xb + 8)
     x09t1 = xin(1*n_in + xb + 9)
     x10t1 = xin(1*n_in + xb + 10)
     x11t1 = xin(1*n_in + xb + 11)
     x12t1 = xin(1*n_in + xb + 12)
     x13t1 = xin(1*n_in + xb + 13)
     x14t1 = xin(1*n_in + xb + 14)
     x15t1 = xin(1*n_in + xb + 15)
     xsumt1 = x00t1 + x01t1 + x02t1 + x03t1 + x04t1 + x05t1 + x06t1 + x07t1 + x08t1 + x09t1 + x10t1 + x11t1 + x12t1 + x13t1 + x14t1 + x15t1
     x01t1 = x01t1 / 16; x02t1 = x02t1 / 256; x03t1 = x03t1 / 4096
     x05t1 = x05t1 / 16; x06t1 = x06t1 / 256; x07t1 = x07t1 / 4096
     x09t1 = x09t1 / 16; x10t1 = x10t1 / 256; x11t1 = x11t1 / 4096
     x13t1 = x13t1 / 16; x14t1 = x14t1 / 256; x15t1 = x15t1 / 4096
     x00t2 = xin(2*n_in + xb + 0)
     x01t2 = xin(2*n_in + xb + 1)
     x02t2 = xin(2*n_in + xb + 2)
     x03t2 = xin(2*n_in + xb + 3)
     x04t2 = xin(2*n_in + xb + 4)
     x05t2 = xin(2*n_in + xb + 5)
     x06t2 = xin(2*n_in + xb + 6)
     x07t2 = xin(2*n_in + xb + 7)
     x08t2 = xin(2*n_in + xb + 8)
     x09t2 = xin(2*n_in + xb + 9)
     x10t2 = xin(2*n_in + xb + 10)
     x11t2 = xin(2*n_in + xb + 11)
     x12t2 = xin(2*n_in + xb + 12)
     x13t2 = xin(2*n_in + xb + 13)
     x14t2 = xin(2*n_in + xb + 14)
     x15t2 = xin(2*n_in + xb + 15)
     xsumt2 = x00t2 + x01t2 + x02t2 + x03t2 + x04t2 + x05t2 + x06t2 + x07t2 + x08t2 + x09t2 + x10t2 + x11t2 + x12t2 + x13t2 + x14t2 + x15t2
     x01t2 = x01t2 / 16; x02t2 = x02t2 / 256; x03t2 = x03t2 / 4096
     x05t2 = x05t2 / 16; x06t2 = x06t2 / 256; x07t2 = x07t2 / 4096
     x09t2 = x09t2 / 16; x10t2 = x10t2 / 256; x11t2 = x11t2 / 4096
     x13t2 = x13t2 / 16; x14t2 = x14t2 / 256; x15t2 = x15t2 / 4096
     x00t3 = xin(3*n_in + xb + 0)
     x01t3 = xin(3*n_in + xb + 1)
     x02t3 = xin(3*n_in + xb + 2)
     x03t3 = xin(3*n_in + xb + 3)
     x04t3 = xin(3*n_in + xb + 4)
     x05t3 = xin(3*n_in + xb + 5)
     x06t3 = xin(3*n_in + xb + 6)
     x07t3 = xin(3*n_in + xb + 7)
     x08t3 = xin(3*n_in + xb + 8)
     x09t3 = xin(3*n_in + xb + 9)
     x10t3 = xin(3*n_in + xb + 10)
     x11t3 = xin(3*n_in + xb + 11)
     x12t3 = xin(3*n_in + xb + 12)
     x13t3 = xin(3*n_in + xb + 13)
     x14t3 = xin(3*n_in + xb + 14)
     x15t3 = xin(3*n_in + xb + 15)
     xsumt3 = x00t3 + x01t3 + x02t3 + x03t3 + x04t3 + x05t3 + x06t3 + x07t3 + x08t3 + x09t3 + x10t3 + x11t3 + x12t3 + x13t3 + x14t3 + x15t3
     x01t3 = x01t3 / 16; x02t3 = x02t3 / 256; x03t3 = x03t3 / 4096
     x05t3 = x05t3 / 16; x06t3 = x06t3 / 256; x07t3 = x07t3 / 4096
     x09t3 = x09t3 / 16; x10t3 = x10t3 / 256; x11t3 = x11t3 / 4096
     x13t3 = x13t3 / 16; x14t3 = x14t3 / 256; x15t3 = x15t3 / 4096
     x00t4 = xin(4*n_in + xb + 0)
     x01t4 = xin(4*n_in + xb + 1)
     x02t4 = xin(4*n_in + xb + 2)
     x03t4 = xin(4*n_in + xb + 3)
     x04t4 = xin(4*n_in + xb + 4)
     x05t4 = xin(4*n_in + xb + 5)
     x06t4 = xin(4*n_in + xb + 6)
     x07t4 = xin(4*n_in + xb + 7)
     x08t4 = xin(4*n_in + xb + 8)
     x09t4 = xin(4*n_in + xb + 9)
     x10t4 = xin(4*n_in + xb + 10)
     x11t4 = xin(4*n_in + xb + 11)
     x12t4 = xin(4*n_in + xb + 12)
     x13t4 = xin(4*n_in + xb + 13)
     x14t4 = xin(4*n_in + xb + 14)
     x15t4 = xin(4*n_in + xb + 15)
     xsumt4 = x00t4 + x01t4 + x02t4 + x03t4 + x04t4 + x05t4 + x06t4 + x07t4 + x08t4 + x09t4 + x10t4 + x11t4 + x12t4 + x13t4 + x14t4 + x15t4
     x01t4 = x01t4 / 16; x02t4 = x02t4 / 256; x03t4 = x03t4 / 4096
     x05t4 = x05t4 / 16; x06t4 = x06t4 / 256; x07t4 = x07t4 / 4096
     x09t4 = x09t4 / 16; x10t4 = x10t4 / 256; x11t4 = x11t4 / 4096
     x13t4 = x13t4 / 16; x14t4 = x14t4 / 256; x15t4 = x15t4 / 4096
     w0a = packed((row0 + 0)*nw + wi); w0b = packed((row0 + 0)*nw + wi + 1)
     sw = scl(((row0 + 0)*ngrp + ig)/2); bw = bia(((row0 + 0)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w0a, 65535), 15), c_float) + x01t0*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w0a, 65535), 3840), c_float) + x03t0*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w0a, 16), 15), c_float) + x05t0*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w0b, 65535), 15), c_float) + x09t0*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w0b, 65535), 3840), c_float) + x11t0*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w0b, 16), 15), c_float) + x13t0*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t0 = acc0t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w0a, 65535), 15), c_float) + x01t1*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w0a, 65535), 3840), c_float) + x03t1*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w0a, 16), 15), c_float) + x05t1*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w0b, 65535), 15), c_float) + x09t1*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w0b, 65535), 3840), c_float) + x11t1*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w0b, 16), 15), c_float) + x13t1*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t1 = acc0t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w0a, 65535), 15), c_float) + x01t2*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w0a, 65535), 3840), c_float) + x03t2*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w0a, 16), 15), c_float) + x05t2*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w0b, 65535), 15), c_float) + x09t2*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w0b, 65535), 3840), c_float) + x11t2*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w0b, 16), 15), c_float) + x13t2*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t2 = acc0t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
     dot = x00t3*real(iand(iand(w0a, 65535), 15), c_float) + x01t3*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t3*real(iand(iand(w0a, 65535), 3840), c_float) + x03t3*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t3*real(iand(shiftr(w0a, 16), 15), c_float) + x05t3*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t3*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t3*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t3*real(iand(iand(w0b, 65535), 15), c_float) + x09t3*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t3*real(iand(iand(w0b, 65535), 3840), c_float) + x11t3*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t3*real(iand(shiftr(w0b, 16), 15), c_float) + x13t3*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t3*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t3*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t3 = acc0t3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt3
     dot = x00t4*real(iand(iand(w0a, 65535), 15), c_float) + x01t4*real(iand(iand(w0a, 65535), 240), c_float) &
           + x02t4*real(iand(iand(w0a, 65535), 3840), c_float) + x03t4*real(iand(iand(w0a, 65535), 61440), c_float) &
         + x04t4*real(iand(shiftr(w0a, 16), 15), c_float) + x05t4*real(iand(shiftr(w0a, 16), 240), c_float) &
           + x06t4*real(iand(shiftr(w0a, 16), 3840), c_float) + x07t4*real(iand(shiftr(w0a, 16), 61440), c_float) &
         + x08t4*real(iand(iand(w0b, 65535), 15), c_float) + x09t4*real(iand(iand(w0b, 65535), 240), c_float) &
           + x10t4*real(iand(iand(w0b, 65535), 3840), c_float) + x11t4*real(iand(iand(w0b, 65535), 61440), c_float) &
         + x12t4*real(iand(shiftr(w0b, 16), 15), c_float) + x13t4*real(iand(shiftr(w0b, 16), 240), c_float) &
           + x14t4*real(iand(shiftr(w0b, 16), 3840), c_float) + x15t4*real(iand(shiftr(w0b, 16), 61440), c_float)
     acc0t4 = acc0t4 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt4
     w1a = packed((row0 + 1)*nw + wi); w1b = packed((row0 + 1)*nw + wi + 1)
     sw = scl(((row0 + 1)*ngrp + ig)/2); bw = bia(((row0 + 1)*ngrp + ig)/2)
     if (mod(ig, 2) == 0) then
        sw = shiftl(sw, 16); bw = shiftl(bw, 16)
     else
        sw = iand(sw, -65536); bw = iand(bw, -65536)
     end if
     dot = x00t0*real(iand(iand(w1a, 65535), 15), c_float) + x01t0*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t0*real(iand(iand(w1a, 65535), 3840), c_float) + x03t0*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t0*real(iand(shiftr(w1a, 16), 15), c_float) + x05t0*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t0*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t0*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t0*real(iand(iand(w1b, 65535), 15), c_float) + x09t0*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t0*real(iand(iand(w1b, 65535), 3840), c_float) + x11t0*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t0*real(iand(shiftr(w1b, 16), 15), c_float) + x13t0*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t0*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t0*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t0 = acc1t0 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt0
     dot = x00t1*real(iand(iand(w1a, 65535), 15), c_float) + x01t1*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t1*real(iand(iand(w1a, 65535), 3840), c_float) + x03t1*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t1*real(iand(shiftr(w1a, 16), 15), c_float) + x05t1*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t1*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t1*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t1*real(iand(iand(w1b, 65535), 15), c_float) + x09t1*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t1*real(iand(iand(w1b, 65535), 3840), c_float) + x11t1*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t1*real(iand(shiftr(w1b, 16), 15), c_float) + x13t1*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t1*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t1*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t1 = acc1t1 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt1
     dot = x00t2*real(iand(iand(w1a, 65535), 15), c_float) + x01t2*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t2*real(iand(iand(w1a, 65535), 3840), c_float) + x03t2*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t2*real(iand(shiftr(w1a, 16), 15), c_float) + x05t2*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t2*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t2*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t2*real(iand(iand(w1b, 65535), 15), c_float) + x09t2*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t2*real(iand(iand(w1b, 65535), 3840), c_float) + x11t2*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t2*real(iand(shiftr(w1b, 16), 15), c_float) + x13t2*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t2*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t2*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t2 = acc1t2 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt2
     dot = x00t3*real(iand(iand(w1a, 65535), 15), c_float) + x01t3*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t3*real(iand(iand(w1a, 65535), 3840), c_float) + x03t3*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t3*real(iand(shiftr(w1a, 16), 15), c_float) + x05t3*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t3*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t3*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t3*real(iand(iand(w1b, 65535), 15), c_float) + x09t3*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t3*real(iand(iand(w1b, 65535), 3840), c_float) + x11t3*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t3*real(iand(shiftr(w1b, 16), 15), c_float) + x13t3*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t3*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t3*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t3 = acc1t3 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt3
     dot = x00t4*real(iand(iand(w1a, 65535), 15), c_float) + x01t4*real(iand(iand(w1a, 65535), 240), c_float) &
           + x02t4*real(iand(iand(w1a, 65535), 3840), c_float) + x03t4*real(iand(iand(w1a, 65535), 61440), c_float) &
         + x04t4*real(iand(shiftr(w1a, 16), 15), c_float) + x05t4*real(iand(shiftr(w1a, 16), 240), c_float) &
           + x06t4*real(iand(shiftr(w1a, 16), 3840), c_float) + x07t4*real(iand(shiftr(w1a, 16), 61440), c_float) &
         + x08t4*real(iand(iand(w1b, 65535), 15), c_float) + x09t4*real(iand(iand(w1b, 65535), 240), c_float) &
           + x10t4*real(iand(iand(w1b, 65535), 3840), c_float) + x11t4*real(iand(iand(w1b, 65535), 61440), c_float) &
         + x12t4*real(iand(shiftr(w1b, 16), 15), c_float) + x13t4*real(iand(shiftr(w1b, 16), 240), c_float) &
           + x14t4*real(iand(shiftr(w1b, 16), 3840), c_float) + x15t4*real(iand(shiftr(w1b, 16), 61440), c_float)
     acc1t4 = acc1t4 + transfer(sw, 1.0_c_float)*dot + transfer(bw, 1.0_c_float)*xsumt4
  end do
  acc0t0 = fg_simd_sum(acc0t0)
  acc1t0 = fg_simd_sum(acc1t0)
  acc0t1 = fg_simd_sum(acc0t1)
  acc1t1 = fg_simd_sum(acc1t1)
  acc0t2 = fg_simd_sum(acc0t2)
  acc1t2 = fg_simd_sum(acc1t2)
  acc0t3 = fg_simd_sum(acc0t3)
  acc1t3 = fg_simd_sum(acc1t3)
  acc0t4 = fg_simd_sum(acc0t4)
  acc1t4 = fg_simd_sum(acc1t4)
  if (lane == 0) then
    yout(0*dims(1)+row0+0) = acc0t0
    yout(0*dims(1)+row0+1) = acc1t0
    yout(1*dims(1)+row0+0) = acc0t1
    yout(1*dims(1)+row0+1) = acc1t1
    yout(2*dims(1)+row0+0) = acc0t2
    yout(2*dims(1)+row0+1) = acc1t2
    yout(3*dims(1)+row0+0) = acc0t3
    yout(3*dims(1)+row0+1) = acc1t3
    yout(4*dims(1)+row0+0) = acc0t4
    yout(4*dims(1)+row0+1) = acc1t4
  end if
end subroutine
