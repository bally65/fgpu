import Metal
// qmm_ab.swift — 隔離量一個 4-bit 矩陣乘核心的 GPU 時間（gpuEndTime − gpuStartTime），同一份隨機權重與輸入，可以和 MLX 的核心交替比
// 編譯：swiftc -O tools/qmm_ab.swift -o tools/qmm_ab
// 用法：BM=字數 BK=輸入維度 BN=輸出維度 tools/qmm_ab 種類:metallib:核心名 ...（每個參數一個核心，跑兩輪）
//   種類：oursh／ours = 本 repo 的 k_qmm3h／k_qmm3（x 是 half／float）；glu = k_qmm_gluh；
//         mlxb = MLX 的 bf16 版（模型實際用的型別）；mlx16、mlx32 = MLX 的 half／float 版；m+三個字母（F/H）= x/W/y 型別
//   MLX 的核心：先把 tools/mlx_qmm_ref.metal 編成 build/mlx_qmm_ref.metallib（指令見該檔），裡面有 mlx_b64（bf16）與 mlx_h64（half）
//   例：BM=1024 BK=4096 BN=4096 tools/qmm_ab oursh:qwen3/qwen_kernels.metallib:k_qmm3h mlxb:build/mlx_qmm_ref.metallib:mlx_b64
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let env = ProcessInfo.processInfo.environment
let M = Int(env["BM"] ?? "512")!, K = Int(env["BK"] ?? "2048")!, N = Int(env["BN"] ?? "6144")!
func buf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: n, options: [])! }
var g: UInt64 = 12345
func rnd() -> UInt32 { g = g &* 6364136223846793005 &+ 1442695040888963407; return UInt32(truncatingIfNeeded: g >> 33) }
let bp = buf(4*N*K/8); let p = bp.contents().bindMemory(to: UInt32.self, capacity: N*K/8); for i in 0..<(N*K/8) { p[i] = rnd() }
let sv: Float = 0.015625, bv: Float = -0.0625
let ng = N*K/64
let bs32 = buf(4*ng), bb32 = buf(4*ng), bs16 = buf(2*ng), bb16 = buf(2*ng), bsP = buf(2*ng), bbP = buf(2*ng)
do { let a = bs32.contents().bindMemory(to: Float.self, capacity: ng), b = bb32.contents().bindMemory(to: Float.self, capacity: ng)
     let c = bs16.contents().bindMemory(to: Float16.self, capacity: ng), d = bb16.contents().bindMemory(to: Float16.self, capacity: ng)
     let e = bsP.contents().bindMemory(to: UInt16.self, capacity: ng), f = bbP.contents().bindMemory(to: UInt16.self, capacity: ng)
     for i in 0..<ng { a[i] = sv; b[i] = bv; c[i] = Float16(sv); d[i] = Float16(bv); e[i] = UInt16(sv.bitPattern >> 16); f[i] = UInt16(bv.bitPattern >> 16) } }
let bx32 = buf(4*M*K), bx16 = buf(2*M*K)
do { let a = bx32.contents().bindMemory(to: Float.self, capacity: M*K), b = bx16.contents().bindMemory(to: Float16.self, capacity: M*K)
     for i in 0..<(M*K) { let v = Float(Int(rnd() % 2001) - 1000) / 1000; a[i] = v; b[i] = Float16(v) } }
let bxb = buf(2*M*K)
do { let a = bx32.contents().bindMemory(to: Float.self, capacity: M*K), b = bxb.contents().bindMemory(to: UInt16.self, capacity: M*K)
     for i in 0..<(M*K) { b[i] = UInt16(a[i].bitPattern >> 16) } }   // bf16（截斷；值都是 k/1000，量時間用）
let by32 = buf(4*M*N), by16 = buf(2*M*N), bd = buf(16), dummy = buf(256)
let dd = bd.contents().bindMemory(to: Int32.self, capacity: 4); dd[0] = Int32(K); dd[1] = Int32(N); dd[2] = Int32(M)
var ref: [Float] = []
let runs = Array(CommandLine.arguments.dropFirst())
for round in 0..<2 {
 for spec in runs {
  let s = spec.split(separator: ":").map(String.init); let kind = s[0], libp = s[1], kn = s[2]
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libp))
  let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: kn)!)
  memset(by32.contents(), 0, 4*M*N); memset(by16.contents(), 0, 2*M*N)
  var best = 1e9
  for _ in 0..<7 {
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso)
    var Kc = Int32(K), Nc = Int32(N), Mc = Int32(M), zero: Int32 = 0
    if kind == "glu" {     // k_qmm_gluh：gate、up 都用同一份權重（量時間用），x half、輸出 half（M×N）
      for (i, b) in [bp, bsP, bbP, bp, bsP, bbP, bx16, by16].enumerated() { e.setBuffer(b, offset: 0, index: i) }
      var gd: [Int32] = [Int32(K), Int32(N), Int32(M)]; e.setBuffer(dev.makeBuffer(bytes: &gd, length: 12)!, offset: 0, index: 8)
      let gtn = s.count > 3 ? Int(s[3])! : 64, gtm = s.count > 4 ? Int(s[4])! : 64   // glu:庫:核心:輸出區塊:字區塊
      e.dispatchThreadgroups(MTLSize(width: N/gtn, height: (M+gtm-1)/gtm, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if kind == "mlxb" {   // MLX bf16（模型實際用的型別）：x、scales、biases、y 都是 bf16
      var Kc2 = Int32(K), Nc2 = Int32(N), Mc2 = Int32(M), z2: Int32 = 0
      for (i, b) in [bp, bsP, bbP, bxb, by16].enumerated() { e.setBuffer(b, offset: 0, index: i) }
      e.setBytes(&Kc2, length: 4, index: 5); e.setBytes(&Nc2, length: 4, index: 6); e.setBytes(&Mc2, length: 4, index: 7); e.setBytes(&z2, length: 4, index: 8)
      for i in 9...15 { e.setBuffer(dummy, offset: 0, index: i) }
      e.setBytes(&z2, length: 4, index: 11)
      e.dispatchThreadgroups(MTLSize(width: N/64, height: (M+63)/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if kind == "ours" || kind == "oursh" {
      for (i, b) in [bp, bsP, bbP, kind == "oursh" ? bx16 : bx32, by32, bd].enumerated() { e.setBuffer(b, offset: 0, index: i) }
      e.dispatchThreadgroups(MTLSize(width: N/64, height: (M+63)/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if kind.hasPrefix("m") && kind.count == 4 {   // m + x/W/y 型別（F/H）
      let c = Array(kind)
      let xb = c[1] == "H" ? bx16 : bx32, sb = c[2] == "H" ? bs16 : bs32, bb2 = c[2] == "H" ? bb16 : bb32, yb = c[3] == "H" ? by16 : by32
      for (i, b) in [bp, sb, bb2, xb, yb].enumerated() { e.setBuffer(b, offset: 0, index: i) }
      e.setBytes(&Kc, length: 4, index: 5); e.setBytes(&Nc, length: 4, index: 6); e.setBytes(&Mc, length: 4, index: 7)
      e.dispatchThreadgroups(MTLSize(width: N/64, height: (M+63)/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
      let is16 = kind == "mlx16"; let tile = kind == "mlx32s" ? 32 : 64
      for (i, b) in [bp, is16 ? bs16 : bs32, is16 ? bb16 : bb32, is16 ? bx16 : bx32, is16 ? by16 : by32].enumerated() { e.setBuffer(b, offset: 0, index: i) }
      e.setBytes(&Kc, length: 4, index: 5); e.setBytes(&Nc, length: 4, index: 6); e.setBytes(&Mc, length: 4, index: 7); e.setBytes(&zero, length: 4, index: 8)
      for i in 9...15 { e.setBuffer(dummy, offset: 0, index: i) }
      e.setBytes(&zero, length: 4, index: 11)
      e.dispatchThreadgroups(MTLSize(width: N/tile, height: (M+tile-1)/tile, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("執行失敗", err); exit(1) }
    best = min(best, cb.gpuEndTime - cb.gpuStartTime)
  }
  var cur = [Float](repeating: 0, count: M*N)
  if kind == "mlx16" || (kind.count == 4 && kind.hasPrefix("m") && Array(kind)[3] == "H") { let y = by16.contents().bindMemory(to: Float16.self, capacity: M*N); for i in 0..<(M*N) { cur[i] = Float(y[i]) } }
  else if kind == "mlxb" { let y = by16.contents().bindMemory(to: UInt16.self, capacity: M*N); for i in 0..<(M*N) { cur[i] = Float(bitPattern: UInt32(y[i]) << 16) } }   // bf16 輸出
  else { let y = by32.contents().bindMemory(to: Float.self, capacity: M*N); for i in 0..<(M*N) { cur[i] = y[i] } }
  if ref.isEmpty { ref = cur }
  var md: Float = 0, mx: Float = 0; for i in 0..<cur.count { md = max(md, abs(cur[i]-ref[i])); mx = max(mx, abs(ref[i])) }
  if round == 1 { print(spec.padding(toLength: 34, withPad: " ", startingAt: 0), String(format: "%.3f ms %6.2f TFLOPS  與第一個最大差 %.2e（值域 %.1f）", best*1e3, 2.0*Double(M*N*K)/best/1e12, md, mx)) }
 }
}
