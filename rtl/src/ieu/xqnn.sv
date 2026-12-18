///////////////////////////////////////////
// xqnn.sv
//
// Purpose: Execute-stage unit for the Xqnn custom instructions (custom-0, funct3 = 3'b111), RV64 only.
//   funct7 = 0  xqmac8    rd, rs1, rs2 : rd = (int32)rd + sum_{i=0..7} int8(rs1[8i+7:8i]) * int8(rs2[8i+7:8i])
//   funct7 = 1  xqrequant rd, rs1, rs2 : rd = saturate_int8(((int32)rs1 * q_fixed + 2^(n-1)) >>> n + zp), n = 31 - shift
//     rs2 = {15'b0, relu[48], zp[47:40], shift[39:32], q_fixed[31:0]}; relu raises the lower clamp from -128 to zp.
// Semantics match Project/src/spike_ext/xqnn.cc and Project/src/kernels/xqmac.h bit for bit.
// Supported xqrequant range: n = 31 - shift in [1, 62] (shift in [-31, 30]); outside it the result is unspecified.
// Everything is combinational; the 32-bit accumulator result is sign-extended to 64 bits.
///////////////////////////////////////////

module xqnn (
  input  logic [63:0] SrcA,       // rs1: 8 packed INT8 (xqmac8) or int32 accumulator (xqrequant)
  input  logic [63:0] SrcB,       // rs2: 8 packed INT8 (xqmac8) or requantization parameters (xqrequant)
  input  logic [63:0] SrcC,       // old value of rd: the accumulator for xqmac8
  input  logic        RequantE,   // funct7[0]: 0 = xqmac8, 1 = xqrequant
  output logic [63:0] Result
);

  // xqmac8: eight signed 8x8 products summed with the 32-bit accumulator (wraps modulo 2^32)
  logic signed [15:0] Prod [8];
  logic signed [31:0] Dot, MacSum;
  logic        [63:0] MacResult;

  for (genvar i = 0; i < 8; i++) begin : lane
    assign Prod[i] = $signed(SrcA[8*i +: 8]) * $signed(SrcB[8*i +: 8]);
  end
  assign Dot       = 32'(Prod[0]) + 32'(Prod[1]) + 32'(Prod[2]) + 32'(Prod[3]) +
                     32'(Prod[4]) + 32'(Prod[5]) + 32'(Prod[6]) + 32'(Prod[7]);
  assign MacSum    = $signed(SrcC[31:0]) + Dot;
  assign MacResult = {{32{MacSum[31]}}, MacSum};

  // xqrequant: 32x32 -> 64-bit product, round-half-up shift, add zero point, saturate
  logic signed [31:0] Acc, QFixed;
  logic signed [7:0]  Shift, Zp;
  logic               Relu;
  logic signed [8:0]  TotalShift;       // n = 31 - shift, wide enough for any int8 shift
  logic        [5:0]  N;
  logic signed [63:0] Scaled, Rounding, Shifted, Biased, Lo, Clamped;
  logic        [63:0] RequantResult;

  assign Acc        = SrcA[31:0];
  assign QFixed     = SrcB[31:0];
  assign Shift      = SrcB[39:32];
  assign Zp         = SrcB[47:40];
  assign Relu       = SrcB[48];
  assign TotalShift = 9'sd31 - 9'(Shift);
  assign N          = TotalShift[5:0];
  assign Scaled     = Acc * QFixed;
  assign Rounding   = 64'sd1 <<< (N - 6'd1);
  assign Shifted    = (Scaled + Rounding) >>> N;
  assign Biased     = Shifted + 64'(Zp);
  assign Lo         = Relu ? 64'(Zp) : -64'sd128;
  assign Clamped    = (Biased < Lo) ? Lo : (Biased > 64'sd127) ? 64'sd127 : Biased;
  assign RequantResult = {{56{Clamped[7]}}, Clamped[7:0]};

  assign Result = RequantE ? RequantResult : MacResult;
endmodule
