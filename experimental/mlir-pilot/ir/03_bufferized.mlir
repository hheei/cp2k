module {
  func.func @vdw_kernel_b2_full(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<4x20xf64>, %arg5: memref<4x20xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_6 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_7 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_6, %arg13 = %cst_6) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %50 = vector.transfer_read %arg0[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %51 = vector.transfer_read %arg1[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %52 = vector.transfer_read %arg2[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %53 = vector.transfer_read %arg3[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %54 = arith.mulf %0, %50 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %1, %51 fastmath<contract> : vector<8xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<8xf64>
      %57 = arith.mulf %2, %52 fastmath<contract> : vector<8xf64>
      %58 = arith.mulf %3, %53 fastmath<contract> : vector<8xf64>
      %59 = arith.addf %57, %58 fastmath<contract> : vector<8xf64>
      %60 = arith.addf %56, %59 fastmath<contract> : vector<8xf64>
      %61 = vector.transfer_read %arg4[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %62 = vector.extract %61[0] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.extract %61[1] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.extract %61[2] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.extract %61[3] : vector<1xf64> from vector<4x1xf64>
      %69 = vector.insert_strided_slice %68, %67 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %62, %69 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %64, %70 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %66, %71 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %68, %72 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %62, %73 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %64, %74 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %66, %75 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %68, %76 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %62, %77 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %64, %78 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %66, %79 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %68, %80 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %62, %81 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %64, %82 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %66, %83 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %68, %84 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %62, %85 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %64, %86 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %66, %87 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %68, %88 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %62, %89 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %64, %90 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %66, %91 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %68, %92 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %62, %93 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %64, %94 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.insert_strided_slice %66, %95 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %97 = vector.insert_strided_slice %68, %96 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %98 = vector.shuffle %97, %97 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %99 = vector.extract_strided_slice %98 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %98 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %98 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %98 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %98 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %98 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %98 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %98 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %98 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %98 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %98 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %98 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %98 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %98 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %98 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %98 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %98 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %98 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %98 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %98 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %98 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %98 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %98 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %98 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %98 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %98 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %98 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %98 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %98 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract_strided_slice %98 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %158 = vector.insert %157, %156 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %159 = vector.extract_strided_slice %98 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %160 = vector.insert %159, %158 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %161 = vector.extract_strided_slice %98 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %162 = vector.insert %161, %160 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %163 = vector.extract %60[0] : f64 from vector<8xf64>
      %164 = vector.insert %163, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %60[1] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %60[2] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %60[3] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %60[4] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.extract %60[5] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.extract %60[6] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.extract %60[7] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %163, %178 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %165, %179 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %167, %180 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %169, %181 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %171, %182 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %173, %183 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %175, %184 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %177, %185 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %163, %186 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %165, %187 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %167, %188 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %169, %189 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %171, %190 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %173, %191 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %175, %192 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %177, %193 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %163, %194 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %165, %195 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %167, %196 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %169, %197 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %171, %198 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %173, %199 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %201 = vector.insert %175, %200 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %202 = vector.insert %177, %201 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %203 = arith.mulf %162, %202 : vector<4x8x1xf64>
      %204 = vector.extract %203[0, 0, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %206 = vector.extract %203[0, 1, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 1] : f64 into vector<4x8xf64>
      %208 = vector.extract %203[0, 2, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 2] : f64 into vector<4x8xf64>
      %210 = vector.extract %203[0, 3, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 3] : f64 into vector<4x8xf64>
      %212 = vector.extract %203[0, 4, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 4] : f64 into vector<4x8xf64>
      %214 = vector.extract %203[0, 5, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [0, 5] : f64 into vector<4x8xf64>
      %216 = vector.extract %203[0, 6, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [0, 6] : f64 into vector<4x8xf64>
      %218 = vector.extract %203[0, 7, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [0, 7] : f64 into vector<4x8xf64>
      %220 = vector.extract %203[1, 0, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 0] : f64 into vector<4x8xf64>
      %222 = vector.extract %203[1, 1, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 1] : f64 into vector<4x8xf64>
      %224 = vector.extract %203[1, 2, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 2] : f64 into vector<4x8xf64>
      %226 = vector.extract %203[1, 3, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 3] : f64 into vector<4x8xf64>
      %228 = vector.extract %203[1, 4, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 4] : f64 into vector<4x8xf64>
      %230 = vector.extract %203[1, 5, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [1, 5] : f64 into vector<4x8xf64>
      %232 = vector.extract %203[1, 6, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [1, 6] : f64 into vector<4x8xf64>
      %234 = vector.extract %203[1, 7, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [1, 7] : f64 into vector<4x8xf64>
      %236 = vector.extract %203[2, 0, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 0] : f64 into vector<4x8xf64>
      %238 = vector.extract %203[2, 1, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 1] : f64 into vector<4x8xf64>
      %240 = vector.extract %203[2, 2, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 2] : f64 into vector<4x8xf64>
      %242 = vector.extract %203[2, 3, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 3] : f64 into vector<4x8xf64>
      %244 = vector.extract %203[2, 4, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 4] : f64 into vector<4x8xf64>
      %246 = vector.extract %203[2, 5, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [2, 5] : f64 into vector<4x8xf64>
      %248 = vector.extract %203[2, 6, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [2, 6] : f64 into vector<4x8xf64>
      %250 = vector.extract %203[2, 7, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [2, 7] : f64 into vector<4x8xf64>
      %252 = vector.extract %203[3, 0, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 0] : f64 into vector<4x8xf64>
      %254 = vector.extract %203[3, 1, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 1] : f64 into vector<4x8xf64>
      %256 = vector.extract %203[3, 2, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 2] : f64 into vector<4x8xf64>
      %258 = vector.extract %203[3, 3, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 3] : f64 into vector<4x8xf64>
      %260 = vector.extract %203[3, 4, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 4] : f64 into vector<4x8xf64>
      %262 = vector.extract %203[3, 5, 0] : f64 from vector<4x8x1xf64>
      %263 = vector.insert %262, %261 [3, 5] : f64 into vector<4x8xf64>
      %264 = vector.extract %203[3, 6, 0] : f64 from vector<4x8x1xf64>
      %265 = vector.insert %264, %263 [3, 6] : f64 into vector<4x8xf64>
      %266 = vector.extract %203[3, 7, 0] : f64 from vector<4x8x1xf64>
      %267 = vector.insert %266, %265 [3, 7] : f64 into vector<4x8xf64>
      %268 = arith.addf %arg12, %267 : vector<4x8xf64>
      %269 = vector.transfer_read %arg0[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %270 = vector.transfer_read %arg1[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %271 = vector.transfer_read %arg2[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %272 = vector.transfer_read %arg3[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %273 = arith.mulf %0, %269 fastmath<contract> : vector<8xf64>
      %274 = arith.mulf %1, %270 fastmath<contract> : vector<8xf64>
      %275 = arith.addf %273, %274 fastmath<contract> : vector<8xf64>
      %276 = arith.mulf %2, %271 fastmath<contract> : vector<8xf64>
      %277 = arith.mulf %3, %272 fastmath<contract> : vector<8xf64>
      %278 = arith.addf %276, %277 fastmath<contract> : vector<8xf64>
      %279 = arith.addf %275, %278 fastmath<contract> : vector<8xf64>
      %280 = vector.extract %279[0] : f64 from vector<8xf64>
      %281 = vector.insert %280, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %282 = vector.extract %279[1] : f64 from vector<8xf64>
      %283 = vector.insert %282, %281 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %284 = vector.extract %279[2] : f64 from vector<8xf64>
      %285 = vector.insert %284, %283 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %286 = vector.extract %279[3] : f64 from vector<8xf64>
      %287 = vector.insert %286, %285 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %288 = vector.extract %279[4] : f64 from vector<8xf64>
      %289 = vector.insert %288, %287 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %290 = vector.extract %279[5] : f64 from vector<8xf64>
      %291 = vector.insert %290, %289 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.extract %279[6] : f64 from vector<8xf64>
      %293 = vector.insert %292, %291 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.extract %279[7] : f64 from vector<8xf64>
      %295 = vector.insert %294, %293 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %280, %295 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %282, %296 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %284, %297 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %286, %298 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %288, %299 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %290, %300 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %292, %301 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %294, %302 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %280, %303 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %282, %304 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %284, %305 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %286, %306 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %288, %307 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %290, %308 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %292, %309 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %294, %310 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %280, %311 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %282, %312 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %284, %313 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %286, %314 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %288, %315 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %317 = vector.insert %290, %316 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %318 = vector.insert %292, %317 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %319 = vector.insert %294, %318 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %320 = arith.mulf %162, %319 : vector<4x8x1xf64>
      %321 = vector.extract %320[0, 0, 0] : f64 from vector<4x8x1xf64>
      %322 = vector.insert %321, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %323 = vector.extract %320[0, 1, 0] : f64 from vector<4x8x1xf64>
      %324 = vector.insert %323, %322 [0, 1] : f64 into vector<4x8xf64>
      %325 = vector.extract %320[0, 2, 0] : f64 from vector<4x8x1xf64>
      %326 = vector.insert %325, %324 [0, 2] : f64 into vector<4x8xf64>
      %327 = vector.extract %320[0, 3, 0] : f64 from vector<4x8x1xf64>
      %328 = vector.insert %327, %326 [0, 3] : f64 into vector<4x8xf64>
      %329 = vector.extract %320[0, 4, 0] : f64 from vector<4x8x1xf64>
      %330 = vector.insert %329, %328 [0, 4] : f64 into vector<4x8xf64>
      %331 = vector.extract %320[0, 5, 0] : f64 from vector<4x8x1xf64>
      %332 = vector.insert %331, %330 [0, 5] : f64 into vector<4x8xf64>
      %333 = vector.extract %320[0, 6, 0] : f64 from vector<4x8x1xf64>
      %334 = vector.insert %333, %332 [0, 6] : f64 into vector<4x8xf64>
      %335 = vector.extract %320[0, 7, 0] : f64 from vector<4x8x1xf64>
      %336 = vector.insert %335, %334 [0, 7] : f64 into vector<4x8xf64>
      %337 = vector.extract %320[1, 0, 0] : f64 from vector<4x8x1xf64>
      %338 = vector.insert %337, %336 [1, 0] : f64 into vector<4x8xf64>
      %339 = vector.extract %320[1, 1, 0] : f64 from vector<4x8x1xf64>
      %340 = vector.insert %339, %338 [1, 1] : f64 into vector<4x8xf64>
      %341 = vector.extract %320[1, 2, 0] : f64 from vector<4x8x1xf64>
      %342 = vector.insert %341, %340 [1, 2] : f64 into vector<4x8xf64>
      %343 = vector.extract %320[1, 3, 0] : f64 from vector<4x8x1xf64>
      %344 = vector.insert %343, %342 [1, 3] : f64 into vector<4x8xf64>
      %345 = vector.extract %320[1, 4, 0] : f64 from vector<4x8x1xf64>
      %346 = vector.insert %345, %344 [1, 4] : f64 into vector<4x8xf64>
      %347 = vector.extract %320[1, 5, 0] : f64 from vector<4x8x1xf64>
      %348 = vector.insert %347, %346 [1, 5] : f64 into vector<4x8xf64>
      %349 = vector.extract %320[1, 6, 0] : f64 from vector<4x8x1xf64>
      %350 = vector.insert %349, %348 [1, 6] : f64 into vector<4x8xf64>
      %351 = vector.extract %320[1, 7, 0] : f64 from vector<4x8x1xf64>
      %352 = vector.insert %351, %350 [1, 7] : f64 into vector<4x8xf64>
      %353 = vector.extract %320[2, 0, 0] : f64 from vector<4x8x1xf64>
      %354 = vector.insert %353, %352 [2, 0] : f64 into vector<4x8xf64>
      %355 = vector.extract %320[2, 1, 0] : f64 from vector<4x8x1xf64>
      %356 = vector.insert %355, %354 [2, 1] : f64 into vector<4x8xf64>
      %357 = vector.extract %320[2, 2, 0] : f64 from vector<4x8x1xf64>
      %358 = vector.insert %357, %356 [2, 2] : f64 into vector<4x8xf64>
      %359 = vector.extract %320[2, 3, 0] : f64 from vector<4x8x1xf64>
      %360 = vector.insert %359, %358 [2, 3] : f64 into vector<4x8xf64>
      %361 = vector.extract %320[2, 4, 0] : f64 from vector<4x8x1xf64>
      %362 = vector.insert %361, %360 [2, 4] : f64 into vector<4x8xf64>
      %363 = vector.extract %320[2, 5, 0] : f64 from vector<4x8x1xf64>
      %364 = vector.insert %363, %362 [2, 5] : f64 into vector<4x8xf64>
      %365 = vector.extract %320[2, 6, 0] : f64 from vector<4x8x1xf64>
      %366 = vector.insert %365, %364 [2, 6] : f64 into vector<4x8xf64>
      %367 = vector.extract %320[2, 7, 0] : f64 from vector<4x8x1xf64>
      %368 = vector.insert %367, %366 [2, 7] : f64 into vector<4x8xf64>
      %369 = vector.extract %320[3, 0, 0] : f64 from vector<4x8x1xf64>
      %370 = vector.insert %369, %368 [3, 0] : f64 into vector<4x8xf64>
      %371 = vector.extract %320[3, 1, 0] : f64 from vector<4x8x1xf64>
      %372 = vector.insert %371, %370 [3, 1] : f64 into vector<4x8xf64>
      %373 = vector.extract %320[3, 2, 0] : f64 from vector<4x8x1xf64>
      %374 = vector.insert %373, %372 [3, 2] : f64 into vector<4x8xf64>
      %375 = vector.extract %320[3, 3, 0] : f64 from vector<4x8x1xf64>
      %376 = vector.insert %375, %374 [3, 3] : f64 into vector<4x8xf64>
      %377 = vector.extract %320[3, 4, 0] : f64 from vector<4x8x1xf64>
      %378 = vector.insert %377, %376 [3, 4] : f64 into vector<4x8xf64>
      %379 = vector.extract %320[3, 5, 0] : f64 from vector<4x8x1xf64>
      %380 = vector.insert %379, %378 [3, 5] : f64 into vector<4x8xf64>
      %381 = vector.extract %320[3, 6, 0] : f64 from vector<4x8x1xf64>
      %382 = vector.insert %381, %380 [3, 6] : f64 into vector<4x8xf64>
      %383 = vector.extract %320[3, 7, 0] : f64 from vector<4x8x1xf64>
      %384 = vector.insert %383, %382 [3, 7] : f64 into vector<4x8xf64>
      %385 = arith.addf %arg13, %384 : vector<4x8xf64>
      scf.yield %268, %385 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.splat %arg10 : vector<4x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<4x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %8 = arith.mulf %4#1, %7 : vector<4x8xf64>
    %9 = vector.extract %8[0] : vector<8xf64> from vector<4x8xf64>
    %10 = arith.addf %9, %cst_5 : vector<8xf64>
    %11 = vector.extract %8[1] : vector<8xf64> from vector<4x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %8[2] : vector<8xf64> from vector<4x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.extract %8[3] : vector<8xf64> from vector<4x8xf64>
    %16 = arith.addf %15, %14 : vector<8xf64>
    %17 = vector.reduction <add>, %16, %cst_7 : vector<8xf64> into f64
    %18 = arith.mulf %5, %4#0 : vector<4x8xf64>
    vector.transfer_write %18, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
    %19 = vector.transfer_read %arg4[%c0, %c8], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %20 = arith.mulf %4#0, %19 : vector<4x8xf64>
    %21 = vector.extract %20[0] : vector<8xf64> from vector<4x8xf64>
    %22 = arith.addf %21, %cst_5 : vector<8xf64>
    %23 = vector.extract %20[1] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %20[2] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %20[3] : vector<8xf64> from vector<4x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.reduction <add>, %28, %17 : vector<8xf64> into f64
    %30 = vector.splat %arg6 : vector<4xf64>
    %31 = vector.splat %arg7 : vector<4xf64>
    %32 = vector.splat %arg8 : vector<4xf64>
    %33 = vector.splat %arg9 : vector<4xf64>
    %34 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4) -> (vector<4x4xf64>) {
      %50 = vector.transfer_read %arg0[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %51 = vector.transfer_read %arg1[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %52 = vector.transfer_read %arg2[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %53 = vector.transfer_read %arg3[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %54 = arith.mulf %30, %50 fastmath<contract> : vector<4xf64>
      %55 = arith.mulf %31, %51 fastmath<contract> : vector<4xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<4xf64>
      %57 = arith.mulf %32, %52 fastmath<contract> : vector<4xf64>
      %58 = arith.mulf %33, %53 fastmath<contract> : vector<4xf64>
      %59 = arith.addf %57, %58 fastmath<contract> : vector<4xf64>
      %60 = arith.addf %56, %59 fastmath<contract> : vector<4xf64>
      %61 = vector.transfer_read %arg4[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %62 = vector.extract %61[0] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.extract %61[1] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.extract %61[2] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.extract %61[3] : vector<1xf64> from vector<4x1xf64>
      %69 = vector.insert_strided_slice %68, %67 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %62, %69 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %64, %70 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %66, %71 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %68, %72 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %62, %73 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %64, %74 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %66, %75 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.insert_strided_slice %68, %76 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %78 = vector.insert_strided_slice %62, %77 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %79 = vector.insert_strided_slice %64, %78 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %80 = vector.insert_strided_slice %66, %79 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %81 = vector.insert_strided_slice %68, %80 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %82 = vector.shuffle %81, %81 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %83 = vector.extract_strided_slice %82 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %85 = vector.extract_strided_slice %82 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %87 = vector.extract_strided_slice %82 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %89 = vector.extract_strided_slice %82 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %91 = vector.extract_strided_slice %82 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %93 = vector.extract_strided_slice %82 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %95 = vector.extract_strided_slice %82 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %97 = vector.extract_strided_slice %82 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %99 = vector.extract_strided_slice %82 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %101 = vector.extract_strided_slice %82 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %103 = vector.extract_strided_slice %82 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %105 = vector.extract_strided_slice %82 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %107 = vector.extract_strided_slice %82 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %109 = vector.extract_strided_slice %82 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %111 = vector.extract_strided_slice %82 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %113 = vector.extract_strided_slice %82 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %115 = vector.extract %60[0] : f64 from vector<4xf64>
      %116 = vector.insert %115, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %117 = vector.extract %60[1] : f64 from vector<4xf64>
      %118 = vector.insert %117, %116 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %119 = vector.extract %60[2] : f64 from vector<4xf64>
      %120 = vector.insert %119, %118 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %121 = vector.extract %60[3] : f64 from vector<4xf64>
      %122 = vector.insert %121, %120 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %123 = vector.insert %115, %122 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.insert %117, %123 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %125 = vector.insert %119, %124 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %121, %125 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %115, %126 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %117, %127 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %119, %128 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %130 = vector.insert %121, %129 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %131 = vector.insert %115, %130 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %132 = vector.insert %117, %131 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %133 = vector.insert %119, %132 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %134 = vector.insert %121, %133 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %135 = arith.mulf %114, %134 : vector<4x4x1xf64>
      %136 = vector.extract %135[0, 0, 0] : f64 from vector<4x4x1xf64>
      %137 = vector.insert %136, %cst_4 [0, 0] : f64 into vector<4x4xf64>
      %138 = vector.extract %135[0, 1, 0] : f64 from vector<4x4x1xf64>
      %139 = vector.insert %138, %137 [0, 1] : f64 into vector<4x4xf64>
      %140 = vector.extract %135[0, 2, 0] : f64 from vector<4x4x1xf64>
      %141 = vector.insert %140, %139 [0, 2] : f64 into vector<4x4xf64>
      %142 = vector.extract %135[0, 3, 0] : f64 from vector<4x4x1xf64>
      %143 = vector.insert %142, %141 [0, 3] : f64 into vector<4x4xf64>
      %144 = vector.extract %135[1, 0, 0] : f64 from vector<4x4x1xf64>
      %145 = vector.insert %144, %143 [1, 0] : f64 into vector<4x4xf64>
      %146 = vector.extract %135[1, 1, 0] : f64 from vector<4x4x1xf64>
      %147 = vector.insert %146, %145 [1, 1] : f64 into vector<4x4xf64>
      %148 = vector.extract %135[1, 2, 0] : f64 from vector<4x4x1xf64>
      %149 = vector.insert %148, %147 [1, 2] : f64 into vector<4x4xf64>
      %150 = vector.extract %135[1, 3, 0] : f64 from vector<4x4x1xf64>
      %151 = vector.insert %150, %149 [1, 3] : f64 into vector<4x4xf64>
      %152 = vector.extract %135[2, 0, 0] : f64 from vector<4x4x1xf64>
      %153 = vector.insert %152, %151 [2, 0] : f64 into vector<4x4xf64>
      %154 = vector.extract %135[2, 1, 0] : f64 from vector<4x4x1xf64>
      %155 = vector.insert %154, %153 [2, 1] : f64 into vector<4x4xf64>
      %156 = vector.extract %135[2, 2, 0] : f64 from vector<4x4x1xf64>
      %157 = vector.insert %156, %155 [2, 2] : f64 into vector<4x4xf64>
      %158 = vector.extract %135[2, 3, 0] : f64 from vector<4x4x1xf64>
      %159 = vector.insert %158, %157 [2, 3] : f64 into vector<4x4xf64>
      %160 = vector.extract %135[3, 0, 0] : f64 from vector<4x4x1xf64>
      %161 = vector.insert %160, %159 [3, 0] : f64 into vector<4x4xf64>
      %162 = vector.extract %135[3, 1, 0] : f64 from vector<4x4x1xf64>
      %163 = vector.insert %162, %161 [3, 1] : f64 into vector<4x4xf64>
      %164 = vector.extract %135[3, 2, 0] : f64 from vector<4x4x1xf64>
      %165 = vector.insert %164, %163 [3, 2] : f64 into vector<4x4xf64>
      %166 = vector.extract %135[3, 3, 0] : f64 from vector<4x4x1xf64>
      %167 = vector.insert %166, %165 [3, 3] : f64 into vector<4x4xf64>
      %168 = arith.addf %arg12, %167 : vector<4x4xf64>
      scf.yield %168 : vector<4x4xf64>
    }
    %35 = vector.splat %arg10 : vector<4x4xf64>
    %36 = arith.mulf %35, %34 : vector<4x4xf64>
    vector.transfer_write %36, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, memref<4x20xf64>
    %37 = vector.transfer_read %arg4[%c0, %c16], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
    %38 = arith.mulf %34, %37 : vector<4x4xf64>
    %39 = vector.extract %38[0] : vector<4xf64> from vector<4x4xf64>
    %40 = arith.addf %39, %cst_3 : vector<4xf64>
    %41 = vector.extract %38[1] : vector<4xf64> from vector<4x4xf64>
    %42 = arith.addf %41, %40 : vector<4xf64>
    %43 = vector.extract %38[2] : vector<4xf64> from vector<4x4xf64>
    %44 = arith.addf %43, %42 : vector<4xf64>
    %45 = vector.extract %38[3] : vector<4xf64> from vector<4x4xf64>
    %46 = arith.addf %45, %44 : vector<4xf64>
    %47 = vector.reduction <add>, %46, %29 : vector<4xf64> into f64
    %48 = vector.splat %47 : vector<f64>
    vector.transfer_write %48, %alloca[] : vector<f64>, memref<f64>
    %49 = memref.load %alloca[] : memref<f64>
    return %49 : f64
  }
  func.func @vdw_kernel_b2_eo(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_6 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_7 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_6, %arg11 = %cst_6) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %45 = vector.transfer_read %arg0[%arg9, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %46 = vector.transfer_read %arg1[%arg9, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %47 = vector.transfer_read %arg2[%arg9, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %48 = vector.transfer_read %arg3[%arg9, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %49 = arith.mulf %0, %45 fastmath<contract> : vector<8xf64>
      %50 = arith.mulf %1, %46 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %2, %47 fastmath<contract> : vector<8xf64>
      %53 = arith.mulf %3, %48 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<8xf64>
      %55 = arith.addf %51, %54 fastmath<contract> : vector<8xf64>
      %56 = vector.transfer_read %arg4[%c0, %arg9], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %57 = vector.extract %56[0] : vector<1xf64> from vector<4x1xf64>
      %58 = vector.insert_strided_slice %57, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %59 = vector.extract %56[1] : vector<1xf64> from vector<4x1xf64>
      %60 = vector.insert_strided_slice %59, %58 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %61 = vector.extract %56[2] : vector<1xf64> from vector<4x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %63 = vector.extract %56[3] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %62 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.insert_strided_slice %57, %64 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.insert_strided_slice %59, %65 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %61, %66 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %63, %67 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %57, %68 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %59, %69 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %61, %70 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %63, %71 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %57, %72 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %59, %73 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %61, %74 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %63, %75 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %57, %76 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %59, %77 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %61, %78 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %63, %79 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %57, %80 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %59, %81 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %61, %82 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %63, %83 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %57, %84 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %59, %85 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %61, %86 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %63, %87 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %57, %88 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %59, %89 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %61, %90 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %63, %91 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.shuffle %92, %92 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %94 = vector.extract_strided_slice %93 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %95 = vector.insert %94, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %96 = vector.extract_strided_slice %93 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %98 = vector.extract_strided_slice %93 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %100 = vector.extract_strided_slice %93 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %102 = vector.extract_strided_slice %93 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %104 = vector.extract_strided_slice %93 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %106 = vector.extract_strided_slice %93 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %108 = vector.extract_strided_slice %93 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %110 = vector.extract_strided_slice %93 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %112 = vector.extract_strided_slice %93 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %114 = vector.extract_strided_slice %93 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %116 = vector.extract_strided_slice %93 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %118 = vector.extract_strided_slice %93 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %119 = vector.insert %118, %117 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %120 = vector.extract_strided_slice %93 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %121 = vector.insert %120, %119 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %122 = vector.extract_strided_slice %93 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %123 = vector.insert %122, %121 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %124 = vector.extract_strided_slice %93 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %125 = vector.insert %124, %123 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %126 = vector.extract_strided_slice %93 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %127 = vector.insert %126, %125 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %128 = vector.extract_strided_slice %93 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %129 = vector.insert %128, %127 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %130 = vector.extract_strided_slice %93 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %131 = vector.insert %130, %129 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %132 = vector.extract_strided_slice %93 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %133 = vector.insert %132, %131 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %134 = vector.extract_strided_slice %93 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %135 = vector.insert %134, %133 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %136 = vector.extract_strided_slice %93 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %137 = vector.insert %136, %135 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %138 = vector.extract_strided_slice %93 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %139 = vector.insert %138, %137 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %140 = vector.extract_strided_slice %93 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %141 = vector.insert %140, %139 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %142 = vector.extract_strided_slice %93 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %143 = vector.insert %142, %141 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %144 = vector.extract_strided_slice %93 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %145 = vector.insert %144, %143 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %146 = vector.extract_strided_slice %93 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %147 = vector.insert %146, %145 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %148 = vector.extract_strided_slice %93 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %149 = vector.insert %148, %147 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %150 = vector.extract_strided_slice %93 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %151 = vector.insert %150, %149 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %152 = vector.extract_strided_slice %93 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %153 = vector.insert %152, %151 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %154 = vector.extract_strided_slice %93 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %155 = vector.insert %154, %153 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %156 = vector.extract_strided_slice %93 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %157 = vector.insert %156, %155 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %158 = vector.extract %55[0] : f64 from vector<8xf64>
      %159 = vector.insert %158, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %160 = vector.extract %55[1] : f64 from vector<8xf64>
      %161 = vector.insert %160, %159 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %162 = vector.extract %55[2] : f64 from vector<8xf64>
      %163 = vector.insert %162, %161 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %164 = vector.extract %55[3] : f64 from vector<8xf64>
      %165 = vector.insert %164, %163 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %166 = vector.extract %55[4] : f64 from vector<8xf64>
      %167 = vector.insert %166, %165 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %168 = vector.extract %55[5] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %170 = vector.extract %55[6] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %172 = vector.extract %55[7] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.insert %158, %173 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.insert %160, %174 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %162, %175 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %164, %176 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %166, %177 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %168, %178 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %170, %179 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %172, %180 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %158, %181 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %160, %182 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %162, %183 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %164, %184 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %166, %185 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %168, %186 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %170, %187 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %172, %188 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %158, %189 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %160, %190 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %162, %191 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %164, %192 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %166, %193 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %168, %194 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %170, %195 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %172, %196 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %198 = arith.mulf %157, %197 : vector<4x8x1xf64>
      %199 = vector.extract %198[0, 0, 0] : f64 from vector<4x8x1xf64>
      %200 = vector.insert %199, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %201 = vector.extract %198[0, 1, 0] : f64 from vector<4x8x1xf64>
      %202 = vector.insert %201, %200 [0, 1] : f64 into vector<4x8xf64>
      %203 = vector.extract %198[0, 2, 0] : f64 from vector<4x8x1xf64>
      %204 = vector.insert %203, %202 [0, 2] : f64 into vector<4x8xf64>
      %205 = vector.extract %198[0, 3, 0] : f64 from vector<4x8x1xf64>
      %206 = vector.insert %205, %204 [0, 3] : f64 into vector<4x8xf64>
      %207 = vector.extract %198[0, 4, 0] : f64 from vector<4x8x1xf64>
      %208 = vector.insert %207, %206 [0, 4] : f64 into vector<4x8xf64>
      %209 = vector.extract %198[0, 5, 0] : f64 from vector<4x8x1xf64>
      %210 = vector.insert %209, %208 [0, 5] : f64 into vector<4x8xf64>
      %211 = vector.extract %198[0, 6, 0] : f64 from vector<4x8x1xf64>
      %212 = vector.insert %211, %210 [0, 6] : f64 into vector<4x8xf64>
      %213 = vector.extract %198[0, 7, 0] : f64 from vector<4x8x1xf64>
      %214 = vector.insert %213, %212 [0, 7] : f64 into vector<4x8xf64>
      %215 = vector.extract %198[1, 0, 0] : f64 from vector<4x8x1xf64>
      %216 = vector.insert %215, %214 [1, 0] : f64 into vector<4x8xf64>
      %217 = vector.extract %198[1, 1, 0] : f64 from vector<4x8x1xf64>
      %218 = vector.insert %217, %216 [1, 1] : f64 into vector<4x8xf64>
      %219 = vector.extract %198[1, 2, 0] : f64 from vector<4x8x1xf64>
      %220 = vector.insert %219, %218 [1, 2] : f64 into vector<4x8xf64>
      %221 = vector.extract %198[1, 3, 0] : f64 from vector<4x8x1xf64>
      %222 = vector.insert %221, %220 [1, 3] : f64 into vector<4x8xf64>
      %223 = vector.extract %198[1, 4, 0] : f64 from vector<4x8x1xf64>
      %224 = vector.insert %223, %222 [1, 4] : f64 into vector<4x8xf64>
      %225 = vector.extract %198[1, 5, 0] : f64 from vector<4x8x1xf64>
      %226 = vector.insert %225, %224 [1, 5] : f64 into vector<4x8xf64>
      %227 = vector.extract %198[1, 6, 0] : f64 from vector<4x8x1xf64>
      %228 = vector.insert %227, %226 [1, 6] : f64 into vector<4x8xf64>
      %229 = vector.extract %198[1, 7, 0] : f64 from vector<4x8x1xf64>
      %230 = vector.insert %229, %228 [1, 7] : f64 into vector<4x8xf64>
      %231 = vector.extract %198[2, 0, 0] : f64 from vector<4x8x1xf64>
      %232 = vector.insert %231, %230 [2, 0] : f64 into vector<4x8xf64>
      %233 = vector.extract %198[2, 1, 0] : f64 from vector<4x8x1xf64>
      %234 = vector.insert %233, %232 [2, 1] : f64 into vector<4x8xf64>
      %235 = vector.extract %198[2, 2, 0] : f64 from vector<4x8x1xf64>
      %236 = vector.insert %235, %234 [2, 2] : f64 into vector<4x8xf64>
      %237 = vector.extract %198[2, 3, 0] : f64 from vector<4x8x1xf64>
      %238 = vector.insert %237, %236 [2, 3] : f64 into vector<4x8xf64>
      %239 = vector.extract %198[2, 4, 0] : f64 from vector<4x8x1xf64>
      %240 = vector.insert %239, %238 [2, 4] : f64 into vector<4x8xf64>
      %241 = vector.extract %198[2, 5, 0] : f64 from vector<4x8x1xf64>
      %242 = vector.insert %241, %240 [2, 5] : f64 into vector<4x8xf64>
      %243 = vector.extract %198[2, 6, 0] : f64 from vector<4x8x1xf64>
      %244 = vector.insert %243, %242 [2, 6] : f64 into vector<4x8xf64>
      %245 = vector.extract %198[2, 7, 0] : f64 from vector<4x8x1xf64>
      %246 = vector.insert %245, %244 [2, 7] : f64 into vector<4x8xf64>
      %247 = vector.extract %198[3, 0, 0] : f64 from vector<4x8x1xf64>
      %248 = vector.insert %247, %246 [3, 0] : f64 into vector<4x8xf64>
      %249 = vector.extract %198[3, 1, 0] : f64 from vector<4x8x1xf64>
      %250 = vector.insert %249, %248 [3, 1] : f64 into vector<4x8xf64>
      %251 = vector.extract %198[3, 2, 0] : f64 from vector<4x8x1xf64>
      %252 = vector.insert %251, %250 [3, 2] : f64 into vector<4x8xf64>
      %253 = vector.extract %198[3, 3, 0] : f64 from vector<4x8x1xf64>
      %254 = vector.insert %253, %252 [3, 3] : f64 into vector<4x8xf64>
      %255 = vector.extract %198[3, 4, 0] : f64 from vector<4x8x1xf64>
      %256 = vector.insert %255, %254 [3, 4] : f64 into vector<4x8xf64>
      %257 = vector.extract %198[3, 5, 0] : f64 from vector<4x8x1xf64>
      %258 = vector.insert %257, %256 [3, 5] : f64 into vector<4x8xf64>
      %259 = vector.extract %198[3, 6, 0] : f64 from vector<4x8x1xf64>
      %260 = vector.insert %259, %258 [3, 6] : f64 into vector<4x8xf64>
      %261 = vector.extract %198[3, 7, 0] : f64 from vector<4x8x1xf64>
      %262 = vector.insert %261, %260 [3, 7] : f64 into vector<4x8xf64>
      %263 = arith.addf %arg10, %262 : vector<4x8xf64>
      %264 = vector.transfer_read %arg0[%arg9, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %265 = vector.transfer_read %arg1[%arg9, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %266 = vector.transfer_read %arg2[%arg9, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %267 = vector.transfer_read %arg3[%arg9, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %268 = arith.mulf %0, %264 fastmath<contract> : vector<8xf64>
      %269 = arith.mulf %1, %265 fastmath<contract> : vector<8xf64>
      %270 = arith.addf %268, %269 fastmath<contract> : vector<8xf64>
      %271 = arith.mulf %2, %266 fastmath<contract> : vector<8xf64>
      %272 = arith.mulf %3, %267 fastmath<contract> : vector<8xf64>
      %273 = arith.addf %271, %272 fastmath<contract> : vector<8xf64>
      %274 = arith.addf %270, %273 fastmath<contract> : vector<8xf64>
      %275 = vector.extract %274[0] : f64 from vector<8xf64>
      %276 = vector.insert %275, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %277 = vector.extract %274[1] : f64 from vector<8xf64>
      %278 = vector.insert %277, %276 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %279 = vector.extract %274[2] : f64 from vector<8xf64>
      %280 = vector.insert %279, %278 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %281 = vector.extract %274[3] : f64 from vector<8xf64>
      %282 = vector.insert %281, %280 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %283 = vector.extract %274[4] : f64 from vector<8xf64>
      %284 = vector.insert %283, %282 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %285 = vector.extract %274[5] : f64 from vector<8xf64>
      %286 = vector.insert %285, %284 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %287 = vector.extract %274[6] : f64 from vector<8xf64>
      %288 = vector.insert %287, %286 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %289 = vector.extract %274[7] : f64 from vector<8xf64>
      %290 = vector.insert %289, %288 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %291 = vector.insert %275, %290 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.insert %277, %291 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.insert %279, %292 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %281, %293 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %283, %294 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %285, %295 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %287, %296 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %289, %297 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %275, %298 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %277, %299 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %279, %300 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %281, %301 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %283, %302 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %285, %303 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %287, %304 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %289, %305 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %275, %306 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %277, %307 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %279, %308 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %281, %309 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %283, %310 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %285, %311 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %287, %312 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %289, %313 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %315 = arith.mulf %157, %314 : vector<4x8x1xf64>
      %316 = vector.extract %315[0, 0, 0] : f64 from vector<4x8x1xf64>
      %317 = vector.insert %316, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %318 = vector.extract %315[0, 1, 0] : f64 from vector<4x8x1xf64>
      %319 = vector.insert %318, %317 [0, 1] : f64 into vector<4x8xf64>
      %320 = vector.extract %315[0, 2, 0] : f64 from vector<4x8x1xf64>
      %321 = vector.insert %320, %319 [0, 2] : f64 into vector<4x8xf64>
      %322 = vector.extract %315[0, 3, 0] : f64 from vector<4x8x1xf64>
      %323 = vector.insert %322, %321 [0, 3] : f64 into vector<4x8xf64>
      %324 = vector.extract %315[0, 4, 0] : f64 from vector<4x8x1xf64>
      %325 = vector.insert %324, %323 [0, 4] : f64 into vector<4x8xf64>
      %326 = vector.extract %315[0, 5, 0] : f64 from vector<4x8x1xf64>
      %327 = vector.insert %326, %325 [0, 5] : f64 into vector<4x8xf64>
      %328 = vector.extract %315[0, 6, 0] : f64 from vector<4x8x1xf64>
      %329 = vector.insert %328, %327 [0, 6] : f64 into vector<4x8xf64>
      %330 = vector.extract %315[0, 7, 0] : f64 from vector<4x8x1xf64>
      %331 = vector.insert %330, %329 [0, 7] : f64 into vector<4x8xf64>
      %332 = vector.extract %315[1, 0, 0] : f64 from vector<4x8x1xf64>
      %333 = vector.insert %332, %331 [1, 0] : f64 into vector<4x8xf64>
      %334 = vector.extract %315[1, 1, 0] : f64 from vector<4x8x1xf64>
      %335 = vector.insert %334, %333 [1, 1] : f64 into vector<4x8xf64>
      %336 = vector.extract %315[1, 2, 0] : f64 from vector<4x8x1xf64>
      %337 = vector.insert %336, %335 [1, 2] : f64 into vector<4x8xf64>
      %338 = vector.extract %315[1, 3, 0] : f64 from vector<4x8x1xf64>
      %339 = vector.insert %338, %337 [1, 3] : f64 into vector<4x8xf64>
      %340 = vector.extract %315[1, 4, 0] : f64 from vector<4x8x1xf64>
      %341 = vector.insert %340, %339 [1, 4] : f64 into vector<4x8xf64>
      %342 = vector.extract %315[1, 5, 0] : f64 from vector<4x8x1xf64>
      %343 = vector.insert %342, %341 [1, 5] : f64 into vector<4x8xf64>
      %344 = vector.extract %315[1, 6, 0] : f64 from vector<4x8x1xf64>
      %345 = vector.insert %344, %343 [1, 6] : f64 into vector<4x8xf64>
      %346 = vector.extract %315[1, 7, 0] : f64 from vector<4x8x1xf64>
      %347 = vector.insert %346, %345 [1, 7] : f64 into vector<4x8xf64>
      %348 = vector.extract %315[2, 0, 0] : f64 from vector<4x8x1xf64>
      %349 = vector.insert %348, %347 [2, 0] : f64 into vector<4x8xf64>
      %350 = vector.extract %315[2, 1, 0] : f64 from vector<4x8x1xf64>
      %351 = vector.insert %350, %349 [2, 1] : f64 into vector<4x8xf64>
      %352 = vector.extract %315[2, 2, 0] : f64 from vector<4x8x1xf64>
      %353 = vector.insert %352, %351 [2, 2] : f64 into vector<4x8xf64>
      %354 = vector.extract %315[2, 3, 0] : f64 from vector<4x8x1xf64>
      %355 = vector.insert %354, %353 [2, 3] : f64 into vector<4x8xf64>
      %356 = vector.extract %315[2, 4, 0] : f64 from vector<4x8x1xf64>
      %357 = vector.insert %356, %355 [2, 4] : f64 into vector<4x8xf64>
      %358 = vector.extract %315[2, 5, 0] : f64 from vector<4x8x1xf64>
      %359 = vector.insert %358, %357 [2, 5] : f64 into vector<4x8xf64>
      %360 = vector.extract %315[2, 6, 0] : f64 from vector<4x8x1xf64>
      %361 = vector.insert %360, %359 [2, 6] : f64 into vector<4x8xf64>
      %362 = vector.extract %315[2, 7, 0] : f64 from vector<4x8x1xf64>
      %363 = vector.insert %362, %361 [2, 7] : f64 into vector<4x8xf64>
      %364 = vector.extract %315[3, 0, 0] : f64 from vector<4x8x1xf64>
      %365 = vector.insert %364, %363 [3, 0] : f64 into vector<4x8xf64>
      %366 = vector.extract %315[3, 1, 0] : f64 from vector<4x8x1xf64>
      %367 = vector.insert %366, %365 [3, 1] : f64 into vector<4x8xf64>
      %368 = vector.extract %315[3, 2, 0] : f64 from vector<4x8x1xf64>
      %369 = vector.insert %368, %367 [3, 2] : f64 into vector<4x8xf64>
      %370 = vector.extract %315[3, 3, 0] : f64 from vector<4x8x1xf64>
      %371 = vector.insert %370, %369 [3, 3] : f64 into vector<4x8xf64>
      %372 = vector.extract %315[3, 4, 0] : f64 from vector<4x8x1xf64>
      %373 = vector.insert %372, %371 [3, 4] : f64 into vector<4x8xf64>
      %374 = vector.extract %315[3, 5, 0] : f64 from vector<4x8x1xf64>
      %375 = vector.insert %374, %373 [3, 5] : f64 into vector<4x8xf64>
      %376 = vector.extract %315[3, 6, 0] : f64 from vector<4x8x1xf64>
      %377 = vector.insert %376, %375 [3, 6] : f64 into vector<4x8xf64>
      %378 = vector.extract %315[3, 7, 0] : f64 from vector<4x8x1xf64>
      %379 = vector.insert %378, %377 [3, 7] : f64 into vector<4x8xf64>
      %380 = arith.addf %arg11, %379 : vector<4x8xf64>
      scf.yield %263, %380 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %6 = arith.mulf %4#1, %5 : vector<4x8xf64>
    %7 = vector.extract %6[0] : vector<8xf64> from vector<4x8xf64>
    %8 = arith.addf %7, %cst_5 : vector<8xf64>
    %9 = vector.extract %6[1] : vector<8xf64> from vector<4x8xf64>
    %10 = arith.addf %9, %8 : vector<8xf64>
    %11 = vector.extract %6[2] : vector<8xf64> from vector<4x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %6[3] : vector<8xf64> from vector<4x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.reduction <add>, %14, %cst_7 : vector<8xf64> into f64
    %16 = vector.transfer_read %arg4[%c0, %c8], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %17 = arith.mulf %4#0, %16 : vector<4x8xf64>
    %18 = vector.extract %17[0] : vector<8xf64> from vector<4x8xf64>
    %19 = arith.addf %18, %cst_5 : vector<8xf64>
    %20 = vector.extract %17[1] : vector<8xf64> from vector<4x8xf64>
    %21 = arith.addf %20, %19 : vector<8xf64>
    %22 = vector.extract %17[2] : vector<8xf64> from vector<4x8xf64>
    %23 = arith.addf %22, %21 : vector<8xf64>
    %24 = vector.extract %17[3] : vector<8xf64> from vector<4x8xf64>
    %25 = arith.addf %24, %23 : vector<8xf64>
    %26 = vector.reduction <add>, %25, %15 : vector<8xf64> into f64
    %27 = vector.splat %arg5 : vector<4xf64>
    %28 = vector.splat %arg6 : vector<4xf64>
    %29 = vector.splat %arg7 : vector<4xf64>
    %30 = vector.splat %arg8 : vector<4xf64>
    %31 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4) -> (vector<4x4xf64>) {
      %45 = vector.transfer_read %arg0[%arg9, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %46 = vector.transfer_read %arg1[%arg9, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %47 = vector.transfer_read %arg2[%arg9, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %48 = vector.transfer_read %arg3[%arg9, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %49 = arith.mulf %27, %45 fastmath<contract> : vector<4xf64>
      %50 = arith.mulf %28, %46 fastmath<contract> : vector<4xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<4xf64>
      %52 = arith.mulf %29, %47 fastmath<contract> : vector<4xf64>
      %53 = arith.mulf %30, %48 fastmath<contract> : vector<4xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<4xf64>
      %55 = arith.addf %51, %54 fastmath<contract> : vector<4xf64>
      %56 = vector.transfer_read %arg4[%c0, %arg9], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %57 = vector.extract %56[0] : vector<1xf64> from vector<4x1xf64>
      %58 = vector.insert_strided_slice %57, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.extract %56[1] : vector<1xf64> from vector<4x1xf64>
      %60 = vector.insert_strided_slice %59, %58 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.extract %56[2] : vector<1xf64> from vector<4x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.extract %56[3] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %62 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %57, %64 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %59, %65 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %61, %66 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %63, %67 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %57, %68 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %59, %69 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %61, %70 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %63, %71 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %57, %72 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %59, %73 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %61, %74 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %63, %75 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.shuffle %76, %76 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %78 = vector.extract_strided_slice %77 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %80 = vector.extract_strided_slice %77 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %82 = vector.extract_strided_slice %77 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %84 = vector.extract_strided_slice %77 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %86 = vector.extract_strided_slice %77 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %88 = vector.extract_strided_slice %77 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %90 = vector.extract_strided_slice %77 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %92 = vector.extract_strided_slice %77 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %94 = vector.extract_strided_slice %77 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %96 = vector.extract_strided_slice %77 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %98 = vector.extract_strided_slice %77 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %100 = vector.extract_strided_slice %77 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %102 = vector.extract_strided_slice %77 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %104 = vector.extract_strided_slice %77 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %106 = vector.extract_strided_slice %77 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %108 = vector.extract_strided_slice %77 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %110 = vector.extract %55[0] : f64 from vector<4xf64>
      %111 = vector.insert %110, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %112 = vector.extract %55[1] : f64 from vector<4xf64>
      %113 = vector.insert %112, %111 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %114 = vector.extract %55[2] : f64 from vector<4xf64>
      %115 = vector.insert %114, %113 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %116 = vector.extract %55[3] : f64 from vector<4xf64>
      %117 = vector.insert %116, %115 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %118 = vector.insert %110, %117 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %119 = vector.insert %112, %118 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %120 = vector.insert %114, %119 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %121 = vector.insert %116, %120 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %122 = vector.insert %110, %121 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %123 = vector.insert %112, %122 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.insert %114, %123 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %125 = vector.insert %116, %124 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %110, %125 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %112, %126 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %114, %127 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %116, %128 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %130 = arith.mulf %109, %129 : vector<4x4x1xf64>
      %131 = vector.extract %130[0, 0, 0] : f64 from vector<4x4x1xf64>
      %132 = vector.insert %131, %cst_4 [0, 0] : f64 into vector<4x4xf64>
      %133 = vector.extract %130[0, 1, 0] : f64 from vector<4x4x1xf64>
      %134 = vector.insert %133, %132 [0, 1] : f64 into vector<4x4xf64>
      %135 = vector.extract %130[0, 2, 0] : f64 from vector<4x4x1xf64>
      %136 = vector.insert %135, %134 [0, 2] : f64 into vector<4x4xf64>
      %137 = vector.extract %130[0, 3, 0] : f64 from vector<4x4x1xf64>
      %138 = vector.insert %137, %136 [0, 3] : f64 into vector<4x4xf64>
      %139 = vector.extract %130[1, 0, 0] : f64 from vector<4x4x1xf64>
      %140 = vector.insert %139, %138 [1, 0] : f64 into vector<4x4xf64>
      %141 = vector.extract %130[1, 1, 0] : f64 from vector<4x4x1xf64>
      %142 = vector.insert %141, %140 [1, 1] : f64 into vector<4x4xf64>
      %143 = vector.extract %130[1, 2, 0] : f64 from vector<4x4x1xf64>
      %144 = vector.insert %143, %142 [1, 2] : f64 into vector<4x4xf64>
      %145 = vector.extract %130[1, 3, 0] : f64 from vector<4x4x1xf64>
      %146 = vector.insert %145, %144 [1, 3] : f64 into vector<4x4xf64>
      %147 = vector.extract %130[2, 0, 0] : f64 from vector<4x4x1xf64>
      %148 = vector.insert %147, %146 [2, 0] : f64 into vector<4x4xf64>
      %149 = vector.extract %130[2, 1, 0] : f64 from vector<4x4x1xf64>
      %150 = vector.insert %149, %148 [2, 1] : f64 into vector<4x4xf64>
      %151 = vector.extract %130[2, 2, 0] : f64 from vector<4x4x1xf64>
      %152 = vector.insert %151, %150 [2, 2] : f64 into vector<4x4xf64>
      %153 = vector.extract %130[2, 3, 0] : f64 from vector<4x4x1xf64>
      %154 = vector.insert %153, %152 [2, 3] : f64 into vector<4x4xf64>
      %155 = vector.extract %130[3, 0, 0] : f64 from vector<4x4x1xf64>
      %156 = vector.insert %155, %154 [3, 0] : f64 into vector<4x4xf64>
      %157 = vector.extract %130[3, 1, 0] : f64 from vector<4x4x1xf64>
      %158 = vector.insert %157, %156 [3, 1] : f64 into vector<4x4xf64>
      %159 = vector.extract %130[3, 2, 0] : f64 from vector<4x4x1xf64>
      %160 = vector.insert %159, %158 [3, 2] : f64 into vector<4x4xf64>
      %161 = vector.extract %130[3, 3, 0] : f64 from vector<4x4x1xf64>
      %162 = vector.insert %161, %160 [3, 3] : f64 into vector<4x4xf64>
      %163 = arith.addf %arg10, %162 : vector<4x4xf64>
      scf.yield %163 : vector<4x4xf64>
    }
    %32 = vector.transfer_read %arg4[%c0, %c16], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
    %33 = arith.mulf %31, %32 : vector<4x4xf64>
    %34 = vector.extract %33[0] : vector<4xf64> from vector<4x4xf64>
    %35 = arith.addf %34, %cst_3 : vector<4xf64>
    %36 = vector.extract %33[1] : vector<4xf64> from vector<4x4xf64>
    %37 = arith.addf %36, %35 : vector<4xf64>
    %38 = vector.extract %33[2] : vector<4xf64> from vector<4x4xf64>
    %39 = arith.addf %38, %37 : vector<4xf64>
    %40 = vector.extract %33[3] : vector<4xf64> from vector<4x4xf64>
    %41 = arith.addf %40, %39 : vector<4xf64>
    %42 = vector.reduction <add>, %41, %26 : vector<4xf64> into f64
    %43 = vector.splat %42 : vector<f64>
    vector.transfer_write %43, %alloca[] : vector<f64>, memref<f64>
    %44 = memref.load %alloca[] : memref<f64>
    return %44 : f64
  }
  func.func @vdw_kernel_b1_full(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<2x20xf64>, %arg5: memref<2x20xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<2x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_5, %arg13 = %cst_5) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %38 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %40 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %41 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %42 = arith.mulf %0, %38 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %1, %39 fastmath<contract> : vector<8xf64>
      %44 = arith.addf %42, %43 fastmath<contract> : vector<8xf64>
      %45 = arith.mulf %2, %40 fastmath<contract> : vector<8xf64>
      %46 = arith.mulf %3, %41 fastmath<contract> : vector<8xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<8xf64>
      %48 = arith.addf %44, %47 fastmath<contract> : vector<8xf64>
      %49 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %50 = vector.extract %49[0] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.extract %49[1] : vector<1xf64> from vector<2x1xf64>
      %53 = vector.insert_strided_slice %52, %51 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %50, %53 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %52, %54 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %50, %55 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %52, %56 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %50, %57 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %52, %58 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %50, %59 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %52, %60 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %50, %61 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %52, %62 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %50, %63 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %52, %64 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %50, %65 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %52, %66 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.shuffle %67, %67 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %69 = vector.extract_strided_slice %68 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %cst_0 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %68 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %68 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %68 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %68 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %68 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %68 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %68 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %68 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %68 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %68 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %68 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %68 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %68 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %68 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract_strided_slice %68 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %101 = vector.extract %48[0] : f64 from vector<8xf64>
      %102 = vector.insert %101, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %48[1] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %48[2] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %48[3] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %48[4] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %48[5] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %48[6] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.extract %48[7] : f64 from vector<8xf64>
      %116 = vector.insert %115, %114 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %101, %116 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %103, %117 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %105, %118 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %107, %119 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %109, %120 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %111, %121 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %113, %122 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %115, %123 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %125 = arith.mulf %100, %124 : vector<2x8x1xf64>
      %126 = vector.extract %125[0, 0, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %128 = vector.extract %125[0, 1, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 1] : f64 into vector<2x8xf64>
      %130 = vector.extract %125[0, 2, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 2] : f64 into vector<2x8xf64>
      %132 = vector.extract %125[0, 3, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 3] : f64 into vector<2x8xf64>
      %134 = vector.extract %125[0, 4, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 4] : f64 into vector<2x8xf64>
      %136 = vector.extract %125[0, 5, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 5] : f64 into vector<2x8xf64>
      %138 = vector.extract %125[0, 6, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 6] : f64 into vector<2x8xf64>
      %140 = vector.extract %125[0, 7, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [0, 7] : f64 into vector<2x8xf64>
      %142 = vector.extract %125[1, 0, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 0] : f64 into vector<2x8xf64>
      %144 = vector.extract %125[1, 1, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 1] : f64 into vector<2x8xf64>
      %146 = vector.extract %125[1, 2, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 2] : f64 into vector<2x8xf64>
      %148 = vector.extract %125[1, 3, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 3] : f64 into vector<2x8xf64>
      %150 = vector.extract %125[1, 4, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 4] : f64 into vector<2x8xf64>
      %152 = vector.extract %125[1, 5, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 5] : f64 into vector<2x8xf64>
      %154 = vector.extract %125[1, 6, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 6] : f64 into vector<2x8xf64>
      %156 = vector.extract %125[1, 7, 0] : f64 from vector<2x8x1xf64>
      %157 = vector.insert %156, %155 [1, 7] : f64 into vector<2x8xf64>
      %158 = arith.addf %arg12, %157 : vector<2x8xf64>
      %159 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %160 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %161 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %162 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %163 = arith.mulf %0, %159 fastmath<contract> : vector<8xf64>
      %164 = arith.mulf %1, %160 fastmath<contract> : vector<8xf64>
      %165 = arith.addf %163, %164 fastmath<contract> : vector<8xf64>
      %166 = arith.mulf %2, %161 fastmath<contract> : vector<8xf64>
      %167 = arith.mulf %3, %162 fastmath<contract> : vector<8xf64>
      %168 = arith.addf %166, %167 fastmath<contract> : vector<8xf64>
      %169 = arith.addf %165, %168 fastmath<contract> : vector<8xf64>
      %170 = vector.extract %169[0] : f64 from vector<8xf64>
      %171 = vector.insert %170, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %169[1] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %169[2] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %169[3] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %169[4] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %169[5] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.extract %169[6] : f64 from vector<8xf64>
      %183 = vector.insert %182, %181 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.extract %169[7] : f64 from vector<8xf64>
      %185 = vector.insert %184, %183 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %170, %185 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %172, %186 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %174, %187 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %176, %188 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %178, %189 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %180, %190 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %192 = vector.insert %182, %191 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.insert %184, %192 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %194 = arith.mulf %100, %193 : vector<2x8x1xf64>
      %195 = vector.extract %194[0, 0, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %197 = vector.extract %194[0, 1, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 1] : f64 into vector<2x8xf64>
      %199 = vector.extract %194[0, 2, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 2] : f64 into vector<2x8xf64>
      %201 = vector.extract %194[0, 3, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 3] : f64 into vector<2x8xf64>
      %203 = vector.extract %194[0, 4, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 4] : f64 into vector<2x8xf64>
      %205 = vector.extract %194[0, 5, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 5] : f64 into vector<2x8xf64>
      %207 = vector.extract %194[0, 6, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [0, 6] : f64 into vector<2x8xf64>
      %209 = vector.extract %194[0, 7, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [0, 7] : f64 into vector<2x8xf64>
      %211 = vector.extract %194[1, 0, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 0] : f64 into vector<2x8xf64>
      %213 = vector.extract %194[1, 1, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 1] : f64 into vector<2x8xf64>
      %215 = vector.extract %194[1, 2, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 2] : f64 into vector<2x8xf64>
      %217 = vector.extract %194[1, 3, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 3] : f64 into vector<2x8xf64>
      %219 = vector.extract %194[1, 4, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 4] : f64 into vector<2x8xf64>
      %221 = vector.extract %194[1, 5, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 5] : f64 into vector<2x8xf64>
      %223 = vector.extract %194[1, 6, 0] : f64 from vector<2x8x1xf64>
      %224 = vector.insert %223, %222 [1, 6] : f64 into vector<2x8xf64>
      %225 = vector.extract %194[1, 7, 0] : f64 from vector<2x8x1xf64>
      %226 = vector.insert %225, %224 [1, 7] : f64 into vector<2x8xf64>
      %227 = arith.addf %arg13, %226 : vector<2x8xf64>
      scf.yield %158, %227 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.splat %arg10 : vector<2x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<2x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %8 = arith.mulf %4#1, %7 : vector<2x8xf64>
    %9 = vector.extract %8[0] : vector<8xf64> from vector<2x8xf64>
    %10 = arith.addf %9, %cst_4 : vector<8xf64>
    %11 = vector.extract %8[1] : vector<8xf64> from vector<2x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.reduction <add>, %12, %cst_6 : vector<8xf64> into f64
    %14 = arith.mulf %5, %4#0 : vector<2x8xf64>
    vector.transfer_write %14, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %15 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %16 = arith.mulf %4#0, %15 : vector<2x8xf64>
    %17 = vector.extract %16[0] : vector<8xf64> from vector<2x8xf64>
    %18 = arith.addf %17, %cst_4 : vector<8xf64>
    %19 = vector.extract %16[1] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.reduction <add>, %20, %13 : vector<8xf64> into f64
    %22 = vector.splat %arg6 : vector<4xf64>
    %23 = vector.splat %arg7 : vector<4xf64>
    %24 = vector.splat %arg8 : vector<4xf64>
    %25 = vector.splat %arg9 : vector<4xf64>
    %26 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<2x4xf64>) {
      %38 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %39 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %40 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %41 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %42 = arith.mulf %22, %38 fastmath<contract> : vector<4xf64>
      %43 = arith.mulf %23, %39 fastmath<contract> : vector<4xf64>
      %44 = arith.addf %42, %43 fastmath<contract> : vector<4xf64>
      %45 = arith.mulf %24, %40 fastmath<contract> : vector<4xf64>
      %46 = arith.mulf %25, %41 fastmath<contract> : vector<4xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<4xf64>
      %48 = arith.addf %44, %47 fastmath<contract> : vector<4xf64>
      %49 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %50 = vector.extract %49[0] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %52 = vector.extract %49[1] : vector<1xf64> from vector<2x1xf64>
      %53 = vector.insert_strided_slice %52, %51 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %54 = vector.insert_strided_slice %50, %53 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.insert_strided_slice %52, %54 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %56 = vector.insert_strided_slice %50, %55 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %57 = vector.insert_strided_slice %52, %56 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.insert_strided_slice %50, %57 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %59 = vector.insert_strided_slice %52, %58 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %60 = vector.shuffle %59, %59 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %61 = vector.extract_strided_slice %60 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %62 = vector.insert %61, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %63 = vector.extract_strided_slice %60 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %64 = vector.insert %63, %62 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %65 = vector.extract_strided_slice %60 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %66 = vector.insert %65, %64 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %67 = vector.extract_strided_slice %60 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %69 = vector.extract_strided_slice %60 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %71 = vector.extract_strided_slice %60 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %73 = vector.extract_strided_slice %60 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %75 = vector.extract_strided_slice %60 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %77 = vector.extract %48[0] : f64 from vector<4xf64>
      %78 = vector.insert %77, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %79 = vector.extract %48[1] : f64 from vector<4xf64>
      %80 = vector.insert %79, %78 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %81 = vector.extract %48[2] : f64 from vector<4xf64>
      %82 = vector.insert %81, %80 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %83 = vector.extract %48[3] : f64 from vector<4xf64>
      %84 = vector.insert %83, %82 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %85 = vector.insert %77, %84 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %86 = vector.insert %79, %85 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %87 = vector.insert %81, %86 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %88 = vector.insert %83, %87 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %89 = arith.mulf %76, %88 : vector<2x4x1xf64>
      %90 = vector.extract %89[0, 0, 0] : f64 from vector<2x4x1xf64>
      %91 = vector.insert %90, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %92 = vector.extract %89[0, 1, 0] : f64 from vector<2x4x1xf64>
      %93 = vector.insert %92, %91 [0, 1] : f64 into vector<2x4xf64>
      %94 = vector.extract %89[0, 2, 0] : f64 from vector<2x4x1xf64>
      %95 = vector.insert %94, %93 [0, 2] : f64 into vector<2x4xf64>
      %96 = vector.extract %89[0, 3, 0] : f64 from vector<2x4x1xf64>
      %97 = vector.insert %96, %95 [0, 3] : f64 into vector<2x4xf64>
      %98 = vector.extract %89[1, 0, 0] : f64 from vector<2x4x1xf64>
      %99 = vector.insert %98, %97 [1, 0] : f64 into vector<2x4xf64>
      %100 = vector.extract %89[1, 1, 0] : f64 from vector<2x4x1xf64>
      %101 = vector.insert %100, %99 [1, 1] : f64 into vector<2x4xf64>
      %102 = vector.extract %89[1, 2, 0] : f64 from vector<2x4x1xf64>
      %103 = vector.insert %102, %101 [1, 2] : f64 into vector<2x4xf64>
      %104 = vector.extract %89[1, 3, 0] : f64 from vector<2x4x1xf64>
      %105 = vector.insert %104, %103 [1, 3] : f64 into vector<2x4xf64>
      %106 = arith.addf %arg12, %105 : vector<2x4xf64>
      scf.yield %106 : vector<2x4xf64>
    }
    %27 = vector.splat %arg10 : vector<2x4xf64>
    %28 = arith.mulf %27, %26 : vector<2x4xf64>
    vector.transfer_write %28, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<2x4xf64>, memref<2x20xf64>
    %29 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x4xf64>
    %30 = arith.mulf %26, %29 : vector<2x4xf64>
    %31 = vector.extract %30[0] : vector<4xf64> from vector<2x4xf64>
    %32 = arith.addf %31, %cst_2 : vector<4xf64>
    %33 = vector.extract %30[1] : vector<4xf64> from vector<2x4xf64>
    %34 = arith.addf %33, %32 : vector<4xf64>
    %35 = vector.reduction <add>, %34, %21 : vector<4xf64> into f64
    %36 = vector.splat %35 : vector<f64>
    vector.transfer_write %36, %alloca[] : vector<f64>, memref<f64>
    %37 = memref.load %alloca[] : memref<f64>
    return %37 : f64
  }
  func.func @vdw_kernel_b1_eo(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<2x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_5, %arg11 = %cst_5) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %33 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %34 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %35 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %36 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %37 = arith.mulf %0, %33 fastmath<contract> : vector<8xf64>
      %38 = arith.mulf %1, %34 fastmath<contract> : vector<8xf64>
      %39 = arith.addf %37, %38 fastmath<contract> : vector<8xf64>
      %40 = arith.mulf %2, %35 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %3, %36 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.addf %39, %42 fastmath<contract> : vector<8xf64>
      %44 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %45 = vector.extract %44[0] : vector<1xf64> from vector<2x1xf64>
      %46 = vector.insert_strided_slice %45, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %47 = vector.extract %44[1] : vector<1xf64> from vector<2x1xf64>
      %48 = vector.insert_strided_slice %47, %46 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %49 = vector.insert_strided_slice %45, %48 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.insert_strided_slice %47, %49 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %45, %50 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %47, %51 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %45, %52 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %47, %53 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %45, %54 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %47, %55 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %45, %56 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %47, %57 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %45, %58 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %47, %59 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %45, %60 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %47, %61 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.shuffle %62, %62 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %64 = vector.extract_strided_slice %63 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %65 = vector.insert %64, %cst_0 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %66 = vector.extract_strided_slice %63 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %67 = vector.insert %66, %65 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %68 = vector.extract_strided_slice %63 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %70 = vector.extract_strided_slice %63 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %72 = vector.extract_strided_slice %63 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %63 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %63 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %63 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %63 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %63 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %63 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %63 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %63 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %63 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %63 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %63 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract %43[0] : f64 from vector<8xf64>
      %97 = vector.insert %96, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %98 = vector.extract %43[1] : f64 from vector<8xf64>
      %99 = vector.insert %98, %97 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %100 = vector.extract %43[2] : f64 from vector<8xf64>
      %101 = vector.insert %100, %99 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %102 = vector.extract %43[3] : f64 from vector<8xf64>
      %103 = vector.insert %102, %101 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %104 = vector.extract %43[4] : f64 from vector<8xf64>
      %105 = vector.insert %104, %103 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %43[5] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %43[6] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %43[7] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.insert %96, %111 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.insert %98, %112 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %100, %113 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %102, %114 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %104, %115 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %106, %116 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %108, %117 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %110, %118 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %120 = arith.mulf %95, %119 : vector<2x8x1xf64>
      %121 = vector.extract %120[0, 0, 0] : f64 from vector<2x8x1xf64>
      %122 = vector.insert %121, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %123 = vector.extract %120[0, 1, 0] : f64 from vector<2x8x1xf64>
      %124 = vector.insert %123, %122 [0, 1] : f64 into vector<2x8xf64>
      %125 = vector.extract %120[0, 2, 0] : f64 from vector<2x8x1xf64>
      %126 = vector.insert %125, %124 [0, 2] : f64 into vector<2x8xf64>
      %127 = vector.extract %120[0, 3, 0] : f64 from vector<2x8x1xf64>
      %128 = vector.insert %127, %126 [0, 3] : f64 into vector<2x8xf64>
      %129 = vector.extract %120[0, 4, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %128 [0, 4] : f64 into vector<2x8xf64>
      %131 = vector.extract %120[0, 5, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 5] : f64 into vector<2x8xf64>
      %133 = vector.extract %120[0, 6, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 6] : f64 into vector<2x8xf64>
      %135 = vector.extract %120[0, 7, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 7] : f64 into vector<2x8xf64>
      %137 = vector.extract %120[1, 0, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [1, 0] : f64 into vector<2x8xf64>
      %139 = vector.extract %120[1, 1, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [1, 1] : f64 into vector<2x8xf64>
      %141 = vector.extract %120[1, 2, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [1, 2] : f64 into vector<2x8xf64>
      %143 = vector.extract %120[1, 3, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [1, 3] : f64 into vector<2x8xf64>
      %145 = vector.extract %120[1, 4, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 4] : f64 into vector<2x8xf64>
      %147 = vector.extract %120[1, 5, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 5] : f64 into vector<2x8xf64>
      %149 = vector.extract %120[1, 6, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 6] : f64 into vector<2x8xf64>
      %151 = vector.extract %120[1, 7, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 7] : f64 into vector<2x8xf64>
      %153 = arith.addf %arg10, %152 : vector<2x8xf64>
      %154 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %155 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %156 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %157 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %158 = arith.mulf %0, %154 fastmath<contract> : vector<8xf64>
      %159 = arith.mulf %1, %155 fastmath<contract> : vector<8xf64>
      %160 = arith.addf %158, %159 fastmath<contract> : vector<8xf64>
      %161 = arith.mulf %2, %156 fastmath<contract> : vector<8xf64>
      %162 = arith.mulf %3, %157 fastmath<contract> : vector<8xf64>
      %163 = arith.addf %161, %162 fastmath<contract> : vector<8xf64>
      %164 = arith.addf %160, %163 fastmath<contract> : vector<8xf64>
      %165 = vector.extract %164[0] : f64 from vector<8xf64>
      %166 = vector.insert %165, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %167 = vector.extract %164[1] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %169 = vector.extract %164[2] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %171 = vector.extract %164[3] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %173 = vector.extract %164[4] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %175 = vector.extract %164[5] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %177 = vector.extract %164[6] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %179 = vector.extract %164[7] : f64 from vector<8xf64>
      %180 = vector.insert %179, %178 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.insert %165, %180 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.insert %167, %181 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.insert %169, %182 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %171, %183 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %173, %184 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %175, %185 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %177, %186 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %179, %187 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %189 = arith.mulf %95, %188 : vector<2x8x1xf64>
      %190 = vector.extract %189[0, 0, 0] : f64 from vector<2x8x1xf64>
      %191 = vector.insert %190, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %192 = vector.extract %189[0, 1, 0] : f64 from vector<2x8x1xf64>
      %193 = vector.insert %192, %191 [0, 1] : f64 into vector<2x8xf64>
      %194 = vector.extract %189[0, 2, 0] : f64 from vector<2x8x1xf64>
      %195 = vector.insert %194, %193 [0, 2] : f64 into vector<2x8xf64>
      %196 = vector.extract %189[0, 3, 0] : f64 from vector<2x8x1xf64>
      %197 = vector.insert %196, %195 [0, 3] : f64 into vector<2x8xf64>
      %198 = vector.extract %189[0, 4, 0] : f64 from vector<2x8x1xf64>
      %199 = vector.insert %198, %197 [0, 4] : f64 into vector<2x8xf64>
      %200 = vector.extract %189[0, 5, 0] : f64 from vector<2x8x1xf64>
      %201 = vector.insert %200, %199 [0, 5] : f64 into vector<2x8xf64>
      %202 = vector.extract %189[0, 6, 0] : f64 from vector<2x8x1xf64>
      %203 = vector.insert %202, %201 [0, 6] : f64 into vector<2x8xf64>
      %204 = vector.extract %189[0, 7, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %203 [0, 7] : f64 into vector<2x8xf64>
      %206 = vector.extract %189[1, 0, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [1, 0] : f64 into vector<2x8xf64>
      %208 = vector.extract %189[1, 1, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [1, 1] : f64 into vector<2x8xf64>
      %210 = vector.extract %189[1, 2, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [1, 2] : f64 into vector<2x8xf64>
      %212 = vector.extract %189[1, 3, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [1, 3] : f64 into vector<2x8xf64>
      %214 = vector.extract %189[1, 4, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [1, 4] : f64 into vector<2x8xf64>
      %216 = vector.extract %189[1, 5, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [1, 5] : f64 into vector<2x8xf64>
      %218 = vector.extract %189[1, 6, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [1, 6] : f64 into vector<2x8xf64>
      %220 = vector.extract %189[1, 7, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 7] : f64 into vector<2x8xf64>
      %222 = arith.addf %arg11, %221 : vector<2x8xf64>
      scf.yield %153, %222 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %6 = arith.mulf %4#1, %5 : vector<2x8xf64>
    %7 = vector.extract %6[0] : vector<8xf64> from vector<2x8xf64>
    %8 = arith.addf %7, %cst_4 : vector<8xf64>
    %9 = vector.extract %6[1] : vector<8xf64> from vector<2x8xf64>
    %10 = arith.addf %9, %8 : vector<8xf64>
    %11 = vector.reduction <add>, %10, %cst_6 : vector<8xf64> into f64
    %12 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %13 = arith.mulf %4#0, %12 : vector<2x8xf64>
    %14 = vector.extract %13[0] : vector<8xf64> from vector<2x8xf64>
    %15 = arith.addf %14, %cst_4 : vector<8xf64>
    %16 = vector.extract %13[1] : vector<8xf64> from vector<2x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.reduction <add>, %17, %11 : vector<8xf64> into f64
    %19 = vector.splat %arg5 : vector<4xf64>
    %20 = vector.splat %arg6 : vector<4xf64>
    %21 = vector.splat %arg7 : vector<4xf64>
    %22 = vector.splat %arg8 : vector<4xf64>
    %23 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<2x4xf64>) {
      %33 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %34 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %35 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %36 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %37 = arith.mulf %19, %33 fastmath<contract> : vector<4xf64>
      %38 = arith.mulf %20, %34 fastmath<contract> : vector<4xf64>
      %39 = arith.addf %37, %38 fastmath<contract> : vector<4xf64>
      %40 = arith.mulf %21, %35 fastmath<contract> : vector<4xf64>
      %41 = arith.mulf %22, %36 fastmath<contract> : vector<4xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<4xf64>
      %43 = arith.addf %39, %42 fastmath<contract> : vector<4xf64>
      %44 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %45 = vector.extract %44[0] : vector<1xf64> from vector<2x1xf64>
      %46 = vector.insert_strided_slice %45, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %47 = vector.extract %44[1] : vector<1xf64> from vector<2x1xf64>
      %48 = vector.insert_strided_slice %47, %46 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %49 = vector.insert_strided_slice %45, %48 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %50 = vector.insert_strided_slice %47, %49 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %51 = vector.insert_strided_slice %45, %50 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %52 = vector.insert_strided_slice %47, %51 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %53 = vector.insert_strided_slice %45, %52 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %54 = vector.insert_strided_slice %47, %53 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.shuffle %54, %54 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %56 = vector.extract_strided_slice %55 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %57 = vector.insert %56, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %58 = vector.extract_strided_slice %55 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %59 = vector.insert %58, %57 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %60 = vector.extract_strided_slice %55 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %61 = vector.insert %60, %59 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %62 = vector.extract_strided_slice %55 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %63 = vector.insert %62, %61 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %64 = vector.extract_strided_slice %55 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %65 = vector.insert %64, %63 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %66 = vector.extract_strided_slice %55 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %67 = vector.insert %66, %65 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %68 = vector.extract_strided_slice %55 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %70 = vector.extract_strided_slice %55 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %72 = vector.extract %43[0] : f64 from vector<4xf64>
      %73 = vector.insert %72, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %74 = vector.extract %43[1] : f64 from vector<4xf64>
      %75 = vector.insert %74, %73 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %76 = vector.extract %43[2] : f64 from vector<4xf64>
      %77 = vector.insert %76, %75 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %78 = vector.extract %43[3] : f64 from vector<4xf64>
      %79 = vector.insert %78, %77 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %80 = vector.insert %72, %79 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %81 = vector.insert %74, %80 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %82 = vector.insert %76, %81 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %83 = vector.insert %78, %82 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %84 = arith.mulf %71, %83 : vector<2x4x1xf64>
      %85 = vector.extract %84[0, 0, 0] : f64 from vector<2x4x1xf64>
      %86 = vector.insert %85, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %87 = vector.extract %84[0, 1, 0] : f64 from vector<2x4x1xf64>
      %88 = vector.insert %87, %86 [0, 1] : f64 into vector<2x4xf64>
      %89 = vector.extract %84[0, 2, 0] : f64 from vector<2x4x1xf64>
      %90 = vector.insert %89, %88 [0, 2] : f64 into vector<2x4xf64>
      %91 = vector.extract %84[0, 3, 0] : f64 from vector<2x4x1xf64>
      %92 = vector.insert %91, %90 [0, 3] : f64 into vector<2x4xf64>
      %93 = vector.extract %84[1, 0, 0] : f64 from vector<2x4x1xf64>
      %94 = vector.insert %93, %92 [1, 0] : f64 into vector<2x4xf64>
      %95 = vector.extract %84[1, 1, 0] : f64 from vector<2x4x1xf64>
      %96 = vector.insert %95, %94 [1, 1] : f64 into vector<2x4xf64>
      %97 = vector.extract %84[1, 2, 0] : f64 from vector<2x4x1xf64>
      %98 = vector.insert %97, %96 [1, 2] : f64 into vector<2x4xf64>
      %99 = vector.extract %84[1, 3, 0] : f64 from vector<2x4x1xf64>
      %100 = vector.insert %99, %98 [1, 3] : f64 into vector<2x4xf64>
      %101 = arith.addf %arg10, %100 : vector<2x4xf64>
      scf.yield %101 : vector<2x4xf64>
    }
    %24 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x4xf64>
    %25 = arith.mulf %23, %24 : vector<2x4xf64>
    %26 = vector.extract %25[0] : vector<4xf64> from vector<2x4xf64>
    %27 = arith.addf %26, %cst_2 : vector<4xf64>
    %28 = vector.extract %25[1] : vector<4xf64> from vector<2x4xf64>
    %29 = arith.addf %28, %27 : vector<4xf64>
    %30 = vector.reduction <add>, %29, %18 : vector<4xf64> into f64
    %31 = vector.splat %30 : vector<f64>
    vector.transfer_write %31, %alloca[] : vector<f64>, memref<f64>
    %32 = memref.load %alloca[] : memref<f64>
    return %32 : f64
  }
  func.func @vdw_batch_b2_full(%arg0: memref<65536x20x20xf64>, %arg1: memref<65536x20x20xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<16x4x20xf64>, %arg8: memref<16x4x20xf64>, %arg9: index, %arg10: f64) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_6 = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_7 = arith.constant 0.000000e+00 : f64
    %0 = vector.splat %arg10 : vector<4x8xf64>
    %1 = vector.splat %arg10 : vector<4x4xf64>
    %2 = scf.for %arg11 = %c0 to %arg9 step %c1 iter_args(%arg12 = %cst_7) -> (f64) {
      %3 = memref.load %arg2[%arg11] : memref<16xi64>
      %4 = arith.index_cast %3 : i64 to index
      %5 = arith.addi %4, %c1 : index
      %subview = memref.subview %arg0[%4, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_8 = memref.subview %arg0[%5, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_9 = memref.subview %arg1[%4, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_10 = memref.subview %arg1[%5, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_11 = memref.subview %arg7[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : memref<16x4x20xf64> to memref<4x20xf64, strided<[20, 1], offset: ?>>
      %subview_12 = memref.subview %arg8[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : memref<16x4x20xf64> to memref<4x20xf64, strided<[20, 1], offset: ?>>
      %6 = memref.load %arg3[%arg11] : memref<16xf64>
      %7 = memref.load %arg4[%arg11] : memref<16xf64>
      %8 = memref.load %arg5[%arg11] : memref<16xf64>
      %9 = memref.load %arg6[%arg11] : memref<16xf64>
      %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %10 = vector.splat %6 : vector<8xf64>
      %11 = vector.splat %7 : vector<8xf64>
      %12 = vector.splat %8 : vector<8xf64>
      %13 = vector.splat %9 : vector<8xf64>
      %14:2 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst, %arg15 = %cst) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %59 = vector.transfer_read %subview[%arg13, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %60 = vector.transfer_read %subview_8[%arg13, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %61 = vector.transfer_read %subview_9[%arg13, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %62 = vector.transfer_read %subview_10[%arg13, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %63 = arith.mulf %10, %59 fastmath<contract> : vector<8xf64>
        %64 = arith.mulf %11, %60 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<8xf64>
        %66 = arith.mulf %12, %61 fastmath<contract> : vector<8xf64>
        %67 = arith.mulf %13, %62 fastmath<contract> : vector<8xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<8xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<8xf64>
        %70 = vector.transfer_read %subview_11[%c0, %arg13], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_3 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
        %73 = vector.extract %70[1] : vector<1xf64> from vector<4x1xf64>
        %74 = vector.insert_strided_slice %73, %72 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
        %75 = vector.extract %70[2] : vector<1xf64> from vector<4x1xf64>
        %76 = vector.insert_strided_slice %75, %74 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
        %77 = vector.extract %70[3] : vector<1xf64> from vector<4x1xf64>
        %78 = vector.insert_strided_slice %77, %76 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
        %79 = vector.insert_strided_slice %71, %78 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
        %80 = vector.insert_strided_slice %73, %79 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
        %81 = vector.insert_strided_slice %75, %80 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
        %82 = vector.insert_strided_slice %77, %81 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
        %83 = vector.insert_strided_slice %71, %82 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
        %84 = vector.insert_strided_slice %73, %83 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
        %85 = vector.insert_strided_slice %75, %84 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
        %86 = vector.insert_strided_slice %77, %85 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
        %87 = vector.insert_strided_slice %71, %86 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
        %88 = vector.insert_strided_slice %73, %87 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
        %89 = vector.insert_strided_slice %75, %88 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
        %90 = vector.insert_strided_slice %77, %89 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
        %91 = vector.insert_strided_slice %71, %90 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
        %92 = vector.insert_strided_slice %73, %91 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
        %93 = vector.insert_strided_slice %75, %92 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
        %94 = vector.insert_strided_slice %77, %93 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
        %95 = vector.insert_strided_slice %71, %94 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
        %96 = vector.insert_strided_slice %73, %95 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
        %97 = vector.insert_strided_slice %75, %96 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
        %98 = vector.insert_strided_slice %77, %97 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
        %99 = vector.insert_strided_slice %71, %98 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
        %100 = vector.insert_strided_slice %73, %99 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
        %101 = vector.insert_strided_slice %75, %100 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
        %102 = vector.insert_strided_slice %77, %101 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
        %103 = vector.insert_strided_slice %71, %102 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
        %104 = vector.insert_strided_slice %73, %103 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
        %105 = vector.insert_strided_slice %75, %104 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
        %106 = vector.insert_strided_slice %77, %105 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
        %107 = vector.shuffle %106, %106 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
        %108 = vector.extract_strided_slice %107 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %109 = vector.insert %108, %cst_4 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
        %110 = vector.extract_strided_slice %107 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %111 = vector.insert %110, %109 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
        %112 = vector.extract_strided_slice %107 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %113 = vector.insert %112, %111 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
        %114 = vector.extract_strided_slice %107 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %115 = vector.insert %114, %113 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
        %116 = vector.extract_strided_slice %107 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %117 = vector.insert %116, %115 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
        %118 = vector.extract_strided_slice %107 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %119 = vector.insert %118, %117 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
        %120 = vector.extract_strided_slice %107 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %121 = vector.insert %120, %119 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
        %122 = vector.extract_strided_slice %107 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %123 = vector.insert %122, %121 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
        %124 = vector.extract_strided_slice %107 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %125 = vector.insert %124, %123 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
        %126 = vector.extract_strided_slice %107 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %127 = vector.insert %126, %125 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
        %128 = vector.extract_strided_slice %107 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %129 = vector.insert %128, %127 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
        %130 = vector.extract_strided_slice %107 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %131 = vector.insert %130, %129 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
        %132 = vector.extract_strided_slice %107 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %133 = vector.insert %132, %131 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
        %134 = vector.extract_strided_slice %107 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %135 = vector.insert %134, %133 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
        %136 = vector.extract_strided_slice %107 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %137 = vector.insert %136, %135 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
        %138 = vector.extract_strided_slice %107 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %139 = vector.insert %138, %137 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
        %140 = vector.extract_strided_slice %107 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %141 = vector.insert %140, %139 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
        %142 = vector.extract_strided_slice %107 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %143 = vector.insert %142, %141 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
        %144 = vector.extract_strided_slice %107 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %145 = vector.insert %144, %143 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
        %146 = vector.extract_strided_slice %107 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %147 = vector.insert %146, %145 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
        %148 = vector.extract_strided_slice %107 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %149 = vector.insert %148, %147 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
        %150 = vector.extract_strided_slice %107 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %151 = vector.insert %150, %149 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
        %152 = vector.extract_strided_slice %107 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %153 = vector.insert %152, %151 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
        %154 = vector.extract_strided_slice %107 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %155 = vector.insert %154, %153 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
        %156 = vector.extract_strided_slice %107 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %157 = vector.insert %156, %155 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
        %158 = vector.extract_strided_slice %107 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %159 = vector.insert %158, %157 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
        %160 = vector.extract_strided_slice %107 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %161 = vector.insert %160, %159 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
        %162 = vector.extract_strided_slice %107 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %163 = vector.insert %162, %161 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
        %164 = vector.extract_strided_slice %107 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %165 = vector.insert %164, %163 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
        %166 = vector.extract_strided_slice %107 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %167 = vector.insert %166, %165 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
        %168 = vector.extract_strided_slice %107 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %169 = vector.insert %168, %167 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
        %170 = vector.extract_strided_slice %107 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %171 = vector.insert %170, %169 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
        %172 = vector.extract %69[0] : f64 from vector<8xf64>
        %173 = vector.insert %172, %cst_4 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %174 = vector.extract %69[1] : f64 from vector<8xf64>
        %175 = vector.insert %174, %173 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %176 = vector.extract %69[2] : f64 from vector<8xf64>
        %177 = vector.insert %176, %175 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %178 = vector.extract %69[3] : f64 from vector<8xf64>
        %179 = vector.insert %178, %177 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %180 = vector.extract %69[4] : f64 from vector<8xf64>
        %181 = vector.insert %180, %179 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %182 = vector.extract %69[5] : f64 from vector<8xf64>
        %183 = vector.insert %182, %181 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %184 = vector.extract %69[6] : f64 from vector<8xf64>
        %185 = vector.insert %184, %183 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %186 = vector.extract %69[7] : f64 from vector<8xf64>
        %187 = vector.insert %186, %185 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %188 = vector.insert %172, %187 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %189 = vector.insert %174, %188 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %190 = vector.insert %176, %189 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %191 = vector.insert %178, %190 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %192 = vector.insert %180, %191 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %193 = vector.insert %182, %192 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %194 = vector.insert %184, %193 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %195 = vector.insert %186, %194 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %196 = vector.insert %172, %195 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %197 = vector.insert %174, %196 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %198 = vector.insert %176, %197 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %199 = vector.insert %178, %198 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %200 = vector.insert %180, %199 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %201 = vector.insert %182, %200 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %202 = vector.insert %184, %201 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %203 = vector.insert %186, %202 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %204 = vector.insert %172, %203 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %205 = vector.insert %174, %204 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %206 = vector.insert %176, %205 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %207 = vector.insert %178, %206 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %208 = vector.insert %180, %207 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %209 = vector.insert %182, %208 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %210 = vector.insert %184, %209 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %211 = vector.insert %186, %210 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %212 = arith.mulf %171, %211 : vector<4x8x1xf64>
        %213 = vector.extract %212[0, 0, 0] : f64 from vector<4x8x1xf64>
        %214 = vector.insert %213, %cst [0, 0] : f64 into vector<4x8xf64>
        %215 = vector.extract %212[0, 1, 0] : f64 from vector<4x8x1xf64>
        %216 = vector.insert %215, %214 [0, 1] : f64 into vector<4x8xf64>
        %217 = vector.extract %212[0, 2, 0] : f64 from vector<4x8x1xf64>
        %218 = vector.insert %217, %216 [0, 2] : f64 into vector<4x8xf64>
        %219 = vector.extract %212[0, 3, 0] : f64 from vector<4x8x1xf64>
        %220 = vector.insert %219, %218 [0, 3] : f64 into vector<4x8xf64>
        %221 = vector.extract %212[0, 4, 0] : f64 from vector<4x8x1xf64>
        %222 = vector.insert %221, %220 [0, 4] : f64 into vector<4x8xf64>
        %223 = vector.extract %212[0, 5, 0] : f64 from vector<4x8x1xf64>
        %224 = vector.insert %223, %222 [0, 5] : f64 into vector<4x8xf64>
        %225 = vector.extract %212[0, 6, 0] : f64 from vector<4x8x1xf64>
        %226 = vector.insert %225, %224 [0, 6] : f64 into vector<4x8xf64>
        %227 = vector.extract %212[0, 7, 0] : f64 from vector<4x8x1xf64>
        %228 = vector.insert %227, %226 [0, 7] : f64 into vector<4x8xf64>
        %229 = vector.extract %212[1, 0, 0] : f64 from vector<4x8x1xf64>
        %230 = vector.insert %229, %228 [1, 0] : f64 into vector<4x8xf64>
        %231 = vector.extract %212[1, 1, 0] : f64 from vector<4x8x1xf64>
        %232 = vector.insert %231, %230 [1, 1] : f64 into vector<4x8xf64>
        %233 = vector.extract %212[1, 2, 0] : f64 from vector<4x8x1xf64>
        %234 = vector.insert %233, %232 [1, 2] : f64 into vector<4x8xf64>
        %235 = vector.extract %212[1, 3, 0] : f64 from vector<4x8x1xf64>
        %236 = vector.insert %235, %234 [1, 3] : f64 into vector<4x8xf64>
        %237 = vector.extract %212[1, 4, 0] : f64 from vector<4x8x1xf64>
        %238 = vector.insert %237, %236 [1, 4] : f64 into vector<4x8xf64>
        %239 = vector.extract %212[1, 5, 0] : f64 from vector<4x8x1xf64>
        %240 = vector.insert %239, %238 [1, 5] : f64 into vector<4x8xf64>
        %241 = vector.extract %212[1, 6, 0] : f64 from vector<4x8x1xf64>
        %242 = vector.insert %241, %240 [1, 6] : f64 into vector<4x8xf64>
        %243 = vector.extract %212[1, 7, 0] : f64 from vector<4x8x1xf64>
        %244 = vector.insert %243, %242 [1, 7] : f64 into vector<4x8xf64>
        %245 = vector.extract %212[2, 0, 0] : f64 from vector<4x8x1xf64>
        %246 = vector.insert %245, %244 [2, 0] : f64 into vector<4x8xf64>
        %247 = vector.extract %212[2, 1, 0] : f64 from vector<4x8x1xf64>
        %248 = vector.insert %247, %246 [2, 1] : f64 into vector<4x8xf64>
        %249 = vector.extract %212[2, 2, 0] : f64 from vector<4x8x1xf64>
        %250 = vector.insert %249, %248 [2, 2] : f64 into vector<4x8xf64>
        %251 = vector.extract %212[2, 3, 0] : f64 from vector<4x8x1xf64>
        %252 = vector.insert %251, %250 [2, 3] : f64 into vector<4x8xf64>
        %253 = vector.extract %212[2, 4, 0] : f64 from vector<4x8x1xf64>
        %254 = vector.insert %253, %252 [2, 4] : f64 into vector<4x8xf64>
        %255 = vector.extract %212[2, 5, 0] : f64 from vector<4x8x1xf64>
        %256 = vector.insert %255, %254 [2, 5] : f64 into vector<4x8xf64>
        %257 = vector.extract %212[2, 6, 0] : f64 from vector<4x8x1xf64>
        %258 = vector.insert %257, %256 [2, 6] : f64 into vector<4x8xf64>
        %259 = vector.extract %212[2, 7, 0] : f64 from vector<4x8x1xf64>
        %260 = vector.insert %259, %258 [2, 7] : f64 into vector<4x8xf64>
        %261 = vector.extract %212[3, 0, 0] : f64 from vector<4x8x1xf64>
        %262 = vector.insert %261, %260 [3, 0] : f64 into vector<4x8xf64>
        %263 = vector.extract %212[3, 1, 0] : f64 from vector<4x8x1xf64>
        %264 = vector.insert %263, %262 [3, 1] : f64 into vector<4x8xf64>
        %265 = vector.extract %212[3, 2, 0] : f64 from vector<4x8x1xf64>
        %266 = vector.insert %265, %264 [3, 2] : f64 into vector<4x8xf64>
        %267 = vector.extract %212[3, 3, 0] : f64 from vector<4x8x1xf64>
        %268 = vector.insert %267, %266 [3, 3] : f64 into vector<4x8xf64>
        %269 = vector.extract %212[3, 4, 0] : f64 from vector<4x8x1xf64>
        %270 = vector.insert %269, %268 [3, 4] : f64 into vector<4x8xf64>
        %271 = vector.extract %212[3, 5, 0] : f64 from vector<4x8x1xf64>
        %272 = vector.insert %271, %270 [3, 5] : f64 into vector<4x8xf64>
        %273 = vector.extract %212[3, 6, 0] : f64 from vector<4x8x1xf64>
        %274 = vector.insert %273, %272 [3, 6] : f64 into vector<4x8xf64>
        %275 = vector.extract %212[3, 7, 0] : f64 from vector<4x8x1xf64>
        %276 = vector.insert %275, %274 [3, 7] : f64 into vector<4x8xf64>
        %277 = arith.addf %arg14, %276 : vector<4x8xf64>
        %278 = vector.transfer_read %subview[%arg13, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %279 = vector.transfer_read %subview_8[%arg13, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %280 = vector.transfer_read %subview_9[%arg13, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %281 = vector.transfer_read %subview_10[%arg13, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %282 = arith.mulf %10, %278 fastmath<contract> : vector<8xf64>
        %283 = arith.mulf %11, %279 fastmath<contract> : vector<8xf64>
        %284 = arith.addf %282, %283 fastmath<contract> : vector<8xf64>
        %285 = arith.mulf %12, %280 fastmath<contract> : vector<8xf64>
        %286 = arith.mulf %13, %281 fastmath<contract> : vector<8xf64>
        %287 = arith.addf %285, %286 fastmath<contract> : vector<8xf64>
        %288 = arith.addf %284, %287 fastmath<contract> : vector<8xf64>
        %289 = vector.extract %288[0] : f64 from vector<8xf64>
        %290 = vector.insert %289, %cst_4 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %291 = vector.extract %288[1] : f64 from vector<8xf64>
        %292 = vector.insert %291, %290 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %293 = vector.extract %288[2] : f64 from vector<8xf64>
        %294 = vector.insert %293, %292 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %295 = vector.extract %288[3] : f64 from vector<8xf64>
        %296 = vector.insert %295, %294 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %297 = vector.extract %288[4] : f64 from vector<8xf64>
        %298 = vector.insert %297, %296 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %299 = vector.extract %288[5] : f64 from vector<8xf64>
        %300 = vector.insert %299, %298 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %301 = vector.extract %288[6] : f64 from vector<8xf64>
        %302 = vector.insert %301, %300 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %303 = vector.extract %288[7] : f64 from vector<8xf64>
        %304 = vector.insert %303, %302 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %305 = vector.insert %289, %304 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %306 = vector.insert %291, %305 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %307 = vector.insert %293, %306 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %308 = vector.insert %295, %307 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %309 = vector.insert %297, %308 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %310 = vector.insert %299, %309 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %311 = vector.insert %301, %310 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %312 = vector.insert %303, %311 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %313 = vector.insert %289, %312 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %314 = vector.insert %291, %313 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %315 = vector.insert %293, %314 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %316 = vector.insert %295, %315 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %317 = vector.insert %297, %316 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %318 = vector.insert %299, %317 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %319 = vector.insert %301, %318 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %320 = vector.insert %303, %319 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %321 = vector.insert %289, %320 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %322 = vector.insert %291, %321 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %323 = vector.insert %293, %322 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %324 = vector.insert %295, %323 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %325 = vector.insert %297, %324 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %326 = vector.insert %299, %325 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %327 = vector.insert %301, %326 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %328 = vector.insert %303, %327 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %329 = arith.mulf %171, %328 : vector<4x8x1xf64>
        %330 = vector.extract %329[0, 0, 0] : f64 from vector<4x8x1xf64>
        %331 = vector.insert %330, %cst [0, 0] : f64 into vector<4x8xf64>
        %332 = vector.extract %329[0, 1, 0] : f64 from vector<4x8x1xf64>
        %333 = vector.insert %332, %331 [0, 1] : f64 into vector<4x8xf64>
        %334 = vector.extract %329[0, 2, 0] : f64 from vector<4x8x1xf64>
        %335 = vector.insert %334, %333 [0, 2] : f64 into vector<4x8xf64>
        %336 = vector.extract %329[0, 3, 0] : f64 from vector<4x8x1xf64>
        %337 = vector.insert %336, %335 [0, 3] : f64 into vector<4x8xf64>
        %338 = vector.extract %329[0, 4, 0] : f64 from vector<4x8x1xf64>
        %339 = vector.insert %338, %337 [0, 4] : f64 into vector<4x8xf64>
        %340 = vector.extract %329[0, 5, 0] : f64 from vector<4x8x1xf64>
        %341 = vector.insert %340, %339 [0, 5] : f64 into vector<4x8xf64>
        %342 = vector.extract %329[0, 6, 0] : f64 from vector<4x8x1xf64>
        %343 = vector.insert %342, %341 [0, 6] : f64 into vector<4x8xf64>
        %344 = vector.extract %329[0, 7, 0] : f64 from vector<4x8x1xf64>
        %345 = vector.insert %344, %343 [0, 7] : f64 into vector<4x8xf64>
        %346 = vector.extract %329[1, 0, 0] : f64 from vector<4x8x1xf64>
        %347 = vector.insert %346, %345 [1, 0] : f64 into vector<4x8xf64>
        %348 = vector.extract %329[1, 1, 0] : f64 from vector<4x8x1xf64>
        %349 = vector.insert %348, %347 [1, 1] : f64 into vector<4x8xf64>
        %350 = vector.extract %329[1, 2, 0] : f64 from vector<4x8x1xf64>
        %351 = vector.insert %350, %349 [1, 2] : f64 into vector<4x8xf64>
        %352 = vector.extract %329[1, 3, 0] : f64 from vector<4x8x1xf64>
        %353 = vector.insert %352, %351 [1, 3] : f64 into vector<4x8xf64>
        %354 = vector.extract %329[1, 4, 0] : f64 from vector<4x8x1xf64>
        %355 = vector.insert %354, %353 [1, 4] : f64 into vector<4x8xf64>
        %356 = vector.extract %329[1, 5, 0] : f64 from vector<4x8x1xf64>
        %357 = vector.insert %356, %355 [1, 5] : f64 into vector<4x8xf64>
        %358 = vector.extract %329[1, 6, 0] : f64 from vector<4x8x1xf64>
        %359 = vector.insert %358, %357 [1, 6] : f64 into vector<4x8xf64>
        %360 = vector.extract %329[1, 7, 0] : f64 from vector<4x8x1xf64>
        %361 = vector.insert %360, %359 [1, 7] : f64 into vector<4x8xf64>
        %362 = vector.extract %329[2, 0, 0] : f64 from vector<4x8x1xf64>
        %363 = vector.insert %362, %361 [2, 0] : f64 into vector<4x8xf64>
        %364 = vector.extract %329[2, 1, 0] : f64 from vector<4x8x1xf64>
        %365 = vector.insert %364, %363 [2, 1] : f64 into vector<4x8xf64>
        %366 = vector.extract %329[2, 2, 0] : f64 from vector<4x8x1xf64>
        %367 = vector.insert %366, %365 [2, 2] : f64 into vector<4x8xf64>
        %368 = vector.extract %329[2, 3, 0] : f64 from vector<4x8x1xf64>
        %369 = vector.insert %368, %367 [2, 3] : f64 into vector<4x8xf64>
        %370 = vector.extract %329[2, 4, 0] : f64 from vector<4x8x1xf64>
        %371 = vector.insert %370, %369 [2, 4] : f64 into vector<4x8xf64>
        %372 = vector.extract %329[2, 5, 0] : f64 from vector<4x8x1xf64>
        %373 = vector.insert %372, %371 [2, 5] : f64 into vector<4x8xf64>
        %374 = vector.extract %329[2, 6, 0] : f64 from vector<4x8x1xf64>
        %375 = vector.insert %374, %373 [2, 6] : f64 into vector<4x8xf64>
        %376 = vector.extract %329[2, 7, 0] : f64 from vector<4x8x1xf64>
        %377 = vector.insert %376, %375 [2, 7] : f64 into vector<4x8xf64>
        %378 = vector.extract %329[3, 0, 0] : f64 from vector<4x8x1xf64>
        %379 = vector.insert %378, %377 [3, 0] : f64 into vector<4x8xf64>
        %380 = vector.extract %329[3, 1, 0] : f64 from vector<4x8x1xf64>
        %381 = vector.insert %380, %379 [3, 1] : f64 into vector<4x8xf64>
        %382 = vector.extract %329[3, 2, 0] : f64 from vector<4x8x1xf64>
        %383 = vector.insert %382, %381 [3, 2] : f64 into vector<4x8xf64>
        %384 = vector.extract %329[3, 3, 0] : f64 from vector<4x8x1xf64>
        %385 = vector.insert %384, %383 [3, 3] : f64 into vector<4x8xf64>
        %386 = vector.extract %329[3, 4, 0] : f64 from vector<4x8x1xf64>
        %387 = vector.insert %386, %385 [3, 4] : f64 into vector<4x8xf64>
        %388 = vector.extract %329[3, 5, 0] : f64 from vector<4x8x1xf64>
        %389 = vector.insert %388, %387 [3, 5] : f64 into vector<4x8xf64>
        %390 = vector.extract %329[3, 6, 0] : f64 from vector<4x8x1xf64>
        %391 = vector.insert %390, %389 [3, 6] : f64 into vector<4x8xf64>
        %392 = vector.extract %329[3, 7, 0] : f64 from vector<4x8x1xf64>
        %393 = vector.insert %392, %391 [3, 7] : f64 into vector<4x8xf64>
        %394 = arith.addf %arg15, %393 : vector<4x8xf64>
        scf.yield %277, %394 : vector<4x8xf64>, vector<4x8xf64>
      }
      %15 = arith.mulf %0, %14#1 : vector<4x8xf64>
      vector.transfer_write %15, %subview_12[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64, strided<[20, 1], offset: ?>>
      %16 = vector.transfer_read %subview_11[%c0, %c0], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x8xf64>
      %17 = arith.mulf %14#1, %16 : vector<4x8xf64>
      %18 = vector.extract %17[0] : vector<8xf64> from vector<4x8xf64>
      %19 = arith.addf %18, %cst_0 : vector<8xf64>
      %20 = vector.extract %17[1] : vector<8xf64> from vector<4x8xf64>
      %21 = arith.addf %20, %19 : vector<8xf64>
      %22 = vector.extract %17[2] : vector<8xf64> from vector<4x8xf64>
      %23 = arith.addf %22, %21 : vector<8xf64>
      %24 = vector.extract %17[3] : vector<8xf64> from vector<4x8xf64>
      %25 = arith.addf %24, %23 : vector<8xf64>
      %26 = vector.reduction <add>, %25, %cst_7 : vector<8xf64> into f64
      %27 = arith.mulf %0, %14#0 : vector<4x8xf64>
      vector.transfer_write %27, %subview_12[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64, strided<[20, 1], offset: ?>>
      %28 = vector.transfer_read %subview_11[%c0, %c8], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x8xf64>
      %29 = arith.mulf %14#0, %28 : vector<4x8xf64>
      %30 = vector.extract %29[0] : vector<8xf64> from vector<4x8xf64>
      %31 = arith.addf %30, %cst_0 : vector<8xf64>
      %32 = vector.extract %29[1] : vector<8xf64> from vector<4x8xf64>
      %33 = arith.addf %32, %31 : vector<8xf64>
      %34 = vector.extract %29[2] : vector<8xf64> from vector<4x8xf64>
      %35 = arith.addf %34, %33 : vector<8xf64>
      %36 = vector.extract %29[3] : vector<8xf64> from vector<4x8xf64>
      %37 = arith.addf %36, %35 : vector<8xf64>
      %38 = vector.reduction <add>, %37, %26 : vector<8xf64> into f64
      %39 = vector.splat %6 : vector<4xf64>
      %40 = vector.splat %7 : vector<4xf64>
      %41 = vector.splat %8 : vector<4xf64>
      %42 = vector.splat %9 : vector<4xf64>
      %43 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst_1) -> (vector<4x4xf64>) {
        %59 = vector.transfer_read %subview[%arg13, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %60 = vector.transfer_read %subview_8[%arg13, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %61 = vector.transfer_read %subview_9[%arg13, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %62 = vector.transfer_read %subview_10[%arg13, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %63 = arith.mulf %39, %59 fastmath<contract> : vector<4xf64>
        %64 = arith.mulf %40, %60 fastmath<contract> : vector<4xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<4xf64>
        %66 = arith.mulf %41, %61 fastmath<contract> : vector<4xf64>
        %67 = arith.mulf %42, %62 fastmath<contract> : vector<4xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<4xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<4xf64>
        %70 = vector.transfer_read %subview_11[%c0, %arg13], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_5 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
        %73 = vector.extract %70[1] : vector<1xf64> from vector<4x1xf64>
        %74 = vector.insert_strided_slice %73, %72 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
        %75 = vector.extract %70[2] : vector<1xf64> from vector<4x1xf64>
        %76 = vector.insert_strided_slice %75, %74 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
        %77 = vector.extract %70[3] : vector<1xf64> from vector<4x1xf64>
        %78 = vector.insert_strided_slice %77, %76 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
        %79 = vector.insert_strided_slice %71, %78 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
        %80 = vector.insert_strided_slice %73, %79 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
        %81 = vector.insert_strided_slice %75, %80 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
        %82 = vector.insert_strided_slice %77, %81 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
        %83 = vector.insert_strided_slice %71, %82 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
        %84 = vector.insert_strided_slice %73, %83 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
        %85 = vector.insert_strided_slice %75, %84 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
        %86 = vector.insert_strided_slice %77, %85 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
        %87 = vector.insert_strided_slice %71, %86 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
        %88 = vector.insert_strided_slice %73, %87 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
        %89 = vector.insert_strided_slice %75, %88 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
        %90 = vector.insert_strided_slice %77, %89 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
        %91 = vector.shuffle %90, %90 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
        %92 = vector.extract_strided_slice %91 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %93 = vector.insert %92, %cst_6 [0, 0] : vector<1xf64> into vector<4x4x1xf64>
        %94 = vector.extract_strided_slice %91 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %95 = vector.insert %94, %93 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
        %96 = vector.extract_strided_slice %91 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %97 = vector.insert %96, %95 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
        %98 = vector.extract_strided_slice %91 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %99 = vector.insert %98, %97 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
        %100 = vector.extract_strided_slice %91 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %101 = vector.insert %100, %99 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
        %102 = vector.extract_strided_slice %91 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %103 = vector.insert %102, %101 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
        %104 = vector.extract_strided_slice %91 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %105 = vector.insert %104, %103 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
        %106 = vector.extract_strided_slice %91 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %107 = vector.insert %106, %105 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
        %108 = vector.extract_strided_slice %91 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %109 = vector.insert %108, %107 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
        %110 = vector.extract_strided_slice %91 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %111 = vector.insert %110, %109 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
        %112 = vector.extract_strided_slice %91 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %113 = vector.insert %112, %111 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
        %114 = vector.extract_strided_slice %91 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %115 = vector.insert %114, %113 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
        %116 = vector.extract_strided_slice %91 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %117 = vector.insert %116, %115 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
        %118 = vector.extract_strided_slice %91 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %119 = vector.insert %118, %117 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
        %120 = vector.extract_strided_slice %91 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %121 = vector.insert %120, %119 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
        %122 = vector.extract_strided_slice %91 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %123 = vector.insert %122, %121 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
        %124 = vector.extract %69[0] : f64 from vector<4xf64>
        %125 = vector.insert %124, %cst_6 [0, 0, 0] : f64 into vector<4x4x1xf64>
        %126 = vector.extract %69[1] : f64 from vector<4xf64>
        %127 = vector.insert %126, %125 [0, 1, 0] : f64 into vector<4x4x1xf64>
        %128 = vector.extract %69[2] : f64 from vector<4xf64>
        %129 = vector.insert %128, %127 [0, 2, 0] : f64 into vector<4x4x1xf64>
        %130 = vector.extract %69[3] : f64 from vector<4xf64>
        %131 = vector.insert %130, %129 [0, 3, 0] : f64 into vector<4x4x1xf64>
        %132 = vector.insert %124, %131 [1, 0, 0] : f64 into vector<4x4x1xf64>
        %133 = vector.insert %126, %132 [1, 1, 0] : f64 into vector<4x4x1xf64>
        %134 = vector.insert %128, %133 [1, 2, 0] : f64 into vector<4x4x1xf64>
        %135 = vector.insert %130, %134 [1, 3, 0] : f64 into vector<4x4x1xf64>
        %136 = vector.insert %124, %135 [2, 0, 0] : f64 into vector<4x4x1xf64>
        %137 = vector.insert %126, %136 [2, 1, 0] : f64 into vector<4x4x1xf64>
        %138 = vector.insert %128, %137 [2, 2, 0] : f64 into vector<4x4x1xf64>
        %139 = vector.insert %130, %138 [2, 3, 0] : f64 into vector<4x4x1xf64>
        %140 = vector.insert %124, %139 [3, 0, 0] : f64 into vector<4x4x1xf64>
        %141 = vector.insert %126, %140 [3, 1, 0] : f64 into vector<4x4x1xf64>
        %142 = vector.insert %128, %141 [3, 2, 0] : f64 into vector<4x4x1xf64>
        %143 = vector.insert %130, %142 [3, 3, 0] : f64 into vector<4x4x1xf64>
        %144 = arith.mulf %123, %143 : vector<4x4x1xf64>
        %145 = vector.extract %144[0, 0, 0] : f64 from vector<4x4x1xf64>
        %146 = vector.insert %145, %cst_1 [0, 0] : f64 into vector<4x4xf64>
        %147 = vector.extract %144[0, 1, 0] : f64 from vector<4x4x1xf64>
        %148 = vector.insert %147, %146 [0, 1] : f64 into vector<4x4xf64>
        %149 = vector.extract %144[0, 2, 0] : f64 from vector<4x4x1xf64>
        %150 = vector.insert %149, %148 [0, 2] : f64 into vector<4x4xf64>
        %151 = vector.extract %144[0, 3, 0] : f64 from vector<4x4x1xf64>
        %152 = vector.insert %151, %150 [0, 3] : f64 into vector<4x4xf64>
        %153 = vector.extract %144[1, 0, 0] : f64 from vector<4x4x1xf64>
        %154 = vector.insert %153, %152 [1, 0] : f64 into vector<4x4xf64>
        %155 = vector.extract %144[1, 1, 0] : f64 from vector<4x4x1xf64>
        %156 = vector.insert %155, %154 [1, 1] : f64 into vector<4x4xf64>
        %157 = vector.extract %144[1, 2, 0] : f64 from vector<4x4x1xf64>
        %158 = vector.insert %157, %156 [1, 2] : f64 into vector<4x4xf64>
        %159 = vector.extract %144[1, 3, 0] : f64 from vector<4x4x1xf64>
        %160 = vector.insert %159, %158 [1, 3] : f64 into vector<4x4xf64>
        %161 = vector.extract %144[2, 0, 0] : f64 from vector<4x4x1xf64>
        %162 = vector.insert %161, %160 [2, 0] : f64 into vector<4x4xf64>
        %163 = vector.extract %144[2, 1, 0] : f64 from vector<4x4x1xf64>
        %164 = vector.insert %163, %162 [2, 1] : f64 into vector<4x4xf64>
        %165 = vector.extract %144[2, 2, 0] : f64 from vector<4x4x1xf64>
        %166 = vector.insert %165, %164 [2, 2] : f64 into vector<4x4xf64>
        %167 = vector.extract %144[2, 3, 0] : f64 from vector<4x4x1xf64>
        %168 = vector.insert %167, %166 [2, 3] : f64 into vector<4x4xf64>
        %169 = vector.extract %144[3, 0, 0] : f64 from vector<4x4x1xf64>
        %170 = vector.insert %169, %168 [3, 0] : f64 into vector<4x4xf64>
        %171 = vector.extract %144[3, 1, 0] : f64 from vector<4x4x1xf64>
        %172 = vector.insert %171, %170 [3, 1] : f64 into vector<4x4xf64>
        %173 = vector.extract %144[3, 2, 0] : f64 from vector<4x4x1xf64>
        %174 = vector.insert %173, %172 [3, 2] : f64 into vector<4x4xf64>
        %175 = vector.extract %144[3, 3, 0] : f64 from vector<4x4x1xf64>
        %176 = vector.insert %175, %174 [3, 3] : f64 into vector<4x4xf64>
        %177 = arith.addf %arg14, %176 : vector<4x4xf64>
        scf.yield %177 : vector<4x4xf64>
      }
      %44 = arith.mulf %1, %43 : vector<4x4xf64>
      vector.transfer_write %44, %subview_12[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, memref<4x20xf64, strided<[20, 1], offset: ?>>
      %45 = vector.transfer_read %subview_11[%c0, %c16], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x4xf64>
      %46 = arith.mulf %43, %45 : vector<4x4xf64>
      %47 = vector.extract %46[0] : vector<4xf64> from vector<4x4xf64>
      %48 = arith.addf %47, %cst_2 : vector<4xf64>
      %49 = vector.extract %46[1] : vector<4xf64> from vector<4x4xf64>
      %50 = arith.addf %49, %48 : vector<4xf64>
      %51 = vector.extract %46[2] : vector<4xf64> from vector<4x4xf64>
      %52 = arith.addf %51, %50 : vector<4xf64>
      %53 = vector.extract %46[3] : vector<4xf64> from vector<4x4xf64>
      %54 = arith.addf %53, %52 : vector<4xf64>
      %55 = vector.reduction <add>, %54, %38 : vector<4xf64> into f64
      %56 = vector.splat %55 : vector<f64>
      vector.transfer_write %56, %alloca[] : vector<f64>, memref<f64>
      %57 = memref.load %alloca[] : memref<f64>
      %58 = arith.addf %arg12, %57 : f64
      scf.yield %58 : f64
    }
    return %2 : f64
  }
  func.func @vdw_batch_b2_eo(%arg0: memref<65536x20x20xf64>, %arg1: memref<65536x20x20xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<16x4x20xf64>, %arg8: index) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_6 = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_7 = arith.constant 0.000000e+00 : f64
    %0 = scf.for %arg9 = %c0 to %arg8 step %c1 iter_args(%arg10 = %cst_7) -> (f64) {
      %1 = memref.load %arg2[%arg9] : memref<16xi64>
      %2 = arith.index_cast %1 : i64 to index
      %3 = arith.addi %2, %c1 : index
      %subview = memref.subview %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_8 = memref.subview %arg0[%3, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_9 = memref.subview %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_10 = memref.subview %arg1[%3, 0, 0] [1, 20, 20] [1, 1, 1] : memref<65536x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_11 = memref.subview %arg7[%arg9, 0, 0] [1, 4, 20] [1, 1, 1] : memref<16x4x20xf64> to memref<4x20xf64, strided<[20, 1], offset: ?>>
      %4 = memref.load %arg3[%arg9] : memref<16xf64>
      %5 = memref.load %arg4[%arg9] : memref<16xf64>
      %6 = memref.load %arg5[%arg9] : memref<16xf64>
      %7 = memref.load %arg6[%arg9] : memref<16xf64>
      %alloca = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %8 = vector.splat %4 : vector<8xf64>
      %9 = vector.splat %5 : vector<8xf64>
      %10 = vector.splat %6 : vector<8xf64>
      %11 = vector.splat %7 : vector<8xf64>
      %12:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst, %arg13 = %cst) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %54 = vector.transfer_read %subview[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %55 = vector.transfer_read %subview_8[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %56 = vector.transfer_read %subview_9[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %57 = vector.transfer_read %subview_10[%arg11, %c8], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %58 = arith.mulf %8, %54 fastmath<contract> : vector<8xf64>
        %59 = arith.mulf %9, %55 fastmath<contract> : vector<8xf64>
        %60 = arith.addf %58, %59 fastmath<contract> : vector<8xf64>
        %61 = arith.mulf %10, %56 fastmath<contract> : vector<8xf64>
        %62 = arith.mulf %11, %57 fastmath<contract> : vector<8xf64>
        %63 = arith.addf %61, %62 fastmath<contract> : vector<8xf64>
        %64 = arith.addf %60, %63 fastmath<contract> : vector<8xf64>
        %65 = vector.transfer_read %subview_11[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x1xf64>
        %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
        %67 = vector.insert_strided_slice %66, %cst_3 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
        %68 = vector.extract %65[1] : vector<1xf64> from vector<4x1xf64>
        %69 = vector.insert_strided_slice %68, %67 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
        %70 = vector.extract %65[2] : vector<1xf64> from vector<4x1xf64>
        %71 = vector.insert_strided_slice %70, %69 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
        %72 = vector.extract %65[3] : vector<1xf64> from vector<4x1xf64>
        %73 = vector.insert_strided_slice %72, %71 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
        %74 = vector.insert_strided_slice %66, %73 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
        %75 = vector.insert_strided_slice %68, %74 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
        %76 = vector.insert_strided_slice %70, %75 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
        %77 = vector.insert_strided_slice %72, %76 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
        %78 = vector.insert_strided_slice %66, %77 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
        %79 = vector.insert_strided_slice %68, %78 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
        %80 = vector.insert_strided_slice %70, %79 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
        %81 = vector.insert_strided_slice %72, %80 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
        %82 = vector.insert_strided_slice %66, %81 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
        %83 = vector.insert_strided_slice %68, %82 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
        %84 = vector.insert_strided_slice %70, %83 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
        %85 = vector.insert_strided_slice %72, %84 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
        %86 = vector.insert_strided_slice %66, %85 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
        %87 = vector.insert_strided_slice %68, %86 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
        %88 = vector.insert_strided_slice %70, %87 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
        %89 = vector.insert_strided_slice %72, %88 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
        %90 = vector.insert_strided_slice %66, %89 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
        %91 = vector.insert_strided_slice %68, %90 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
        %92 = vector.insert_strided_slice %70, %91 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
        %93 = vector.insert_strided_slice %72, %92 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
        %94 = vector.insert_strided_slice %66, %93 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
        %95 = vector.insert_strided_slice %68, %94 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
        %96 = vector.insert_strided_slice %70, %95 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
        %97 = vector.insert_strided_slice %72, %96 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
        %98 = vector.insert_strided_slice %66, %97 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
        %99 = vector.insert_strided_slice %68, %98 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
        %100 = vector.insert_strided_slice %70, %99 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
        %101 = vector.insert_strided_slice %72, %100 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
        %102 = vector.shuffle %101, %101 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
        %103 = vector.extract_strided_slice %102 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %104 = vector.insert %103, %cst_4 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
        %105 = vector.extract_strided_slice %102 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %106 = vector.insert %105, %104 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
        %107 = vector.extract_strided_slice %102 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %108 = vector.insert %107, %106 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
        %109 = vector.extract_strided_slice %102 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %110 = vector.insert %109, %108 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
        %111 = vector.extract_strided_slice %102 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %112 = vector.insert %111, %110 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
        %113 = vector.extract_strided_slice %102 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %114 = vector.insert %113, %112 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
        %115 = vector.extract_strided_slice %102 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %116 = vector.insert %115, %114 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
        %117 = vector.extract_strided_slice %102 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %118 = vector.insert %117, %116 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
        %119 = vector.extract_strided_slice %102 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %120 = vector.insert %119, %118 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
        %121 = vector.extract_strided_slice %102 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %122 = vector.insert %121, %120 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
        %123 = vector.extract_strided_slice %102 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %124 = vector.insert %123, %122 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
        %125 = vector.extract_strided_slice %102 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %126 = vector.insert %125, %124 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
        %127 = vector.extract_strided_slice %102 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %128 = vector.insert %127, %126 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
        %129 = vector.extract_strided_slice %102 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %130 = vector.insert %129, %128 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
        %131 = vector.extract_strided_slice %102 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %132 = vector.insert %131, %130 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
        %133 = vector.extract_strided_slice %102 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %134 = vector.insert %133, %132 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
        %135 = vector.extract_strided_slice %102 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %136 = vector.insert %135, %134 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
        %137 = vector.extract_strided_slice %102 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %138 = vector.insert %137, %136 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
        %139 = vector.extract_strided_slice %102 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %140 = vector.insert %139, %138 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
        %141 = vector.extract_strided_slice %102 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %142 = vector.insert %141, %140 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
        %143 = vector.extract_strided_slice %102 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %144 = vector.insert %143, %142 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
        %145 = vector.extract_strided_slice %102 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %146 = vector.insert %145, %144 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
        %147 = vector.extract_strided_slice %102 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %148 = vector.insert %147, %146 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
        %149 = vector.extract_strided_slice %102 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %150 = vector.insert %149, %148 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
        %151 = vector.extract_strided_slice %102 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %152 = vector.insert %151, %150 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
        %153 = vector.extract_strided_slice %102 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %154 = vector.insert %153, %152 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
        %155 = vector.extract_strided_slice %102 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %156 = vector.insert %155, %154 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
        %157 = vector.extract_strided_slice %102 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %158 = vector.insert %157, %156 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
        %159 = vector.extract_strided_slice %102 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %160 = vector.insert %159, %158 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
        %161 = vector.extract_strided_slice %102 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %162 = vector.insert %161, %160 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
        %163 = vector.extract_strided_slice %102 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %164 = vector.insert %163, %162 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
        %165 = vector.extract_strided_slice %102 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %166 = vector.insert %165, %164 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
        %167 = vector.extract %64[0] : f64 from vector<8xf64>
        %168 = vector.insert %167, %cst_4 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %169 = vector.extract %64[1] : f64 from vector<8xf64>
        %170 = vector.insert %169, %168 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %171 = vector.extract %64[2] : f64 from vector<8xf64>
        %172 = vector.insert %171, %170 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %173 = vector.extract %64[3] : f64 from vector<8xf64>
        %174 = vector.insert %173, %172 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %175 = vector.extract %64[4] : f64 from vector<8xf64>
        %176 = vector.insert %175, %174 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %177 = vector.extract %64[5] : f64 from vector<8xf64>
        %178 = vector.insert %177, %176 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %179 = vector.extract %64[6] : f64 from vector<8xf64>
        %180 = vector.insert %179, %178 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %181 = vector.extract %64[7] : f64 from vector<8xf64>
        %182 = vector.insert %181, %180 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %183 = vector.insert %167, %182 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %184 = vector.insert %169, %183 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %185 = vector.insert %171, %184 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %186 = vector.insert %173, %185 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %187 = vector.insert %175, %186 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %188 = vector.insert %177, %187 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %189 = vector.insert %179, %188 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %190 = vector.insert %181, %189 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %191 = vector.insert %167, %190 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %192 = vector.insert %169, %191 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %193 = vector.insert %171, %192 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %194 = vector.insert %173, %193 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %195 = vector.insert %175, %194 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %196 = vector.insert %177, %195 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %197 = vector.insert %179, %196 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %198 = vector.insert %181, %197 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %199 = vector.insert %167, %198 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %200 = vector.insert %169, %199 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %201 = vector.insert %171, %200 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %202 = vector.insert %173, %201 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %203 = vector.insert %175, %202 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %204 = vector.insert %177, %203 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %205 = vector.insert %179, %204 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %206 = vector.insert %181, %205 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %207 = arith.mulf %166, %206 : vector<4x8x1xf64>
        %208 = vector.extract %207[0, 0, 0] : f64 from vector<4x8x1xf64>
        %209 = vector.insert %208, %cst [0, 0] : f64 into vector<4x8xf64>
        %210 = vector.extract %207[0, 1, 0] : f64 from vector<4x8x1xf64>
        %211 = vector.insert %210, %209 [0, 1] : f64 into vector<4x8xf64>
        %212 = vector.extract %207[0, 2, 0] : f64 from vector<4x8x1xf64>
        %213 = vector.insert %212, %211 [0, 2] : f64 into vector<4x8xf64>
        %214 = vector.extract %207[0, 3, 0] : f64 from vector<4x8x1xf64>
        %215 = vector.insert %214, %213 [0, 3] : f64 into vector<4x8xf64>
        %216 = vector.extract %207[0, 4, 0] : f64 from vector<4x8x1xf64>
        %217 = vector.insert %216, %215 [0, 4] : f64 into vector<4x8xf64>
        %218 = vector.extract %207[0, 5, 0] : f64 from vector<4x8x1xf64>
        %219 = vector.insert %218, %217 [0, 5] : f64 into vector<4x8xf64>
        %220 = vector.extract %207[0, 6, 0] : f64 from vector<4x8x1xf64>
        %221 = vector.insert %220, %219 [0, 6] : f64 into vector<4x8xf64>
        %222 = vector.extract %207[0, 7, 0] : f64 from vector<4x8x1xf64>
        %223 = vector.insert %222, %221 [0, 7] : f64 into vector<4x8xf64>
        %224 = vector.extract %207[1, 0, 0] : f64 from vector<4x8x1xf64>
        %225 = vector.insert %224, %223 [1, 0] : f64 into vector<4x8xf64>
        %226 = vector.extract %207[1, 1, 0] : f64 from vector<4x8x1xf64>
        %227 = vector.insert %226, %225 [1, 1] : f64 into vector<4x8xf64>
        %228 = vector.extract %207[1, 2, 0] : f64 from vector<4x8x1xf64>
        %229 = vector.insert %228, %227 [1, 2] : f64 into vector<4x8xf64>
        %230 = vector.extract %207[1, 3, 0] : f64 from vector<4x8x1xf64>
        %231 = vector.insert %230, %229 [1, 3] : f64 into vector<4x8xf64>
        %232 = vector.extract %207[1, 4, 0] : f64 from vector<4x8x1xf64>
        %233 = vector.insert %232, %231 [1, 4] : f64 into vector<4x8xf64>
        %234 = vector.extract %207[1, 5, 0] : f64 from vector<4x8x1xf64>
        %235 = vector.insert %234, %233 [1, 5] : f64 into vector<4x8xf64>
        %236 = vector.extract %207[1, 6, 0] : f64 from vector<4x8x1xf64>
        %237 = vector.insert %236, %235 [1, 6] : f64 into vector<4x8xf64>
        %238 = vector.extract %207[1, 7, 0] : f64 from vector<4x8x1xf64>
        %239 = vector.insert %238, %237 [1, 7] : f64 into vector<4x8xf64>
        %240 = vector.extract %207[2, 0, 0] : f64 from vector<4x8x1xf64>
        %241 = vector.insert %240, %239 [2, 0] : f64 into vector<4x8xf64>
        %242 = vector.extract %207[2, 1, 0] : f64 from vector<4x8x1xf64>
        %243 = vector.insert %242, %241 [2, 1] : f64 into vector<4x8xf64>
        %244 = vector.extract %207[2, 2, 0] : f64 from vector<4x8x1xf64>
        %245 = vector.insert %244, %243 [2, 2] : f64 into vector<4x8xf64>
        %246 = vector.extract %207[2, 3, 0] : f64 from vector<4x8x1xf64>
        %247 = vector.insert %246, %245 [2, 3] : f64 into vector<4x8xf64>
        %248 = vector.extract %207[2, 4, 0] : f64 from vector<4x8x1xf64>
        %249 = vector.insert %248, %247 [2, 4] : f64 into vector<4x8xf64>
        %250 = vector.extract %207[2, 5, 0] : f64 from vector<4x8x1xf64>
        %251 = vector.insert %250, %249 [2, 5] : f64 into vector<4x8xf64>
        %252 = vector.extract %207[2, 6, 0] : f64 from vector<4x8x1xf64>
        %253 = vector.insert %252, %251 [2, 6] : f64 into vector<4x8xf64>
        %254 = vector.extract %207[2, 7, 0] : f64 from vector<4x8x1xf64>
        %255 = vector.insert %254, %253 [2, 7] : f64 into vector<4x8xf64>
        %256 = vector.extract %207[3, 0, 0] : f64 from vector<4x8x1xf64>
        %257 = vector.insert %256, %255 [3, 0] : f64 into vector<4x8xf64>
        %258 = vector.extract %207[3, 1, 0] : f64 from vector<4x8x1xf64>
        %259 = vector.insert %258, %257 [3, 1] : f64 into vector<4x8xf64>
        %260 = vector.extract %207[3, 2, 0] : f64 from vector<4x8x1xf64>
        %261 = vector.insert %260, %259 [3, 2] : f64 into vector<4x8xf64>
        %262 = vector.extract %207[3, 3, 0] : f64 from vector<4x8x1xf64>
        %263 = vector.insert %262, %261 [3, 3] : f64 into vector<4x8xf64>
        %264 = vector.extract %207[3, 4, 0] : f64 from vector<4x8x1xf64>
        %265 = vector.insert %264, %263 [3, 4] : f64 into vector<4x8xf64>
        %266 = vector.extract %207[3, 5, 0] : f64 from vector<4x8x1xf64>
        %267 = vector.insert %266, %265 [3, 5] : f64 into vector<4x8xf64>
        %268 = vector.extract %207[3, 6, 0] : f64 from vector<4x8x1xf64>
        %269 = vector.insert %268, %267 [3, 6] : f64 into vector<4x8xf64>
        %270 = vector.extract %207[3, 7, 0] : f64 from vector<4x8x1xf64>
        %271 = vector.insert %270, %269 [3, 7] : f64 into vector<4x8xf64>
        %272 = arith.addf %arg12, %271 : vector<4x8xf64>
        %273 = vector.transfer_read %subview[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %274 = vector.transfer_read %subview_8[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %275 = vector.transfer_read %subview_9[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %276 = vector.transfer_read %subview_10[%arg11, %c0], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %277 = arith.mulf %8, %273 fastmath<contract> : vector<8xf64>
        %278 = arith.mulf %9, %274 fastmath<contract> : vector<8xf64>
        %279 = arith.addf %277, %278 fastmath<contract> : vector<8xf64>
        %280 = arith.mulf %10, %275 fastmath<contract> : vector<8xf64>
        %281 = arith.mulf %11, %276 fastmath<contract> : vector<8xf64>
        %282 = arith.addf %280, %281 fastmath<contract> : vector<8xf64>
        %283 = arith.addf %279, %282 fastmath<contract> : vector<8xf64>
        %284 = vector.extract %283[0] : f64 from vector<8xf64>
        %285 = vector.insert %284, %cst_4 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %286 = vector.extract %283[1] : f64 from vector<8xf64>
        %287 = vector.insert %286, %285 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %288 = vector.extract %283[2] : f64 from vector<8xf64>
        %289 = vector.insert %288, %287 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %290 = vector.extract %283[3] : f64 from vector<8xf64>
        %291 = vector.insert %290, %289 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %292 = vector.extract %283[4] : f64 from vector<8xf64>
        %293 = vector.insert %292, %291 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %294 = vector.extract %283[5] : f64 from vector<8xf64>
        %295 = vector.insert %294, %293 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %296 = vector.extract %283[6] : f64 from vector<8xf64>
        %297 = vector.insert %296, %295 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %298 = vector.extract %283[7] : f64 from vector<8xf64>
        %299 = vector.insert %298, %297 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %300 = vector.insert %284, %299 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %301 = vector.insert %286, %300 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %302 = vector.insert %288, %301 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %303 = vector.insert %290, %302 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %304 = vector.insert %292, %303 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %305 = vector.insert %294, %304 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %306 = vector.insert %296, %305 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %307 = vector.insert %298, %306 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %308 = vector.insert %284, %307 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %309 = vector.insert %286, %308 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %310 = vector.insert %288, %309 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %311 = vector.insert %290, %310 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %312 = vector.insert %292, %311 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %313 = vector.insert %294, %312 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %314 = vector.insert %296, %313 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %315 = vector.insert %298, %314 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %316 = vector.insert %284, %315 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %317 = vector.insert %286, %316 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %318 = vector.insert %288, %317 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %319 = vector.insert %290, %318 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %320 = vector.insert %292, %319 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %321 = vector.insert %294, %320 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %322 = vector.insert %296, %321 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %323 = vector.insert %298, %322 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %324 = arith.mulf %166, %323 : vector<4x8x1xf64>
        %325 = vector.extract %324[0, 0, 0] : f64 from vector<4x8x1xf64>
        %326 = vector.insert %325, %cst [0, 0] : f64 into vector<4x8xf64>
        %327 = vector.extract %324[0, 1, 0] : f64 from vector<4x8x1xf64>
        %328 = vector.insert %327, %326 [0, 1] : f64 into vector<4x8xf64>
        %329 = vector.extract %324[0, 2, 0] : f64 from vector<4x8x1xf64>
        %330 = vector.insert %329, %328 [0, 2] : f64 into vector<4x8xf64>
        %331 = vector.extract %324[0, 3, 0] : f64 from vector<4x8x1xf64>
        %332 = vector.insert %331, %330 [0, 3] : f64 into vector<4x8xf64>
        %333 = vector.extract %324[0, 4, 0] : f64 from vector<4x8x1xf64>
        %334 = vector.insert %333, %332 [0, 4] : f64 into vector<4x8xf64>
        %335 = vector.extract %324[0, 5, 0] : f64 from vector<4x8x1xf64>
        %336 = vector.insert %335, %334 [0, 5] : f64 into vector<4x8xf64>
        %337 = vector.extract %324[0, 6, 0] : f64 from vector<4x8x1xf64>
        %338 = vector.insert %337, %336 [0, 6] : f64 into vector<4x8xf64>
        %339 = vector.extract %324[0, 7, 0] : f64 from vector<4x8x1xf64>
        %340 = vector.insert %339, %338 [0, 7] : f64 into vector<4x8xf64>
        %341 = vector.extract %324[1, 0, 0] : f64 from vector<4x8x1xf64>
        %342 = vector.insert %341, %340 [1, 0] : f64 into vector<4x8xf64>
        %343 = vector.extract %324[1, 1, 0] : f64 from vector<4x8x1xf64>
        %344 = vector.insert %343, %342 [1, 1] : f64 into vector<4x8xf64>
        %345 = vector.extract %324[1, 2, 0] : f64 from vector<4x8x1xf64>
        %346 = vector.insert %345, %344 [1, 2] : f64 into vector<4x8xf64>
        %347 = vector.extract %324[1, 3, 0] : f64 from vector<4x8x1xf64>
        %348 = vector.insert %347, %346 [1, 3] : f64 into vector<4x8xf64>
        %349 = vector.extract %324[1, 4, 0] : f64 from vector<4x8x1xf64>
        %350 = vector.insert %349, %348 [1, 4] : f64 into vector<4x8xf64>
        %351 = vector.extract %324[1, 5, 0] : f64 from vector<4x8x1xf64>
        %352 = vector.insert %351, %350 [1, 5] : f64 into vector<4x8xf64>
        %353 = vector.extract %324[1, 6, 0] : f64 from vector<4x8x1xf64>
        %354 = vector.insert %353, %352 [1, 6] : f64 into vector<4x8xf64>
        %355 = vector.extract %324[1, 7, 0] : f64 from vector<4x8x1xf64>
        %356 = vector.insert %355, %354 [1, 7] : f64 into vector<4x8xf64>
        %357 = vector.extract %324[2, 0, 0] : f64 from vector<4x8x1xf64>
        %358 = vector.insert %357, %356 [2, 0] : f64 into vector<4x8xf64>
        %359 = vector.extract %324[2, 1, 0] : f64 from vector<4x8x1xf64>
        %360 = vector.insert %359, %358 [2, 1] : f64 into vector<4x8xf64>
        %361 = vector.extract %324[2, 2, 0] : f64 from vector<4x8x1xf64>
        %362 = vector.insert %361, %360 [2, 2] : f64 into vector<4x8xf64>
        %363 = vector.extract %324[2, 3, 0] : f64 from vector<4x8x1xf64>
        %364 = vector.insert %363, %362 [2, 3] : f64 into vector<4x8xf64>
        %365 = vector.extract %324[2, 4, 0] : f64 from vector<4x8x1xf64>
        %366 = vector.insert %365, %364 [2, 4] : f64 into vector<4x8xf64>
        %367 = vector.extract %324[2, 5, 0] : f64 from vector<4x8x1xf64>
        %368 = vector.insert %367, %366 [2, 5] : f64 into vector<4x8xf64>
        %369 = vector.extract %324[2, 6, 0] : f64 from vector<4x8x1xf64>
        %370 = vector.insert %369, %368 [2, 6] : f64 into vector<4x8xf64>
        %371 = vector.extract %324[2, 7, 0] : f64 from vector<4x8x1xf64>
        %372 = vector.insert %371, %370 [2, 7] : f64 into vector<4x8xf64>
        %373 = vector.extract %324[3, 0, 0] : f64 from vector<4x8x1xf64>
        %374 = vector.insert %373, %372 [3, 0] : f64 into vector<4x8xf64>
        %375 = vector.extract %324[3, 1, 0] : f64 from vector<4x8x1xf64>
        %376 = vector.insert %375, %374 [3, 1] : f64 into vector<4x8xf64>
        %377 = vector.extract %324[3, 2, 0] : f64 from vector<4x8x1xf64>
        %378 = vector.insert %377, %376 [3, 2] : f64 into vector<4x8xf64>
        %379 = vector.extract %324[3, 3, 0] : f64 from vector<4x8x1xf64>
        %380 = vector.insert %379, %378 [3, 3] : f64 into vector<4x8xf64>
        %381 = vector.extract %324[3, 4, 0] : f64 from vector<4x8x1xf64>
        %382 = vector.insert %381, %380 [3, 4] : f64 into vector<4x8xf64>
        %383 = vector.extract %324[3, 5, 0] : f64 from vector<4x8x1xf64>
        %384 = vector.insert %383, %382 [3, 5] : f64 into vector<4x8xf64>
        %385 = vector.extract %324[3, 6, 0] : f64 from vector<4x8x1xf64>
        %386 = vector.insert %385, %384 [3, 6] : f64 into vector<4x8xf64>
        %387 = vector.extract %324[3, 7, 0] : f64 from vector<4x8x1xf64>
        %388 = vector.insert %387, %386 [3, 7] : f64 into vector<4x8xf64>
        %389 = arith.addf %arg13, %388 : vector<4x8xf64>
        scf.yield %272, %389 : vector<4x8xf64>, vector<4x8xf64>
      }
      %13 = vector.transfer_read %subview_11[%c0, %c0], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x8xf64>
      %14 = arith.mulf %12#1, %13 : vector<4x8xf64>
      %15 = vector.extract %14[0] : vector<8xf64> from vector<4x8xf64>
      %16 = arith.addf %15, %cst_0 : vector<8xf64>
      %17 = vector.extract %14[1] : vector<8xf64> from vector<4x8xf64>
      %18 = arith.addf %17, %16 : vector<8xf64>
      %19 = vector.extract %14[2] : vector<8xf64> from vector<4x8xf64>
      %20 = arith.addf %19, %18 : vector<8xf64>
      %21 = vector.extract %14[3] : vector<8xf64> from vector<4x8xf64>
      %22 = arith.addf %21, %20 : vector<8xf64>
      %23 = vector.reduction <add>, %22, %cst_7 : vector<8xf64> into f64
      %24 = vector.transfer_read %subview_11[%c0, %c8], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x8xf64>
      %25 = arith.mulf %12#0, %24 : vector<4x8xf64>
      %26 = vector.extract %25[0] : vector<8xf64> from vector<4x8xf64>
      %27 = arith.addf %26, %cst_0 : vector<8xf64>
      %28 = vector.extract %25[1] : vector<8xf64> from vector<4x8xf64>
      %29 = arith.addf %28, %27 : vector<8xf64>
      %30 = vector.extract %25[2] : vector<8xf64> from vector<4x8xf64>
      %31 = arith.addf %30, %29 : vector<8xf64>
      %32 = vector.extract %25[3] : vector<8xf64> from vector<4x8xf64>
      %33 = arith.addf %32, %31 : vector<8xf64>
      %34 = vector.reduction <add>, %33, %23 : vector<8xf64> into f64
      %35 = vector.splat %4 : vector<4xf64>
      %36 = vector.splat %5 : vector<4xf64>
      %37 = vector.splat %6 : vector<4xf64>
      %38 = vector.splat %7 : vector<4xf64>
      %39 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<4x4xf64>) {
        %54 = vector.transfer_read %subview[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %55 = vector.transfer_read %subview_8[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %56 = vector.transfer_read %subview_9[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %57 = vector.transfer_read %subview_10[%arg11, %c16], %cst_7 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %58 = arith.mulf %35, %54 fastmath<contract> : vector<4xf64>
        %59 = arith.mulf %36, %55 fastmath<contract> : vector<4xf64>
        %60 = arith.addf %58, %59 fastmath<contract> : vector<4xf64>
        %61 = arith.mulf %37, %56 fastmath<contract> : vector<4xf64>
        %62 = arith.mulf %38, %57 fastmath<contract> : vector<4xf64>
        %63 = arith.addf %61, %62 fastmath<contract> : vector<4xf64>
        %64 = arith.addf %60, %63 fastmath<contract> : vector<4xf64>
        %65 = vector.transfer_read %subview_11[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x1xf64>
        %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
        %67 = vector.insert_strided_slice %66, %cst_5 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
        %68 = vector.extract %65[1] : vector<1xf64> from vector<4x1xf64>
        %69 = vector.insert_strided_slice %68, %67 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
        %70 = vector.extract %65[2] : vector<1xf64> from vector<4x1xf64>
        %71 = vector.insert_strided_slice %70, %69 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
        %72 = vector.extract %65[3] : vector<1xf64> from vector<4x1xf64>
        %73 = vector.insert_strided_slice %72, %71 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
        %74 = vector.insert_strided_slice %66, %73 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
        %75 = vector.insert_strided_slice %68, %74 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
        %76 = vector.insert_strided_slice %70, %75 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
        %77 = vector.insert_strided_slice %72, %76 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
        %78 = vector.insert_strided_slice %66, %77 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
        %79 = vector.insert_strided_slice %68, %78 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
        %80 = vector.insert_strided_slice %70, %79 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
        %81 = vector.insert_strided_slice %72, %80 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
        %82 = vector.insert_strided_slice %66, %81 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
        %83 = vector.insert_strided_slice %68, %82 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
        %84 = vector.insert_strided_slice %70, %83 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
        %85 = vector.insert_strided_slice %72, %84 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
        %86 = vector.shuffle %85, %85 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
        %87 = vector.extract_strided_slice %86 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %88 = vector.insert %87, %cst_6 [0, 0] : vector<1xf64> into vector<4x4x1xf64>
        %89 = vector.extract_strided_slice %86 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %90 = vector.insert %89, %88 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
        %91 = vector.extract_strided_slice %86 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %92 = vector.insert %91, %90 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
        %93 = vector.extract_strided_slice %86 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %94 = vector.insert %93, %92 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
        %95 = vector.extract_strided_slice %86 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %96 = vector.insert %95, %94 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
        %97 = vector.extract_strided_slice %86 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %98 = vector.insert %97, %96 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
        %99 = vector.extract_strided_slice %86 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %100 = vector.insert %99, %98 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
        %101 = vector.extract_strided_slice %86 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %102 = vector.insert %101, %100 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
        %103 = vector.extract_strided_slice %86 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %104 = vector.insert %103, %102 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
        %105 = vector.extract_strided_slice %86 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %106 = vector.insert %105, %104 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
        %107 = vector.extract_strided_slice %86 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %108 = vector.insert %107, %106 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
        %109 = vector.extract_strided_slice %86 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %110 = vector.insert %109, %108 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
        %111 = vector.extract_strided_slice %86 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %112 = vector.insert %111, %110 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
        %113 = vector.extract_strided_slice %86 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %114 = vector.insert %113, %112 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
        %115 = vector.extract_strided_slice %86 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %116 = vector.insert %115, %114 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
        %117 = vector.extract_strided_slice %86 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %118 = vector.insert %117, %116 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
        %119 = vector.extract %64[0] : f64 from vector<4xf64>
        %120 = vector.insert %119, %cst_6 [0, 0, 0] : f64 into vector<4x4x1xf64>
        %121 = vector.extract %64[1] : f64 from vector<4xf64>
        %122 = vector.insert %121, %120 [0, 1, 0] : f64 into vector<4x4x1xf64>
        %123 = vector.extract %64[2] : f64 from vector<4xf64>
        %124 = vector.insert %123, %122 [0, 2, 0] : f64 into vector<4x4x1xf64>
        %125 = vector.extract %64[3] : f64 from vector<4xf64>
        %126 = vector.insert %125, %124 [0, 3, 0] : f64 into vector<4x4x1xf64>
        %127 = vector.insert %119, %126 [1, 0, 0] : f64 into vector<4x4x1xf64>
        %128 = vector.insert %121, %127 [1, 1, 0] : f64 into vector<4x4x1xf64>
        %129 = vector.insert %123, %128 [1, 2, 0] : f64 into vector<4x4x1xf64>
        %130 = vector.insert %125, %129 [1, 3, 0] : f64 into vector<4x4x1xf64>
        %131 = vector.insert %119, %130 [2, 0, 0] : f64 into vector<4x4x1xf64>
        %132 = vector.insert %121, %131 [2, 1, 0] : f64 into vector<4x4x1xf64>
        %133 = vector.insert %123, %132 [2, 2, 0] : f64 into vector<4x4x1xf64>
        %134 = vector.insert %125, %133 [2, 3, 0] : f64 into vector<4x4x1xf64>
        %135 = vector.insert %119, %134 [3, 0, 0] : f64 into vector<4x4x1xf64>
        %136 = vector.insert %121, %135 [3, 1, 0] : f64 into vector<4x4x1xf64>
        %137 = vector.insert %123, %136 [3, 2, 0] : f64 into vector<4x4x1xf64>
        %138 = vector.insert %125, %137 [3, 3, 0] : f64 into vector<4x4x1xf64>
        %139 = arith.mulf %118, %138 : vector<4x4x1xf64>
        %140 = vector.extract %139[0, 0, 0] : f64 from vector<4x4x1xf64>
        %141 = vector.insert %140, %cst_1 [0, 0] : f64 into vector<4x4xf64>
        %142 = vector.extract %139[0, 1, 0] : f64 from vector<4x4x1xf64>
        %143 = vector.insert %142, %141 [0, 1] : f64 into vector<4x4xf64>
        %144 = vector.extract %139[0, 2, 0] : f64 from vector<4x4x1xf64>
        %145 = vector.insert %144, %143 [0, 2] : f64 into vector<4x4xf64>
        %146 = vector.extract %139[0, 3, 0] : f64 from vector<4x4x1xf64>
        %147 = vector.insert %146, %145 [0, 3] : f64 into vector<4x4xf64>
        %148 = vector.extract %139[1, 0, 0] : f64 from vector<4x4x1xf64>
        %149 = vector.insert %148, %147 [1, 0] : f64 into vector<4x4xf64>
        %150 = vector.extract %139[1, 1, 0] : f64 from vector<4x4x1xf64>
        %151 = vector.insert %150, %149 [1, 1] : f64 into vector<4x4xf64>
        %152 = vector.extract %139[1, 2, 0] : f64 from vector<4x4x1xf64>
        %153 = vector.insert %152, %151 [1, 2] : f64 into vector<4x4xf64>
        %154 = vector.extract %139[1, 3, 0] : f64 from vector<4x4x1xf64>
        %155 = vector.insert %154, %153 [1, 3] : f64 into vector<4x4xf64>
        %156 = vector.extract %139[2, 0, 0] : f64 from vector<4x4x1xf64>
        %157 = vector.insert %156, %155 [2, 0] : f64 into vector<4x4xf64>
        %158 = vector.extract %139[2, 1, 0] : f64 from vector<4x4x1xf64>
        %159 = vector.insert %158, %157 [2, 1] : f64 into vector<4x4xf64>
        %160 = vector.extract %139[2, 2, 0] : f64 from vector<4x4x1xf64>
        %161 = vector.insert %160, %159 [2, 2] : f64 into vector<4x4xf64>
        %162 = vector.extract %139[2, 3, 0] : f64 from vector<4x4x1xf64>
        %163 = vector.insert %162, %161 [2, 3] : f64 into vector<4x4xf64>
        %164 = vector.extract %139[3, 0, 0] : f64 from vector<4x4x1xf64>
        %165 = vector.insert %164, %163 [3, 0] : f64 into vector<4x4xf64>
        %166 = vector.extract %139[3, 1, 0] : f64 from vector<4x4x1xf64>
        %167 = vector.insert %166, %165 [3, 1] : f64 into vector<4x4xf64>
        %168 = vector.extract %139[3, 2, 0] : f64 from vector<4x4x1xf64>
        %169 = vector.insert %168, %167 [3, 2] : f64 into vector<4x4xf64>
        %170 = vector.extract %139[3, 3, 0] : f64 from vector<4x4x1xf64>
        %171 = vector.insert %170, %169 [3, 3] : f64 into vector<4x4xf64>
        %172 = arith.addf %arg12, %171 : vector<4x4xf64>
        scf.yield %172 : vector<4x4xf64>
      }
      %40 = vector.transfer_read %subview_11[%c0, %c16], %cst_7 {in_bounds = [true, true]} : memref<4x20xf64, strided<[20, 1], offset: ?>>, vector<4x4xf64>
      %41 = arith.mulf %39, %40 : vector<4x4xf64>
      %42 = vector.extract %41[0] : vector<4xf64> from vector<4x4xf64>
      %43 = arith.addf %42, %cst_2 : vector<4xf64>
      %44 = vector.extract %41[1] : vector<4xf64> from vector<4x4xf64>
      %45 = arith.addf %44, %43 : vector<4xf64>
      %46 = vector.extract %41[2] : vector<4xf64> from vector<4x4xf64>
      %47 = arith.addf %46, %45 : vector<4xf64>
      %48 = vector.extract %41[3] : vector<4xf64> from vector<4x4xf64>
      %49 = arith.addf %48, %47 : vector<4xf64>
      %50 = vector.reduction <add>, %49, %34 : vector<4xf64> into f64
      %51 = vector.splat %50 : vector<f64>
      vector.transfer_write %51, %alloca[] : vector<f64>, memref<f64>
      %52 = memref.load %alloca[] : memref<f64>
      %53 = arith.addf %arg10, %52 : f64
      scf.yield %53 : f64
    }
    return %0 : f64
  }
}

