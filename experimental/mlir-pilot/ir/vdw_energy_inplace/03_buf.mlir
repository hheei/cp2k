module {
  func.func @vdw_core_b2_full_pad24(%arg0: memref<20x24xf64>, %arg1: memref<20x24xf64>, %arg2: memref<20x24xf64>, %arg3: memref<20x24xf64>, %arg4: memref<4x24xf64>, %arg5: memref<4x24xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 attributes {pilot.pattern = "contraction_2cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<24xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
    vector.transfer_write %cst_2, %alloca[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
    %alloca_4 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %48 = vector.transfer_read %arg0[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg1[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg2[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %51 = vector.transfer_read %arg3[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %52 = arith.mulf %0, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.mulf %1, %49 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %2, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.mulf %3, %51 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<8xf64>
      %58 = arith.addf %54, %57 fastmath<contract> : vector<8xf64>
      %59 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
      %60 = vector.extract %59[0] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %59[1] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.extract %59[2] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.extract %59[3] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %60, %67 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %62, %68 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %64, %69 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %66, %70 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %60, %71 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %62, %72 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %64, %73 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %66, %74 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %60, %75 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %62, %76 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %64, %77 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %66, %78 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %60, %79 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %62, %80 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %64, %81 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %66, %82 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %60, %83 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %62, %84 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %64, %85 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %66, %86 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %60, %87 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %62, %88 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %64, %89 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %66, %90 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %60, %91 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %62, %92 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %64, %93 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %66, %94 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.shuffle %95, %95 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %97 = vector.extract_strided_slice %96 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %96 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %96 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %96 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %96 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %96 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %96 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %96 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %96 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %96 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %96 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %96 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %96 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %96 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %96 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %96 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %96 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %96 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %96 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %96 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %96 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %96 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %96 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %96 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %96 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %96 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %96 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %96 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %96 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %96 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract_strided_slice %96 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %158 = vector.insert %157, %156 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %159 = vector.extract_strided_slice %96 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %160 = vector.insert %159, %158 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %161 = vector.extract %58[0] : f64 from vector<8xf64>
      %162 = vector.insert %161, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %58[1] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %58[2] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %58[3] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %58[4] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %58[5] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.extract %58[6] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.extract %58[7] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %161, %176 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %163, %177 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %165, %178 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %167, %179 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %169, %180 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %171, %181 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %173, %182 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %175, %183 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %161, %184 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %163, %185 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %165, %186 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %167, %187 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %169, %188 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %171, %189 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %173, %190 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %175, %191 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %161, %192 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %163, %193 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %165, %194 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %167, %195 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %169, %196 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %171, %197 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %173, %198 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %175, %199 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %201 = arith.mulf %160, %200 : vector<4x8x1xf64>
      %202 = vector.extract %201[0, 0, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %204 = vector.extract %201[0, 1, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 1] : f64 into vector<4x8xf64>
      %206 = vector.extract %201[0, 2, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 2] : f64 into vector<4x8xf64>
      %208 = vector.extract %201[0, 3, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 3] : f64 into vector<4x8xf64>
      %210 = vector.extract %201[0, 4, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 4] : f64 into vector<4x8xf64>
      %212 = vector.extract %201[0, 5, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 5] : f64 into vector<4x8xf64>
      %214 = vector.extract %201[0, 6, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [0, 6] : f64 into vector<4x8xf64>
      %216 = vector.extract %201[0, 7, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [0, 7] : f64 into vector<4x8xf64>
      %218 = vector.extract %201[1, 0, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 0] : f64 into vector<4x8xf64>
      %220 = vector.extract %201[1, 1, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 1] : f64 into vector<4x8xf64>
      %222 = vector.extract %201[1, 2, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 2] : f64 into vector<4x8xf64>
      %224 = vector.extract %201[1, 3, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 3] : f64 into vector<4x8xf64>
      %226 = vector.extract %201[1, 4, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 4] : f64 into vector<4x8xf64>
      %228 = vector.extract %201[1, 5, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 5] : f64 into vector<4x8xf64>
      %230 = vector.extract %201[1, 6, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [1, 6] : f64 into vector<4x8xf64>
      %232 = vector.extract %201[1, 7, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [1, 7] : f64 into vector<4x8xf64>
      %234 = vector.extract %201[2, 0, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 0] : f64 into vector<4x8xf64>
      %236 = vector.extract %201[2, 1, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 1] : f64 into vector<4x8xf64>
      %238 = vector.extract %201[2, 2, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 2] : f64 into vector<4x8xf64>
      %240 = vector.extract %201[2, 3, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 3] : f64 into vector<4x8xf64>
      %242 = vector.extract %201[2, 4, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 4] : f64 into vector<4x8xf64>
      %244 = vector.extract %201[2, 5, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 5] : f64 into vector<4x8xf64>
      %246 = vector.extract %201[2, 6, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [2, 6] : f64 into vector<4x8xf64>
      %248 = vector.extract %201[2, 7, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [2, 7] : f64 into vector<4x8xf64>
      %250 = vector.extract %201[3, 0, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 0] : f64 into vector<4x8xf64>
      %252 = vector.extract %201[3, 1, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 1] : f64 into vector<4x8xf64>
      %254 = vector.extract %201[3, 2, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 2] : f64 into vector<4x8xf64>
      %256 = vector.extract %201[3, 3, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 3] : f64 into vector<4x8xf64>
      %258 = vector.extract %201[3, 4, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 4] : f64 into vector<4x8xf64>
      %260 = vector.extract %201[3, 5, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 5] : f64 into vector<4x8xf64>
      %262 = vector.extract %201[3, 6, 0] : f64 from vector<4x8x1xf64>
      %263 = vector.insert %262, %261 [3, 6] : f64 into vector<4x8xf64>
      %264 = vector.extract %201[3, 7, 0] : f64 from vector<4x8x1xf64>
      %265 = vector.insert %264, %263 [3, 7] : f64 into vector<4x8xf64>
      %266 = arith.addf %arg12, %265 : vector<4x8xf64>
      %267 = vector.transfer_read %arg0[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %268 = vector.transfer_read %arg1[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %269 = vector.transfer_read %arg2[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %270 = vector.transfer_read %arg3[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %271 = arith.mulf %0, %267 fastmath<contract> : vector<8xf64>
      %272 = arith.mulf %1, %268 fastmath<contract> : vector<8xf64>
      %273 = arith.addf %271, %272 fastmath<contract> : vector<8xf64>
      %274 = arith.mulf %2, %269 fastmath<contract> : vector<8xf64>
      %275 = arith.mulf %3, %270 fastmath<contract> : vector<8xf64>
      %276 = arith.addf %274, %275 fastmath<contract> : vector<8xf64>
      %277 = arith.addf %273, %276 fastmath<contract> : vector<8xf64>
      %278 = vector.extract %277[0] : f64 from vector<8xf64>
      %279 = vector.insert %278, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %280 = vector.extract %277[1] : f64 from vector<8xf64>
      %281 = vector.insert %280, %279 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %282 = vector.extract %277[2] : f64 from vector<8xf64>
      %283 = vector.insert %282, %281 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %284 = vector.extract %277[3] : f64 from vector<8xf64>
      %285 = vector.insert %284, %283 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %286 = vector.extract %277[4] : f64 from vector<8xf64>
      %287 = vector.insert %286, %285 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %288 = vector.extract %277[5] : f64 from vector<8xf64>
      %289 = vector.insert %288, %287 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %290 = vector.extract %277[6] : f64 from vector<8xf64>
      %291 = vector.insert %290, %289 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.extract %277[7] : f64 from vector<8xf64>
      %293 = vector.insert %292, %291 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %278, %293 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %280, %294 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %282, %295 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %284, %296 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %286, %297 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %288, %298 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %290, %299 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %292, %300 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %278, %301 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %280, %302 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %282, %303 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %284, %304 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %286, %305 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %288, %306 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %290, %307 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %292, %308 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %278, %309 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %280, %310 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %282, %311 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %284, %312 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %286, %313 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %288, %314 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %290, %315 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %317 = vector.insert %292, %316 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %318 = arith.mulf %160, %317 : vector<4x8x1xf64>
      %319 = vector.extract %318[0, 0, 0] : f64 from vector<4x8x1xf64>
      %320 = vector.insert %319, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %321 = vector.extract %318[0, 1, 0] : f64 from vector<4x8x1xf64>
      %322 = vector.insert %321, %320 [0, 1] : f64 into vector<4x8xf64>
      %323 = vector.extract %318[0, 2, 0] : f64 from vector<4x8x1xf64>
      %324 = vector.insert %323, %322 [0, 2] : f64 into vector<4x8xf64>
      %325 = vector.extract %318[0, 3, 0] : f64 from vector<4x8x1xf64>
      %326 = vector.insert %325, %324 [0, 3] : f64 into vector<4x8xf64>
      %327 = vector.extract %318[0, 4, 0] : f64 from vector<4x8x1xf64>
      %328 = vector.insert %327, %326 [0, 4] : f64 into vector<4x8xf64>
      %329 = vector.extract %318[0, 5, 0] : f64 from vector<4x8x1xf64>
      %330 = vector.insert %329, %328 [0, 5] : f64 into vector<4x8xf64>
      %331 = vector.extract %318[0, 6, 0] : f64 from vector<4x8x1xf64>
      %332 = vector.insert %331, %330 [0, 6] : f64 into vector<4x8xf64>
      %333 = vector.extract %318[0, 7, 0] : f64 from vector<4x8x1xf64>
      %334 = vector.insert %333, %332 [0, 7] : f64 into vector<4x8xf64>
      %335 = vector.extract %318[1, 0, 0] : f64 from vector<4x8x1xf64>
      %336 = vector.insert %335, %334 [1, 0] : f64 into vector<4x8xf64>
      %337 = vector.extract %318[1, 1, 0] : f64 from vector<4x8x1xf64>
      %338 = vector.insert %337, %336 [1, 1] : f64 into vector<4x8xf64>
      %339 = vector.extract %318[1, 2, 0] : f64 from vector<4x8x1xf64>
      %340 = vector.insert %339, %338 [1, 2] : f64 into vector<4x8xf64>
      %341 = vector.extract %318[1, 3, 0] : f64 from vector<4x8x1xf64>
      %342 = vector.insert %341, %340 [1, 3] : f64 into vector<4x8xf64>
      %343 = vector.extract %318[1, 4, 0] : f64 from vector<4x8x1xf64>
      %344 = vector.insert %343, %342 [1, 4] : f64 into vector<4x8xf64>
      %345 = vector.extract %318[1, 5, 0] : f64 from vector<4x8x1xf64>
      %346 = vector.insert %345, %344 [1, 5] : f64 into vector<4x8xf64>
      %347 = vector.extract %318[1, 6, 0] : f64 from vector<4x8x1xf64>
      %348 = vector.insert %347, %346 [1, 6] : f64 into vector<4x8xf64>
      %349 = vector.extract %318[1, 7, 0] : f64 from vector<4x8x1xf64>
      %350 = vector.insert %349, %348 [1, 7] : f64 into vector<4x8xf64>
      %351 = vector.extract %318[2, 0, 0] : f64 from vector<4x8x1xf64>
      %352 = vector.insert %351, %350 [2, 0] : f64 into vector<4x8xf64>
      %353 = vector.extract %318[2, 1, 0] : f64 from vector<4x8x1xf64>
      %354 = vector.insert %353, %352 [2, 1] : f64 into vector<4x8xf64>
      %355 = vector.extract %318[2, 2, 0] : f64 from vector<4x8x1xf64>
      %356 = vector.insert %355, %354 [2, 2] : f64 into vector<4x8xf64>
      %357 = vector.extract %318[2, 3, 0] : f64 from vector<4x8x1xf64>
      %358 = vector.insert %357, %356 [2, 3] : f64 into vector<4x8xf64>
      %359 = vector.extract %318[2, 4, 0] : f64 from vector<4x8x1xf64>
      %360 = vector.insert %359, %358 [2, 4] : f64 into vector<4x8xf64>
      %361 = vector.extract %318[2, 5, 0] : f64 from vector<4x8x1xf64>
      %362 = vector.insert %361, %360 [2, 5] : f64 into vector<4x8xf64>
      %363 = vector.extract %318[2, 6, 0] : f64 from vector<4x8x1xf64>
      %364 = vector.insert %363, %362 [2, 6] : f64 into vector<4x8xf64>
      %365 = vector.extract %318[2, 7, 0] : f64 from vector<4x8x1xf64>
      %366 = vector.insert %365, %364 [2, 7] : f64 into vector<4x8xf64>
      %367 = vector.extract %318[3, 0, 0] : f64 from vector<4x8x1xf64>
      %368 = vector.insert %367, %366 [3, 0] : f64 into vector<4x8xf64>
      %369 = vector.extract %318[3, 1, 0] : f64 from vector<4x8x1xf64>
      %370 = vector.insert %369, %368 [3, 1] : f64 into vector<4x8xf64>
      %371 = vector.extract %318[3, 2, 0] : f64 from vector<4x8x1xf64>
      %372 = vector.insert %371, %370 [3, 2] : f64 into vector<4x8xf64>
      %373 = vector.extract %318[3, 3, 0] : f64 from vector<4x8x1xf64>
      %374 = vector.insert %373, %372 [3, 3] : f64 into vector<4x8xf64>
      %375 = vector.extract %318[3, 4, 0] : f64 from vector<4x8x1xf64>
      %376 = vector.insert %375, %374 [3, 4] : f64 into vector<4x8xf64>
      %377 = vector.extract %318[3, 5, 0] : f64 from vector<4x8x1xf64>
      %378 = vector.insert %377, %376 [3, 5] : f64 into vector<4x8xf64>
      %379 = vector.extract %318[3, 6, 0] : f64 from vector<4x8x1xf64>
      %380 = vector.insert %379, %378 [3, 6] : f64 into vector<4x8xf64>
      %381 = vector.extract %318[3, 7, 0] : f64 from vector<4x8x1xf64>
      %382 = vector.insert %381, %380 [3, 7] : f64 into vector<4x8xf64>
      %383 = arith.addf %arg13, %382 : vector<4x8xf64>
      scf.yield %266, %383 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.splat %arg10 : vector<4x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<4x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<4x8xf64>
    %9 = vector.transfer_read %alloca[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<4x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<4x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.extract %8[2] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %8[3] : vector<8xf64> from vector<4x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.reduction <add>, %17, %cst_3 : vector<8xf64> into f64
    %19 = arith.mulf %5, %4#0 : vector<4x8xf64>
    vector.transfer_write %19, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
    %20 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %21 = arith.mulf %4#0, %20 fastmath<contract> : vector<4x8xf64>
    %22 = vector.transfer_read %alloca[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %23 = vector.extract %21[0] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %21[1] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %21[2] : vector<8xf64> from vector<4x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.extract %21[3] : vector<8xf64> from vector<4x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.reduction <add>, %30, %18 : vector<8xf64> into f64
    %32 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<4x8xf64>) {
      %48 = vector.transfer_read %arg0[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg1[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg2[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %51 = vector.transfer_read %arg3[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %52 = arith.mulf %0, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.mulf %1, %49 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %2, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.mulf %3, %51 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<8xf64>
      %58 = arith.addf %54, %57 fastmath<contract> : vector<8xf64>
      %59 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
      %60 = vector.extract %59[0] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %59[1] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.extract %59[2] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.extract %59[3] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %60, %67 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %62, %68 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %64, %69 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %66, %70 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %60, %71 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %62, %72 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %64, %73 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %66, %74 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %60, %75 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %62, %76 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %64, %77 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %66, %78 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %60, %79 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %62, %80 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %64, %81 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %66, %82 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %60, %83 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %62, %84 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %64, %85 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %66, %86 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %60, %87 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %62, %88 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %64, %89 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %66, %90 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %60, %91 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %62, %92 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %64, %93 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %66, %94 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.shuffle %95, %95 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %97 = vector.extract_strided_slice %96 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %96 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %96 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %96 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %96 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %96 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %96 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %96 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %96 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %96 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %96 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %96 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %96 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %96 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %96 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %96 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %96 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %96 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %96 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %96 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %96 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %96 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %96 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %96 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %96 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %96 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %96 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %96 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %96 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %96 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract_strided_slice %96 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %158 = vector.insert %157, %156 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %159 = vector.extract_strided_slice %96 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %160 = vector.insert %159, %158 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %161 = vector.extract %58[0] : f64 from vector<8xf64>
      %162 = vector.insert %161, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %58[1] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %58[2] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %58[3] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %58[4] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %58[5] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.extract %58[6] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.extract %58[7] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %161, %176 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %163, %177 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %165, %178 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %167, %179 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %169, %180 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %171, %181 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %173, %182 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %175, %183 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %161, %184 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %163, %185 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %165, %186 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %167, %187 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %169, %188 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %171, %189 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %173, %190 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %175, %191 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %161, %192 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %163, %193 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %165, %194 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %167, %195 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %169, %196 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %171, %197 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %173, %198 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %175, %199 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %201 = arith.mulf %160, %200 : vector<4x8x1xf64>
      %202 = vector.extract %201[0, 0, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %204 = vector.extract %201[0, 1, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 1] : f64 into vector<4x8xf64>
      %206 = vector.extract %201[0, 2, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 2] : f64 into vector<4x8xf64>
      %208 = vector.extract %201[0, 3, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 3] : f64 into vector<4x8xf64>
      %210 = vector.extract %201[0, 4, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 4] : f64 into vector<4x8xf64>
      %212 = vector.extract %201[0, 5, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 5] : f64 into vector<4x8xf64>
      %214 = vector.extract %201[0, 6, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [0, 6] : f64 into vector<4x8xf64>
      %216 = vector.extract %201[0, 7, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [0, 7] : f64 into vector<4x8xf64>
      %218 = vector.extract %201[1, 0, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 0] : f64 into vector<4x8xf64>
      %220 = vector.extract %201[1, 1, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 1] : f64 into vector<4x8xf64>
      %222 = vector.extract %201[1, 2, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 2] : f64 into vector<4x8xf64>
      %224 = vector.extract %201[1, 3, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 3] : f64 into vector<4x8xf64>
      %226 = vector.extract %201[1, 4, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 4] : f64 into vector<4x8xf64>
      %228 = vector.extract %201[1, 5, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 5] : f64 into vector<4x8xf64>
      %230 = vector.extract %201[1, 6, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [1, 6] : f64 into vector<4x8xf64>
      %232 = vector.extract %201[1, 7, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [1, 7] : f64 into vector<4x8xf64>
      %234 = vector.extract %201[2, 0, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 0] : f64 into vector<4x8xf64>
      %236 = vector.extract %201[2, 1, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 1] : f64 into vector<4x8xf64>
      %238 = vector.extract %201[2, 2, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 2] : f64 into vector<4x8xf64>
      %240 = vector.extract %201[2, 3, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 3] : f64 into vector<4x8xf64>
      %242 = vector.extract %201[2, 4, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 4] : f64 into vector<4x8xf64>
      %244 = vector.extract %201[2, 5, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 5] : f64 into vector<4x8xf64>
      %246 = vector.extract %201[2, 6, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [2, 6] : f64 into vector<4x8xf64>
      %248 = vector.extract %201[2, 7, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [2, 7] : f64 into vector<4x8xf64>
      %250 = vector.extract %201[3, 0, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 0] : f64 into vector<4x8xf64>
      %252 = vector.extract %201[3, 1, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 1] : f64 into vector<4x8xf64>
      %254 = vector.extract %201[3, 2, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 2] : f64 into vector<4x8xf64>
      %256 = vector.extract %201[3, 3, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 3] : f64 into vector<4x8xf64>
      %258 = vector.extract %201[3, 4, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 4] : f64 into vector<4x8xf64>
      %260 = vector.extract %201[3, 5, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 5] : f64 into vector<4x8xf64>
      %262 = vector.extract %201[3, 6, 0] : f64 from vector<4x8x1xf64>
      %263 = vector.insert %262, %261 [3, 6] : f64 into vector<4x8xf64>
      %264 = vector.extract %201[3, 7, 0] : f64 from vector<4x8x1xf64>
      %265 = vector.insert %264, %263 [3, 7] : f64 into vector<4x8xf64>
      %266 = arith.addf %arg12, %265 : vector<4x8xf64>
      scf.yield %266 : vector<4x8xf64>
    }
    %33 = arith.mulf %5, %32 : vector<4x8xf64>
    vector.transfer_write %33, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
    %34 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %35 = arith.mulf %32, %34 fastmath<contract> : vector<4x8xf64>
    %36 = vector.transfer_read %alloca[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %37 = vector.extract %35[0] : vector<8xf64> from vector<4x8xf64>
    %38 = arith.addf %37, %36 : vector<8xf64>
    %39 = vector.extract %35[1] : vector<8xf64> from vector<4x8xf64>
    %40 = arith.addf %39, %38 : vector<8xf64>
    %41 = vector.extract %35[2] : vector<8xf64> from vector<4x8xf64>
    %42 = arith.addf %41, %40 : vector<8xf64>
    %43 = vector.extract %35[3] : vector<8xf64> from vector<4x8xf64>
    %44 = arith.addf %43, %42 : vector<8xf64>
    %45 = vector.reduction <add>, %44, %31 : vector<8xf64> into f64
    %46 = vector.splat %45 : vector<f64>
    vector.transfer_write %46, %alloca_4[] : vector<f64>, memref<f64>
    %47 = memref.load %alloca_4[] : memref<f64>
    return %47 : f64
  }
  func.func @vdw_core_b2_eo_pad24(%arg0: memref<20x24xf64>, %arg1: memref<20x24xf64>, %arg2: memref<20x24xf64>, %arg3: memref<20x24xf64>, %arg4: memref<4x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<24xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
    vector.transfer_write %cst_2, %alloca[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
    %alloca_4 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1, %arg11 = %cst_1) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %44 = vector.transfer_read %arg0[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %45 = vector.transfer_read %arg1[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %46 = vector.transfer_read %arg2[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %47 = vector.transfer_read %arg3[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %48 = arith.mulf %0, %44 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %1, %45 fastmath<contract> : vector<8xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<8xf64>
      %51 = arith.mulf %2, %46 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %3, %47 fastmath<contract> : vector<8xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %50, %53 fastmath<contract> : vector<8xf64>
      %55 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
      %56 = vector.extract %55[0] : vector<1xf64> from vector<4x1xf64>
      %57 = vector.insert_strided_slice %56, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %58 = vector.extract %55[1] : vector<1xf64> from vector<4x1xf64>
      %59 = vector.insert_strided_slice %58, %57 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %60 = vector.extract %55[2] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %59 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %55[3] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.insert_strided_slice %56, %63 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.insert_strided_slice %58, %64 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.insert_strided_slice %60, %65 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %62, %66 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %56, %67 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %58, %68 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %60, %69 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %62, %70 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %56, %71 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %58, %72 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %60, %73 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %62, %74 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %56, %75 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %58, %76 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %60, %77 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %62, %78 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %56, %79 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %58, %80 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %60, %81 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %62, %82 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %56, %83 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %58, %84 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %60, %85 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %62, %86 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %56, %87 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %58, %88 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %60, %89 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %62, %90 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.shuffle %91, %91 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %93 = vector.extract_strided_slice %92 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %94 = vector.insert %93, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %95 = vector.extract_strided_slice %92 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %97 = vector.extract_strided_slice %92 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %92 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %92 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %92 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %92 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %92 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %92 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %92 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %92 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %92 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %92 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %92 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %92 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %92 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %92 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %92 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %92 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %92 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %92 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %92 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %92 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %92 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %92 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %92 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %92 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %92 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %92 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %92 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %92 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %92 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract %54[0] : f64 from vector<8xf64>
      %158 = vector.insert %157, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %159 = vector.extract %54[1] : f64 from vector<8xf64>
      %160 = vector.insert %159, %158 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %161 = vector.extract %54[2] : f64 from vector<8xf64>
      %162 = vector.insert %161, %160 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %54[3] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %54[4] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %54[5] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %54[6] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %54[7] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.insert %157, %172 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.insert %159, %173 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.insert %161, %174 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %163, %175 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %165, %176 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %167, %177 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %169, %178 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %171, %179 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %157, %180 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %159, %181 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %161, %182 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %163, %183 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %165, %184 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %167, %185 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %169, %186 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %171, %187 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %157, %188 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %159, %189 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %161, %190 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %163, %191 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %165, %192 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %167, %193 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %169, %194 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %171, %195 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %197 = arith.mulf %156, %196 : vector<4x8x1xf64>
      %198 = vector.extract %197[0, 0, 0] : f64 from vector<4x8x1xf64>
      %199 = vector.insert %198, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %200 = vector.extract %197[0, 1, 0] : f64 from vector<4x8x1xf64>
      %201 = vector.insert %200, %199 [0, 1] : f64 into vector<4x8xf64>
      %202 = vector.extract %197[0, 2, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %201 [0, 2] : f64 into vector<4x8xf64>
      %204 = vector.extract %197[0, 3, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 3] : f64 into vector<4x8xf64>
      %206 = vector.extract %197[0, 4, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 4] : f64 into vector<4x8xf64>
      %208 = vector.extract %197[0, 5, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 5] : f64 into vector<4x8xf64>
      %210 = vector.extract %197[0, 6, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 6] : f64 into vector<4x8xf64>
      %212 = vector.extract %197[0, 7, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 7] : f64 into vector<4x8xf64>
      %214 = vector.extract %197[1, 0, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [1, 0] : f64 into vector<4x8xf64>
      %216 = vector.extract %197[1, 1, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [1, 1] : f64 into vector<4x8xf64>
      %218 = vector.extract %197[1, 2, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 2] : f64 into vector<4x8xf64>
      %220 = vector.extract %197[1, 3, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 3] : f64 into vector<4x8xf64>
      %222 = vector.extract %197[1, 4, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 4] : f64 into vector<4x8xf64>
      %224 = vector.extract %197[1, 5, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 5] : f64 into vector<4x8xf64>
      %226 = vector.extract %197[1, 6, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 6] : f64 into vector<4x8xf64>
      %228 = vector.extract %197[1, 7, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 7] : f64 into vector<4x8xf64>
      %230 = vector.extract %197[2, 0, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [2, 0] : f64 into vector<4x8xf64>
      %232 = vector.extract %197[2, 1, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [2, 1] : f64 into vector<4x8xf64>
      %234 = vector.extract %197[2, 2, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 2] : f64 into vector<4x8xf64>
      %236 = vector.extract %197[2, 3, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 3] : f64 into vector<4x8xf64>
      %238 = vector.extract %197[2, 4, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 4] : f64 into vector<4x8xf64>
      %240 = vector.extract %197[2, 5, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 5] : f64 into vector<4x8xf64>
      %242 = vector.extract %197[2, 6, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 6] : f64 into vector<4x8xf64>
      %244 = vector.extract %197[2, 7, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 7] : f64 into vector<4x8xf64>
      %246 = vector.extract %197[3, 0, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [3, 0] : f64 into vector<4x8xf64>
      %248 = vector.extract %197[3, 1, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [3, 1] : f64 into vector<4x8xf64>
      %250 = vector.extract %197[3, 2, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 2] : f64 into vector<4x8xf64>
      %252 = vector.extract %197[3, 3, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 3] : f64 into vector<4x8xf64>
      %254 = vector.extract %197[3, 4, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 4] : f64 into vector<4x8xf64>
      %256 = vector.extract %197[3, 5, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 5] : f64 into vector<4x8xf64>
      %258 = vector.extract %197[3, 6, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 6] : f64 into vector<4x8xf64>
      %260 = vector.extract %197[3, 7, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 7] : f64 into vector<4x8xf64>
      %262 = arith.addf %arg10, %261 : vector<4x8xf64>
      %263 = vector.transfer_read %arg0[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %264 = vector.transfer_read %arg1[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %265 = vector.transfer_read %arg2[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %266 = vector.transfer_read %arg3[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %267 = arith.mulf %0, %263 fastmath<contract> : vector<8xf64>
      %268 = arith.mulf %1, %264 fastmath<contract> : vector<8xf64>
      %269 = arith.addf %267, %268 fastmath<contract> : vector<8xf64>
      %270 = arith.mulf %2, %265 fastmath<contract> : vector<8xf64>
      %271 = arith.mulf %3, %266 fastmath<contract> : vector<8xf64>
      %272 = arith.addf %270, %271 fastmath<contract> : vector<8xf64>
      %273 = arith.addf %269, %272 fastmath<contract> : vector<8xf64>
      %274 = vector.extract %273[0] : f64 from vector<8xf64>
      %275 = vector.insert %274, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %276 = vector.extract %273[1] : f64 from vector<8xf64>
      %277 = vector.insert %276, %275 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %278 = vector.extract %273[2] : f64 from vector<8xf64>
      %279 = vector.insert %278, %277 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %280 = vector.extract %273[3] : f64 from vector<8xf64>
      %281 = vector.insert %280, %279 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %282 = vector.extract %273[4] : f64 from vector<8xf64>
      %283 = vector.insert %282, %281 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %284 = vector.extract %273[5] : f64 from vector<8xf64>
      %285 = vector.insert %284, %283 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %286 = vector.extract %273[6] : f64 from vector<8xf64>
      %287 = vector.insert %286, %285 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %288 = vector.extract %273[7] : f64 from vector<8xf64>
      %289 = vector.insert %288, %287 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %290 = vector.insert %274, %289 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %291 = vector.insert %276, %290 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.insert %278, %291 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.insert %280, %292 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %282, %293 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %284, %294 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %286, %295 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %288, %296 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %274, %297 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %276, %298 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %278, %299 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %280, %300 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %282, %301 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %284, %302 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %286, %303 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %288, %304 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %274, %305 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %276, %306 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %278, %307 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %280, %308 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %282, %309 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %284, %310 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %286, %311 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %288, %312 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %314 = arith.mulf %156, %313 : vector<4x8x1xf64>
      %315 = vector.extract %314[0, 0, 0] : f64 from vector<4x8x1xf64>
      %316 = vector.insert %315, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %317 = vector.extract %314[0, 1, 0] : f64 from vector<4x8x1xf64>
      %318 = vector.insert %317, %316 [0, 1] : f64 into vector<4x8xf64>
      %319 = vector.extract %314[0, 2, 0] : f64 from vector<4x8x1xf64>
      %320 = vector.insert %319, %318 [0, 2] : f64 into vector<4x8xf64>
      %321 = vector.extract %314[0, 3, 0] : f64 from vector<4x8x1xf64>
      %322 = vector.insert %321, %320 [0, 3] : f64 into vector<4x8xf64>
      %323 = vector.extract %314[0, 4, 0] : f64 from vector<4x8x1xf64>
      %324 = vector.insert %323, %322 [0, 4] : f64 into vector<4x8xf64>
      %325 = vector.extract %314[0, 5, 0] : f64 from vector<4x8x1xf64>
      %326 = vector.insert %325, %324 [0, 5] : f64 into vector<4x8xf64>
      %327 = vector.extract %314[0, 6, 0] : f64 from vector<4x8x1xf64>
      %328 = vector.insert %327, %326 [0, 6] : f64 into vector<4x8xf64>
      %329 = vector.extract %314[0, 7, 0] : f64 from vector<4x8x1xf64>
      %330 = vector.insert %329, %328 [0, 7] : f64 into vector<4x8xf64>
      %331 = vector.extract %314[1, 0, 0] : f64 from vector<4x8x1xf64>
      %332 = vector.insert %331, %330 [1, 0] : f64 into vector<4x8xf64>
      %333 = vector.extract %314[1, 1, 0] : f64 from vector<4x8x1xf64>
      %334 = vector.insert %333, %332 [1, 1] : f64 into vector<4x8xf64>
      %335 = vector.extract %314[1, 2, 0] : f64 from vector<4x8x1xf64>
      %336 = vector.insert %335, %334 [1, 2] : f64 into vector<4x8xf64>
      %337 = vector.extract %314[1, 3, 0] : f64 from vector<4x8x1xf64>
      %338 = vector.insert %337, %336 [1, 3] : f64 into vector<4x8xf64>
      %339 = vector.extract %314[1, 4, 0] : f64 from vector<4x8x1xf64>
      %340 = vector.insert %339, %338 [1, 4] : f64 into vector<4x8xf64>
      %341 = vector.extract %314[1, 5, 0] : f64 from vector<4x8x1xf64>
      %342 = vector.insert %341, %340 [1, 5] : f64 into vector<4x8xf64>
      %343 = vector.extract %314[1, 6, 0] : f64 from vector<4x8x1xf64>
      %344 = vector.insert %343, %342 [1, 6] : f64 into vector<4x8xf64>
      %345 = vector.extract %314[1, 7, 0] : f64 from vector<4x8x1xf64>
      %346 = vector.insert %345, %344 [1, 7] : f64 into vector<4x8xf64>
      %347 = vector.extract %314[2, 0, 0] : f64 from vector<4x8x1xf64>
      %348 = vector.insert %347, %346 [2, 0] : f64 into vector<4x8xf64>
      %349 = vector.extract %314[2, 1, 0] : f64 from vector<4x8x1xf64>
      %350 = vector.insert %349, %348 [2, 1] : f64 into vector<4x8xf64>
      %351 = vector.extract %314[2, 2, 0] : f64 from vector<4x8x1xf64>
      %352 = vector.insert %351, %350 [2, 2] : f64 into vector<4x8xf64>
      %353 = vector.extract %314[2, 3, 0] : f64 from vector<4x8x1xf64>
      %354 = vector.insert %353, %352 [2, 3] : f64 into vector<4x8xf64>
      %355 = vector.extract %314[2, 4, 0] : f64 from vector<4x8x1xf64>
      %356 = vector.insert %355, %354 [2, 4] : f64 into vector<4x8xf64>
      %357 = vector.extract %314[2, 5, 0] : f64 from vector<4x8x1xf64>
      %358 = vector.insert %357, %356 [2, 5] : f64 into vector<4x8xf64>
      %359 = vector.extract %314[2, 6, 0] : f64 from vector<4x8x1xf64>
      %360 = vector.insert %359, %358 [2, 6] : f64 into vector<4x8xf64>
      %361 = vector.extract %314[2, 7, 0] : f64 from vector<4x8x1xf64>
      %362 = vector.insert %361, %360 [2, 7] : f64 into vector<4x8xf64>
      %363 = vector.extract %314[3, 0, 0] : f64 from vector<4x8x1xf64>
      %364 = vector.insert %363, %362 [3, 0] : f64 into vector<4x8xf64>
      %365 = vector.extract %314[3, 1, 0] : f64 from vector<4x8x1xf64>
      %366 = vector.insert %365, %364 [3, 1] : f64 into vector<4x8xf64>
      %367 = vector.extract %314[3, 2, 0] : f64 from vector<4x8x1xf64>
      %368 = vector.insert %367, %366 [3, 2] : f64 into vector<4x8xf64>
      %369 = vector.extract %314[3, 3, 0] : f64 from vector<4x8x1xf64>
      %370 = vector.insert %369, %368 [3, 3] : f64 into vector<4x8xf64>
      %371 = vector.extract %314[3, 4, 0] : f64 from vector<4x8x1xf64>
      %372 = vector.insert %371, %370 [3, 4] : f64 into vector<4x8xf64>
      %373 = vector.extract %314[3, 5, 0] : f64 from vector<4x8x1xf64>
      %374 = vector.insert %373, %372 [3, 5] : f64 into vector<4x8xf64>
      %375 = vector.extract %314[3, 6, 0] : f64 from vector<4x8x1xf64>
      %376 = vector.insert %375, %374 [3, 6] : f64 into vector<4x8xf64>
      %377 = vector.extract %314[3, 7, 0] : f64 from vector<4x8x1xf64>
      %378 = vector.insert %377, %376 [3, 7] : f64 into vector<4x8xf64>
      %379 = arith.addf %arg11, %378 : vector<4x8xf64>
      scf.yield %262, %379 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %6 = arith.mulf %4#1, %5 fastmath<contract> : vector<4x8xf64>
    %7 = vector.transfer_read %alloca[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %8 = vector.extract %6[0] : vector<8xf64> from vector<4x8xf64>
    %9 = arith.addf %8, %7 : vector<8xf64>
    %10 = vector.extract %6[1] : vector<8xf64> from vector<4x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %6[2] : vector<8xf64> from vector<4x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.extract %6[3] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.reduction <add>, %15, %cst_3 : vector<8xf64> into f64
    %17 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %18 = arith.mulf %4#0, %17 fastmath<contract> : vector<4x8xf64>
    %19 = vector.transfer_read %alloca[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %20 = vector.extract %18[0] : vector<8xf64> from vector<4x8xf64>
    %21 = arith.addf %20, %19 : vector<8xf64>
    %22 = vector.extract %18[1] : vector<8xf64> from vector<4x8xf64>
    %23 = arith.addf %22, %21 : vector<8xf64>
    %24 = vector.extract %18[2] : vector<8xf64> from vector<4x8xf64>
    %25 = arith.addf %24, %23 : vector<8xf64>
    %26 = vector.extract %18[3] : vector<8xf64> from vector<4x8xf64>
    %27 = arith.addf %26, %25 : vector<8xf64>
    %28 = vector.reduction <add>, %27, %16 : vector<8xf64> into f64
    %29 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1) -> (vector<4x8xf64>) {
      %44 = vector.transfer_read %arg0[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %45 = vector.transfer_read %arg1[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %46 = vector.transfer_read %arg2[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %47 = vector.transfer_read %arg3[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %48 = arith.mulf %0, %44 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %1, %45 fastmath<contract> : vector<8xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<8xf64>
      %51 = arith.mulf %2, %46 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %3, %47 fastmath<contract> : vector<8xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %50, %53 fastmath<contract> : vector<8xf64>
      %55 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
      %56 = vector.extract %55[0] : vector<1xf64> from vector<4x1xf64>
      %57 = vector.insert_strided_slice %56, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %58 = vector.extract %55[1] : vector<1xf64> from vector<4x1xf64>
      %59 = vector.insert_strided_slice %58, %57 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %60 = vector.extract %55[2] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %59 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %55[3] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.insert_strided_slice %56, %63 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.insert_strided_slice %58, %64 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.insert_strided_slice %60, %65 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %62, %66 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %56, %67 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %58, %68 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %60, %69 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %62, %70 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %56, %71 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %58, %72 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %60, %73 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %62, %74 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %56, %75 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %58, %76 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %60, %77 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %62, %78 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %56, %79 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %58, %80 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %60, %81 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %62, %82 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %56, %83 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %58, %84 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %60, %85 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %62, %86 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %56, %87 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %58, %88 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %60, %89 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %62, %90 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.shuffle %91, %91 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %93 = vector.extract_strided_slice %92 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %94 = vector.insert %93, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %95 = vector.extract_strided_slice %92 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %97 = vector.extract_strided_slice %92 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %92 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %92 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %92 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %92 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %92 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %92 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %92 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %92 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %92 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %92 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %92 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %92 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %92 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %92 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %92 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %92 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %92 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %92 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %92 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %92 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %92 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %92 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %92 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %92 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %92 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %92 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %92 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %92 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %92 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract %54[0] : f64 from vector<8xf64>
      %158 = vector.insert %157, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %159 = vector.extract %54[1] : f64 from vector<8xf64>
      %160 = vector.insert %159, %158 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %161 = vector.extract %54[2] : f64 from vector<8xf64>
      %162 = vector.insert %161, %160 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %54[3] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %54[4] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %54[5] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %54[6] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %54[7] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.insert %157, %172 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.insert %159, %173 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.insert %161, %174 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %163, %175 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %165, %176 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %167, %177 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %169, %178 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %171, %179 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %157, %180 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %159, %181 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %161, %182 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %163, %183 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %165, %184 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %167, %185 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %169, %186 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %171, %187 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %157, %188 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %159, %189 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %161, %190 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %163, %191 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %165, %192 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %167, %193 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %169, %194 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %171, %195 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %197 = arith.mulf %156, %196 : vector<4x8x1xf64>
      %198 = vector.extract %197[0, 0, 0] : f64 from vector<4x8x1xf64>
      %199 = vector.insert %198, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %200 = vector.extract %197[0, 1, 0] : f64 from vector<4x8x1xf64>
      %201 = vector.insert %200, %199 [0, 1] : f64 into vector<4x8xf64>
      %202 = vector.extract %197[0, 2, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %201 [0, 2] : f64 into vector<4x8xf64>
      %204 = vector.extract %197[0, 3, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 3] : f64 into vector<4x8xf64>
      %206 = vector.extract %197[0, 4, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 4] : f64 into vector<4x8xf64>
      %208 = vector.extract %197[0, 5, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 5] : f64 into vector<4x8xf64>
      %210 = vector.extract %197[0, 6, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 6] : f64 into vector<4x8xf64>
      %212 = vector.extract %197[0, 7, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 7] : f64 into vector<4x8xf64>
      %214 = vector.extract %197[1, 0, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [1, 0] : f64 into vector<4x8xf64>
      %216 = vector.extract %197[1, 1, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [1, 1] : f64 into vector<4x8xf64>
      %218 = vector.extract %197[1, 2, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 2] : f64 into vector<4x8xf64>
      %220 = vector.extract %197[1, 3, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 3] : f64 into vector<4x8xf64>
      %222 = vector.extract %197[1, 4, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 4] : f64 into vector<4x8xf64>
      %224 = vector.extract %197[1, 5, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 5] : f64 into vector<4x8xf64>
      %226 = vector.extract %197[1, 6, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 6] : f64 into vector<4x8xf64>
      %228 = vector.extract %197[1, 7, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 7] : f64 into vector<4x8xf64>
      %230 = vector.extract %197[2, 0, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [2, 0] : f64 into vector<4x8xf64>
      %232 = vector.extract %197[2, 1, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [2, 1] : f64 into vector<4x8xf64>
      %234 = vector.extract %197[2, 2, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 2] : f64 into vector<4x8xf64>
      %236 = vector.extract %197[2, 3, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 3] : f64 into vector<4x8xf64>
      %238 = vector.extract %197[2, 4, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 4] : f64 into vector<4x8xf64>
      %240 = vector.extract %197[2, 5, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 5] : f64 into vector<4x8xf64>
      %242 = vector.extract %197[2, 6, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 6] : f64 into vector<4x8xf64>
      %244 = vector.extract %197[2, 7, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 7] : f64 into vector<4x8xf64>
      %246 = vector.extract %197[3, 0, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [3, 0] : f64 into vector<4x8xf64>
      %248 = vector.extract %197[3, 1, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [3, 1] : f64 into vector<4x8xf64>
      %250 = vector.extract %197[3, 2, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 2] : f64 into vector<4x8xf64>
      %252 = vector.extract %197[3, 3, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 3] : f64 into vector<4x8xf64>
      %254 = vector.extract %197[3, 4, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 4] : f64 into vector<4x8xf64>
      %256 = vector.extract %197[3, 5, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 5] : f64 into vector<4x8xf64>
      %258 = vector.extract %197[3, 6, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 6] : f64 into vector<4x8xf64>
      %260 = vector.extract %197[3, 7, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 7] : f64 into vector<4x8xf64>
      %262 = arith.addf %arg10, %261 : vector<4x8xf64>
      scf.yield %262 : vector<4x8xf64>
    }
    %30 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
    %31 = arith.mulf %29, %30 fastmath<contract> : vector<4x8xf64>
    %32 = vector.transfer_read %alloca[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %33 = vector.extract %31[0] : vector<8xf64> from vector<4x8xf64>
    %34 = arith.addf %33, %32 : vector<8xf64>
    %35 = vector.extract %31[1] : vector<8xf64> from vector<4x8xf64>
    %36 = arith.addf %35, %34 : vector<8xf64>
    %37 = vector.extract %31[2] : vector<8xf64> from vector<4x8xf64>
    %38 = arith.addf %37, %36 : vector<8xf64>
    %39 = vector.extract %31[3] : vector<8xf64> from vector<4x8xf64>
    %40 = arith.addf %39, %38 : vector<8xf64>
    %41 = vector.reduction <add>, %40, %28 : vector<8xf64> into f64
    %42 = vector.splat %41 : vector<f64>
    vector.transfer_write %42, %alloca_4[] : vector<f64>, memref<f64>
    %43 = memref.load %alloca_4[] : memref<f64>
    return %43 : f64
  }
  func.func @vdw_core_b1_full_pad24(%arg0: memref<20x24xf64>, %arg1: memref<20x24xf64>, %arg2: memref<20x24xf64>, %arg3: memref<20x24xf64>, %arg4: memref<2x24xf64>, %arg5: memref<2x24xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 attributes {pilot.pattern = "contraction_2cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<24xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
    vector.transfer_write %cst_2, %alloca[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
    %alloca_4 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %36 = vector.transfer_read %arg0[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg1[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg2[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg3[%arg11, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %40 = arith.mulf %0, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %1, %37 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %2, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<8xf64>
      %47 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %48, %57 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %50, %58 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %48, %59 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %50, %60 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %48, %61 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %50, %62 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %48, %63 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %50, %64 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.shuffle %65, %65 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %67 = vector.extract_strided_slice %66 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %66 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %66 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %66 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %66 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %66 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %66 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %66 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %66 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %66 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %66 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %66 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %66 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %66 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %66 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %66 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract %46[0] : f64 from vector<8xf64>
      %100 = vector.insert %99, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %46[1] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %46[2] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %46[3] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %46[4] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %46[5] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %46[6] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %46[7] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %99, %114 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %101, %115 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %103, %116 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %105, %117 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %107, %118 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %109, %119 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %111, %120 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %113, %121 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %123 = arith.mulf %98, %122 : vector<2x8x1xf64>
      %124 = vector.extract %123[0, 0, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %126 = vector.extract %123[0, 1, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 1] : f64 into vector<2x8xf64>
      %128 = vector.extract %123[0, 2, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 2] : f64 into vector<2x8xf64>
      %130 = vector.extract %123[0, 3, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 3] : f64 into vector<2x8xf64>
      %132 = vector.extract %123[0, 4, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 4] : f64 into vector<2x8xf64>
      %134 = vector.extract %123[0, 5, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 5] : f64 into vector<2x8xf64>
      %136 = vector.extract %123[0, 6, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 6] : f64 into vector<2x8xf64>
      %138 = vector.extract %123[0, 7, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 7] : f64 into vector<2x8xf64>
      %140 = vector.extract %123[1, 0, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<2x8xf64>
      %142 = vector.extract %123[1, 1, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<2x8xf64>
      %144 = vector.extract %123[1, 2, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<2x8xf64>
      %146 = vector.extract %123[1, 3, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<2x8xf64>
      %148 = vector.extract %123[1, 4, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 4] : f64 into vector<2x8xf64>
      %150 = vector.extract %123[1, 5, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 5] : f64 into vector<2x8xf64>
      %152 = vector.extract %123[1, 6, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 6] : f64 into vector<2x8xf64>
      %154 = vector.extract %123[1, 7, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 7] : f64 into vector<2x8xf64>
      %156 = arith.addf %arg12, %155 : vector<2x8xf64>
      %157 = vector.transfer_read %arg0[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %158 = vector.transfer_read %arg1[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %159 = vector.transfer_read %arg2[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %160 = vector.transfer_read %arg3[%arg11, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %161 = arith.mulf %0, %157 fastmath<contract> : vector<8xf64>
      %162 = arith.mulf %1, %158 fastmath<contract> : vector<8xf64>
      %163 = arith.addf %161, %162 fastmath<contract> : vector<8xf64>
      %164 = arith.mulf %2, %159 fastmath<contract> : vector<8xf64>
      %165 = arith.mulf %3, %160 fastmath<contract> : vector<8xf64>
      %166 = arith.addf %164, %165 fastmath<contract> : vector<8xf64>
      %167 = arith.addf %163, %166 fastmath<contract> : vector<8xf64>
      %168 = vector.extract %167[0] : f64 from vector<8xf64>
      %169 = vector.insert %168, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %170 = vector.extract %167[1] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %167[2] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %167[3] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %167[4] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %167[5] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %167[6] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.extract %167[7] : f64 from vector<8xf64>
      %183 = vector.insert %182, %181 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %168, %183 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %170, %184 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %172, %185 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %174, %186 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %176, %187 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %178, %188 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %180, %189 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %182, %190 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %192 = arith.mulf %98, %191 : vector<2x8x1xf64>
      %193 = vector.extract %192[0, 0, 0] : f64 from vector<2x8x1xf64>
      %194 = vector.insert %193, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %195 = vector.extract %192[0, 1, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %194 [0, 1] : f64 into vector<2x8xf64>
      %197 = vector.extract %192[0, 2, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 2] : f64 into vector<2x8xf64>
      %199 = vector.extract %192[0, 3, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 3] : f64 into vector<2x8xf64>
      %201 = vector.extract %192[0, 4, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 4] : f64 into vector<2x8xf64>
      %203 = vector.extract %192[0, 5, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 5] : f64 into vector<2x8xf64>
      %205 = vector.extract %192[0, 6, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 6] : f64 into vector<2x8xf64>
      %207 = vector.extract %192[0, 7, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [0, 7] : f64 into vector<2x8xf64>
      %209 = vector.extract %192[1, 0, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [1, 0] : f64 into vector<2x8xf64>
      %211 = vector.extract %192[1, 1, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 1] : f64 into vector<2x8xf64>
      %213 = vector.extract %192[1, 2, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 2] : f64 into vector<2x8xf64>
      %215 = vector.extract %192[1, 3, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 3] : f64 into vector<2x8xf64>
      %217 = vector.extract %192[1, 4, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 4] : f64 into vector<2x8xf64>
      %219 = vector.extract %192[1, 5, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 5] : f64 into vector<2x8xf64>
      %221 = vector.extract %192[1, 6, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 6] : f64 into vector<2x8xf64>
      %223 = vector.extract %192[1, 7, 0] : f64 from vector<2x8x1xf64>
      %224 = vector.insert %223, %222 [1, 7] : f64 into vector<2x8xf64>
      %225 = arith.addf %arg13, %224 : vector<2x8xf64>
      scf.yield %156, %225 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.splat %arg10 : vector<2x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<2x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<2x8xf64>
    %9 = vector.transfer_read %alloca[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<2x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.reduction <add>, %13, %cst_3 : vector<8xf64> into f64
    %15 = arith.mulf %5, %4#0 : vector<2x8xf64>
    vector.transfer_write %15, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %16 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %17 = arith.mulf %4#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %alloca[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %14 : vector<8xf64> into f64
    %24 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<2x8xf64>) {
      %36 = vector.transfer_read %arg0[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg1[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg2[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg3[%arg11, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %40 = arith.mulf %0, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %1, %37 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %2, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<8xf64>
      %47 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %48, %57 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %50, %58 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %48, %59 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %50, %60 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %48, %61 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %50, %62 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %48, %63 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %50, %64 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.shuffle %65, %65 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %67 = vector.extract_strided_slice %66 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %66 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %66 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %66 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %66 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %66 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %66 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %66 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %66 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %66 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %66 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %66 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %66 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %66 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %66 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %66 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract %46[0] : f64 from vector<8xf64>
      %100 = vector.insert %99, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %46[1] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %46[2] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %46[3] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %46[4] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %46[5] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %46[6] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %46[7] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %99, %114 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %101, %115 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %103, %116 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %105, %117 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %107, %118 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %109, %119 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %111, %120 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %113, %121 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %123 = arith.mulf %98, %122 : vector<2x8x1xf64>
      %124 = vector.extract %123[0, 0, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %126 = vector.extract %123[0, 1, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 1] : f64 into vector<2x8xf64>
      %128 = vector.extract %123[0, 2, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 2] : f64 into vector<2x8xf64>
      %130 = vector.extract %123[0, 3, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 3] : f64 into vector<2x8xf64>
      %132 = vector.extract %123[0, 4, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 4] : f64 into vector<2x8xf64>
      %134 = vector.extract %123[0, 5, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 5] : f64 into vector<2x8xf64>
      %136 = vector.extract %123[0, 6, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 6] : f64 into vector<2x8xf64>
      %138 = vector.extract %123[0, 7, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 7] : f64 into vector<2x8xf64>
      %140 = vector.extract %123[1, 0, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<2x8xf64>
      %142 = vector.extract %123[1, 1, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<2x8xf64>
      %144 = vector.extract %123[1, 2, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<2x8xf64>
      %146 = vector.extract %123[1, 3, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<2x8xf64>
      %148 = vector.extract %123[1, 4, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 4] : f64 into vector<2x8xf64>
      %150 = vector.extract %123[1, 5, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 5] : f64 into vector<2x8xf64>
      %152 = vector.extract %123[1, 6, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 6] : f64 into vector<2x8xf64>
      %154 = vector.extract %123[1, 7, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 7] : f64 into vector<2x8xf64>
      %156 = arith.addf %arg12, %155 : vector<2x8xf64>
      scf.yield %156 : vector<2x8xf64>
    }
    %25 = arith.mulf %5, %24 : vector<2x8xf64>
    vector.transfer_write %25, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %26 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %27 = arith.mulf %24, %26 fastmath<contract> : vector<2x8xf64>
    %28 = vector.transfer_read %alloca[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %29 = vector.extract %27[0] : vector<8xf64> from vector<2x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.extract %27[1] : vector<8xf64> from vector<2x8xf64>
    %32 = arith.addf %31, %30 : vector<8xf64>
    %33 = vector.reduction <add>, %32, %23 : vector<8xf64> into f64
    %34 = vector.splat %33 : vector<f64>
    vector.transfer_write %34, %alloca_4[] : vector<f64>, memref<f64>
    %35 = memref.load %alloca_4[] : memref<f64>
    return %35 : f64
  }
  func.func @vdw_core_b1_eo_pad24(%arg0: memref<20x24xf64>, %arg1: memref<20x24xf64>, %arg2: memref<20x24xf64>, %arg3: memref<20x24xf64>, %arg4: memref<2x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<24xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
    vector.transfer_write %cst_2, %alloca[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
    %alloca_4 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1, %arg11 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %32 = vector.transfer_read %arg0[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %33 = vector.transfer_read %arg1[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %34 = vector.transfer_read %arg2[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %35 = vector.transfer_read %arg3[%arg9, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %36 = arith.mulf %0, %32 fastmath<contract> : vector<8xf64>
      %37 = arith.mulf %1, %33 fastmath<contract> : vector<8xf64>
      %38 = arith.addf %36, %37 fastmath<contract> : vector<8xf64>
      %39 = arith.mulf %2, %34 fastmath<contract> : vector<8xf64>
      %40 = arith.mulf %3, %35 fastmath<contract> : vector<8xf64>
      %41 = arith.addf %39, %40 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %38, %41 fastmath<contract> : vector<8xf64>
      %43 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x1xf64>
      %44 = vector.extract %43[0] : vector<1xf64> from vector<2x1xf64>
      %45 = vector.insert_strided_slice %44, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %46 = vector.extract %43[1] : vector<1xf64> from vector<2x1xf64>
      %47 = vector.insert_strided_slice %46, %45 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %48 = vector.insert_strided_slice %44, %47 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %49 = vector.insert_strided_slice %46, %48 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.insert_strided_slice %44, %49 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %46, %50 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %44, %51 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %46, %52 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %44, %53 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %46, %54 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %44, %55 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %46, %56 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %44, %57 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %46, %58 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %44, %59 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %46, %60 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.shuffle %61, %61 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %63 = vector.extract_strided_slice %62 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %64 = vector.insert %63, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %65 = vector.extract_strided_slice %62 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %66 = vector.insert %65, %64 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %67 = vector.extract_strided_slice %62 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %62 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %62 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %62 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %62 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %62 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %62 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %62 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %62 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %62 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %62 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %62 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %62 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %62 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract %42[0] : f64 from vector<8xf64>
      %96 = vector.insert %95, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %97 = vector.extract %42[1] : f64 from vector<8xf64>
      %98 = vector.insert %97, %96 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %99 = vector.extract %42[2] : f64 from vector<8xf64>
      %100 = vector.insert %99, %98 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %42[3] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %42[4] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %42[5] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %42[6] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %42[7] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.insert %95, %110 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.insert %97, %111 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.insert %99, %112 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %101, %113 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %103, %114 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %105, %115 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %107, %116 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %109, %117 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %119 = arith.mulf %94, %118 : vector<2x8x1xf64>
      %120 = vector.extract %119[0, 0, 0] : f64 from vector<2x8x1xf64>
      %121 = vector.insert %120, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %122 = vector.extract %119[0, 1, 0] : f64 from vector<2x8x1xf64>
      %123 = vector.insert %122, %121 [0, 1] : f64 into vector<2x8xf64>
      %124 = vector.extract %119[0, 2, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %123 [0, 2] : f64 into vector<2x8xf64>
      %126 = vector.extract %119[0, 3, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 3] : f64 into vector<2x8xf64>
      %128 = vector.extract %119[0, 4, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 4] : f64 into vector<2x8xf64>
      %130 = vector.extract %119[0, 5, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 5] : f64 into vector<2x8xf64>
      %132 = vector.extract %119[0, 6, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 6] : f64 into vector<2x8xf64>
      %134 = vector.extract %119[0, 7, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 7] : f64 into vector<2x8xf64>
      %136 = vector.extract %119[1, 0, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [1, 0] : f64 into vector<2x8xf64>
      %138 = vector.extract %119[1, 1, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [1, 1] : f64 into vector<2x8xf64>
      %140 = vector.extract %119[1, 2, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 2] : f64 into vector<2x8xf64>
      %142 = vector.extract %119[1, 3, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 3] : f64 into vector<2x8xf64>
      %144 = vector.extract %119[1, 4, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 4] : f64 into vector<2x8xf64>
      %146 = vector.extract %119[1, 5, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 5] : f64 into vector<2x8xf64>
      %148 = vector.extract %119[1, 6, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 6] : f64 into vector<2x8xf64>
      %150 = vector.extract %119[1, 7, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 7] : f64 into vector<2x8xf64>
      %152 = arith.addf %arg10, %151 : vector<2x8xf64>
      %153 = vector.transfer_read %arg0[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %154 = vector.transfer_read %arg1[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %155 = vector.transfer_read %arg2[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %156 = vector.transfer_read %arg3[%arg9, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %157 = arith.mulf %0, %153 fastmath<contract> : vector<8xf64>
      %158 = arith.mulf %1, %154 fastmath<contract> : vector<8xf64>
      %159 = arith.addf %157, %158 fastmath<contract> : vector<8xf64>
      %160 = arith.mulf %2, %155 fastmath<contract> : vector<8xf64>
      %161 = arith.mulf %3, %156 fastmath<contract> : vector<8xf64>
      %162 = arith.addf %160, %161 fastmath<contract> : vector<8xf64>
      %163 = arith.addf %159, %162 fastmath<contract> : vector<8xf64>
      %164 = vector.extract %163[0] : f64 from vector<8xf64>
      %165 = vector.insert %164, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %166 = vector.extract %163[1] : f64 from vector<8xf64>
      %167 = vector.insert %166, %165 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %168 = vector.extract %163[2] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %170 = vector.extract %163[3] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %163[4] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %163[5] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %163[6] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %163[7] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.insert %164, %179 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.insert %166, %180 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.insert %168, %181 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.insert %170, %182 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %172, %183 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %174, %184 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %176, %185 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %178, %186 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %188 = arith.mulf %94, %187 : vector<2x8x1xf64>
      %189 = vector.extract %188[0, 0, 0] : f64 from vector<2x8x1xf64>
      %190 = vector.insert %189, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %191 = vector.extract %188[0, 1, 0] : f64 from vector<2x8x1xf64>
      %192 = vector.insert %191, %190 [0, 1] : f64 into vector<2x8xf64>
      %193 = vector.extract %188[0, 2, 0] : f64 from vector<2x8x1xf64>
      %194 = vector.insert %193, %192 [0, 2] : f64 into vector<2x8xf64>
      %195 = vector.extract %188[0, 3, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %194 [0, 3] : f64 into vector<2x8xf64>
      %197 = vector.extract %188[0, 4, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 4] : f64 into vector<2x8xf64>
      %199 = vector.extract %188[0, 5, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 5] : f64 into vector<2x8xf64>
      %201 = vector.extract %188[0, 6, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 6] : f64 into vector<2x8xf64>
      %203 = vector.extract %188[0, 7, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 7] : f64 into vector<2x8xf64>
      %205 = vector.extract %188[1, 0, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [1, 0] : f64 into vector<2x8xf64>
      %207 = vector.extract %188[1, 1, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [1, 1] : f64 into vector<2x8xf64>
      %209 = vector.extract %188[1, 2, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [1, 2] : f64 into vector<2x8xf64>
      %211 = vector.extract %188[1, 3, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 3] : f64 into vector<2x8xf64>
      %213 = vector.extract %188[1, 4, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 4] : f64 into vector<2x8xf64>
      %215 = vector.extract %188[1, 5, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 5] : f64 into vector<2x8xf64>
      %217 = vector.extract %188[1, 6, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 6] : f64 into vector<2x8xf64>
      %219 = vector.extract %188[1, 7, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 7] : f64 into vector<2x8xf64>
      %221 = arith.addf %arg11, %220 : vector<2x8xf64>
      scf.yield %152, %221 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %6 = arith.mulf %4#1, %5 fastmath<contract> : vector<2x8xf64>
    %7 = vector.transfer_read %alloca[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %8 = vector.extract %6[0] : vector<8xf64> from vector<2x8xf64>
    %9 = arith.addf %8, %7 : vector<8xf64>
    %10 = vector.extract %6[1] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.reduction <add>, %11, %cst_3 : vector<8xf64> into f64
    %13 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %14 = arith.mulf %4#0, %13 fastmath<contract> : vector<2x8xf64>
    %15 = vector.transfer_read %alloca[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %16 = vector.extract %14[0] : vector<8xf64> from vector<2x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.extract %14[1] : vector<8xf64> from vector<2x8xf64>
    %19 = arith.addf %18, %17 : vector<8xf64>
    %20 = vector.reduction <add>, %19, %12 : vector<8xf64> into f64
    %21 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1) -> (vector<2x8xf64>) {
      %32 = vector.transfer_read %arg0[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %33 = vector.transfer_read %arg1[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %34 = vector.transfer_read %arg2[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %35 = vector.transfer_read %arg3[%arg9, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %36 = arith.mulf %0, %32 fastmath<contract> : vector<8xf64>
      %37 = arith.mulf %1, %33 fastmath<contract> : vector<8xf64>
      %38 = arith.addf %36, %37 fastmath<contract> : vector<8xf64>
      %39 = arith.mulf %2, %34 fastmath<contract> : vector<8xf64>
      %40 = arith.mulf %3, %35 fastmath<contract> : vector<8xf64>
      %41 = arith.addf %39, %40 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %38, %41 fastmath<contract> : vector<8xf64>
      %43 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x1xf64>
      %44 = vector.extract %43[0] : vector<1xf64> from vector<2x1xf64>
      %45 = vector.insert_strided_slice %44, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %46 = vector.extract %43[1] : vector<1xf64> from vector<2x1xf64>
      %47 = vector.insert_strided_slice %46, %45 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %48 = vector.insert_strided_slice %44, %47 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %49 = vector.insert_strided_slice %46, %48 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.insert_strided_slice %44, %49 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %46, %50 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %44, %51 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %46, %52 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %44, %53 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %46, %54 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %44, %55 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %46, %56 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %44, %57 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %46, %58 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %44, %59 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %46, %60 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.shuffle %61, %61 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %63 = vector.extract_strided_slice %62 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %64 = vector.insert %63, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %65 = vector.extract_strided_slice %62 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %66 = vector.insert %65, %64 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %67 = vector.extract_strided_slice %62 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %62 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %62 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %62 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %62 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %62 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %62 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %62 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %62 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %62 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %62 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %62 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %62 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %62 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract %42[0] : f64 from vector<8xf64>
      %96 = vector.insert %95, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %97 = vector.extract %42[1] : f64 from vector<8xf64>
      %98 = vector.insert %97, %96 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %99 = vector.extract %42[2] : f64 from vector<8xf64>
      %100 = vector.insert %99, %98 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %42[3] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %42[4] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %42[5] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %42[6] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %42[7] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.insert %95, %110 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.insert %97, %111 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.insert %99, %112 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %101, %113 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %103, %114 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %105, %115 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %107, %116 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %109, %117 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %119 = arith.mulf %94, %118 : vector<2x8x1xf64>
      %120 = vector.extract %119[0, 0, 0] : f64 from vector<2x8x1xf64>
      %121 = vector.insert %120, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %122 = vector.extract %119[0, 1, 0] : f64 from vector<2x8x1xf64>
      %123 = vector.insert %122, %121 [0, 1] : f64 into vector<2x8xf64>
      %124 = vector.extract %119[0, 2, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %123 [0, 2] : f64 into vector<2x8xf64>
      %126 = vector.extract %119[0, 3, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 3] : f64 into vector<2x8xf64>
      %128 = vector.extract %119[0, 4, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 4] : f64 into vector<2x8xf64>
      %130 = vector.extract %119[0, 5, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 5] : f64 into vector<2x8xf64>
      %132 = vector.extract %119[0, 6, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 6] : f64 into vector<2x8xf64>
      %134 = vector.extract %119[0, 7, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 7] : f64 into vector<2x8xf64>
      %136 = vector.extract %119[1, 0, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [1, 0] : f64 into vector<2x8xf64>
      %138 = vector.extract %119[1, 1, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [1, 1] : f64 into vector<2x8xf64>
      %140 = vector.extract %119[1, 2, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 2] : f64 into vector<2x8xf64>
      %142 = vector.extract %119[1, 3, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 3] : f64 into vector<2x8xf64>
      %144 = vector.extract %119[1, 4, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 4] : f64 into vector<2x8xf64>
      %146 = vector.extract %119[1, 5, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 5] : f64 into vector<2x8xf64>
      %148 = vector.extract %119[1, 6, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 6] : f64 into vector<2x8xf64>
      %150 = vector.extract %119[1, 7, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 7] : f64 into vector<2x8xf64>
      %152 = arith.addf %arg10, %151 : vector<2x8xf64>
      scf.yield %152 : vector<2x8xf64>
    }
    %22 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<2x24xf64>, vector<2x8xf64>
    %23 = arith.mulf %21, %22 fastmath<contract> : vector<2x8xf64>
    %24 = vector.transfer_read %alloca[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %25 = vector.extract %23[0] : vector<8xf64> from vector<2x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %23[1] : vector<8xf64> from vector<2x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.reduction <add>, %28, %20 : vector<8xf64> into f64
    %30 = vector.splat %29 : vector<f64>
    vector.transfer_write %30, %alloca_4[] : vector<f64>, memref<f64>
    %31 = memref.load %alloca_4[] : memref<f64>
    return %31 : f64
  }
  func.func @vdw_batch_b2_inplace_pad24(%arg0: memref<1025x20x24xf64>, %arg1: memref<1025x20x24xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<4096x2x24xf64>, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<24xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<4x24xf64>
    %0 = vector.splat %arg11 : vector<4x8xf64>
    %subview = memref.subview %alloca[0, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1]>>
    %subview_4 = memref.subview %alloca[2, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1], offset: 48>>
    %1 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %cst_3) -> (f64) {
      %2 = memref.load %arg2[%arg12] : memref<16xi64>
      %3 = arith.index_cast %2 : i64 to index
      %4 = arith.addi %3, %c1 : index
      %5 = memref.load %arg3[%arg12] : memref<16xf64>
      %6 = memref.load %arg4[%arg12] : memref<16xf64>
      %7 = memref.load %arg5[%arg12] : memref<16xf64>
      %8 = memref.load %arg6[%arg12] : memref<16xf64>
      %subview_5 = memref.subview %arg0[%3, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_6 = memref.subview %arg0[%4, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_7 = memref.subview %arg1[%3, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_8 = memref.subview %arg1[%4, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %9 = arith.addi %arg9, %arg12 : index
      %10 = arith.subi %arg8, %9 : index
      %subview_9 = memref.subview %arg7[%9, 0, 0] [1, 2, 24] [1, 1, 1] : memref<4096x2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      %subview_10 = memref.subview %arg7[%10, 0, 0] [1, 2, 24] [1, 1, 1] : memref<4096x2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      %alloca_11 = memref.alloca() {alignment = 64 : i64} : memref<4x24xf64>
      %subview_12 = memref.subview %alloca_11[0, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1]>>
      memref.copy %subview_9, %subview_12 : memref<2x24xf64, strided<[24, 1], offset: ?>> to memref<2x24xf64, strided<[24, 1]>>
      %subview_13 = memref.subview %alloca_11[2, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1], offset: 48>>
      memref.copy %subview_10, %subview_13 : memref<2x24xf64, strided<[24, 1], offset: ?>> to memref<2x24xf64, strided<[24, 1], offset: 48>>
      %alloca_14 = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
      vector.transfer_write %cst, %alloca_14[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
      %alloca_15 = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %11 = vector.splat %5 : vector<8xf64>
      %12 = vector.splat %6 : vector<8xf64>
      %13 = vector.splat %7 : vector<8xf64>
      %14 = vector.splat %8 : vector<8xf64>
      %15:2 = scf.for %arg14 = %c0 to %c20 step %c1 iter_args(%arg15 = %cst_0, %arg16 = %cst_0) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %59 = vector.transfer_read %subview_5[%arg14, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %60 = vector.transfer_read %subview_6[%arg14, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %61 = vector.transfer_read %subview_7[%arg14, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %62 = vector.transfer_read %subview_8[%arg14, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %63 = arith.mulf %11, %59 fastmath<contract> : vector<8xf64>
        %64 = arith.mulf %12, %60 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<8xf64>
        %66 = arith.mulf %13, %61 fastmath<contract> : vector<8xf64>
        %67 = arith.mulf %14, %62 fastmath<contract> : vector<8xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<8xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<8xf64>
        %70 = vector.transfer_read %alloca_11[%c0, %arg14], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
        %109 = vector.insert %108, %cst_2 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
        %173 = vector.insert %172, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
        %214 = vector.insert %213, %cst_0 [0, 0] : f64 into vector<4x8xf64>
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
        %277 = arith.addf %arg15, %276 : vector<4x8xf64>
        %278 = vector.transfer_read %subview_5[%arg14, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %279 = vector.transfer_read %subview_6[%arg14, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %280 = vector.transfer_read %subview_7[%arg14, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %281 = vector.transfer_read %subview_8[%arg14, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %282 = arith.mulf %11, %278 fastmath<contract> : vector<8xf64>
        %283 = arith.mulf %12, %279 fastmath<contract> : vector<8xf64>
        %284 = arith.addf %282, %283 fastmath<contract> : vector<8xf64>
        %285 = arith.mulf %13, %280 fastmath<contract> : vector<8xf64>
        %286 = arith.mulf %14, %281 fastmath<contract> : vector<8xf64>
        %287 = arith.addf %285, %286 fastmath<contract> : vector<8xf64>
        %288 = arith.addf %284, %287 fastmath<contract> : vector<8xf64>
        %289 = vector.extract %288[0] : f64 from vector<8xf64>
        %290 = vector.insert %289, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
        %331 = vector.insert %330, %cst_0 [0, 0] : f64 into vector<4x8xf64>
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
        %394 = arith.addf %arg16, %393 : vector<4x8xf64>
        scf.yield %277, %394 : vector<4x8xf64>, vector<4x8xf64>
      }
      %16 = arith.mulf %0, %15#1 : vector<4x8xf64>
      vector.transfer_write %16, %alloca[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
      %17 = vector.transfer_read %alloca_11[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %18 = arith.mulf %15#1, %17 fastmath<contract> : vector<4x8xf64>
      %19 = vector.transfer_read %alloca_14[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %20 = vector.extract %18[0] : vector<8xf64> from vector<4x8xf64>
      %21 = arith.addf %20, %19 : vector<8xf64>
      %22 = vector.extract %18[1] : vector<8xf64> from vector<4x8xf64>
      %23 = arith.addf %22, %21 : vector<8xf64>
      %24 = vector.extract %18[2] : vector<8xf64> from vector<4x8xf64>
      %25 = arith.addf %24, %23 : vector<8xf64>
      %26 = vector.extract %18[3] : vector<8xf64> from vector<4x8xf64>
      %27 = arith.addf %26, %25 : vector<8xf64>
      %28 = vector.reduction <add>, %27, %cst_3 : vector<8xf64> into f64
      %29 = arith.mulf %0, %15#0 : vector<4x8xf64>
      vector.transfer_write %29, %alloca[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
      %30 = vector.transfer_read %alloca_11[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %31 = arith.mulf %15#0, %30 fastmath<contract> : vector<4x8xf64>
      %32 = vector.transfer_read %alloca_14[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %33 = vector.extract %31[0] : vector<8xf64> from vector<4x8xf64>
      %34 = arith.addf %33, %32 : vector<8xf64>
      %35 = vector.extract %31[1] : vector<8xf64> from vector<4x8xf64>
      %36 = arith.addf %35, %34 : vector<8xf64>
      %37 = vector.extract %31[2] : vector<8xf64> from vector<4x8xf64>
      %38 = arith.addf %37, %36 : vector<8xf64>
      %39 = vector.extract %31[3] : vector<8xf64> from vector<4x8xf64>
      %40 = arith.addf %39, %38 : vector<8xf64>
      %41 = vector.reduction <add>, %40, %28 : vector<8xf64> into f64
      %42 = scf.for %arg14 = %c0 to %c20 step %c1 iter_args(%arg15 = %cst_0) -> (vector<4x8xf64>) {
        %59 = vector.transfer_read %subview_5[%arg14, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %60 = vector.transfer_read %subview_6[%arg14, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %61 = vector.transfer_read %subview_7[%arg14, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %62 = vector.transfer_read %subview_8[%arg14, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %63 = arith.mulf %11, %59 fastmath<contract> : vector<8xf64>
        %64 = arith.mulf %12, %60 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<8xf64>
        %66 = arith.mulf %13, %61 fastmath<contract> : vector<8xf64>
        %67 = arith.mulf %14, %62 fastmath<contract> : vector<8xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<8xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<8xf64>
        %70 = vector.transfer_read %alloca_11[%c0, %arg14], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
        %109 = vector.insert %108, %cst_2 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
        %173 = vector.insert %172, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
        %214 = vector.insert %213, %cst_0 [0, 0] : f64 into vector<4x8xf64>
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
        %277 = arith.addf %arg15, %276 : vector<4x8xf64>
        scf.yield %277 : vector<4x8xf64>
      }
      %43 = arith.mulf %0, %42 : vector<4x8xf64>
      vector.transfer_write %43, %alloca[%c0, %c16] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x24xf64>
      %44 = vector.transfer_read %alloca_11[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %45 = arith.mulf %42, %44 fastmath<contract> : vector<4x8xf64>
      %46 = vector.transfer_read %alloca_14[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %47 = vector.extract %45[0] : vector<8xf64> from vector<4x8xf64>
      %48 = arith.addf %47, %46 : vector<8xf64>
      %49 = vector.extract %45[1] : vector<8xf64> from vector<4x8xf64>
      %50 = arith.addf %49, %48 : vector<8xf64>
      %51 = vector.extract %45[2] : vector<8xf64> from vector<4x8xf64>
      %52 = arith.addf %51, %50 : vector<8xf64>
      %53 = vector.extract %45[3] : vector<8xf64> from vector<4x8xf64>
      %54 = arith.addf %53, %52 : vector<8xf64>
      %55 = vector.reduction <add>, %54, %41 : vector<8xf64> into f64
      %56 = vector.splat %55 : vector<f64>
      vector.transfer_write %56, %alloca_15[] : vector<f64>, memref<f64>
      %57 = memref.load %alloca_15[] : memref<f64>
      memref.copy %subview, %subview_9 : memref<2x24xf64, strided<[24, 1]>> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      memref.copy %subview_4, %subview_10 : memref<2x24xf64, strided<[24, 1], offset: 48>> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      %58 = arith.addf %arg13, %57 : f64
      scf.yield %58 : f64
    }
    return %1 : f64
  }
  func.func @vdw_batch_b2_eo_pad24(%arg0: memref<1025x20x24xf64>, %arg1: memref<1025x20x24xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<4096x2x24xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<24xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_3 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<4x24xf64>
    %subview = memref.subview %alloca[0, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1]>>
    %subview_4 = memref.subview %alloca[2, 0] [2, 24] [1, 1] : memref<4x24xf64> to memref<2x24xf64, strided<[24, 1], offset: 48>>
    %0 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst_3) -> (f64) {
      %1 = memref.load %arg2[%arg11] : memref<16xi64>
      %2 = arith.index_cast %1 : i64 to index
      %3 = arith.addi %2, %c1 : index
      %4 = memref.load %arg3[%arg11] : memref<16xf64>
      %5 = memref.load %arg4[%arg11] : memref<16xf64>
      %6 = memref.load %arg5[%arg11] : memref<16xf64>
      %7 = memref.load %arg6[%arg11] : memref<16xf64>
      %subview_5 = memref.subview %arg0[%2, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_6 = memref.subview %arg0[%3, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_7 = memref.subview %arg1[%2, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %subview_8 = memref.subview %arg1[%3, 0, 0] [1, 20, 24] [1, 1, 1] : memref<1025x20x24xf64> to memref<20x24xf64, strided<[24, 1], offset: ?>>
      %8 = arith.addi %arg9, %arg11 : index
      %9 = arith.subi %arg8, %8 : index
      %subview_9 = memref.subview %arg7[%8, 0, 0] [1, 2, 24] [1, 1, 1] : memref<4096x2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      %subview_10 = memref.subview %arg7[%9, 0, 0] [1, 2, 24] [1, 1, 1] : memref<4096x2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
      memref.copy %subview_9, %subview : memref<2x24xf64, strided<[24, 1], offset: ?>> to memref<2x24xf64, strided<[24, 1]>>
      memref.copy %subview_10, %subview_4 : memref<2x24xf64, strided<[24, 1], offset: ?>> to memref<2x24xf64, strided<[24, 1], offset: 48>>
      %alloca_11 = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
      vector.transfer_write %cst, %alloca_11[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
      %alloca_12 = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %10 = vector.splat %4 : vector<8xf64>
      %11 = vector.splat %5 : vector<8xf64>
      %12 = vector.splat %6 : vector<8xf64>
      %13 = vector.splat %7 : vector<8xf64>
      %14:2 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst_0, %arg15 = %cst_0) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %55 = vector.transfer_read %subview_5[%arg13, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %56 = vector.transfer_read %subview_6[%arg13, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %57 = vector.transfer_read %subview_7[%arg13, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %58 = vector.transfer_read %subview_8[%arg13, %c8], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %59 = arith.mulf %10, %55 fastmath<contract> : vector<8xf64>
        %60 = arith.mulf %11, %56 fastmath<contract> : vector<8xf64>
        %61 = arith.addf %59, %60 fastmath<contract> : vector<8xf64>
        %62 = arith.mulf %12, %57 fastmath<contract> : vector<8xf64>
        %63 = arith.mulf %13, %58 fastmath<contract> : vector<8xf64>
        %64 = arith.addf %62, %63 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %61, %64 fastmath<contract> : vector<8xf64>
        %66 = vector.transfer_read %alloca[%c0, %arg13], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
        %67 = vector.extract %66[0] : vector<1xf64> from vector<4x1xf64>
        %68 = vector.insert_strided_slice %67, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
        %69 = vector.extract %66[1] : vector<1xf64> from vector<4x1xf64>
        %70 = vector.insert_strided_slice %69, %68 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
        %71 = vector.extract %66[2] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %70 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
        %73 = vector.extract %66[3] : vector<1xf64> from vector<4x1xf64>
        %74 = vector.insert_strided_slice %73, %72 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
        %75 = vector.insert_strided_slice %67, %74 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
        %76 = vector.insert_strided_slice %69, %75 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
        %77 = vector.insert_strided_slice %71, %76 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
        %78 = vector.insert_strided_slice %73, %77 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
        %79 = vector.insert_strided_slice %67, %78 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
        %80 = vector.insert_strided_slice %69, %79 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
        %81 = vector.insert_strided_slice %71, %80 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
        %82 = vector.insert_strided_slice %73, %81 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
        %83 = vector.insert_strided_slice %67, %82 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
        %84 = vector.insert_strided_slice %69, %83 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
        %85 = vector.insert_strided_slice %71, %84 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
        %86 = vector.insert_strided_slice %73, %85 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
        %87 = vector.insert_strided_slice %67, %86 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
        %88 = vector.insert_strided_slice %69, %87 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
        %89 = vector.insert_strided_slice %71, %88 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
        %90 = vector.insert_strided_slice %73, %89 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
        %91 = vector.insert_strided_slice %67, %90 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
        %92 = vector.insert_strided_slice %69, %91 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
        %93 = vector.insert_strided_slice %71, %92 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
        %94 = vector.insert_strided_slice %73, %93 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
        %95 = vector.insert_strided_slice %67, %94 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
        %96 = vector.insert_strided_slice %69, %95 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
        %97 = vector.insert_strided_slice %71, %96 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
        %98 = vector.insert_strided_slice %73, %97 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
        %99 = vector.insert_strided_slice %67, %98 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
        %100 = vector.insert_strided_slice %69, %99 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
        %101 = vector.insert_strided_slice %71, %100 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
        %102 = vector.insert_strided_slice %73, %101 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
        %103 = vector.shuffle %102, %102 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
        %104 = vector.extract_strided_slice %103 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %105 = vector.insert %104, %cst_2 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
        %106 = vector.extract_strided_slice %103 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %107 = vector.insert %106, %105 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
        %108 = vector.extract_strided_slice %103 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %109 = vector.insert %108, %107 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
        %110 = vector.extract_strided_slice %103 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %111 = vector.insert %110, %109 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
        %112 = vector.extract_strided_slice %103 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %113 = vector.insert %112, %111 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
        %114 = vector.extract_strided_slice %103 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %115 = vector.insert %114, %113 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
        %116 = vector.extract_strided_slice %103 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %117 = vector.insert %116, %115 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
        %118 = vector.extract_strided_slice %103 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %119 = vector.insert %118, %117 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
        %120 = vector.extract_strided_slice %103 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %121 = vector.insert %120, %119 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
        %122 = vector.extract_strided_slice %103 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %123 = vector.insert %122, %121 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
        %124 = vector.extract_strided_slice %103 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %125 = vector.insert %124, %123 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
        %126 = vector.extract_strided_slice %103 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %127 = vector.insert %126, %125 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
        %128 = vector.extract_strided_slice %103 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %129 = vector.insert %128, %127 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
        %130 = vector.extract_strided_slice %103 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %131 = vector.insert %130, %129 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
        %132 = vector.extract_strided_slice %103 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %133 = vector.insert %132, %131 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
        %134 = vector.extract_strided_slice %103 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %135 = vector.insert %134, %133 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
        %136 = vector.extract_strided_slice %103 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %137 = vector.insert %136, %135 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
        %138 = vector.extract_strided_slice %103 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %139 = vector.insert %138, %137 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
        %140 = vector.extract_strided_slice %103 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %141 = vector.insert %140, %139 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
        %142 = vector.extract_strided_slice %103 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %143 = vector.insert %142, %141 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
        %144 = vector.extract_strided_slice %103 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %145 = vector.insert %144, %143 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
        %146 = vector.extract_strided_slice %103 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %147 = vector.insert %146, %145 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
        %148 = vector.extract_strided_slice %103 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %149 = vector.insert %148, %147 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
        %150 = vector.extract_strided_slice %103 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %151 = vector.insert %150, %149 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
        %152 = vector.extract_strided_slice %103 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %153 = vector.insert %152, %151 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
        %154 = vector.extract_strided_slice %103 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %155 = vector.insert %154, %153 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
        %156 = vector.extract_strided_slice %103 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %157 = vector.insert %156, %155 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
        %158 = vector.extract_strided_slice %103 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %159 = vector.insert %158, %157 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
        %160 = vector.extract_strided_slice %103 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %161 = vector.insert %160, %159 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
        %162 = vector.extract_strided_slice %103 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %163 = vector.insert %162, %161 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
        %164 = vector.extract_strided_slice %103 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %165 = vector.insert %164, %163 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
        %166 = vector.extract_strided_slice %103 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %167 = vector.insert %166, %165 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
        %168 = vector.extract %65[0] : f64 from vector<8xf64>
        %169 = vector.insert %168, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %170 = vector.extract %65[1] : f64 from vector<8xf64>
        %171 = vector.insert %170, %169 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %172 = vector.extract %65[2] : f64 from vector<8xf64>
        %173 = vector.insert %172, %171 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %174 = vector.extract %65[3] : f64 from vector<8xf64>
        %175 = vector.insert %174, %173 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %176 = vector.extract %65[4] : f64 from vector<8xf64>
        %177 = vector.insert %176, %175 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %178 = vector.extract %65[5] : f64 from vector<8xf64>
        %179 = vector.insert %178, %177 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %180 = vector.extract %65[6] : f64 from vector<8xf64>
        %181 = vector.insert %180, %179 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %182 = vector.extract %65[7] : f64 from vector<8xf64>
        %183 = vector.insert %182, %181 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %184 = vector.insert %168, %183 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %185 = vector.insert %170, %184 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %186 = vector.insert %172, %185 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %187 = vector.insert %174, %186 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %188 = vector.insert %176, %187 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %189 = vector.insert %178, %188 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %190 = vector.insert %180, %189 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %191 = vector.insert %182, %190 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %192 = vector.insert %168, %191 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %193 = vector.insert %170, %192 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %194 = vector.insert %172, %193 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %195 = vector.insert %174, %194 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %196 = vector.insert %176, %195 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %197 = vector.insert %178, %196 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %198 = vector.insert %180, %197 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %199 = vector.insert %182, %198 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %200 = vector.insert %168, %199 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %201 = vector.insert %170, %200 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %202 = vector.insert %172, %201 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %203 = vector.insert %174, %202 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %204 = vector.insert %176, %203 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %205 = vector.insert %178, %204 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %206 = vector.insert %180, %205 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %207 = vector.insert %182, %206 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %208 = arith.mulf %167, %207 : vector<4x8x1xf64>
        %209 = vector.extract %208[0, 0, 0] : f64 from vector<4x8x1xf64>
        %210 = vector.insert %209, %cst_0 [0, 0] : f64 into vector<4x8xf64>
        %211 = vector.extract %208[0, 1, 0] : f64 from vector<4x8x1xf64>
        %212 = vector.insert %211, %210 [0, 1] : f64 into vector<4x8xf64>
        %213 = vector.extract %208[0, 2, 0] : f64 from vector<4x8x1xf64>
        %214 = vector.insert %213, %212 [0, 2] : f64 into vector<4x8xf64>
        %215 = vector.extract %208[0, 3, 0] : f64 from vector<4x8x1xf64>
        %216 = vector.insert %215, %214 [0, 3] : f64 into vector<4x8xf64>
        %217 = vector.extract %208[0, 4, 0] : f64 from vector<4x8x1xf64>
        %218 = vector.insert %217, %216 [0, 4] : f64 into vector<4x8xf64>
        %219 = vector.extract %208[0, 5, 0] : f64 from vector<4x8x1xf64>
        %220 = vector.insert %219, %218 [0, 5] : f64 into vector<4x8xf64>
        %221 = vector.extract %208[0, 6, 0] : f64 from vector<4x8x1xf64>
        %222 = vector.insert %221, %220 [0, 6] : f64 into vector<4x8xf64>
        %223 = vector.extract %208[0, 7, 0] : f64 from vector<4x8x1xf64>
        %224 = vector.insert %223, %222 [0, 7] : f64 into vector<4x8xf64>
        %225 = vector.extract %208[1, 0, 0] : f64 from vector<4x8x1xf64>
        %226 = vector.insert %225, %224 [1, 0] : f64 into vector<4x8xf64>
        %227 = vector.extract %208[1, 1, 0] : f64 from vector<4x8x1xf64>
        %228 = vector.insert %227, %226 [1, 1] : f64 into vector<4x8xf64>
        %229 = vector.extract %208[1, 2, 0] : f64 from vector<4x8x1xf64>
        %230 = vector.insert %229, %228 [1, 2] : f64 into vector<4x8xf64>
        %231 = vector.extract %208[1, 3, 0] : f64 from vector<4x8x1xf64>
        %232 = vector.insert %231, %230 [1, 3] : f64 into vector<4x8xf64>
        %233 = vector.extract %208[1, 4, 0] : f64 from vector<4x8x1xf64>
        %234 = vector.insert %233, %232 [1, 4] : f64 into vector<4x8xf64>
        %235 = vector.extract %208[1, 5, 0] : f64 from vector<4x8x1xf64>
        %236 = vector.insert %235, %234 [1, 5] : f64 into vector<4x8xf64>
        %237 = vector.extract %208[1, 6, 0] : f64 from vector<4x8x1xf64>
        %238 = vector.insert %237, %236 [1, 6] : f64 into vector<4x8xf64>
        %239 = vector.extract %208[1, 7, 0] : f64 from vector<4x8x1xf64>
        %240 = vector.insert %239, %238 [1, 7] : f64 into vector<4x8xf64>
        %241 = vector.extract %208[2, 0, 0] : f64 from vector<4x8x1xf64>
        %242 = vector.insert %241, %240 [2, 0] : f64 into vector<4x8xf64>
        %243 = vector.extract %208[2, 1, 0] : f64 from vector<4x8x1xf64>
        %244 = vector.insert %243, %242 [2, 1] : f64 into vector<4x8xf64>
        %245 = vector.extract %208[2, 2, 0] : f64 from vector<4x8x1xf64>
        %246 = vector.insert %245, %244 [2, 2] : f64 into vector<4x8xf64>
        %247 = vector.extract %208[2, 3, 0] : f64 from vector<4x8x1xf64>
        %248 = vector.insert %247, %246 [2, 3] : f64 into vector<4x8xf64>
        %249 = vector.extract %208[2, 4, 0] : f64 from vector<4x8x1xf64>
        %250 = vector.insert %249, %248 [2, 4] : f64 into vector<4x8xf64>
        %251 = vector.extract %208[2, 5, 0] : f64 from vector<4x8x1xf64>
        %252 = vector.insert %251, %250 [2, 5] : f64 into vector<4x8xf64>
        %253 = vector.extract %208[2, 6, 0] : f64 from vector<4x8x1xf64>
        %254 = vector.insert %253, %252 [2, 6] : f64 into vector<4x8xf64>
        %255 = vector.extract %208[2, 7, 0] : f64 from vector<4x8x1xf64>
        %256 = vector.insert %255, %254 [2, 7] : f64 into vector<4x8xf64>
        %257 = vector.extract %208[3, 0, 0] : f64 from vector<4x8x1xf64>
        %258 = vector.insert %257, %256 [3, 0] : f64 into vector<4x8xf64>
        %259 = vector.extract %208[3, 1, 0] : f64 from vector<4x8x1xf64>
        %260 = vector.insert %259, %258 [3, 1] : f64 into vector<4x8xf64>
        %261 = vector.extract %208[3, 2, 0] : f64 from vector<4x8x1xf64>
        %262 = vector.insert %261, %260 [3, 2] : f64 into vector<4x8xf64>
        %263 = vector.extract %208[3, 3, 0] : f64 from vector<4x8x1xf64>
        %264 = vector.insert %263, %262 [3, 3] : f64 into vector<4x8xf64>
        %265 = vector.extract %208[3, 4, 0] : f64 from vector<4x8x1xf64>
        %266 = vector.insert %265, %264 [3, 4] : f64 into vector<4x8xf64>
        %267 = vector.extract %208[3, 5, 0] : f64 from vector<4x8x1xf64>
        %268 = vector.insert %267, %266 [3, 5] : f64 into vector<4x8xf64>
        %269 = vector.extract %208[3, 6, 0] : f64 from vector<4x8x1xf64>
        %270 = vector.insert %269, %268 [3, 6] : f64 into vector<4x8xf64>
        %271 = vector.extract %208[3, 7, 0] : f64 from vector<4x8x1xf64>
        %272 = vector.insert %271, %270 [3, 7] : f64 into vector<4x8xf64>
        %273 = arith.addf %arg14, %272 : vector<4x8xf64>
        %274 = vector.transfer_read %subview_5[%arg13, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %275 = vector.transfer_read %subview_6[%arg13, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %276 = vector.transfer_read %subview_7[%arg13, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %277 = vector.transfer_read %subview_8[%arg13, %c0], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %278 = arith.mulf %10, %274 fastmath<contract> : vector<8xf64>
        %279 = arith.mulf %11, %275 fastmath<contract> : vector<8xf64>
        %280 = arith.addf %278, %279 fastmath<contract> : vector<8xf64>
        %281 = arith.mulf %12, %276 fastmath<contract> : vector<8xf64>
        %282 = arith.mulf %13, %277 fastmath<contract> : vector<8xf64>
        %283 = arith.addf %281, %282 fastmath<contract> : vector<8xf64>
        %284 = arith.addf %280, %283 fastmath<contract> : vector<8xf64>
        %285 = vector.extract %284[0] : f64 from vector<8xf64>
        %286 = vector.insert %285, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %287 = vector.extract %284[1] : f64 from vector<8xf64>
        %288 = vector.insert %287, %286 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %289 = vector.extract %284[2] : f64 from vector<8xf64>
        %290 = vector.insert %289, %288 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %291 = vector.extract %284[3] : f64 from vector<8xf64>
        %292 = vector.insert %291, %290 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %293 = vector.extract %284[4] : f64 from vector<8xf64>
        %294 = vector.insert %293, %292 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %295 = vector.extract %284[5] : f64 from vector<8xf64>
        %296 = vector.insert %295, %294 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %297 = vector.extract %284[6] : f64 from vector<8xf64>
        %298 = vector.insert %297, %296 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %299 = vector.extract %284[7] : f64 from vector<8xf64>
        %300 = vector.insert %299, %298 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %301 = vector.insert %285, %300 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %302 = vector.insert %287, %301 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %303 = vector.insert %289, %302 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %304 = vector.insert %291, %303 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %305 = vector.insert %293, %304 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %306 = vector.insert %295, %305 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %307 = vector.insert %297, %306 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %308 = vector.insert %299, %307 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %309 = vector.insert %285, %308 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %310 = vector.insert %287, %309 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %311 = vector.insert %289, %310 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %312 = vector.insert %291, %311 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %313 = vector.insert %293, %312 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %314 = vector.insert %295, %313 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %315 = vector.insert %297, %314 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %316 = vector.insert %299, %315 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %317 = vector.insert %285, %316 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %318 = vector.insert %287, %317 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %319 = vector.insert %289, %318 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %320 = vector.insert %291, %319 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %321 = vector.insert %293, %320 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %322 = vector.insert %295, %321 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %323 = vector.insert %297, %322 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %324 = vector.insert %299, %323 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %325 = arith.mulf %167, %324 : vector<4x8x1xf64>
        %326 = vector.extract %325[0, 0, 0] : f64 from vector<4x8x1xf64>
        %327 = vector.insert %326, %cst_0 [0, 0] : f64 into vector<4x8xf64>
        %328 = vector.extract %325[0, 1, 0] : f64 from vector<4x8x1xf64>
        %329 = vector.insert %328, %327 [0, 1] : f64 into vector<4x8xf64>
        %330 = vector.extract %325[0, 2, 0] : f64 from vector<4x8x1xf64>
        %331 = vector.insert %330, %329 [0, 2] : f64 into vector<4x8xf64>
        %332 = vector.extract %325[0, 3, 0] : f64 from vector<4x8x1xf64>
        %333 = vector.insert %332, %331 [0, 3] : f64 into vector<4x8xf64>
        %334 = vector.extract %325[0, 4, 0] : f64 from vector<4x8x1xf64>
        %335 = vector.insert %334, %333 [0, 4] : f64 into vector<4x8xf64>
        %336 = vector.extract %325[0, 5, 0] : f64 from vector<4x8x1xf64>
        %337 = vector.insert %336, %335 [0, 5] : f64 into vector<4x8xf64>
        %338 = vector.extract %325[0, 6, 0] : f64 from vector<4x8x1xf64>
        %339 = vector.insert %338, %337 [0, 6] : f64 into vector<4x8xf64>
        %340 = vector.extract %325[0, 7, 0] : f64 from vector<4x8x1xf64>
        %341 = vector.insert %340, %339 [0, 7] : f64 into vector<4x8xf64>
        %342 = vector.extract %325[1, 0, 0] : f64 from vector<4x8x1xf64>
        %343 = vector.insert %342, %341 [1, 0] : f64 into vector<4x8xf64>
        %344 = vector.extract %325[1, 1, 0] : f64 from vector<4x8x1xf64>
        %345 = vector.insert %344, %343 [1, 1] : f64 into vector<4x8xf64>
        %346 = vector.extract %325[1, 2, 0] : f64 from vector<4x8x1xf64>
        %347 = vector.insert %346, %345 [1, 2] : f64 into vector<4x8xf64>
        %348 = vector.extract %325[1, 3, 0] : f64 from vector<4x8x1xf64>
        %349 = vector.insert %348, %347 [1, 3] : f64 into vector<4x8xf64>
        %350 = vector.extract %325[1, 4, 0] : f64 from vector<4x8x1xf64>
        %351 = vector.insert %350, %349 [1, 4] : f64 into vector<4x8xf64>
        %352 = vector.extract %325[1, 5, 0] : f64 from vector<4x8x1xf64>
        %353 = vector.insert %352, %351 [1, 5] : f64 into vector<4x8xf64>
        %354 = vector.extract %325[1, 6, 0] : f64 from vector<4x8x1xf64>
        %355 = vector.insert %354, %353 [1, 6] : f64 into vector<4x8xf64>
        %356 = vector.extract %325[1, 7, 0] : f64 from vector<4x8x1xf64>
        %357 = vector.insert %356, %355 [1, 7] : f64 into vector<4x8xf64>
        %358 = vector.extract %325[2, 0, 0] : f64 from vector<4x8x1xf64>
        %359 = vector.insert %358, %357 [2, 0] : f64 into vector<4x8xf64>
        %360 = vector.extract %325[2, 1, 0] : f64 from vector<4x8x1xf64>
        %361 = vector.insert %360, %359 [2, 1] : f64 into vector<4x8xf64>
        %362 = vector.extract %325[2, 2, 0] : f64 from vector<4x8x1xf64>
        %363 = vector.insert %362, %361 [2, 2] : f64 into vector<4x8xf64>
        %364 = vector.extract %325[2, 3, 0] : f64 from vector<4x8x1xf64>
        %365 = vector.insert %364, %363 [2, 3] : f64 into vector<4x8xf64>
        %366 = vector.extract %325[2, 4, 0] : f64 from vector<4x8x1xf64>
        %367 = vector.insert %366, %365 [2, 4] : f64 into vector<4x8xf64>
        %368 = vector.extract %325[2, 5, 0] : f64 from vector<4x8x1xf64>
        %369 = vector.insert %368, %367 [2, 5] : f64 into vector<4x8xf64>
        %370 = vector.extract %325[2, 6, 0] : f64 from vector<4x8x1xf64>
        %371 = vector.insert %370, %369 [2, 6] : f64 into vector<4x8xf64>
        %372 = vector.extract %325[2, 7, 0] : f64 from vector<4x8x1xf64>
        %373 = vector.insert %372, %371 [2, 7] : f64 into vector<4x8xf64>
        %374 = vector.extract %325[3, 0, 0] : f64 from vector<4x8x1xf64>
        %375 = vector.insert %374, %373 [3, 0] : f64 into vector<4x8xf64>
        %376 = vector.extract %325[3, 1, 0] : f64 from vector<4x8x1xf64>
        %377 = vector.insert %376, %375 [3, 1] : f64 into vector<4x8xf64>
        %378 = vector.extract %325[3, 2, 0] : f64 from vector<4x8x1xf64>
        %379 = vector.insert %378, %377 [3, 2] : f64 into vector<4x8xf64>
        %380 = vector.extract %325[3, 3, 0] : f64 from vector<4x8x1xf64>
        %381 = vector.insert %380, %379 [3, 3] : f64 into vector<4x8xf64>
        %382 = vector.extract %325[3, 4, 0] : f64 from vector<4x8x1xf64>
        %383 = vector.insert %382, %381 [3, 4] : f64 into vector<4x8xf64>
        %384 = vector.extract %325[3, 5, 0] : f64 from vector<4x8x1xf64>
        %385 = vector.insert %384, %383 [3, 5] : f64 into vector<4x8xf64>
        %386 = vector.extract %325[3, 6, 0] : f64 from vector<4x8x1xf64>
        %387 = vector.insert %386, %385 [3, 6] : f64 into vector<4x8xf64>
        %388 = vector.extract %325[3, 7, 0] : f64 from vector<4x8x1xf64>
        %389 = vector.insert %388, %387 [3, 7] : f64 into vector<4x8xf64>
        %390 = arith.addf %arg15, %389 : vector<4x8xf64>
        scf.yield %273, %390 : vector<4x8xf64>, vector<4x8xf64>
      }
      %15 = vector.transfer_read %alloca[%c0, %c0], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %16 = arith.mulf %14#1, %15 fastmath<contract> : vector<4x8xf64>
      %17 = vector.transfer_read %alloca_11[%c0], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %18 = vector.extract %16[0] : vector<8xf64> from vector<4x8xf64>
      %19 = arith.addf %18, %17 : vector<8xf64>
      %20 = vector.extract %16[1] : vector<8xf64> from vector<4x8xf64>
      %21 = arith.addf %20, %19 : vector<8xf64>
      %22 = vector.extract %16[2] : vector<8xf64> from vector<4x8xf64>
      %23 = arith.addf %22, %21 : vector<8xf64>
      %24 = vector.extract %16[3] : vector<8xf64> from vector<4x8xf64>
      %25 = arith.addf %24, %23 : vector<8xf64>
      %26 = vector.reduction <add>, %25, %cst_3 : vector<8xf64> into f64
      %27 = vector.transfer_read %alloca[%c0, %c8], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %28 = arith.mulf %14#0, %27 fastmath<contract> : vector<4x8xf64>
      %29 = vector.transfer_read %alloca_11[%c8], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %30 = vector.extract %28[0] : vector<8xf64> from vector<4x8xf64>
      %31 = arith.addf %30, %29 : vector<8xf64>
      %32 = vector.extract %28[1] : vector<8xf64> from vector<4x8xf64>
      %33 = arith.addf %32, %31 : vector<8xf64>
      %34 = vector.extract %28[2] : vector<8xf64> from vector<4x8xf64>
      %35 = arith.addf %34, %33 : vector<8xf64>
      %36 = vector.extract %28[3] : vector<8xf64> from vector<4x8xf64>
      %37 = arith.addf %36, %35 : vector<8xf64>
      %38 = vector.reduction <add>, %37, %26 : vector<8xf64> into f64
      %39 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst_0) -> (vector<4x8xf64>) {
        %55 = vector.transfer_read %subview_5[%arg13, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %56 = vector.transfer_read %subview_6[%arg13, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %57 = vector.transfer_read %subview_7[%arg13, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %58 = vector.transfer_read %subview_8[%arg13, %c16], %cst_3 {in_bounds = [true]} : memref<20x24xf64, strided<[24, 1], offset: ?>>, vector<8xf64>
        %59 = arith.mulf %10, %55 fastmath<contract> : vector<8xf64>
        %60 = arith.mulf %11, %56 fastmath<contract> : vector<8xf64>
        %61 = arith.addf %59, %60 fastmath<contract> : vector<8xf64>
        %62 = arith.mulf %12, %57 fastmath<contract> : vector<8xf64>
        %63 = arith.mulf %13, %58 fastmath<contract> : vector<8xf64>
        %64 = arith.addf %62, %63 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %61, %64 fastmath<contract> : vector<8xf64>
        %66 = vector.transfer_read %alloca[%c0, %arg13], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x1xf64>
        %67 = vector.extract %66[0] : vector<1xf64> from vector<4x1xf64>
        %68 = vector.insert_strided_slice %67, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
        %69 = vector.extract %66[1] : vector<1xf64> from vector<4x1xf64>
        %70 = vector.insert_strided_slice %69, %68 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
        %71 = vector.extract %66[2] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %70 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
        %73 = vector.extract %66[3] : vector<1xf64> from vector<4x1xf64>
        %74 = vector.insert_strided_slice %73, %72 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
        %75 = vector.insert_strided_slice %67, %74 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
        %76 = vector.insert_strided_slice %69, %75 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
        %77 = vector.insert_strided_slice %71, %76 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
        %78 = vector.insert_strided_slice %73, %77 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
        %79 = vector.insert_strided_slice %67, %78 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
        %80 = vector.insert_strided_slice %69, %79 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
        %81 = vector.insert_strided_slice %71, %80 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
        %82 = vector.insert_strided_slice %73, %81 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
        %83 = vector.insert_strided_slice %67, %82 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
        %84 = vector.insert_strided_slice %69, %83 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
        %85 = vector.insert_strided_slice %71, %84 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
        %86 = vector.insert_strided_slice %73, %85 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
        %87 = vector.insert_strided_slice %67, %86 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
        %88 = vector.insert_strided_slice %69, %87 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
        %89 = vector.insert_strided_slice %71, %88 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
        %90 = vector.insert_strided_slice %73, %89 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
        %91 = vector.insert_strided_slice %67, %90 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
        %92 = vector.insert_strided_slice %69, %91 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
        %93 = vector.insert_strided_slice %71, %92 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
        %94 = vector.insert_strided_slice %73, %93 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
        %95 = vector.insert_strided_slice %67, %94 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
        %96 = vector.insert_strided_slice %69, %95 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
        %97 = vector.insert_strided_slice %71, %96 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
        %98 = vector.insert_strided_slice %73, %97 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
        %99 = vector.insert_strided_slice %67, %98 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
        %100 = vector.insert_strided_slice %69, %99 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
        %101 = vector.insert_strided_slice %71, %100 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
        %102 = vector.insert_strided_slice %73, %101 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
        %103 = vector.shuffle %102, %102 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
        %104 = vector.extract_strided_slice %103 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %105 = vector.insert %104, %cst_2 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
        %106 = vector.extract_strided_slice %103 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %107 = vector.insert %106, %105 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
        %108 = vector.extract_strided_slice %103 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %109 = vector.insert %108, %107 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
        %110 = vector.extract_strided_slice %103 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %111 = vector.insert %110, %109 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
        %112 = vector.extract_strided_slice %103 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %113 = vector.insert %112, %111 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
        %114 = vector.extract_strided_slice %103 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %115 = vector.insert %114, %113 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
        %116 = vector.extract_strided_slice %103 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %117 = vector.insert %116, %115 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
        %118 = vector.extract_strided_slice %103 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %119 = vector.insert %118, %117 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
        %120 = vector.extract_strided_slice %103 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %121 = vector.insert %120, %119 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
        %122 = vector.extract_strided_slice %103 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %123 = vector.insert %122, %121 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
        %124 = vector.extract_strided_slice %103 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %125 = vector.insert %124, %123 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
        %126 = vector.extract_strided_slice %103 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %127 = vector.insert %126, %125 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
        %128 = vector.extract_strided_slice %103 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %129 = vector.insert %128, %127 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
        %130 = vector.extract_strided_slice %103 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %131 = vector.insert %130, %129 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
        %132 = vector.extract_strided_slice %103 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %133 = vector.insert %132, %131 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
        %134 = vector.extract_strided_slice %103 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %135 = vector.insert %134, %133 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
        %136 = vector.extract_strided_slice %103 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %137 = vector.insert %136, %135 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
        %138 = vector.extract_strided_slice %103 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %139 = vector.insert %138, %137 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
        %140 = vector.extract_strided_slice %103 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %141 = vector.insert %140, %139 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
        %142 = vector.extract_strided_slice %103 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %143 = vector.insert %142, %141 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
        %144 = vector.extract_strided_slice %103 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %145 = vector.insert %144, %143 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
        %146 = vector.extract_strided_slice %103 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %147 = vector.insert %146, %145 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
        %148 = vector.extract_strided_slice %103 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %149 = vector.insert %148, %147 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
        %150 = vector.extract_strided_slice %103 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %151 = vector.insert %150, %149 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
        %152 = vector.extract_strided_slice %103 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %153 = vector.insert %152, %151 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
        %154 = vector.extract_strided_slice %103 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %155 = vector.insert %154, %153 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
        %156 = vector.extract_strided_slice %103 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %157 = vector.insert %156, %155 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
        %158 = vector.extract_strided_slice %103 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %159 = vector.insert %158, %157 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
        %160 = vector.extract_strided_slice %103 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %161 = vector.insert %160, %159 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
        %162 = vector.extract_strided_slice %103 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %163 = vector.insert %162, %161 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
        %164 = vector.extract_strided_slice %103 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %165 = vector.insert %164, %163 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
        %166 = vector.extract_strided_slice %103 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %167 = vector.insert %166, %165 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
        %168 = vector.extract %65[0] : f64 from vector<8xf64>
        %169 = vector.insert %168, %cst_2 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %170 = vector.extract %65[1] : f64 from vector<8xf64>
        %171 = vector.insert %170, %169 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %172 = vector.extract %65[2] : f64 from vector<8xf64>
        %173 = vector.insert %172, %171 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %174 = vector.extract %65[3] : f64 from vector<8xf64>
        %175 = vector.insert %174, %173 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %176 = vector.extract %65[4] : f64 from vector<8xf64>
        %177 = vector.insert %176, %175 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %178 = vector.extract %65[5] : f64 from vector<8xf64>
        %179 = vector.insert %178, %177 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %180 = vector.extract %65[6] : f64 from vector<8xf64>
        %181 = vector.insert %180, %179 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %182 = vector.extract %65[7] : f64 from vector<8xf64>
        %183 = vector.insert %182, %181 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %184 = vector.insert %168, %183 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %185 = vector.insert %170, %184 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %186 = vector.insert %172, %185 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %187 = vector.insert %174, %186 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %188 = vector.insert %176, %187 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %189 = vector.insert %178, %188 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %190 = vector.insert %180, %189 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %191 = vector.insert %182, %190 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %192 = vector.insert %168, %191 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %193 = vector.insert %170, %192 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %194 = vector.insert %172, %193 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %195 = vector.insert %174, %194 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %196 = vector.insert %176, %195 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %197 = vector.insert %178, %196 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %198 = vector.insert %180, %197 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %199 = vector.insert %182, %198 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %200 = vector.insert %168, %199 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %201 = vector.insert %170, %200 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %202 = vector.insert %172, %201 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %203 = vector.insert %174, %202 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %204 = vector.insert %176, %203 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %205 = vector.insert %178, %204 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %206 = vector.insert %180, %205 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %207 = vector.insert %182, %206 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %208 = arith.mulf %167, %207 : vector<4x8x1xf64>
        %209 = vector.extract %208[0, 0, 0] : f64 from vector<4x8x1xf64>
        %210 = vector.insert %209, %cst_0 [0, 0] : f64 into vector<4x8xf64>
        %211 = vector.extract %208[0, 1, 0] : f64 from vector<4x8x1xf64>
        %212 = vector.insert %211, %210 [0, 1] : f64 into vector<4x8xf64>
        %213 = vector.extract %208[0, 2, 0] : f64 from vector<4x8x1xf64>
        %214 = vector.insert %213, %212 [0, 2] : f64 into vector<4x8xf64>
        %215 = vector.extract %208[0, 3, 0] : f64 from vector<4x8x1xf64>
        %216 = vector.insert %215, %214 [0, 3] : f64 into vector<4x8xf64>
        %217 = vector.extract %208[0, 4, 0] : f64 from vector<4x8x1xf64>
        %218 = vector.insert %217, %216 [0, 4] : f64 into vector<4x8xf64>
        %219 = vector.extract %208[0, 5, 0] : f64 from vector<4x8x1xf64>
        %220 = vector.insert %219, %218 [0, 5] : f64 into vector<4x8xf64>
        %221 = vector.extract %208[0, 6, 0] : f64 from vector<4x8x1xf64>
        %222 = vector.insert %221, %220 [0, 6] : f64 into vector<4x8xf64>
        %223 = vector.extract %208[0, 7, 0] : f64 from vector<4x8x1xf64>
        %224 = vector.insert %223, %222 [0, 7] : f64 into vector<4x8xf64>
        %225 = vector.extract %208[1, 0, 0] : f64 from vector<4x8x1xf64>
        %226 = vector.insert %225, %224 [1, 0] : f64 into vector<4x8xf64>
        %227 = vector.extract %208[1, 1, 0] : f64 from vector<4x8x1xf64>
        %228 = vector.insert %227, %226 [1, 1] : f64 into vector<4x8xf64>
        %229 = vector.extract %208[1, 2, 0] : f64 from vector<4x8x1xf64>
        %230 = vector.insert %229, %228 [1, 2] : f64 into vector<4x8xf64>
        %231 = vector.extract %208[1, 3, 0] : f64 from vector<4x8x1xf64>
        %232 = vector.insert %231, %230 [1, 3] : f64 into vector<4x8xf64>
        %233 = vector.extract %208[1, 4, 0] : f64 from vector<4x8x1xf64>
        %234 = vector.insert %233, %232 [1, 4] : f64 into vector<4x8xf64>
        %235 = vector.extract %208[1, 5, 0] : f64 from vector<4x8x1xf64>
        %236 = vector.insert %235, %234 [1, 5] : f64 into vector<4x8xf64>
        %237 = vector.extract %208[1, 6, 0] : f64 from vector<4x8x1xf64>
        %238 = vector.insert %237, %236 [1, 6] : f64 into vector<4x8xf64>
        %239 = vector.extract %208[1, 7, 0] : f64 from vector<4x8x1xf64>
        %240 = vector.insert %239, %238 [1, 7] : f64 into vector<4x8xf64>
        %241 = vector.extract %208[2, 0, 0] : f64 from vector<4x8x1xf64>
        %242 = vector.insert %241, %240 [2, 0] : f64 into vector<4x8xf64>
        %243 = vector.extract %208[2, 1, 0] : f64 from vector<4x8x1xf64>
        %244 = vector.insert %243, %242 [2, 1] : f64 into vector<4x8xf64>
        %245 = vector.extract %208[2, 2, 0] : f64 from vector<4x8x1xf64>
        %246 = vector.insert %245, %244 [2, 2] : f64 into vector<4x8xf64>
        %247 = vector.extract %208[2, 3, 0] : f64 from vector<4x8x1xf64>
        %248 = vector.insert %247, %246 [2, 3] : f64 into vector<4x8xf64>
        %249 = vector.extract %208[2, 4, 0] : f64 from vector<4x8x1xf64>
        %250 = vector.insert %249, %248 [2, 4] : f64 into vector<4x8xf64>
        %251 = vector.extract %208[2, 5, 0] : f64 from vector<4x8x1xf64>
        %252 = vector.insert %251, %250 [2, 5] : f64 into vector<4x8xf64>
        %253 = vector.extract %208[2, 6, 0] : f64 from vector<4x8x1xf64>
        %254 = vector.insert %253, %252 [2, 6] : f64 into vector<4x8xf64>
        %255 = vector.extract %208[2, 7, 0] : f64 from vector<4x8x1xf64>
        %256 = vector.insert %255, %254 [2, 7] : f64 into vector<4x8xf64>
        %257 = vector.extract %208[3, 0, 0] : f64 from vector<4x8x1xf64>
        %258 = vector.insert %257, %256 [3, 0] : f64 into vector<4x8xf64>
        %259 = vector.extract %208[3, 1, 0] : f64 from vector<4x8x1xf64>
        %260 = vector.insert %259, %258 [3, 1] : f64 into vector<4x8xf64>
        %261 = vector.extract %208[3, 2, 0] : f64 from vector<4x8x1xf64>
        %262 = vector.insert %261, %260 [3, 2] : f64 into vector<4x8xf64>
        %263 = vector.extract %208[3, 3, 0] : f64 from vector<4x8x1xf64>
        %264 = vector.insert %263, %262 [3, 3] : f64 into vector<4x8xf64>
        %265 = vector.extract %208[3, 4, 0] : f64 from vector<4x8x1xf64>
        %266 = vector.insert %265, %264 [3, 4] : f64 into vector<4x8xf64>
        %267 = vector.extract %208[3, 5, 0] : f64 from vector<4x8x1xf64>
        %268 = vector.insert %267, %266 [3, 5] : f64 into vector<4x8xf64>
        %269 = vector.extract %208[3, 6, 0] : f64 from vector<4x8x1xf64>
        %270 = vector.insert %269, %268 [3, 6] : f64 into vector<4x8xf64>
        %271 = vector.extract %208[3, 7, 0] : f64 from vector<4x8x1xf64>
        %272 = vector.insert %271, %270 [3, 7] : f64 into vector<4x8xf64>
        %273 = arith.addf %arg14, %272 : vector<4x8xf64>
        scf.yield %273 : vector<4x8xf64>
      }
      %40 = vector.transfer_read %alloca[%c0, %c16], %cst_3 {in_bounds = [true, true]} : memref<4x24xf64>, vector<4x8xf64>
      %41 = arith.mulf %39, %40 fastmath<contract> : vector<4x8xf64>
      %42 = vector.transfer_read %alloca_11[%c16], %cst_3 {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
      %43 = vector.extract %41[0] : vector<8xf64> from vector<4x8xf64>
      %44 = arith.addf %43, %42 : vector<8xf64>
      %45 = vector.extract %41[1] : vector<8xf64> from vector<4x8xf64>
      %46 = arith.addf %45, %44 : vector<8xf64>
      %47 = vector.extract %41[2] : vector<8xf64> from vector<4x8xf64>
      %48 = arith.addf %47, %46 : vector<8xf64>
      %49 = vector.extract %41[3] : vector<8xf64> from vector<4x8xf64>
      %50 = arith.addf %49, %48 : vector<8xf64>
      %51 = vector.reduction <add>, %50, %38 : vector<8xf64> into f64
      %52 = vector.splat %51 : vector<f64>
      vector.transfer_write %52, %alloca_12[] : vector<f64>, memref<f64>
      %53 = memref.load %alloca_12[] : memref<f64>
      %54 = arith.addf %arg12, %53 : f64
      scf.yield %54 : f64
    }
    return %0 : f64
  }
  func.func @vdw_single_b1_inplace_pad24(%arg0: memref<20x24xf64>, %arg1: memref<20x24xf64>, %arg2: memref<20x24xf64>, %arg3: memref<20x24xf64>, %arg4: memref<4096x2x24xf64>, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 {
    %cst = arith.constant 0.000000e+00 : f64
    %c0 = arith.constant 0 : index
    %c20 = arith.constant 20 : index
    %c1 = arith.constant 1 : index
    %cst_0 = arith.constant dense<0.000000e+00> : vector<24xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %subview = memref.subview %arg4[%arg5, 0, 0] [1, 2, 24] [1, 1, 1] : memref<4096x2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<2x24xf64>
    %alloca_4 = memref.alloca() {alignment = 64 : i64} : memref<24xf64>
    vector.transfer_write %cst_0, %alloca_4[%c0] {in_bounds = [true]} : vector<24xf64>, memref<24xf64>
    %alloca_5 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %36 = vector.transfer_read %arg0[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg1[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg2[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg3[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %40 = arith.mulf %0, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %1, %37 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %2, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<8xf64>
      %47 = vector.transfer_read %subview[%c0, %arg11], %cst {in_bounds = [true, true]} : memref<2x24xf64, strided<[24, 1], offset: ?>>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %48, %57 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %50, %58 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %48, %59 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %50, %60 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %48, %61 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %50, %62 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %48, %63 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %50, %64 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.shuffle %65, %65 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %67 = vector.extract_strided_slice %66 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %cst_3 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %66 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %66 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %66 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %66 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %66 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %66 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %66 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %66 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %66 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %66 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %66 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %66 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %66 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %66 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %66 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract %46[0] : f64 from vector<8xf64>
      %100 = vector.insert %99, %cst_3 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %46[1] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %46[2] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %46[3] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %46[4] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %46[5] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %46[6] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %46[7] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %99, %114 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %101, %115 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %103, %116 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %105, %117 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %107, %118 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %109, %119 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %111, %120 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %113, %121 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %123 = arith.mulf %98, %122 : vector<2x8x1xf64>
      %124 = vector.extract %123[0, 0, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %126 = vector.extract %123[0, 1, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 1] : f64 into vector<2x8xf64>
      %128 = vector.extract %123[0, 2, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 2] : f64 into vector<2x8xf64>
      %130 = vector.extract %123[0, 3, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 3] : f64 into vector<2x8xf64>
      %132 = vector.extract %123[0, 4, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 4] : f64 into vector<2x8xf64>
      %134 = vector.extract %123[0, 5, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 5] : f64 into vector<2x8xf64>
      %136 = vector.extract %123[0, 6, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 6] : f64 into vector<2x8xf64>
      %138 = vector.extract %123[0, 7, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 7] : f64 into vector<2x8xf64>
      %140 = vector.extract %123[1, 0, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<2x8xf64>
      %142 = vector.extract %123[1, 1, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<2x8xf64>
      %144 = vector.extract %123[1, 2, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<2x8xf64>
      %146 = vector.extract %123[1, 3, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<2x8xf64>
      %148 = vector.extract %123[1, 4, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 4] : f64 into vector<2x8xf64>
      %150 = vector.extract %123[1, 5, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 5] : f64 into vector<2x8xf64>
      %152 = vector.extract %123[1, 6, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 6] : f64 into vector<2x8xf64>
      %154 = vector.extract %123[1, 7, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 7] : f64 into vector<2x8xf64>
      %156 = arith.addf %arg12, %155 : vector<2x8xf64>
      %157 = vector.transfer_read %arg0[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %158 = vector.transfer_read %arg1[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %159 = vector.transfer_read %arg2[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %160 = vector.transfer_read %arg3[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %161 = arith.mulf %0, %157 fastmath<contract> : vector<8xf64>
      %162 = arith.mulf %1, %158 fastmath<contract> : vector<8xf64>
      %163 = arith.addf %161, %162 fastmath<contract> : vector<8xf64>
      %164 = arith.mulf %2, %159 fastmath<contract> : vector<8xf64>
      %165 = arith.mulf %3, %160 fastmath<contract> : vector<8xf64>
      %166 = arith.addf %164, %165 fastmath<contract> : vector<8xf64>
      %167 = arith.addf %163, %166 fastmath<contract> : vector<8xf64>
      %168 = vector.extract %167[0] : f64 from vector<8xf64>
      %169 = vector.insert %168, %cst_3 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %170 = vector.extract %167[1] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %167[2] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %167[3] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %167[4] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %167[5] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %167[6] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.extract %167[7] : f64 from vector<8xf64>
      %183 = vector.insert %182, %181 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %168, %183 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %170, %184 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %172, %185 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %174, %186 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %176, %187 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %178, %188 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %180, %189 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %182, %190 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %192 = arith.mulf %98, %191 : vector<2x8x1xf64>
      %193 = vector.extract %192[0, 0, 0] : f64 from vector<2x8x1xf64>
      %194 = vector.insert %193, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %195 = vector.extract %192[0, 1, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %194 [0, 1] : f64 into vector<2x8xf64>
      %197 = vector.extract %192[0, 2, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 2] : f64 into vector<2x8xf64>
      %199 = vector.extract %192[0, 3, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 3] : f64 into vector<2x8xf64>
      %201 = vector.extract %192[0, 4, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 4] : f64 into vector<2x8xf64>
      %203 = vector.extract %192[0, 5, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 5] : f64 into vector<2x8xf64>
      %205 = vector.extract %192[0, 6, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 6] : f64 into vector<2x8xf64>
      %207 = vector.extract %192[0, 7, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [0, 7] : f64 into vector<2x8xf64>
      %209 = vector.extract %192[1, 0, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [1, 0] : f64 into vector<2x8xf64>
      %211 = vector.extract %192[1, 1, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 1] : f64 into vector<2x8xf64>
      %213 = vector.extract %192[1, 2, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 2] : f64 into vector<2x8xf64>
      %215 = vector.extract %192[1, 3, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 3] : f64 into vector<2x8xf64>
      %217 = vector.extract %192[1, 4, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 4] : f64 into vector<2x8xf64>
      %219 = vector.extract %192[1, 5, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 5] : f64 into vector<2x8xf64>
      %221 = vector.extract %192[1, 6, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 6] : f64 into vector<2x8xf64>
      %223 = vector.extract %192[1, 7, 0] : f64 from vector<2x8x1xf64>
      %224 = vector.insert %223, %222 [1, 7] : f64 into vector<2x8xf64>
      %225 = arith.addf %arg13, %224 : vector<2x8xf64>
      scf.yield %156, %225 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.splat %arg10 : vector<2x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<2x8xf64>
    vector.transfer_write %6, %alloca[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %7 = vector.transfer_read %subview[%c0, %c0], %cst {in_bounds = [true, true]} : memref<2x24xf64, strided<[24, 1], offset: ?>>, vector<2x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<2x8xf64>
    %9 = vector.transfer_read %alloca_4[%c0], %cst {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<2x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.reduction <add>, %13, %cst : vector<8xf64> into f64
    %15 = arith.mulf %5, %4#0 : vector<2x8xf64>
    vector.transfer_write %15, %alloca[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %16 = vector.transfer_read %subview[%c0, %c8], %cst {in_bounds = [true, true]} : memref<2x24xf64, strided<[24, 1], offset: ?>>, vector<2x8xf64>
    %17 = arith.mulf %4#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %alloca_4[%c8], %cst {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %14 : vector<8xf64> into f64
    %24 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<2x8xf64>) {
      %36 = vector.transfer_read %arg0[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg1[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg2[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg3[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x24xf64>, vector<8xf64>
      %40 = arith.mulf %0, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %1, %37 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %2, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<8xf64>
      %47 = vector.transfer_read %subview[%c0, %arg11], %cst {in_bounds = [true, true]} : memref<2x24xf64, strided<[24, 1], offset: ?>>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %48, %57 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %50, %58 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %48, %59 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %50, %60 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %48, %61 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %50, %62 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %48, %63 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %50, %64 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.shuffle %65, %65 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %67 = vector.extract_strided_slice %66 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %cst_3 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %66 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %66 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %66 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %66 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %66 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %66 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %66 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %66 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %66 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %66 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %66 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %66 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %66 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %66 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %66 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract %46[0] : f64 from vector<8xf64>
      %100 = vector.insert %99, %cst_3 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %46[1] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %46[2] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %46[3] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %46[4] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %46[5] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %46[6] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %46[7] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %99, %114 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %101, %115 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %103, %116 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %105, %117 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %107, %118 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %109, %119 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %111, %120 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %113, %121 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %123 = arith.mulf %98, %122 : vector<2x8x1xf64>
      %124 = vector.extract %123[0, 0, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %126 = vector.extract %123[0, 1, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 1] : f64 into vector<2x8xf64>
      %128 = vector.extract %123[0, 2, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 2] : f64 into vector<2x8xf64>
      %130 = vector.extract %123[0, 3, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 3] : f64 into vector<2x8xf64>
      %132 = vector.extract %123[0, 4, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 4] : f64 into vector<2x8xf64>
      %134 = vector.extract %123[0, 5, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 5] : f64 into vector<2x8xf64>
      %136 = vector.extract %123[0, 6, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 6] : f64 into vector<2x8xf64>
      %138 = vector.extract %123[0, 7, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 7] : f64 into vector<2x8xf64>
      %140 = vector.extract %123[1, 0, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<2x8xf64>
      %142 = vector.extract %123[1, 1, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<2x8xf64>
      %144 = vector.extract %123[1, 2, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<2x8xf64>
      %146 = vector.extract %123[1, 3, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<2x8xf64>
      %148 = vector.extract %123[1, 4, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 4] : f64 into vector<2x8xf64>
      %150 = vector.extract %123[1, 5, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 5] : f64 into vector<2x8xf64>
      %152 = vector.extract %123[1, 6, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 6] : f64 into vector<2x8xf64>
      %154 = vector.extract %123[1, 7, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 7] : f64 into vector<2x8xf64>
      %156 = arith.addf %arg12, %155 : vector<2x8xf64>
      scf.yield %156 : vector<2x8xf64>
    }
    %25 = arith.mulf %5, %24 : vector<2x8xf64>
    vector.transfer_write %25, %alloca[%c0, %c16] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x24xf64>
    %26 = vector.transfer_read %subview[%c0, %c16], %cst {in_bounds = [true, true]} : memref<2x24xf64, strided<[24, 1], offset: ?>>, vector<2x8xf64>
    %27 = arith.mulf %24, %26 fastmath<contract> : vector<2x8xf64>
    %28 = vector.transfer_read %alloca_4[%c16], %cst {in_bounds = [true]} : memref<24xf64>, vector<8xf64>
    %29 = vector.extract %27[0] : vector<8xf64> from vector<2x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.extract %27[1] : vector<8xf64> from vector<2x8xf64>
    %32 = arith.addf %31, %30 : vector<8xf64>
    %33 = vector.reduction <add>, %32, %23 : vector<8xf64> into f64
    %34 = vector.splat %33 : vector<f64>
    vector.transfer_write %34, %alloca_5[] : vector<f64>, memref<f64>
    %35 = memref.load %alloca_5[] : memref<f64>
    memref.copy %alloca, %subview : memref<2x24xf64> to memref<2x24xf64, strided<[24, 1], offset: ?>>
    return %35 : f64
  }
  func.func @vdw_core_b2_full_pad20(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<4x20xf64>, %arg5: memref<4x20xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 attributes {pilot.pattern = "contraction_2cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<20xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
    vector.transfer_write %cst_5, %alloca[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
    %alloca_7 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4, %arg13 = %cst_4) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %53 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %54 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %55 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %56 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %57 = arith.mulf %0, %53 fastmath<contract> : vector<8xf64>
      %58 = arith.mulf %1, %54 fastmath<contract> : vector<8xf64>
      %59 = arith.addf %57, %58 fastmath<contract> : vector<8xf64>
      %60 = arith.mulf %2, %55 fastmath<contract> : vector<8xf64>
      %61 = arith.mulf %3, %56 fastmath<contract> : vector<8xf64>
      %62 = arith.addf %60, %61 fastmath<contract> : vector<8xf64>
      %63 = arith.addf %59, %62 fastmath<contract> : vector<8xf64>
      %64 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %65 = vector.extract %64[0] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.extract %64[1] : vector<1xf64> from vector<4x1xf64>
      %68 = vector.insert_strided_slice %67, %66 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.extract %64[2] : vector<1xf64> from vector<4x1xf64>
      %70 = vector.insert_strided_slice %69, %68 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.extract %64[3] : vector<1xf64> from vector<4x1xf64>
      %72 = vector.insert_strided_slice %71, %70 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %65, %72 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %67, %73 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %69, %74 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %71, %75 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %65, %76 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %67, %77 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %69, %78 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %71, %79 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %65, %80 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %67, %81 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %69, %82 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %71, %83 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %65, %84 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %67, %85 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %69, %86 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %71, %87 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %65, %88 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %67, %89 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %69, %90 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %71, %91 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %65, %92 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %67, %93 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %69, %94 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.insert_strided_slice %71, %95 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %97 = vector.insert_strided_slice %65, %96 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %98 = vector.insert_strided_slice %67, %97 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %99 = vector.insert_strided_slice %69, %98 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %100 = vector.insert_strided_slice %71, %99 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %101 = vector.shuffle %100, %100 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %102 = vector.extract_strided_slice %101 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %103 = vector.insert %102, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %104 = vector.extract_strided_slice %101 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %106 = vector.extract_strided_slice %101 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %108 = vector.extract_strided_slice %101 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %110 = vector.extract_strided_slice %101 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %112 = vector.extract_strided_slice %101 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %114 = vector.extract_strided_slice %101 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %116 = vector.extract_strided_slice %101 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %118 = vector.extract_strided_slice %101 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %119 = vector.insert %118, %117 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %120 = vector.extract_strided_slice %101 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %121 = vector.insert %120, %119 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %122 = vector.extract_strided_slice %101 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %123 = vector.insert %122, %121 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %124 = vector.extract_strided_slice %101 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %125 = vector.insert %124, %123 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %126 = vector.extract_strided_slice %101 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %127 = vector.insert %126, %125 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %128 = vector.extract_strided_slice %101 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %129 = vector.insert %128, %127 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %130 = vector.extract_strided_slice %101 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %131 = vector.insert %130, %129 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %132 = vector.extract_strided_slice %101 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %133 = vector.insert %132, %131 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %134 = vector.extract_strided_slice %101 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %135 = vector.insert %134, %133 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %136 = vector.extract_strided_slice %101 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %137 = vector.insert %136, %135 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %138 = vector.extract_strided_slice %101 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %139 = vector.insert %138, %137 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %140 = vector.extract_strided_slice %101 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %141 = vector.insert %140, %139 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %142 = vector.extract_strided_slice %101 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %143 = vector.insert %142, %141 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %144 = vector.extract_strided_slice %101 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %145 = vector.insert %144, %143 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %146 = vector.extract_strided_slice %101 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %147 = vector.insert %146, %145 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %148 = vector.extract_strided_slice %101 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %149 = vector.insert %148, %147 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %150 = vector.extract_strided_slice %101 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %151 = vector.insert %150, %149 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %152 = vector.extract_strided_slice %101 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %153 = vector.insert %152, %151 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %154 = vector.extract_strided_slice %101 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %155 = vector.insert %154, %153 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %156 = vector.extract_strided_slice %101 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %157 = vector.insert %156, %155 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %158 = vector.extract_strided_slice %101 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %159 = vector.insert %158, %157 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %160 = vector.extract_strided_slice %101 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %161 = vector.insert %160, %159 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %162 = vector.extract_strided_slice %101 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %163 = vector.insert %162, %161 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %164 = vector.extract_strided_slice %101 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %165 = vector.insert %164, %163 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %166 = vector.extract %63[0] : f64 from vector<8xf64>
      %167 = vector.insert %166, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %168 = vector.extract %63[1] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %170 = vector.extract %63[2] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %172 = vector.extract %63[3] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.extract %63[4] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.extract %63[5] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.extract %63[6] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.extract %63[7] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %166, %181 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %168, %182 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %170, %183 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %172, %184 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %174, %185 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %176, %186 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %178, %187 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %180, %188 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %166, %189 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %168, %190 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %170, %191 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %172, %192 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %174, %193 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %176, %194 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %178, %195 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %180, %196 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %166, %197 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %168, %198 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %170, %199 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %201 = vector.insert %172, %200 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %202 = vector.insert %174, %201 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %203 = vector.insert %176, %202 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %204 = vector.insert %178, %203 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %205 = vector.insert %180, %204 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %206 = arith.mulf %165, %205 : vector<4x8x1xf64>
      %207 = vector.extract %206[0, 0, 0] : f64 from vector<4x8x1xf64>
      %208 = vector.insert %207, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %209 = vector.extract %206[0, 1, 0] : f64 from vector<4x8x1xf64>
      %210 = vector.insert %209, %208 [0, 1] : f64 into vector<4x8xf64>
      %211 = vector.extract %206[0, 2, 0] : f64 from vector<4x8x1xf64>
      %212 = vector.insert %211, %210 [0, 2] : f64 into vector<4x8xf64>
      %213 = vector.extract %206[0, 3, 0] : f64 from vector<4x8x1xf64>
      %214 = vector.insert %213, %212 [0, 3] : f64 into vector<4x8xf64>
      %215 = vector.extract %206[0, 4, 0] : f64 from vector<4x8x1xf64>
      %216 = vector.insert %215, %214 [0, 4] : f64 into vector<4x8xf64>
      %217 = vector.extract %206[0, 5, 0] : f64 from vector<4x8x1xf64>
      %218 = vector.insert %217, %216 [0, 5] : f64 into vector<4x8xf64>
      %219 = vector.extract %206[0, 6, 0] : f64 from vector<4x8x1xf64>
      %220 = vector.insert %219, %218 [0, 6] : f64 into vector<4x8xf64>
      %221 = vector.extract %206[0, 7, 0] : f64 from vector<4x8x1xf64>
      %222 = vector.insert %221, %220 [0, 7] : f64 into vector<4x8xf64>
      %223 = vector.extract %206[1, 0, 0] : f64 from vector<4x8x1xf64>
      %224 = vector.insert %223, %222 [1, 0] : f64 into vector<4x8xf64>
      %225 = vector.extract %206[1, 1, 0] : f64 from vector<4x8x1xf64>
      %226 = vector.insert %225, %224 [1, 1] : f64 into vector<4x8xf64>
      %227 = vector.extract %206[1, 2, 0] : f64 from vector<4x8x1xf64>
      %228 = vector.insert %227, %226 [1, 2] : f64 into vector<4x8xf64>
      %229 = vector.extract %206[1, 3, 0] : f64 from vector<4x8x1xf64>
      %230 = vector.insert %229, %228 [1, 3] : f64 into vector<4x8xf64>
      %231 = vector.extract %206[1, 4, 0] : f64 from vector<4x8x1xf64>
      %232 = vector.insert %231, %230 [1, 4] : f64 into vector<4x8xf64>
      %233 = vector.extract %206[1, 5, 0] : f64 from vector<4x8x1xf64>
      %234 = vector.insert %233, %232 [1, 5] : f64 into vector<4x8xf64>
      %235 = vector.extract %206[1, 6, 0] : f64 from vector<4x8x1xf64>
      %236 = vector.insert %235, %234 [1, 6] : f64 into vector<4x8xf64>
      %237 = vector.extract %206[1, 7, 0] : f64 from vector<4x8x1xf64>
      %238 = vector.insert %237, %236 [1, 7] : f64 into vector<4x8xf64>
      %239 = vector.extract %206[2, 0, 0] : f64 from vector<4x8x1xf64>
      %240 = vector.insert %239, %238 [2, 0] : f64 into vector<4x8xf64>
      %241 = vector.extract %206[2, 1, 0] : f64 from vector<4x8x1xf64>
      %242 = vector.insert %241, %240 [2, 1] : f64 into vector<4x8xf64>
      %243 = vector.extract %206[2, 2, 0] : f64 from vector<4x8x1xf64>
      %244 = vector.insert %243, %242 [2, 2] : f64 into vector<4x8xf64>
      %245 = vector.extract %206[2, 3, 0] : f64 from vector<4x8x1xf64>
      %246 = vector.insert %245, %244 [2, 3] : f64 into vector<4x8xf64>
      %247 = vector.extract %206[2, 4, 0] : f64 from vector<4x8x1xf64>
      %248 = vector.insert %247, %246 [2, 4] : f64 into vector<4x8xf64>
      %249 = vector.extract %206[2, 5, 0] : f64 from vector<4x8x1xf64>
      %250 = vector.insert %249, %248 [2, 5] : f64 into vector<4x8xf64>
      %251 = vector.extract %206[2, 6, 0] : f64 from vector<4x8x1xf64>
      %252 = vector.insert %251, %250 [2, 6] : f64 into vector<4x8xf64>
      %253 = vector.extract %206[2, 7, 0] : f64 from vector<4x8x1xf64>
      %254 = vector.insert %253, %252 [2, 7] : f64 into vector<4x8xf64>
      %255 = vector.extract %206[3, 0, 0] : f64 from vector<4x8x1xf64>
      %256 = vector.insert %255, %254 [3, 0] : f64 into vector<4x8xf64>
      %257 = vector.extract %206[3, 1, 0] : f64 from vector<4x8x1xf64>
      %258 = vector.insert %257, %256 [3, 1] : f64 into vector<4x8xf64>
      %259 = vector.extract %206[3, 2, 0] : f64 from vector<4x8x1xf64>
      %260 = vector.insert %259, %258 [3, 2] : f64 into vector<4x8xf64>
      %261 = vector.extract %206[3, 3, 0] : f64 from vector<4x8x1xf64>
      %262 = vector.insert %261, %260 [3, 3] : f64 into vector<4x8xf64>
      %263 = vector.extract %206[3, 4, 0] : f64 from vector<4x8x1xf64>
      %264 = vector.insert %263, %262 [3, 4] : f64 into vector<4x8xf64>
      %265 = vector.extract %206[3, 5, 0] : f64 from vector<4x8x1xf64>
      %266 = vector.insert %265, %264 [3, 5] : f64 into vector<4x8xf64>
      %267 = vector.extract %206[3, 6, 0] : f64 from vector<4x8x1xf64>
      %268 = vector.insert %267, %266 [3, 6] : f64 into vector<4x8xf64>
      %269 = vector.extract %206[3, 7, 0] : f64 from vector<4x8x1xf64>
      %270 = vector.insert %269, %268 [3, 7] : f64 into vector<4x8xf64>
      %271 = arith.addf %arg12, %270 : vector<4x8xf64>
      %272 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %273 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %274 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %275 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %276 = arith.mulf %0, %272 fastmath<contract> : vector<8xf64>
      %277 = arith.mulf %1, %273 fastmath<contract> : vector<8xf64>
      %278 = arith.addf %276, %277 fastmath<contract> : vector<8xf64>
      %279 = arith.mulf %2, %274 fastmath<contract> : vector<8xf64>
      %280 = arith.mulf %3, %275 fastmath<contract> : vector<8xf64>
      %281 = arith.addf %279, %280 fastmath<contract> : vector<8xf64>
      %282 = arith.addf %278, %281 fastmath<contract> : vector<8xf64>
      %283 = vector.extract %282[0] : f64 from vector<8xf64>
      %284 = vector.insert %283, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %285 = vector.extract %282[1] : f64 from vector<8xf64>
      %286 = vector.insert %285, %284 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %287 = vector.extract %282[2] : f64 from vector<8xf64>
      %288 = vector.insert %287, %286 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %289 = vector.extract %282[3] : f64 from vector<8xf64>
      %290 = vector.insert %289, %288 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %291 = vector.extract %282[4] : f64 from vector<8xf64>
      %292 = vector.insert %291, %290 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.extract %282[5] : f64 from vector<8xf64>
      %294 = vector.insert %293, %292 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.extract %282[6] : f64 from vector<8xf64>
      %296 = vector.insert %295, %294 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.extract %282[7] : f64 from vector<8xf64>
      %298 = vector.insert %297, %296 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %283, %298 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %285, %299 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %287, %300 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %289, %301 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %291, %302 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %293, %303 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %295, %304 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %297, %305 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %283, %306 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %285, %307 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %287, %308 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %289, %309 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %291, %310 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %293, %311 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %295, %312 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %297, %313 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %283, %314 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %285, %315 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %317 = vector.insert %287, %316 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %318 = vector.insert %289, %317 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %319 = vector.insert %291, %318 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %320 = vector.insert %293, %319 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %321 = vector.insert %295, %320 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %322 = vector.insert %297, %321 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %323 = arith.mulf %165, %322 : vector<4x8x1xf64>
      %324 = vector.extract %323[0, 0, 0] : f64 from vector<4x8x1xf64>
      %325 = vector.insert %324, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %326 = vector.extract %323[0, 1, 0] : f64 from vector<4x8x1xf64>
      %327 = vector.insert %326, %325 [0, 1] : f64 into vector<4x8xf64>
      %328 = vector.extract %323[0, 2, 0] : f64 from vector<4x8x1xf64>
      %329 = vector.insert %328, %327 [0, 2] : f64 into vector<4x8xf64>
      %330 = vector.extract %323[0, 3, 0] : f64 from vector<4x8x1xf64>
      %331 = vector.insert %330, %329 [0, 3] : f64 into vector<4x8xf64>
      %332 = vector.extract %323[0, 4, 0] : f64 from vector<4x8x1xf64>
      %333 = vector.insert %332, %331 [0, 4] : f64 into vector<4x8xf64>
      %334 = vector.extract %323[0, 5, 0] : f64 from vector<4x8x1xf64>
      %335 = vector.insert %334, %333 [0, 5] : f64 into vector<4x8xf64>
      %336 = vector.extract %323[0, 6, 0] : f64 from vector<4x8x1xf64>
      %337 = vector.insert %336, %335 [0, 6] : f64 into vector<4x8xf64>
      %338 = vector.extract %323[0, 7, 0] : f64 from vector<4x8x1xf64>
      %339 = vector.insert %338, %337 [0, 7] : f64 into vector<4x8xf64>
      %340 = vector.extract %323[1, 0, 0] : f64 from vector<4x8x1xf64>
      %341 = vector.insert %340, %339 [1, 0] : f64 into vector<4x8xf64>
      %342 = vector.extract %323[1, 1, 0] : f64 from vector<4x8x1xf64>
      %343 = vector.insert %342, %341 [1, 1] : f64 into vector<4x8xf64>
      %344 = vector.extract %323[1, 2, 0] : f64 from vector<4x8x1xf64>
      %345 = vector.insert %344, %343 [1, 2] : f64 into vector<4x8xf64>
      %346 = vector.extract %323[1, 3, 0] : f64 from vector<4x8x1xf64>
      %347 = vector.insert %346, %345 [1, 3] : f64 into vector<4x8xf64>
      %348 = vector.extract %323[1, 4, 0] : f64 from vector<4x8x1xf64>
      %349 = vector.insert %348, %347 [1, 4] : f64 into vector<4x8xf64>
      %350 = vector.extract %323[1, 5, 0] : f64 from vector<4x8x1xf64>
      %351 = vector.insert %350, %349 [1, 5] : f64 into vector<4x8xf64>
      %352 = vector.extract %323[1, 6, 0] : f64 from vector<4x8x1xf64>
      %353 = vector.insert %352, %351 [1, 6] : f64 into vector<4x8xf64>
      %354 = vector.extract %323[1, 7, 0] : f64 from vector<4x8x1xf64>
      %355 = vector.insert %354, %353 [1, 7] : f64 into vector<4x8xf64>
      %356 = vector.extract %323[2, 0, 0] : f64 from vector<4x8x1xf64>
      %357 = vector.insert %356, %355 [2, 0] : f64 into vector<4x8xf64>
      %358 = vector.extract %323[2, 1, 0] : f64 from vector<4x8x1xf64>
      %359 = vector.insert %358, %357 [2, 1] : f64 into vector<4x8xf64>
      %360 = vector.extract %323[2, 2, 0] : f64 from vector<4x8x1xf64>
      %361 = vector.insert %360, %359 [2, 2] : f64 into vector<4x8xf64>
      %362 = vector.extract %323[2, 3, 0] : f64 from vector<4x8x1xf64>
      %363 = vector.insert %362, %361 [2, 3] : f64 into vector<4x8xf64>
      %364 = vector.extract %323[2, 4, 0] : f64 from vector<4x8x1xf64>
      %365 = vector.insert %364, %363 [2, 4] : f64 into vector<4x8xf64>
      %366 = vector.extract %323[2, 5, 0] : f64 from vector<4x8x1xf64>
      %367 = vector.insert %366, %365 [2, 5] : f64 into vector<4x8xf64>
      %368 = vector.extract %323[2, 6, 0] : f64 from vector<4x8x1xf64>
      %369 = vector.insert %368, %367 [2, 6] : f64 into vector<4x8xf64>
      %370 = vector.extract %323[2, 7, 0] : f64 from vector<4x8x1xf64>
      %371 = vector.insert %370, %369 [2, 7] : f64 into vector<4x8xf64>
      %372 = vector.extract %323[3, 0, 0] : f64 from vector<4x8x1xf64>
      %373 = vector.insert %372, %371 [3, 0] : f64 into vector<4x8xf64>
      %374 = vector.extract %323[3, 1, 0] : f64 from vector<4x8x1xf64>
      %375 = vector.insert %374, %373 [3, 1] : f64 into vector<4x8xf64>
      %376 = vector.extract %323[3, 2, 0] : f64 from vector<4x8x1xf64>
      %377 = vector.insert %376, %375 [3, 2] : f64 into vector<4x8xf64>
      %378 = vector.extract %323[3, 3, 0] : f64 from vector<4x8x1xf64>
      %379 = vector.insert %378, %377 [3, 3] : f64 into vector<4x8xf64>
      %380 = vector.extract %323[3, 4, 0] : f64 from vector<4x8x1xf64>
      %381 = vector.insert %380, %379 [3, 4] : f64 into vector<4x8xf64>
      %382 = vector.extract %323[3, 5, 0] : f64 from vector<4x8x1xf64>
      %383 = vector.insert %382, %381 [3, 5] : f64 into vector<4x8xf64>
      %384 = vector.extract %323[3, 6, 0] : f64 from vector<4x8x1xf64>
      %385 = vector.insert %384, %383 [3, 6] : f64 into vector<4x8xf64>
      %386 = vector.extract %323[3, 7, 0] : f64 from vector<4x8x1xf64>
      %387 = vector.insert %386, %385 [3, 7] : f64 into vector<4x8xf64>
      %388 = arith.addf %arg13, %387 : vector<4x8xf64>
      scf.yield %271, %388 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.splat %arg10 : vector<4x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<4x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<4x8xf64>
    %9 = vector.transfer_read %alloca[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<4x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<4x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.extract %8[2] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %8[3] : vector<8xf64> from vector<4x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.reduction <add>, %17, %cst_6 : vector<8xf64> into f64
    %19 = arith.mulf %5, %4#0 : vector<4x8xf64>
    vector.transfer_write %19, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
    %20 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %21 = arith.mulf %4#0, %20 fastmath<contract> : vector<4x8xf64>
    %22 = vector.transfer_read %alloca[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %23 = vector.extract %21[0] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %21[1] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %21[2] : vector<8xf64> from vector<4x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.extract %21[3] : vector<8xf64> from vector<4x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.reduction <add>, %30, %18 : vector<8xf64> into f64
    %32 = vector.splat %arg6 : vector<4xf64>
    %33 = vector.splat %arg7 : vector<4xf64>
    %34 = vector.splat %arg8 : vector<4xf64>
    %35 = vector.splat %arg9 : vector<4xf64>
    %36 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<4x4xf64>) {
      %53 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %54 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %55 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %56 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %57 = arith.mulf %32, %53 fastmath<contract> : vector<4xf64>
      %58 = arith.mulf %33, %54 fastmath<contract> : vector<4xf64>
      %59 = arith.addf %57, %58 fastmath<contract> : vector<4xf64>
      %60 = arith.mulf %34, %55 fastmath<contract> : vector<4xf64>
      %61 = arith.mulf %35, %56 fastmath<contract> : vector<4xf64>
      %62 = arith.addf %60, %61 fastmath<contract> : vector<4xf64>
      %63 = arith.addf %59, %62 fastmath<contract> : vector<4xf64>
      %64 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %65 = vector.extract %64[0] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.extract %64[1] : vector<1xf64> from vector<4x1xf64>
      %68 = vector.insert_strided_slice %67, %66 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.extract %64[2] : vector<1xf64> from vector<4x1xf64>
      %70 = vector.insert_strided_slice %69, %68 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.extract %64[3] : vector<1xf64> from vector<4x1xf64>
      %72 = vector.insert_strided_slice %71, %70 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %65, %72 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %67, %73 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %69, %74 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %71, %75 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.insert_strided_slice %65, %76 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %78 = vector.insert_strided_slice %67, %77 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %79 = vector.insert_strided_slice %69, %78 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %80 = vector.insert_strided_slice %71, %79 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %81 = vector.insert_strided_slice %65, %80 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %82 = vector.insert_strided_slice %67, %81 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %83 = vector.insert_strided_slice %69, %82 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %84 = vector.insert_strided_slice %71, %83 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %85 = vector.shuffle %84, %84 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %86 = vector.extract_strided_slice %85 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %88 = vector.extract_strided_slice %85 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %90 = vector.extract_strided_slice %85 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %92 = vector.extract_strided_slice %85 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %94 = vector.extract_strided_slice %85 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %96 = vector.extract_strided_slice %85 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %98 = vector.extract_strided_slice %85 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %100 = vector.extract_strided_slice %85 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %102 = vector.extract_strided_slice %85 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %104 = vector.extract_strided_slice %85 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %106 = vector.extract_strided_slice %85 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %108 = vector.extract_strided_slice %85 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %110 = vector.extract_strided_slice %85 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %112 = vector.extract_strided_slice %85 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %114 = vector.extract_strided_slice %85 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %116 = vector.extract_strided_slice %85 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %118 = vector.extract %63[0] : f64 from vector<4xf64>
      %119 = vector.insert %118, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %120 = vector.extract %63[1] : f64 from vector<4xf64>
      %121 = vector.insert %120, %119 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %122 = vector.extract %63[2] : f64 from vector<4xf64>
      %123 = vector.insert %122, %121 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.extract %63[3] : f64 from vector<4xf64>
      %125 = vector.insert %124, %123 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %118, %125 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %120, %126 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %122, %127 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %124, %128 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %130 = vector.insert %118, %129 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %131 = vector.insert %120, %130 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %132 = vector.insert %122, %131 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %133 = vector.insert %124, %132 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %134 = vector.insert %118, %133 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %135 = vector.insert %120, %134 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %136 = vector.insert %122, %135 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %137 = vector.insert %124, %136 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %138 = arith.mulf %117, %137 : vector<4x4x1xf64>
      %139 = vector.extract %138[0, 0, 0] : f64 from vector<4x4x1xf64>
      %140 = vector.insert %139, %cst_3 [0, 0] : f64 into vector<4x4xf64>
      %141 = vector.extract %138[0, 1, 0] : f64 from vector<4x4x1xf64>
      %142 = vector.insert %141, %140 [0, 1] : f64 into vector<4x4xf64>
      %143 = vector.extract %138[0, 2, 0] : f64 from vector<4x4x1xf64>
      %144 = vector.insert %143, %142 [0, 2] : f64 into vector<4x4xf64>
      %145 = vector.extract %138[0, 3, 0] : f64 from vector<4x4x1xf64>
      %146 = vector.insert %145, %144 [0, 3] : f64 into vector<4x4xf64>
      %147 = vector.extract %138[1, 0, 0] : f64 from vector<4x4x1xf64>
      %148 = vector.insert %147, %146 [1, 0] : f64 into vector<4x4xf64>
      %149 = vector.extract %138[1, 1, 0] : f64 from vector<4x4x1xf64>
      %150 = vector.insert %149, %148 [1, 1] : f64 into vector<4x4xf64>
      %151 = vector.extract %138[1, 2, 0] : f64 from vector<4x4x1xf64>
      %152 = vector.insert %151, %150 [1, 2] : f64 into vector<4x4xf64>
      %153 = vector.extract %138[1, 3, 0] : f64 from vector<4x4x1xf64>
      %154 = vector.insert %153, %152 [1, 3] : f64 into vector<4x4xf64>
      %155 = vector.extract %138[2, 0, 0] : f64 from vector<4x4x1xf64>
      %156 = vector.insert %155, %154 [2, 0] : f64 into vector<4x4xf64>
      %157 = vector.extract %138[2, 1, 0] : f64 from vector<4x4x1xf64>
      %158 = vector.insert %157, %156 [2, 1] : f64 into vector<4x4xf64>
      %159 = vector.extract %138[2, 2, 0] : f64 from vector<4x4x1xf64>
      %160 = vector.insert %159, %158 [2, 2] : f64 into vector<4x4xf64>
      %161 = vector.extract %138[2, 3, 0] : f64 from vector<4x4x1xf64>
      %162 = vector.insert %161, %160 [2, 3] : f64 into vector<4x4xf64>
      %163 = vector.extract %138[3, 0, 0] : f64 from vector<4x4x1xf64>
      %164 = vector.insert %163, %162 [3, 0] : f64 into vector<4x4xf64>
      %165 = vector.extract %138[3, 1, 0] : f64 from vector<4x4x1xf64>
      %166 = vector.insert %165, %164 [3, 1] : f64 into vector<4x4xf64>
      %167 = vector.extract %138[3, 2, 0] : f64 from vector<4x4x1xf64>
      %168 = vector.insert %167, %166 [3, 2] : f64 into vector<4x4xf64>
      %169 = vector.extract %138[3, 3, 0] : f64 from vector<4x4x1xf64>
      %170 = vector.insert %169, %168 [3, 3] : f64 into vector<4x4xf64>
      %171 = arith.addf %arg12, %170 : vector<4x4xf64>
      scf.yield %171 : vector<4x4xf64>
    }
    %37 = vector.splat %arg10 : vector<4x4xf64>
    %38 = arith.mulf %37, %36 : vector<4x4xf64>
    vector.transfer_write %38, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, memref<4x20xf64>
    %39 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
    %40 = arith.mulf %36, %39 fastmath<contract> : vector<4x4xf64>
    %41 = vector.transfer_read %alloca[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
    %42 = vector.extract %40[0] : vector<4xf64> from vector<4x4xf64>
    %43 = arith.addf %42, %41 : vector<4xf64>
    %44 = vector.extract %40[1] : vector<4xf64> from vector<4x4xf64>
    %45 = arith.addf %44, %43 : vector<4xf64>
    %46 = vector.extract %40[2] : vector<4xf64> from vector<4x4xf64>
    %47 = arith.addf %46, %45 : vector<4xf64>
    %48 = vector.extract %40[3] : vector<4xf64> from vector<4x4xf64>
    %49 = arith.addf %48, %47 : vector<4xf64>
    %50 = vector.reduction <add>, %49, %31 : vector<4xf64> into f64
    %51 = vector.splat %50 : vector<f64>
    vector.transfer_write %51, %alloca_7[] : vector<f64>, memref<f64>
    %52 = memref.load %alloca_7[] : memref<f64>
    return %52 : f64
  }
  func.func @vdw_core_b2_eo_pad20(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<20xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
    vector.transfer_write %cst_5, %alloca[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
    %alloca_7 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4, %arg11 = %cst_4) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %48 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %51 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %52 = arith.mulf %0, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.mulf %1, %49 fastmath<contract> : vector<8xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %2, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.mulf %3, %51 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<8xf64>
      %58 = arith.addf %54, %57 fastmath<contract> : vector<8xf64>
      %59 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %60 = vector.extract %59[0] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %59[1] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.extract %59[2] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.extract %59[3] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %60, %67 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %62, %68 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %64, %69 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %66, %70 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %60, %71 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %62, %72 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %64, %73 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %66, %74 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %60, %75 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %62, %76 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %64, %77 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %66, %78 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %60, %79 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %62, %80 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %64, %81 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %66, %82 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %60, %83 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %62, %84 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %64, %85 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %66, %86 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %60, %87 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %62, %88 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %64, %89 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %66, %90 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %60, %91 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %62, %92 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %64, %93 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %66, %94 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.shuffle %95, %95 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %97 = vector.extract_strided_slice %96 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %96 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %96 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %96 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %96 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %96 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %96 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %96 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %96 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %96 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %96 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %96 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %96 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %96 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %96 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %96 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %96 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %96 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %96 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %96 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %96 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %96 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %96 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %96 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %96 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %96 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %96 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %96 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %96 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %96 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract_strided_slice %96 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %158 = vector.insert %157, %156 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %159 = vector.extract_strided_slice %96 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %160 = vector.insert %159, %158 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %161 = vector.extract %58[0] : f64 from vector<8xf64>
      %162 = vector.insert %161, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %58[1] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %58[2] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %58[3] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %58[4] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %58[5] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.extract %58[6] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.extract %58[7] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %161, %176 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %163, %177 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %165, %178 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %167, %179 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %169, %180 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %171, %181 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %173, %182 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %175, %183 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %161, %184 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %163, %185 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %165, %186 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %167, %187 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %169, %188 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %171, %189 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %173, %190 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %175, %191 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %161, %192 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %163, %193 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %165, %194 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %167, %195 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %169, %196 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %171, %197 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %173, %198 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %175, %199 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %201 = arith.mulf %160, %200 : vector<4x8x1xf64>
      %202 = vector.extract %201[0, 0, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %204 = vector.extract %201[0, 1, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 1] : f64 into vector<4x8xf64>
      %206 = vector.extract %201[0, 2, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 2] : f64 into vector<4x8xf64>
      %208 = vector.extract %201[0, 3, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 3] : f64 into vector<4x8xf64>
      %210 = vector.extract %201[0, 4, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 4] : f64 into vector<4x8xf64>
      %212 = vector.extract %201[0, 5, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 5] : f64 into vector<4x8xf64>
      %214 = vector.extract %201[0, 6, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [0, 6] : f64 into vector<4x8xf64>
      %216 = vector.extract %201[0, 7, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [0, 7] : f64 into vector<4x8xf64>
      %218 = vector.extract %201[1, 0, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 0] : f64 into vector<4x8xf64>
      %220 = vector.extract %201[1, 1, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 1] : f64 into vector<4x8xf64>
      %222 = vector.extract %201[1, 2, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 2] : f64 into vector<4x8xf64>
      %224 = vector.extract %201[1, 3, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 3] : f64 into vector<4x8xf64>
      %226 = vector.extract %201[1, 4, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 4] : f64 into vector<4x8xf64>
      %228 = vector.extract %201[1, 5, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 5] : f64 into vector<4x8xf64>
      %230 = vector.extract %201[1, 6, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [1, 6] : f64 into vector<4x8xf64>
      %232 = vector.extract %201[1, 7, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [1, 7] : f64 into vector<4x8xf64>
      %234 = vector.extract %201[2, 0, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 0] : f64 into vector<4x8xf64>
      %236 = vector.extract %201[2, 1, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 1] : f64 into vector<4x8xf64>
      %238 = vector.extract %201[2, 2, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 2] : f64 into vector<4x8xf64>
      %240 = vector.extract %201[2, 3, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 3] : f64 into vector<4x8xf64>
      %242 = vector.extract %201[2, 4, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 4] : f64 into vector<4x8xf64>
      %244 = vector.extract %201[2, 5, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 5] : f64 into vector<4x8xf64>
      %246 = vector.extract %201[2, 6, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [2, 6] : f64 into vector<4x8xf64>
      %248 = vector.extract %201[2, 7, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [2, 7] : f64 into vector<4x8xf64>
      %250 = vector.extract %201[3, 0, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 0] : f64 into vector<4x8xf64>
      %252 = vector.extract %201[3, 1, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 1] : f64 into vector<4x8xf64>
      %254 = vector.extract %201[3, 2, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 2] : f64 into vector<4x8xf64>
      %256 = vector.extract %201[3, 3, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 3] : f64 into vector<4x8xf64>
      %258 = vector.extract %201[3, 4, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 4] : f64 into vector<4x8xf64>
      %260 = vector.extract %201[3, 5, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 5] : f64 into vector<4x8xf64>
      %262 = vector.extract %201[3, 6, 0] : f64 from vector<4x8x1xf64>
      %263 = vector.insert %262, %261 [3, 6] : f64 into vector<4x8xf64>
      %264 = vector.extract %201[3, 7, 0] : f64 from vector<4x8x1xf64>
      %265 = vector.insert %264, %263 [3, 7] : f64 into vector<4x8xf64>
      %266 = arith.addf %arg10, %265 : vector<4x8xf64>
      %267 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %268 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %269 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %270 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %271 = arith.mulf %0, %267 fastmath<contract> : vector<8xf64>
      %272 = arith.mulf %1, %268 fastmath<contract> : vector<8xf64>
      %273 = arith.addf %271, %272 fastmath<contract> : vector<8xf64>
      %274 = arith.mulf %2, %269 fastmath<contract> : vector<8xf64>
      %275 = arith.mulf %3, %270 fastmath<contract> : vector<8xf64>
      %276 = arith.addf %274, %275 fastmath<contract> : vector<8xf64>
      %277 = arith.addf %273, %276 fastmath<contract> : vector<8xf64>
      %278 = vector.extract %277[0] : f64 from vector<8xf64>
      %279 = vector.insert %278, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %280 = vector.extract %277[1] : f64 from vector<8xf64>
      %281 = vector.insert %280, %279 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %282 = vector.extract %277[2] : f64 from vector<8xf64>
      %283 = vector.insert %282, %281 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %284 = vector.extract %277[3] : f64 from vector<8xf64>
      %285 = vector.insert %284, %283 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %286 = vector.extract %277[4] : f64 from vector<8xf64>
      %287 = vector.insert %286, %285 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %288 = vector.extract %277[5] : f64 from vector<8xf64>
      %289 = vector.insert %288, %287 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %290 = vector.extract %277[6] : f64 from vector<8xf64>
      %291 = vector.insert %290, %289 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.extract %277[7] : f64 from vector<8xf64>
      %293 = vector.insert %292, %291 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %278, %293 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %280, %294 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %282, %295 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %284, %296 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %286, %297 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %288, %298 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %290, %299 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %292, %300 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %278, %301 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %280, %302 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %282, %303 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %284, %304 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %286, %305 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %288, %306 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %290, %307 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %292, %308 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %278, %309 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %280, %310 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %282, %311 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %284, %312 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %286, %313 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %288, %314 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %290, %315 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %317 = vector.insert %292, %316 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %318 = arith.mulf %160, %317 : vector<4x8x1xf64>
      %319 = vector.extract %318[0, 0, 0] : f64 from vector<4x8x1xf64>
      %320 = vector.insert %319, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %321 = vector.extract %318[0, 1, 0] : f64 from vector<4x8x1xf64>
      %322 = vector.insert %321, %320 [0, 1] : f64 into vector<4x8xf64>
      %323 = vector.extract %318[0, 2, 0] : f64 from vector<4x8x1xf64>
      %324 = vector.insert %323, %322 [0, 2] : f64 into vector<4x8xf64>
      %325 = vector.extract %318[0, 3, 0] : f64 from vector<4x8x1xf64>
      %326 = vector.insert %325, %324 [0, 3] : f64 into vector<4x8xf64>
      %327 = vector.extract %318[0, 4, 0] : f64 from vector<4x8x1xf64>
      %328 = vector.insert %327, %326 [0, 4] : f64 into vector<4x8xf64>
      %329 = vector.extract %318[0, 5, 0] : f64 from vector<4x8x1xf64>
      %330 = vector.insert %329, %328 [0, 5] : f64 into vector<4x8xf64>
      %331 = vector.extract %318[0, 6, 0] : f64 from vector<4x8x1xf64>
      %332 = vector.insert %331, %330 [0, 6] : f64 into vector<4x8xf64>
      %333 = vector.extract %318[0, 7, 0] : f64 from vector<4x8x1xf64>
      %334 = vector.insert %333, %332 [0, 7] : f64 into vector<4x8xf64>
      %335 = vector.extract %318[1, 0, 0] : f64 from vector<4x8x1xf64>
      %336 = vector.insert %335, %334 [1, 0] : f64 into vector<4x8xf64>
      %337 = vector.extract %318[1, 1, 0] : f64 from vector<4x8x1xf64>
      %338 = vector.insert %337, %336 [1, 1] : f64 into vector<4x8xf64>
      %339 = vector.extract %318[1, 2, 0] : f64 from vector<4x8x1xf64>
      %340 = vector.insert %339, %338 [1, 2] : f64 into vector<4x8xf64>
      %341 = vector.extract %318[1, 3, 0] : f64 from vector<4x8x1xf64>
      %342 = vector.insert %341, %340 [1, 3] : f64 into vector<4x8xf64>
      %343 = vector.extract %318[1, 4, 0] : f64 from vector<4x8x1xf64>
      %344 = vector.insert %343, %342 [1, 4] : f64 into vector<4x8xf64>
      %345 = vector.extract %318[1, 5, 0] : f64 from vector<4x8x1xf64>
      %346 = vector.insert %345, %344 [1, 5] : f64 into vector<4x8xf64>
      %347 = vector.extract %318[1, 6, 0] : f64 from vector<4x8x1xf64>
      %348 = vector.insert %347, %346 [1, 6] : f64 into vector<4x8xf64>
      %349 = vector.extract %318[1, 7, 0] : f64 from vector<4x8x1xf64>
      %350 = vector.insert %349, %348 [1, 7] : f64 into vector<4x8xf64>
      %351 = vector.extract %318[2, 0, 0] : f64 from vector<4x8x1xf64>
      %352 = vector.insert %351, %350 [2, 0] : f64 into vector<4x8xf64>
      %353 = vector.extract %318[2, 1, 0] : f64 from vector<4x8x1xf64>
      %354 = vector.insert %353, %352 [2, 1] : f64 into vector<4x8xf64>
      %355 = vector.extract %318[2, 2, 0] : f64 from vector<4x8x1xf64>
      %356 = vector.insert %355, %354 [2, 2] : f64 into vector<4x8xf64>
      %357 = vector.extract %318[2, 3, 0] : f64 from vector<4x8x1xf64>
      %358 = vector.insert %357, %356 [2, 3] : f64 into vector<4x8xf64>
      %359 = vector.extract %318[2, 4, 0] : f64 from vector<4x8x1xf64>
      %360 = vector.insert %359, %358 [2, 4] : f64 into vector<4x8xf64>
      %361 = vector.extract %318[2, 5, 0] : f64 from vector<4x8x1xf64>
      %362 = vector.insert %361, %360 [2, 5] : f64 into vector<4x8xf64>
      %363 = vector.extract %318[2, 6, 0] : f64 from vector<4x8x1xf64>
      %364 = vector.insert %363, %362 [2, 6] : f64 into vector<4x8xf64>
      %365 = vector.extract %318[2, 7, 0] : f64 from vector<4x8x1xf64>
      %366 = vector.insert %365, %364 [2, 7] : f64 into vector<4x8xf64>
      %367 = vector.extract %318[3, 0, 0] : f64 from vector<4x8x1xf64>
      %368 = vector.insert %367, %366 [3, 0] : f64 into vector<4x8xf64>
      %369 = vector.extract %318[3, 1, 0] : f64 from vector<4x8x1xf64>
      %370 = vector.insert %369, %368 [3, 1] : f64 into vector<4x8xf64>
      %371 = vector.extract %318[3, 2, 0] : f64 from vector<4x8x1xf64>
      %372 = vector.insert %371, %370 [3, 2] : f64 into vector<4x8xf64>
      %373 = vector.extract %318[3, 3, 0] : f64 from vector<4x8x1xf64>
      %374 = vector.insert %373, %372 [3, 3] : f64 into vector<4x8xf64>
      %375 = vector.extract %318[3, 4, 0] : f64 from vector<4x8x1xf64>
      %376 = vector.insert %375, %374 [3, 4] : f64 into vector<4x8xf64>
      %377 = vector.extract %318[3, 5, 0] : f64 from vector<4x8x1xf64>
      %378 = vector.insert %377, %376 [3, 5] : f64 into vector<4x8xf64>
      %379 = vector.extract %318[3, 6, 0] : f64 from vector<4x8x1xf64>
      %380 = vector.insert %379, %378 [3, 6] : f64 into vector<4x8xf64>
      %381 = vector.extract %318[3, 7, 0] : f64 from vector<4x8x1xf64>
      %382 = vector.insert %381, %380 [3, 7] : f64 into vector<4x8xf64>
      %383 = arith.addf %arg11, %382 : vector<4x8xf64>
      scf.yield %266, %383 : vector<4x8xf64>, vector<4x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %6 = arith.mulf %4#1, %5 fastmath<contract> : vector<4x8xf64>
    %7 = vector.transfer_read %alloca[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %8 = vector.extract %6[0] : vector<8xf64> from vector<4x8xf64>
    %9 = arith.addf %8, %7 : vector<8xf64>
    %10 = vector.extract %6[1] : vector<8xf64> from vector<4x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %6[2] : vector<8xf64> from vector<4x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.extract %6[3] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.reduction <add>, %15, %cst_6 : vector<8xf64> into f64
    %17 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
    %18 = arith.mulf %4#0, %17 fastmath<contract> : vector<4x8xf64>
    %19 = vector.transfer_read %alloca[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %20 = vector.extract %18[0] : vector<8xf64> from vector<4x8xf64>
    %21 = arith.addf %20, %19 : vector<8xf64>
    %22 = vector.extract %18[1] : vector<8xf64> from vector<4x8xf64>
    %23 = arith.addf %22, %21 : vector<8xf64>
    %24 = vector.extract %18[2] : vector<8xf64> from vector<4x8xf64>
    %25 = arith.addf %24, %23 : vector<8xf64>
    %26 = vector.extract %18[3] : vector<8xf64> from vector<4x8xf64>
    %27 = arith.addf %26, %25 : vector<8xf64>
    %28 = vector.reduction <add>, %27, %16 : vector<8xf64> into f64
    %29 = vector.splat %arg5 : vector<4xf64>
    %30 = vector.splat %arg6 : vector<4xf64>
    %31 = vector.splat %arg7 : vector<4xf64>
    %32 = vector.splat %arg8 : vector<4xf64>
    %33 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<4x4xf64>) {
      %48 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %49 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %50 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %51 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %52 = arith.mulf %29, %48 fastmath<contract> : vector<4xf64>
      %53 = arith.mulf %30, %49 fastmath<contract> : vector<4xf64>
      %54 = arith.addf %52, %53 fastmath<contract> : vector<4xf64>
      %55 = arith.mulf %31, %50 fastmath<contract> : vector<4xf64>
      %56 = arith.mulf %32, %51 fastmath<contract> : vector<4xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<4xf64>
      %58 = arith.addf %54, %57 fastmath<contract> : vector<4xf64>
      %59 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
      %60 = vector.extract %59[0] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.extract %59[1] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.extract %59[2] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.extract %59[3] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %65 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %60, %67 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %62, %68 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %64, %69 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %66, %70 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %60, %71 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %62, %72 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %64, %73 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %66, %74 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %60, %75 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.insert_strided_slice %62, %76 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %78 = vector.insert_strided_slice %64, %77 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %79 = vector.insert_strided_slice %66, %78 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %80 = vector.shuffle %79, %79 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %81 = vector.extract_strided_slice %80 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %83 = vector.extract_strided_slice %80 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %85 = vector.extract_strided_slice %80 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %87 = vector.extract_strided_slice %80 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %89 = vector.extract_strided_slice %80 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %91 = vector.extract_strided_slice %80 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %93 = vector.extract_strided_slice %80 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %95 = vector.extract_strided_slice %80 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %97 = vector.extract_strided_slice %80 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %99 = vector.extract_strided_slice %80 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %101 = vector.extract_strided_slice %80 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %103 = vector.extract_strided_slice %80 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %105 = vector.extract_strided_slice %80 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %107 = vector.extract_strided_slice %80 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %109 = vector.extract_strided_slice %80 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %111 = vector.extract_strided_slice %80 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %113 = vector.extract %58[0] : f64 from vector<4xf64>
      %114 = vector.insert %113, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %115 = vector.extract %58[1] : f64 from vector<4xf64>
      %116 = vector.insert %115, %114 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %117 = vector.extract %58[2] : f64 from vector<4xf64>
      %118 = vector.insert %117, %116 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %119 = vector.extract %58[3] : f64 from vector<4xf64>
      %120 = vector.insert %119, %118 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %121 = vector.insert %113, %120 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %122 = vector.insert %115, %121 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %123 = vector.insert %117, %122 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.insert %119, %123 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %125 = vector.insert %113, %124 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %115, %125 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %117, %126 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %119, %127 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %113, %128 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %130 = vector.insert %115, %129 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %131 = vector.insert %117, %130 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %132 = vector.insert %119, %131 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %133 = arith.mulf %112, %132 : vector<4x4x1xf64>
      %134 = vector.extract %133[0, 0, 0] : f64 from vector<4x4x1xf64>
      %135 = vector.insert %134, %cst_3 [0, 0] : f64 into vector<4x4xf64>
      %136 = vector.extract %133[0, 1, 0] : f64 from vector<4x4x1xf64>
      %137 = vector.insert %136, %135 [0, 1] : f64 into vector<4x4xf64>
      %138 = vector.extract %133[0, 2, 0] : f64 from vector<4x4x1xf64>
      %139 = vector.insert %138, %137 [0, 2] : f64 into vector<4x4xf64>
      %140 = vector.extract %133[0, 3, 0] : f64 from vector<4x4x1xf64>
      %141 = vector.insert %140, %139 [0, 3] : f64 into vector<4x4xf64>
      %142 = vector.extract %133[1, 0, 0] : f64 from vector<4x4x1xf64>
      %143 = vector.insert %142, %141 [1, 0] : f64 into vector<4x4xf64>
      %144 = vector.extract %133[1, 1, 0] : f64 from vector<4x4x1xf64>
      %145 = vector.insert %144, %143 [1, 1] : f64 into vector<4x4xf64>
      %146 = vector.extract %133[1, 2, 0] : f64 from vector<4x4x1xf64>
      %147 = vector.insert %146, %145 [1, 2] : f64 into vector<4x4xf64>
      %148 = vector.extract %133[1, 3, 0] : f64 from vector<4x4x1xf64>
      %149 = vector.insert %148, %147 [1, 3] : f64 into vector<4x4xf64>
      %150 = vector.extract %133[2, 0, 0] : f64 from vector<4x4x1xf64>
      %151 = vector.insert %150, %149 [2, 0] : f64 into vector<4x4xf64>
      %152 = vector.extract %133[2, 1, 0] : f64 from vector<4x4x1xf64>
      %153 = vector.insert %152, %151 [2, 1] : f64 into vector<4x4xf64>
      %154 = vector.extract %133[2, 2, 0] : f64 from vector<4x4x1xf64>
      %155 = vector.insert %154, %153 [2, 2] : f64 into vector<4x4xf64>
      %156 = vector.extract %133[2, 3, 0] : f64 from vector<4x4x1xf64>
      %157 = vector.insert %156, %155 [2, 3] : f64 into vector<4x4xf64>
      %158 = vector.extract %133[3, 0, 0] : f64 from vector<4x4x1xf64>
      %159 = vector.insert %158, %157 [3, 0] : f64 into vector<4x4xf64>
      %160 = vector.extract %133[3, 1, 0] : f64 from vector<4x4x1xf64>
      %161 = vector.insert %160, %159 [3, 1] : f64 into vector<4x4xf64>
      %162 = vector.extract %133[3, 2, 0] : f64 from vector<4x4x1xf64>
      %163 = vector.insert %162, %161 [3, 2] : f64 into vector<4x4xf64>
      %164 = vector.extract %133[3, 3, 0] : f64 from vector<4x4x1xf64>
      %165 = vector.insert %164, %163 [3, 3] : f64 into vector<4x4xf64>
      %166 = arith.addf %arg10, %165 : vector<4x4xf64>
      scf.yield %166 : vector<4x4xf64>
    }
    %34 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
    %35 = arith.mulf %33, %34 fastmath<contract> : vector<4x4xf64>
    %36 = vector.transfer_read %alloca[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
    %37 = vector.extract %35[0] : vector<4xf64> from vector<4x4xf64>
    %38 = arith.addf %37, %36 : vector<4xf64>
    %39 = vector.extract %35[1] : vector<4xf64> from vector<4x4xf64>
    %40 = arith.addf %39, %38 : vector<4xf64>
    %41 = vector.extract %35[2] : vector<4xf64> from vector<4x4xf64>
    %42 = arith.addf %41, %40 : vector<4xf64>
    %43 = vector.extract %35[3] : vector<4xf64> from vector<4x4xf64>
    %44 = arith.addf %43, %42 : vector<4xf64>
    %45 = vector.reduction <add>, %44, %28 : vector<4xf64> into f64
    %46 = vector.splat %45 : vector<f64>
    vector.transfer_write %46, %alloca_7[] : vector<f64>, memref<f64>
    %47 = memref.load %alloca_7[] : memref<f64>
    return %47 : f64
  }
  func.func @vdw_core_b1_full_pad20(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<2x20xf64>, %arg5: memref<2x20xf64>, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 attributes {pilot.pattern = "contraction_2cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<2x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<20xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
    vector.transfer_write %cst_5, %alloca[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
    %alloca_7 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4, %arg13 = %cst_4) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %41 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %42 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %43 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %44 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %45 = arith.mulf %0, %41 fastmath<contract> : vector<8xf64>
      %46 = arith.mulf %1, %42 fastmath<contract> : vector<8xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<8xf64>
      %48 = arith.mulf %2, %43 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %3, %44 fastmath<contract> : vector<8xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %47, %50 fastmath<contract> : vector<8xf64>
      %52 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %53 = vector.extract %52[0] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.extract %52[1] : vector<1xf64> from vector<2x1xf64>
      %56 = vector.insert_strided_slice %55, %54 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %53, %56 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %55, %57 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %53, %58 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %55, %59 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %53, %60 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %55, %61 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %53, %62 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %55, %63 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %53, %64 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %55, %65 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %53, %66 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %55, %67 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %53, %68 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %55, %69 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.shuffle %70, %70 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %72 = vector.extract_strided_slice %71 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %cst_1 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %71 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %71 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %71 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %71 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %71 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %71 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %71 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %71 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %71 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %71 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %71 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %71 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract_strided_slice %71 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %100 = vector.extract_strided_slice %71 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %102 = vector.extract_strided_slice %71 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %104 = vector.extract %51[0] : f64 from vector<8xf64>
      %105 = vector.insert %104, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %51[1] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %51[2] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %51[3] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %51[4] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.extract %51[5] : f64 from vector<8xf64>
      %115 = vector.insert %114, %113 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.extract %51[6] : f64 from vector<8xf64>
      %117 = vector.insert %116, %115 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.extract %51[7] : f64 from vector<8xf64>
      %119 = vector.insert %118, %117 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %104, %119 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %106, %120 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %108, %121 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %110, %122 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %112, %123 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %125 = vector.insert %114, %124 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %126 = vector.insert %116, %125 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %127 = vector.insert %118, %126 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %128 = arith.mulf %103, %127 : vector<2x8x1xf64>
      %129 = vector.extract %128[0, 0, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %131 = vector.extract %128[0, 1, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 1] : f64 into vector<2x8xf64>
      %133 = vector.extract %128[0, 2, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 2] : f64 into vector<2x8xf64>
      %135 = vector.extract %128[0, 3, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 3] : f64 into vector<2x8xf64>
      %137 = vector.extract %128[0, 4, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 4] : f64 into vector<2x8xf64>
      %139 = vector.extract %128[0, 5, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [0, 5] : f64 into vector<2x8xf64>
      %141 = vector.extract %128[0, 6, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [0, 6] : f64 into vector<2x8xf64>
      %143 = vector.extract %128[0, 7, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [0, 7] : f64 into vector<2x8xf64>
      %145 = vector.extract %128[1, 0, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 0] : f64 into vector<2x8xf64>
      %147 = vector.extract %128[1, 1, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 1] : f64 into vector<2x8xf64>
      %149 = vector.extract %128[1, 2, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 2] : f64 into vector<2x8xf64>
      %151 = vector.extract %128[1, 3, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 3] : f64 into vector<2x8xf64>
      %153 = vector.extract %128[1, 4, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 4] : f64 into vector<2x8xf64>
      %155 = vector.extract %128[1, 5, 0] : f64 from vector<2x8x1xf64>
      %156 = vector.insert %155, %154 [1, 5] : f64 into vector<2x8xf64>
      %157 = vector.extract %128[1, 6, 0] : f64 from vector<2x8x1xf64>
      %158 = vector.insert %157, %156 [1, 6] : f64 into vector<2x8xf64>
      %159 = vector.extract %128[1, 7, 0] : f64 from vector<2x8x1xf64>
      %160 = vector.insert %159, %158 [1, 7] : f64 into vector<2x8xf64>
      %161 = arith.addf %arg12, %160 : vector<2x8xf64>
      %162 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %163 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %164 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %165 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %166 = arith.mulf %0, %162 fastmath<contract> : vector<8xf64>
      %167 = arith.mulf %1, %163 fastmath<contract> : vector<8xf64>
      %168 = arith.addf %166, %167 fastmath<contract> : vector<8xf64>
      %169 = arith.mulf %2, %164 fastmath<contract> : vector<8xf64>
      %170 = arith.mulf %3, %165 fastmath<contract> : vector<8xf64>
      %171 = arith.addf %169, %170 fastmath<contract> : vector<8xf64>
      %172 = arith.addf %168, %171 fastmath<contract> : vector<8xf64>
      %173 = vector.extract %172[0] : f64 from vector<8xf64>
      %174 = vector.insert %173, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %175 = vector.extract %172[1] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %177 = vector.extract %172[2] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %179 = vector.extract %172[3] : f64 from vector<8xf64>
      %180 = vector.insert %179, %178 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.extract %172[4] : f64 from vector<8xf64>
      %182 = vector.insert %181, %180 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.extract %172[5] : f64 from vector<8xf64>
      %184 = vector.insert %183, %182 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.extract %172[6] : f64 from vector<8xf64>
      %186 = vector.insert %185, %184 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.extract %172[7] : f64 from vector<8xf64>
      %188 = vector.insert %187, %186 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %173, %188 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %175, %189 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %177, %190 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %192 = vector.insert %179, %191 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.insert %181, %192 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %194 = vector.insert %183, %193 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %195 = vector.insert %185, %194 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %196 = vector.insert %187, %195 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %197 = arith.mulf %103, %196 : vector<2x8x1xf64>
      %198 = vector.extract %197[0, 0, 0] : f64 from vector<2x8x1xf64>
      %199 = vector.insert %198, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %200 = vector.extract %197[0, 1, 0] : f64 from vector<2x8x1xf64>
      %201 = vector.insert %200, %199 [0, 1] : f64 into vector<2x8xf64>
      %202 = vector.extract %197[0, 2, 0] : f64 from vector<2x8x1xf64>
      %203 = vector.insert %202, %201 [0, 2] : f64 into vector<2x8xf64>
      %204 = vector.extract %197[0, 3, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %203 [0, 3] : f64 into vector<2x8xf64>
      %206 = vector.extract %197[0, 4, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [0, 4] : f64 into vector<2x8xf64>
      %208 = vector.extract %197[0, 5, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [0, 5] : f64 into vector<2x8xf64>
      %210 = vector.extract %197[0, 6, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [0, 6] : f64 into vector<2x8xf64>
      %212 = vector.extract %197[0, 7, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [0, 7] : f64 into vector<2x8xf64>
      %214 = vector.extract %197[1, 0, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [1, 0] : f64 into vector<2x8xf64>
      %216 = vector.extract %197[1, 1, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [1, 1] : f64 into vector<2x8xf64>
      %218 = vector.extract %197[1, 2, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [1, 2] : f64 into vector<2x8xf64>
      %220 = vector.extract %197[1, 3, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 3] : f64 into vector<2x8xf64>
      %222 = vector.extract %197[1, 4, 0] : f64 from vector<2x8x1xf64>
      %223 = vector.insert %222, %221 [1, 4] : f64 into vector<2x8xf64>
      %224 = vector.extract %197[1, 5, 0] : f64 from vector<2x8x1xf64>
      %225 = vector.insert %224, %223 [1, 5] : f64 into vector<2x8xf64>
      %226 = vector.extract %197[1, 6, 0] : f64 from vector<2x8x1xf64>
      %227 = vector.insert %226, %225 [1, 6] : f64 into vector<2x8xf64>
      %228 = vector.extract %197[1, 7, 0] : f64 from vector<2x8x1xf64>
      %229 = vector.insert %228, %227 [1, 7] : f64 into vector<2x8xf64>
      %230 = arith.addf %arg13, %229 : vector<2x8xf64>
      scf.yield %161, %230 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.splat %arg10 : vector<2x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<2x8xf64>
    vector.transfer_write %6, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %7 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<2x8xf64>
    %9 = vector.transfer_read %alloca[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<2x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.reduction <add>, %13, %cst_6 : vector<8xf64> into f64
    %15 = arith.mulf %5, %4#0 : vector<2x8xf64>
    vector.transfer_write %15, %arg5[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %16 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %17 = arith.mulf %4#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %alloca[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %14 : vector<8xf64> into f64
    %24 = vector.splat %arg6 : vector<4xf64>
    %25 = vector.splat %arg7 : vector<4xf64>
    %26 = vector.splat %arg8 : vector<4xf64>
    %27 = vector.splat %arg9 : vector<4xf64>
    %28 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<2x4xf64>) {
      %41 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %42 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %43 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %44 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %45 = arith.mulf %24, %41 fastmath<contract> : vector<4xf64>
      %46 = arith.mulf %25, %42 fastmath<contract> : vector<4xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<4xf64>
      %48 = arith.mulf %26, %43 fastmath<contract> : vector<4xf64>
      %49 = arith.mulf %27, %44 fastmath<contract> : vector<4xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<4xf64>
      %51 = arith.addf %47, %50 fastmath<contract> : vector<4xf64>
      %52 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %53 = vector.extract %52[0] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.extract %52[1] : vector<1xf64> from vector<2x1xf64>
      %56 = vector.insert_strided_slice %55, %54 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %57 = vector.insert_strided_slice %53, %56 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.insert_strided_slice %55, %57 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %59 = vector.insert_strided_slice %53, %58 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %60 = vector.insert_strided_slice %55, %59 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %61 = vector.insert_strided_slice %53, %60 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %62 = vector.insert_strided_slice %55, %61 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %63 = vector.shuffle %62, %62 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %64 = vector.extract_strided_slice %63 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %65 = vector.insert %64, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %66 = vector.extract_strided_slice %63 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %67 = vector.insert %66, %65 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %68 = vector.extract_strided_slice %63 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %70 = vector.extract_strided_slice %63 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %72 = vector.extract_strided_slice %63 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %74 = vector.extract_strided_slice %63 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %76 = vector.extract_strided_slice %63 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %78 = vector.extract_strided_slice %63 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %80 = vector.extract %51[0] : f64 from vector<4xf64>
      %81 = vector.insert %80, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %82 = vector.extract %51[1] : f64 from vector<4xf64>
      %83 = vector.insert %82, %81 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %84 = vector.extract %51[2] : f64 from vector<4xf64>
      %85 = vector.insert %84, %83 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %86 = vector.extract %51[3] : f64 from vector<4xf64>
      %87 = vector.insert %86, %85 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %88 = vector.insert %80, %87 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %89 = vector.insert %82, %88 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %90 = vector.insert %84, %89 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %91 = vector.insert %86, %90 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %92 = arith.mulf %79, %91 : vector<2x4x1xf64>
      %93 = vector.extract %92[0, 0, 0] : f64 from vector<2x4x1xf64>
      %94 = vector.insert %93, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %95 = vector.extract %92[0, 1, 0] : f64 from vector<2x4x1xf64>
      %96 = vector.insert %95, %94 [0, 1] : f64 into vector<2x4xf64>
      %97 = vector.extract %92[0, 2, 0] : f64 from vector<2x4x1xf64>
      %98 = vector.insert %97, %96 [0, 2] : f64 into vector<2x4xf64>
      %99 = vector.extract %92[0, 3, 0] : f64 from vector<2x4x1xf64>
      %100 = vector.insert %99, %98 [0, 3] : f64 into vector<2x4xf64>
      %101 = vector.extract %92[1, 0, 0] : f64 from vector<2x4x1xf64>
      %102 = vector.insert %101, %100 [1, 0] : f64 into vector<2x4xf64>
      %103 = vector.extract %92[1, 1, 0] : f64 from vector<2x4x1xf64>
      %104 = vector.insert %103, %102 [1, 1] : f64 into vector<2x4xf64>
      %105 = vector.extract %92[1, 2, 0] : f64 from vector<2x4x1xf64>
      %106 = vector.insert %105, %104 [1, 2] : f64 into vector<2x4xf64>
      %107 = vector.extract %92[1, 3, 0] : f64 from vector<2x4x1xf64>
      %108 = vector.insert %107, %106 [1, 3] : f64 into vector<2x4xf64>
      %109 = arith.addf %arg12, %108 : vector<2x4xf64>
      scf.yield %109 : vector<2x4xf64>
    }
    %29 = vector.splat %arg10 : vector<2x4xf64>
    %30 = arith.mulf %29, %28 : vector<2x4xf64>
    vector.transfer_write %30, %arg5[%c0, %c16] {in_bounds = [true, true]} : vector<2x4xf64>, memref<2x20xf64>
    %31 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x4xf64>
    %32 = arith.mulf %28, %31 fastmath<contract> : vector<2x4xf64>
    %33 = vector.transfer_read %alloca[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
    %34 = vector.extract %32[0] : vector<4xf64> from vector<2x4xf64>
    %35 = arith.addf %34, %33 : vector<4xf64>
    %36 = vector.extract %32[1] : vector<4xf64> from vector<2x4xf64>
    %37 = arith.addf %36, %35 : vector<4xf64>
    %38 = vector.reduction <add>, %37, %23 : vector<4xf64> into f64
    %39 = vector.splat %38 : vector<f64>
    vector.transfer_write %39, %alloca_7[] : vector<f64>, memref<f64>
    %40 = memref.load %alloca_7[] : memref<f64>
    return %40 : f64
  }
  func.func @vdw_core_b1_eo_pad20(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x1xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<2x4xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<20xf64>
    %c1 = arith.constant 1 : index
    %c20 = arith.constant 20 : index
    %c0 = arith.constant 0 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
    vector.transfer_write %cst_5, %alloca[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
    %alloca_7 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg5 : vector<8xf64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4, %arg11 = %cst_4) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %36 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %39 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %40 = arith.mulf %0, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %1, %37 fastmath<contract> : vector<8xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %2, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<8xf64>
      %47 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %48, %57 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %50, %58 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %48, %59 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %50, %60 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %48, %61 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %50, %62 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %48, %63 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %50, %64 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.shuffle %65, %65 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %67 = vector.extract_strided_slice %66 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %cst_1 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %66 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %66 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %66 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %66 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %66 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %66 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %66 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %66 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %66 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %66 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %66 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %66 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %66 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %66 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %66 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract %46[0] : f64 from vector<8xf64>
      %100 = vector.insert %99, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %46[1] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %46[2] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %46[3] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %46[4] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %46[5] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %46[6] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %46[7] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %99, %114 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %101, %115 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %103, %116 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %105, %117 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %107, %118 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %109, %119 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %111, %120 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %113, %121 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %123 = arith.mulf %98, %122 : vector<2x8x1xf64>
      %124 = vector.extract %123[0, 0, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %126 = vector.extract %123[0, 1, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 1] : f64 into vector<2x8xf64>
      %128 = vector.extract %123[0, 2, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 2] : f64 into vector<2x8xf64>
      %130 = vector.extract %123[0, 3, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 3] : f64 into vector<2x8xf64>
      %132 = vector.extract %123[0, 4, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 4] : f64 into vector<2x8xf64>
      %134 = vector.extract %123[0, 5, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 5] : f64 into vector<2x8xf64>
      %136 = vector.extract %123[0, 6, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 6] : f64 into vector<2x8xf64>
      %138 = vector.extract %123[0, 7, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 7] : f64 into vector<2x8xf64>
      %140 = vector.extract %123[1, 0, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<2x8xf64>
      %142 = vector.extract %123[1, 1, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<2x8xf64>
      %144 = vector.extract %123[1, 2, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<2x8xf64>
      %146 = vector.extract %123[1, 3, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<2x8xf64>
      %148 = vector.extract %123[1, 4, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 4] : f64 into vector<2x8xf64>
      %150 = vector.extract %123[1, 5, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 5] : f64 into vector<2x8xf64>
      %152 = vector.extract %123[1, 6, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 6] : f64 into vector<2x8xf64>
      %154 = vector.extract %123[1, 7, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 7] : f64 into vector<2x8xf64>
      %156 = arith.addf %arg10, %155 : vector<2x8xf64>
      %157 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %158 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %159 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %160 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %161 = arith.mulf %0, %157 fastmath<contract> : vector<8xf64>
      %162 = arith.mulf %1, %158 fastmath<contract> : vector<8xf64>
      %163 = arith.addf %161, %162 fastmath<contract> : vector<8xf64>
      %164 = arith.mulf %2, %159 fastmath<contract> : vector<8xf64>
      %165 = arith.mulf %3, %160 fastmath<contract> : vector<8xf64>
      %166 = arith.addf %164, %165 fastmath<contract> : vector<8xf64>
      %167 = arith.addf %163, %166 fastmath<contract> : vector<8xf64>
      %168 = vector.extract %167[0] : f64 from vector<8xf64>
      %169 = vector.insert %168, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %170 = vector.extract %167[1] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %167[2] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %167[3] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %167[4] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %167[5] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %167[6] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.extract %167[7] : f64 from vector<8xf64>
      %183 = vector.insert %182, %181 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %168, %183 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %170, %184 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %172, %185 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %174, %186 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %176, %187 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %178, %188 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %180, %189 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %182, %190 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %192 = arith.mulf %98, %191 : vector<2x8x1xf64>
      %193 = vector.extract %192[0, 0, 0] : f64 from vector<2x8x1xf64>
      %194 = vector.insert %193, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %195 = vector.extract %192[0, 1, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %194 [0, 1] : f64 into vector<2x8xf64>
      %197 = vector.extract %192[0, 2, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 2] : f64 into vector<2x8xf64>
      %199 = vector.extract %192[0, 3, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 3] : f64 into vector<2x8xf64>
      %201 = vector.extract %192[0, 4, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 4] : f64 into vector<2x8xf64>
      %203 = vector.extract %192[0, 5, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 5] : f64 into vector<2x8xf64>
      %205 = vector.extract %192[0, 6, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 6] : f64 into vector<2x8xf64>
      %207 = vector.extract %192[0, 7, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [0, 7] : f64 into vector<2x8xf64>
      %209 = vector.extract %192[1, 0, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [1, 0] : f64 into vector<2x8xf64>
      %211 = vector.extract %192[1, 1, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 1] : f64 into vector<2x8xf64>
      %213 = vector.extract %192[1, 2, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 2] : f64 into vector<2x8xf64>
      %215 = vector.extract %192[1, 3, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 3] : f64 into vector<2x8xf64>
      %217 = vector.extract %192[1, 4, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 4] : f64 into vector<2x8xf64>
      %219 = vector.extract %192[1, 5, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 5] : f64 into vector<2x8xf64>
      %221 = vector.extract %192[1, 6, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 6] : f64 into vector<2x8xf64>
      %223 = vector.extract %192[1, 7, 0] : f64 from vector<2x8x1xf64>
      %224 = vector.insert %223, %222 [1, 7] : f64 into vector<2x8xf64>
      %225 = arith.addf %arg11, %224 : vector<2x8xf64>
      scf.yield %156, %225 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %6 = arith.mulf %4#1, %5 fastmath<contract> : vector<2x8xf64>
    %7 = vector.transfer_read %alloca[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %8 = vector.extract %6[0] : vector<8xf64> from vector<2x8xf64>
    %9 = arith.addf %8, %7 : vector<8xf64>
    %10 = vector.extract %6[1] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.reduction <add>, %11, %cst_6 : vector<8xf64> into f64
    %13 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x8xf64>
    %14 = arith.mulf %4#0, %13 fastmath<contract> : vector<2x8xf64>
    %15 = vector.transfer_read %alloca[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %16 = vector.extract %14[0] : vector<8xf64> from vector<2x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.extract %14[1] : vector<8xf64> from vector<2x8xf64>
    %19 = arith.addf %18, %17 : vector<8xf64>
    %20 = vector.reduction <add>, %19, %12 : vector<8xf64> into f64
    %21 = vector.splat %arg5 : vector<4xf64>
    %22 = vector.splat %arg6 : vector<4xf64>
    %23 = vector.splat %arg7 : vector<4xf64>
    %24 = vector.splat %arg8 : vector<4xf64>
    %25 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<2x4xf64>) {
      %36 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %37 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %38 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %39 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %40 = arith.mulf %21, %36 fastmath<contract> : vector<4xf64>
      %41 = arith.mulf %22, %37 fastmath<contract> : vector<4xf64>
      %42 = arith.addf %40, %41 fastmath<contract> : vector<4xf64>
      %43 = arith.mulf %23, %38 fastmath<contract> : vector<4xf64>
      %44 = arith.mulf %24, %39 fastmath<contract> : vector<4xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<4xf64>
      %46 = arith.addf %42, %45 fastmath<contract> : vector<4xf64>
      %47 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x1xf64>
      %48 = vector.extract %47[0] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %50 = vector.extract %47[1] : vector<1xf64> from vector<2x1xf64>
      %51 = vector.insert_strided_slice %50, %49 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %52 = vector.insert_strided_slice %48, %51 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %53 = vector.insert_strided_slice %50, %52 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %54 = vector.insert_strided_slice %48, %53 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.insert_strided_slice %50, %54 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %56 = vector.insert_strided_slice %48, %55 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %57 = vector.insert_strided_slice %50, %56 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.shuffle %57, %57 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %59 = vector.extract_strided_slice %58 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %60 = vector.insert %59, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %61 = vector.extract_strided_slice %58 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %62 = vector.insert %61, %60 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %63 = vector.extract_strided_slice %58 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %64 = vector.insert %63, %62 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %65 = vector.extract_strided_slice %58 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %66 = vector.insert %65, %64 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %67 = vector.extract_strided_slice %58 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %69 = vector.extract_strided_slice %58 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %71 = vector.extract_strided_slice %58 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %73 = vector.extract_strided_slice %58 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %75 = vector.extract %46[0] : f64 from vector<4xf64>
      %76 = vector.insert %75, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %77 = vector.extract %46[1] : f64 from vector<4xf64>
      %78 = vector.insert %77, %76 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %79 = vector.extract %46[2] : f64 from vector<4xf64>
      %80 = vector.insert %79, %78 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %81 = vector.extract %46[3] : f64 from vector<4xf64>
      %82 = vector.insert %81, %80 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %83 = vector.insert %75, %82 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %84 = vector.insert %77, %83 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %85 = vector.insert %79, %84 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %86 = vector.insert %81, %85 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %87 = arith.mulf %74, %86 : vector<2x4x1xf64>
      %88 = vector.extract %87[0, 0, 0] : f64 from vector<2x4x1xf64>
      %89 = vector.insert %88, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %90 = vector.extract %87[0, 1, 0] : f64 from vector<2x4x1xf64>
      %91 = vector.insert %90, %89 [0, 1] : f64 into vector<2x4xf64>
      %92 = vector.extract %87[0, 2, 0] : f64 from vector<2x4x1xf64>
      %93 = vector.insert %92, %91 [0, 2] : f64 into vector<2x4xf64>
      %94 = vector.extract %87[0, 3, 0] : f64 from vector<2x4x1xf64>
      %95 = vector.insert %94, %93 [0, 3] : f64 into vector<2x4xf64>
      %96 = vector.extract %87[1, 0, 0] : f64 from vector<2x4x1xf64>
      %97 = vector.insert %96, %95 [1, 0] : f64 into vector<2x4xf64>
      %98 = vector.extract %87[1, 1, 0] : f64 from vector<2x4x1xf64>
      %99 = vector.insert %98, %97 [1, 1] : f64 into vector<2x4xf64>
      %100 = vector.extract %87[1, 2, 0] : f64 from vector<2x4x1xf64>
      %101 = vector.insert %100, %99 [1, 2] : f64 into vector<2x4xf64>
      %102 = vector.extract %87[1, 3, 0] : f64 from vector<2x4x1xf64>
      %103 = vector.insert %102, %101 [1, 3] : f64 into vector<2x4xf64>
      %104 = arith.addf %arg10, %103 : vector<2x4xf64>
      scf.yield %104 : vector<2x4xf64>
    }
    %26 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<2x20xf64>, vector<2x4xf64>
    %27 = arith.mulf %25, %26 fastmath<contract> : vector<2x4xf64>
    %28 = vector.transfer_read %alloca[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
    %29 = vector.extract %27[0] : vector<4xf64> from vector<2x4xf64>
    %30 = arith.addf %29, %28 : vector<4xf64>
    %31 = vector.extract %27[1] : vector<4xf64> from vector<2x4xf64>
    %32 = arith.addf %31, %30 : vector<4xf64>
    %33 = vector.reduction <add>, %32, %20 : vector<4xf64> into f64
    %34 = vector.splat %33 : vector<f64>
    vector.transfer_write %34, %alloca_7[] : vector<f64>, memref<f64>
    %35 = memref.load %alloca_7[] : memref<f64>
    return %35 : f64
  }
  func.func @vdw_batch_b2_inplace_pad20(%arg0: memref<1025x20x20xf64>, %arg1: memref<1025x20x20xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<4096x2x20xf64>, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<20xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<4x20xf64>
    %0 = vector.splat %arg11 : vector<4x8xf64>
    %1 = vector.splat %arg11 : vector<4x4xf64>
    %subview = memref.subview %alloca[0, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1]>>
    %subview_7 = memref.subview %alloca[2, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1], offset: 40>>
    %2 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %cst_6) -> (f64) {
      %3 = memref.load %arg2[%arg12] : memref<16xi64>
      %4 = arith.index_cast %3 : i64 to index
      %5 = arith.addi %4, %c1 : index
      %6 = memref.load %arg3[%arg12] : memref<16xf64>
      %7 = memref.load %arg4[%arg12] : memref<16xf64>
      %8 = memref.load %arg5[%arg12] : memref<16xf64>
      %9 = memref.load %arg6[%arg12] : memref<16xf64>
      %subview_8 = memref.subview %arg0[%4, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_9 = memref.subview %arg0[%5, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_10 = memref.subview %arg1[%4, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_11 = memref.subview %arg1[%5, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %10 = arith.addi %arg9, %arg12 : index
      %11 = arith.subi %arg8, %10 : index
      %subview_12 = memref.subview %arg7[%10, 0, 0] [1, 2, 20] [1, 1, 1] : memref<4096x2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      %subview_13 = memref.subview %arg7[%11, 0, 0] [1, 2, 20] [1, 1, 1] : memref<4096x2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      %alloca_14 = memref.alloca() {alignment = 64 : i64} : memref<4x20xf64>
      %subview_15 = memref.subview %alloca_14[0, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1]>>
      memref.copy %subview_12, %subview_15 : memref<2x20xf64, strided<[20, 1], offset: ?>> to memref<2x20xf64, strided<[20, 1]>>
      %subview_16 = memref.subview %alloca_14[2, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1], offset: 40>>
      memref.copy %subview_13, %subview_16 : memref<2x20xf64, strided<[20, 1], offset: ?>> to memref<2x20xf64, strided<[20, 1], offset: 40>>
      %alloca_17 = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
      vector.transfer_write %cst, %alloca_17[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
      %alloca_18 = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %12 = vector.splat %6 : vector<8xf64>
      %13 = vector.splat %7 : vector<8xf64>
      %14 = vector.splat %8 : vector<8xf64>
      %15 = vector.splat %9 : vector<8xf64>
      %16:2 = scf.for %arg14 = %c0 to %c20 step %c1 iter_args(%arg15 = %cst_0, %arg16 = %cst_0) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %64 = vector.transfer_read %subview_8[%arg14, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %65 = vector.transfer_read %subview_9[%arg14, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %66 = vector.transfer_read %subview_10[%arg14, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %67 = vector.transfer_read %subview_11[%arg14, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %68 = arith.mulf %12, %64 fastmath<contract> : vector<8xf64>
        %69 = arith.mulf %13, %65 fastmath<contract> : vector<8xf64>
        %70 = arith.addf %68, %69 fastmath<contract> : vector<8xf64>
        %71 = arith.mulf %14, %66 fastmath<contract> : vector<8xf64>
        %72 = arith.mulf %15, %67 fastmath<contract> : vector<8xf64>
        %73 = arith.addf %71, %72 fastmath<contract> : vector<8xf64>
        %74 = arith.addf %70, %73 fastmath<contract> : vector<8xf64>
        %75 = vector.transfer_read %alloca_14[%c0, %arg14], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
        %76 = vector.extract %75[0] : vector<1xf64> from vector<4x1xf64>
        %77 = vector.insert_strided_slice %76, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
        %78 = vector.extract %75[1] : vector<1xf64> from vector<4x1xf64>
        %79 = vector.insert_strided_slice %78, %77 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
        %80 = vector.extract %75[2] : vector<1xf64> from vector<4x1xf64>
        %81 = vector.insert_strided_slice %80, %79 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
        %82 = vector.extract %75[3] : vector<1xf64> from vector<4x1xf64>
        %83 = vector.insert_strided_slice %82, %81 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
        %84 = vector.insert_strided_slice %76, %83 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
        %85 = vector.insert_strided_slice %78, %84 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
        %86 = vector.insert_strided_slice %80, %85 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
        %87 = vector.insert_strided_slice %82, %86 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
        %88 = vector.insert_strided_slice %76, %87 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
        %89 = vector.insert_strided_slice %78, %88 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
        %90 = vector.insert_strided_slice %80, %89 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
        %91 = vector.insert_strided_slice %82, %90 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
        %92 = vector.insert_strided_slice %76, %91 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
        %93 = vector.insert_strided_slice %78, %92 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
        %94 = vector.insert_strided_slice %80, %93 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
        %95 = vector.insert_strided_slice %82, %94 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
        %96 = vector.insert_strided_slice %76, %95 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
        %97 = vector.insert_strided_slice %78, %96 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
        %98 = vector.insert_strided_slice %80, %97 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
        %99 = vector.insert_strided_slice %82, %98 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
        %100 = vector.insert_strided_slice %76, %99 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
        %101 = vector.insert_strided_slice %78, %100 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
        %102 = vector.insert_strided_slice %80, %101 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
        %103 = vector.insert_strided_slice %82, %102 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
        %104 = vector.insert_strided_slice %76, %103 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
        %105 = vector.insert_strided_slice %78, %104 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
        %106 = vector.insert_strided_slice %80, %105 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
        %107 = vector.insert_strided_slice %82, %106 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
        %108 = vector.insert_strided_slice %76, %107 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
        %109 = vector.insert_strided_slice %78, %108 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
        %110 = vector.insert_strided_slice %80, %109 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
        %111 = vector.insert_strided_slice %82, %110 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
        %112 = vector.shuffle %111, %111 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
        %113 = vector.extract_strided_slice %112 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %114 = vector.insert %113, %cst_3 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
        %115 = vector.extract_strided_slice %112 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %116 = vector.insert %115, %114 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
        %117 = vector.extract_strided_slice %112 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %118 = vector.insert %117, %116 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
        %119 = vector.extract_strided_slice %112 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %120 = vector.insert %119, %118 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
        %121 = vector.extract_strided_slice %112 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %122 = vector.insert %121, %120 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
        %123 = vector.extract_strided_slice %112 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %124 = vector.insert %123, %122 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
        %125 = vector.extract_strided_slice %112 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %126 = vector.insert %125, %124 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
        %127 = vector.extract_strided_slice %112 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %128 = vector.insert %127, %126 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
        %129 = vector.extract_strided_slice %112 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %130 = vector.insert %129, %128 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
        %131 = vector.extract_strided_slice %112 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %132 = vector.insert %131, %130 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
        %133 = vector.extract_strided_slice %112 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %134 = vector.insert %133, %132 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
        %135 = vector.extract_strided_slice %112 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %136 = vector.insert %135, %134 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
        %137 = vector.extract_strided_slice %112 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %138 = vector.insert %137, %136 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
        %139 = vector.extract_strided_slice %112 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %140 = vector.insert %139, %138 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
        %141 = vector.extract_strided_slice %112 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %142 = vector.insert %141, %140 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
        %143 = vector.extract_strided_slice %112 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %144 = vector.insert %143, %142 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
        %145 = vector.extract_strided_slice %112 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %146 = vector.insert %145, %144 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
        %147 = vector.extract_strided_slice %112 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %148 = vector.insert %147, %146 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
        %149 = vector.extract_strided_slice %112 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %150 = vector.insert %149, %148 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
        %151 = vector.extract_strided_slice %112 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %152 = vector.insert %151, %150 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
        %153 = vector.extract_strided_slice %112 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %154 = vector.insert %153, %152 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
        %155 = vector.extract_strided_slice %112 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %156 = vector.insert %155, %154 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
        %157 = vector.extract_strided_slice %112 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %158 = vector.insert %157, %156 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
        %159 = vector.extract_strided_slice %112 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %160 = vector.insert %159, %158 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
        %161 = vector.extract_strided_slice %112 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %162 = vector.insert %161, %160 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
        %163 = vector.extract_strided_slice %112 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %164 = vector.insert %163, %162 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
        %165 = vector.extract_strided_slice %112 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %166 = vector.insert %165, %164 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
        %167 = vector.extract_strided_slice %112 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %168 = vector.insert %167, %166 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
        %169 = vector.extract_strided_slice %112 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %170 = vector.insert %169, %168 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
        %171 = vector.extract_strided_slice %112 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %172 = vector.insert %171, %170 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
        %173 = vector.extract_strided_slice %112 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %174 = vector.insert %173, %172 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
        %175 = vector.extract_strided_slice %112 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
        %176 = vector.insert %175, %174 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
        %177 = vector.extract %74[0] : f64 from vector<8xf64>
        %178 = vector.insert %177, %cst_3 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %179 = vector.extract %74[1] : f64 from vector<8xf64>
        %180 = vector.insert %179, %178 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %181 = vector.extract %74[2] : f64 from vector<8xf64>
        %182 = vector.insert %181, %180 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %183 = vector.extract %74[3] : f64 from vector<8xf64>
        %184 = vector.insert %183, %182 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %185 = vector.extract %74[4] : f64 from vector<8xf64>
        %186 = vector.insert %185, %184 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %187 = vector.extract %74[5] : f64 from vector<8xf64>
        %188 = vector.insert %187, %186 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %189 = vector.extract %74[6] : f64 from vector<8xf64>
        %190 = vector.insert %189, %188 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %191 = vector.extract %74[7] : f64 from vector<8xf64>
        %192 = vector.insert %191, %190 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %193 = vector.insert %177, %192 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %194 = vector.insert %179, %193 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %195 = vector.insert %181, %194 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %196 = vector.insert %183, %195 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %197 = vector.insert %185, %196 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %198 = vector.insert %187, %197 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %199 = vector.insert %189, %198 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %200 = vector.insert %191, %199 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %201 = vector.insert %177, %200 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %202 = vector.insert %179, %201 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %203 = vector.insert %181, %202 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %204 = vector.insert %183, %203 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %205 = vector.insert %185, %204 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %206 = vector.insert %187, %205 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %207 = vector.insert %189, %206 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %208 = vector.insert %191, %207 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %209 = vector.insert %177, %208 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %210 = vector.insert %179, %209 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %211 = vector.insert %181, %210 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %212 = vector.insert %183, %211 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %213 = vector.insert %185, %212 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %214 = vector.insert %187, %213 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %215 = vector.insert %189, %214 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %216 = vector.insert %191, %215 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %217 = arith.mulf %176, %216 : vector<4x8x1xf64>
        %218 = vector.extract %217[0, 0, 0] : f64 from vector<4x8x1xf64>
        %219 = vector.insert %218, %cst_0 [0, 0] : f64 into vector<4x8xf64>
        %220 = vector.extract %217[0, 1, 0] : f64 from vector<4x8x1xf64>
        %221 = vector.insert %220, %219 [0, 1] : f64 into vector<4x8xf64>
        %222 = vector.extract %217[0, 2, 0] : f64 from vector<4x8x1xf64>
        %223 = vector.insert %222, %221 [0, 2] : f64 into vector<4x8xf64>
        %224 = vector.extract %217[0, 3, 0] : f64 from vector<4x8x1xf64>
        %225 = vector.insert %224, %223 [0, 3] : f64 into vector<4x8xf64>
        %226 = vector.extract %217[0, 4, 0] : f64 from vector<4x8x1xf64>
        %227 = vector.insert %226, %225 [0, 4] : f64 into vector<4x8xf64>
        %228 = vector.extract %217[0, 5, 0] : f64 from vector<4x8x1xf64>
        %229 = vector.insert %228, %227 [0, 5] : f64 into vector<4x8xf64>
        %230 = vector.extract %217[0, 6, 0] : f64 from vector<4x8x1xf64>
        %231 = vector.insert %230, %229 [0, 6] : f64 into vector<4x8xf64>
        %232 = vector.extract %217[0, 7, 0] : f64 from vector<4x8x1xf64>
        %233 = vector.insert %232, %231 [0, 7] : f64 into vector<4x8xf64>
        %234 = vector.extract %217[1, 0, 0] : f64 from vector<4x8x1xf64>
        %235 = vector.insert %234, %233 [1, 0] : f64 into vector<4x8xf64>
        %236 = vector.extract %217[1, 1, 0] : f64 from vector<4x8x1xf64>
        %237 = vector.insert %236, %235 [1, 1] : f64 into vector<4x8xf64>
        %238 = vector.extract %217[1, 2, 0] : f64 from vector<4x8x1xf64>
        %239 = vector.insert %238, %237 [1, 2] : f64 into vector<4x8xf64>
        %240 = vector.extract %217[1, 3, 0] : f64 from vector<4x8x1xf64>
        %241 = vector.insert %240, %239 [1, 3] : f64 into vector<4x8xf64>
        %242 = vector.extract %217[1, 4, 0] : f64 from vector<4x8x1xf64>
        %243 = vector.insert %242, %241 [1, 4] : f64 into vector<4x8xf64>
        %244 = vector.extract %217[1, 5, 0] : f64 from vector<4x8x1xf64>
        %245 = vector.insert %244, %243 [1, 5] : f64 into vector<4x8xf64>
        %246 = vector.extract %217[1, 6, 0] : f64 from vector<4x8x1xf64>
        %247 = vector.insert %246, %245 [1, 6] : f64 into vector<4x8xf64>
        %248 = vector.extract %217[1, 7, 0] : f64 from vector<4x8x1xf64>
        %249 = vector.insert %248, %247 [1, 7] : f64 into vector<4x8xf64>
        %250 = vector.extract %217[2, 0, 0] : f64 from vector<4x8x1xf64>
        %251 = vector.insert %250, %249 [2, 0] : f64 into vector<4x8xf64>
        %252 = vector.extract %217[2, 1, 0] : f64 from vector<4x8x1xf64>
        %253 = vector.insert %252, %251 [2, 1] : f64 into vector<4x8xf64>
        %254 = vector.extract %217[2, 2, 0] : f64 from vector<4x8x1xf64>
        %255 = vector.insert %254, %253 [2, 2] : f64 into vector<4x8xf64>
        %256 = vector.extract %217[2, 3, 0] : f64 from vector<4x8x1xf64>
        %257 = vector.insert %256, %255 [2, 3] : f64 into vector<4x8xf64>
        %258 = vector.extract %217[2, 4, 0] : f64 from vector<4x8x1xf64>
        %259 = vector.insert %258, %257 [2, 4] : f64 into vector<4x8xf64>
        %260 = vector.extract %217[2, 5, 0] : f64 from vector<4x8x1xf64>
        %261 = vector.insert %260, %259 [2, 5] : f64 into vector<4x8xf64>
        %262 = vector.extract %217[2, 6, 0] : f64 from vector<4x8x1xf64>
        %263 = vector.insert %262, %261 [2, 6] : f64 into vector<4x8xf64>
        %264 = vector.extract %217[2, 7, 0] : f64 from vector<4x8x1xf64>
        %265 = vector.insert %264, %263 [2, 7] : f64 into vector<4x8xf64>
        %266 = vector.extract %217[3, 0, 0] : f64 from vector<4x8x1xf64>
        %267 = vector.insert %266, %265 [3, 0] : f64 into vector<4x8xf64>
        %268 = vector.extract %217[3, 1, 0] : f64 from vector<4x8x1xf64>
        %269 = vector.insert %268, %267 [3, 1] : f64 into vector<4x8xf64>
        %270 = vector.extract %217[3, 2, 0] : f64 from vector<4x8x1xf64>
        %271 = vector.insert %270, %269 [3, 2] : f64 into vector<4x8xf64>
        %272 = vector.extract %217[3, 3, 0] : f64 from vector<4x8x1xf64>
        %273 = vector.insert %272, %271 [3, 3] : f64 into vector<4x8xf64>
        %274 = vector.extract %217[3, 4, 0] : f64 from vector<4x8x1xf64>
        %275 = vector.insert %274, %273 [3, 4] : f64 into vector<4x8xf64>
        %276 = vector.extract %217[3, 5, 0] : f64 from vector<4x8x1xf64>
        %277 = vector.insert %276, %275 [3, 5] : f64 into vector<4x8xf64>
        %278 = vector.extract %217[3, 6, 0] : f64 from vector<4x8x1xf64>
        %279 = vector.insert %278, %277 [3, 6] : f64 into vector<4x8xf64>
        %280 = vector.extract %217[3, 7, 0] : f64 from vector<4x8x1xf64>
        %281 = vector.insert %280, %279 [3, 7] : f64 into vector<4x8xf64>
        %282 = arith.addf %arg15, %281 : vector<4x8xf64>
        %283 = vector.transfer_read %subview_8[%arg14, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %284 = vector.transfer_read %subview_9[%arg14, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %285 = vector.transfer_read %subview_10[%arg14, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %286 = vector.transfer_read %subview_11[%arg14, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %287 = arith.mulf %12, %283 fastmath<contract> : vector<8xf64>
        %288 = arith.mulf %13, %284 fastmath<contract> : vector<8xf64>
        %289 = arith.addf %287, %288 fastmath<contract> : vector<8xf64>
        %290 = arith.mulf %14, %285 fastmath<contract> : vector<8xf64>
        %291 = arith.mulf %15, %286 fastmath<contract> : vector<8xf64>
        %292 = arith.addf %290, %291 fastmath<contract> : vector<8xf64>
        %293 = arith.addf %289, %292 fastmath<contract> : vector<8xf64>
        %294 = vector.extract %293[0] : f64 from vector<8xf64>
        %295 = vector.insert %294, %cst_3 [0, 0, 0] : f64 into vector<4x8x1xf64>
        %296 = vector.extract %293[1] : f64 from vector<8xf64>
        %297 = vector.insert %296, %295 [0, 1, 0] : f64 into vector<4x8x1xf64>
        %298 = vector.extract %293[2] : f64 from vector<8xf64>
        %299 = vector.insert %298, %297 [0, 2, 0] : f64 into vector<4x8x1xf64>
        %300 = vector.extract %293[3] : f64 from vector<8xf64>
        %301 = vector.insert %300, %299 [0, 3, 0] : f64 into vector<4x8x1xf64>
        %302 = vector.extract %293[4] : f64 from vector<8xf64>
        %303 = vector.insert %302, %301 [0, 4, 0] : f64 into vector<4x8x1xf64>
        %304 = vector.extract %293[5] : f64 from vector<8xf64>
        %305 = vector.insert %304, %303 [0, 5, 0] : f64 into vector<4x8x1xf64>
        %306 = vector.extract %293[6] : f64 from vector<8xf64>
        %307 = vector.insert %306, %305 [0, 6, 0] : f64 into vector<4x8x1xf64>
        %308 = vector.extract %293[7] : f64 from vector<8xf64>
        %309 = vector.insert %308, %307 [0, 7, 0] : f64 into vector<4x8x1xf64>
        %310 = vector.insert %294, %309 [1, 0, 0] : f64 into vector<4x8x1xf64>
        %311 = vector.insert %296, %310 [1, 1, 0] : f64 into vector<4x8x1xf64>
        %312 = vector.insert %298, %311 [1, 2, 0] : f64 into vector<4x8x1xf64>
        %313 = vector.insert %300, %312 [1, 3, 0] : f64 into vector<4x8x1xf64>
        %314 = vector.insert %302, %313 [1, 4, 0] : f64 into vector<4x8x1xf64>
        %315 = vector.insert %304, %314 [1, 5, 0] : f64 into vector<4x8x1xf64>
        %316 = vector.insert %306, %315 [1, 6, 0] : f64 into vector<4x8x1xf64>
        %317 = vector.insert %308, %316 [1, 7, 0] : f64 into vector<4x8x1xf64>
        %318 = vector.insert %294, %317 [2, 0, 0] : f64 into vector<4x8x1xf64>
        %319 = vector.insert %296, %318 [2, 1, 0] : f64 into vector<4x8x1xf64>
        %320 = vector.insert %298, %319 [2, 2, 0] : f64 into vector<4x8x1xf64>
        %321 = vector.insert %300, %320 [2, 3, 0] : f64 into vector<4x8x1xf64>
        %322 = vector.insert %302, %321 [2, 4, 0] : f64 into vector<4x8x1xf64>
        %323 = vector.insert %304, %322 [2, 5, 0] : f64 into vector<4x8x1xf64>
        %324 = vector.insert %306, %323 [2, 6, 0] : f64 into vector<4x8x1xf64>
        %325 = vector.insert %308, %324 [2, 7, 0] : f64 into vector<4x8x1xf64>
        %326 = vector.insert %294, %325 [3, 0, 0] : f64 into vector<4x8x1xf64>
        %327 = vector.insert %296, %326 [3, 1, 0] : f64 into vector<4x8x1xf64>
        %328 = vector.insert %298, %327 [3, 2, 0] : f64 into vector<4x8x1xf64>
        %329 = vector.insert %300, %328 [3, 3, 0] : f64 into vector<4x8x1xf64>
        %330 = vector.insert %302, %329 [3, 4, 0] : f64 into vector<4x8x1xf64>
        %331 = vector.insert %304, %330 [3, 5, 0] : f64 into vector<4x8x1xf64>
        %332 = vector.insert %306, %331 [3, 6, 0] : f64 into vector<4x8x1xf64>
        %333 = vector.insert %308, %332 [3, 7, 0] : f64 into vector<4x8x1xf64>
        %334 = arith.mulf %176, %333 : vector<4x8x1xf64>
        %335 = vector.extract %334[0, 0, 0] : f64 from vector<4x8x1xf64>
        %336 = vector.insert %335, %cst_0 [0, 0] : f64 into vector<4x8xf64>
        %337 = vector.extract %334[0, 1, 0] : f64 from vector<4x8x1xf64>
        %338 = vector.insert %337, %336 [0, 1] : f64 into vector<4x8xf64>
        %339 = vector.extract %334[0, 2, 0] : f64 from vector<4x8x1xf64>
        %340 = vector.insert %339, %338 [0, 2] : f64 into vector<4x8xf64>
        %341 = vector.extract %334[0, 3, 0] : f64 from vector<4x8x1xf64>
        %342 = vector.insert %341, %340 [0, 3] : f64 into vector<4x8xf64>
        %343 = vector.extract %334[0, 4, 0] : f64 from vector<4x8x1xf64>
        %344 = vector.insert %343, %342 [0, 4] : f64 into vector<4x8xf64>
        %345 = vector.extract %334[0, 5, 0] : f64 from vector<4x8x1xf64>
        %346 = vector.insert %345, %344 [0, 5] : f64 into vector<4x8xf64>
        %347 = vector.extract %334[0, 6, 0] : f64 from vector<4x8x1xf64>
        %348 = vector.insert %347, %346 [0, 6] : f64 into vector<4x8xf64>
        %349 = vector.extract %334[0, 7, 0] : f64 from vector<4x8x1xf64>
        %350 = vector.insert %349, %348 [0, 7] : f64 into vector<4x8xf64>
        %351 = vector.extract %334[1, 0, 0] : f64 from vector<4x8x1xf64>
        %352 = vector.insert %351, %350 [1, 0] : f64 into vector<4x8xf64>
        %353 = vector.extract %334[1, 1, 0] : f64 from vector<4x8x1xf64>
        %354 = vector.insert %353, %352 [1, 1] : f64 into vector<4x8xf64>
        %355 = vector.extract %334[1, 2, 0] : f64 from vector<4x8x1xf64>
        %356 = vector.insert %355, %354 [1, 2] : f64 into vector<4x8xf64>
        %357 = vector.extract %334[1, 3, 0] : f64 from vector<4x8x1xf64>
        %358 = vector.insert %357, %356 [1, 3] : f64 into vector<4x8xf64>
        %359 = vector.extract %334[1, 4, 0] : f64 from vector<4x8x1xf64>
        %360 = vector.insert %359, %358 [1, 4] : f64 into vector<4x8xf64>
        %361 = vector.extract %334[1, 5, 0] : f64 from vector<4x8x1xf64>
        %362 = vector.insert %361, %360 [1, 5] : f64 into vector<4x8xf64>
        %363 = vector.extract %334[1, 6, 0] : f64 from vector<4x8x1xf64>
        %364 = vector.insert %363, %362 [1, 6] : f64 into vector<4x8xf64>
        %365 = vector.extract %334[1, 7, 0] : f64 from vector<4x8x1xf64>
        %366 = vector.insert %365, %364 [1, 7] : f64 into vector<4x8xf64>
        %367 = vector.extract %334[2, 0, 0] : f64 from vector<4x8x1xf64>
        %368 = vector.insert %367, %366 [2, 0] : f64 into vector<4x8xf64>
        %369 = vector.extract %334[2, 1, 0] : f64 from vector<4x8x1xf64>
        %370 = vector.insert %369, %368 [2, 1] : f64 into vector<4x8xf64>
        %371 = vector.extract %334[2, 2, 0] : f64 from vector<4x8x1xf64>
        %372 = vector.insert %371, %370 [2, 2] : f64 into vector<4x8xf64>
        %373 = vector.extract %334[2, 3, 0] : f64 from vector<4x8x1xf64>
        %374 = vector.insert %373, %372 [2, 3] : f64 into vector<4x8xf64>
        %375 = vector.extract %334[2, 4, 0] : f64 from vector<4x8x1xf64>
        %376 = vector.insert %375, %374 [2, 4] : f64 into vector<4x8xf64>
        %377 = vector.extract %334[2, 5, 0] : f64 from vector<4x8x1xf64>
        %378 = vector.insert %377, %376 [2, 5] : f64 into vector<4x8xf64>
        %379 = vector.extract %334[2, 6, 0] : f64 from vector<4x8x1xf64>
        %380 = vector.insert %379, %378 [2, 6] : f64 into vector<4x8xf64>
        %381 = vector.extract %334[2, 7, 0] : f64 from vector<4x8x1xf64>
        %382 = vector.insert %381, %380 [2, 7] : f64 into vector<4x8xf64>
        %383 = vector.extract %334[3, 0, 0] : f64 from vector<4x8x1xf64>
        %384 = vector.insert %383, %382 [3, 0] : f64 into vector<4x8xf64>
        %385 = vector.extract %334[3, 1, 0] : f64 from vector<4x8x1xf64>
        %386 = vector.insert %385, %384 [3, 1] : f64 into vector<4x8xf64>
        %387 = vector.extract %334[3, 2, 0] : f64 from vector<4x8x1xf64>
        %388 = vector.insert %387, %386 [3, 2] : f64 into vector<4x8xf64>
        %389 = vector.extract %334[3, 3, 0] : f64 from vector<4x8x1xf64>
        %390 = vector.insert %389, %388 [3, 3] : f64 into vector<4x8xf64>
        %391 = vector.extract %334[3, 4, 0] : f64 from vector<4x8x1xf64>
        %392 = vector.insert %391, %390 [3, 4] : f64 into vector<4x8xf64>
        %393 = vector.extract %334[3, 5, 0] : f64 from vector<4x8x1xf64>
        %394 = vector.insert %393, %392 [3, 5] : f64 into vector<4x8xf64>
        %395 = vector.extract %334[3, 6, 0] : f64 from vector<4x8x1xf64>
        %396 = vector.insert %395, %394 [3, 6] : f64 into vector<4x8xf64>
        %397 = vector.extract %334[3, 7, 0] : f64 from vector<4x8x1xf64>
        %398 = vector.insert %397, %396 [3, 7] : f64 into vector<4x8xf64>
        %399 = arith.addf %arg16, %398 : vector<4x8xf64>
        scf.yield %282, %399 : vector<4x8xf64>, vector<4x8xf64>
      }
      %17 = arith.mulf %0, %16#1 : vector<4x8xf64>
      vector.transfer_write %17, %alloca[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
      %18 = vector.transfer_read %alloca_14[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
      %19 = arith.mulf %16#1, %18 fastmath<contract> : vector<4x8xf64>
      %20 = vector.transfer_read %alloca_17[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
      %21 = vector.extract %19[0] : vector<8xf64> from vector<4x8xf64>
      %22 = arith.addf %21, %20 : vector<8xf64>
      %23 = vector.extract %19[1] : vector<8xf64> from vector<4x8xf64>
      %24 = arith.addf %23, %22 : vector<8xf64>
      %25 = vector.extract %19[2] : vector<8xf64> from vector<4x8xf64>
      %26 = arith.addf %25, %24 : vector<8xf64>
      %27 = vector.extract %19[3] : vector<8xf64> from vector<4x8xf64>
      %28 = arith.addf %27, %26 : vector<8xf64>
      %29 = vector.reduction <add>, %28, %cst_6 : vector<8xf64> into f64
      %30 = arith.mulf %0, %16#0 : vector<4x8xf64>
      vector.transfer_write %30, %alloca[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, memref<4x20xf64>
      %31 = vector.transfer_read %alloca_14[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
      %32 = arith.mulf %16#0, %31 fastmath<contract> : vector<4x8xf64>
      %33 = vector.transfer_read %alloca_17[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
      %34 = vector.extract %32[0] : vector<8xf64> from vector<4x8xf64>
      %35 = arith.addf %34, %33 : vector<8xf64>
      %36 = vector.extract %32[1] : vector<8xf64> from vector<4x8xf64>
      %37 = arith.addf %36, %35 : vector<8xf64>
      %38 = vector.extract %32[2] : vector<8xf64> from vector<4x8xf64>
      %39 = arith.addf %38, %37 : vector<8xf64>
      %40 = vector.extract %32[3] : vector<8xf64> from vector<4x8xf64>
      %41 = arith.addf %40, %39 : vector<8xf64>
      %42 = vector.reduction <add>, %41, %29 : vector<8xf64> into f64
      %43 = vector.splat %6 : vector<4xf64>
      %44 = vector.splat %7 : vector<4xf64>
      %45 = vector.splat %8 : vector<4xf64>
      %46 = vector.splat %9 : vector<4xf64>
      %47 = scf.for %arg14 = %c0 to %c20 step %c1 iter_args(%arg15 = %cst_1) -> (vector<4x4xf64>) {
        %64 = vector.transfer_read %subview_8[%arg14, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %65 = vector.transfer_read %subview_9[%arg14, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %66 = vector.transfer_read %subview_10[%arg14, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %67 = vector.transfer_read %subview_11[%arg14, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %68 = arith.mulf %43, %64 fastmath<contract> : vector<4xf64>
        %69 = arith.mulf %44, %65 fastmath<contract> : vector<4xf64>
        %70 = arith.addf %68, %69 fastmath<contract> : vector<4xf64>
        %71 = arith.mulf %45, %66 fastmath<contract> : vector<4xf64>
        %72 = arith.mulf %46, %67 fastmath<contract> : vector<4xf64>
        %73 = arith.addf %71, %72 fastmath<contract> : vector<4xf64>
        %74 = arith.addf %70, %73 fastmath<contract> : vector<4xf64>
        %75 = vector.transfer_read %alloca_14[%c0, %arg14], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
        %76 = vector.extract %75[0] : vector<1xf64> from vector<4x1xf64>
        %77 = vector.insert_strided_slice %76, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
        %78 = vector.extract %75[1] : vector<1xf64> from vector<4x1xf64>
        %79 = vector.insert_strided_slice %78, %77 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
        %80 = vector.extract %75[2] : vector<1xf64> from vector<4x1xf64>
        %81 = vector.insert_strided_slice %80, %79 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
        %82 = vector.extract %75[3] : vector<1xf64> from vector<4x1xf64>
        %83 = vector.insert_strided_slice %82, %81 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
        %84 = vector.insert_strided_slice %76, %83 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
        %85 = vector.insert_strided_slice %78, %84 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
        %86 = vector.insert_strided_slice %80, %85 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
        %87 = vector.insert_strided_slice %82, %86 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
        %88 = vector.insert_strided_slice %76, %87 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
        %89 = vector.insert_strided_slice %78, %88 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
        %90 = vector.insert_strided_slice %80, %89 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
        %91 = vector.insert_strided_slice %82, %90 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
        %92 = vector.insert_strided_slice %76, %91 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
        %93 = vector.insert_strided_slice %78, %92 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
        %94 = vector.insert_strided_slice %80, %93 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
        %95 = vector.insert_strided_slice %82, %94 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
        %96 = vector.shuffle %95, %95 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
        %97 = vector.extract_strided_slice %96 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %98 = vector.insert %97, %cst_5 [0, 0] : vector<1xf64> into vector<4x4x1xf64>
        %99 = vector.extract_strided_slice %96 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %100 = vector.insert %99, %98 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
        %101 = vector.extract_strided_slice %96 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %102 = vector.insert %101, %100 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
        %103 = vector.extract_strided_slice %96 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %104 = vector.insert %103, %102 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
        %105 = vector.extract_strided_slice %96 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %106 = vector.insert %105, %104 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
        %107 = vector.extract_strided_slice %96 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %108 = vector.insert %107, %106 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
        %109 = vector.extract_strided_slice %96 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %110 = vector.insert %109, %108 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
        %111 = vector.extract_strided_slice %96 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %112 = vector.insert %111, %110 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
        %113 = vector.extract_strided_slice %96 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %114 = vector.insert %113, %112 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
        %115 = vector.extract_strided_slice %96 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %116 = vector.insert %115, %114 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
        %117 = vector.extract_strided_slice %96 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %118 = vector.insert %117, %116 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
        %119 = vector.extract_strided_slice %96 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %120 = vector.insert %119, %118 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
        %121 = vector.extract_strided_slice %96 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %122 = vector.insert %121, %120 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
        %123 = vector.extract_strided_slice %96 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %124 = vector.insert %123, %122 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
        %125 = vector.extract_strided_slice %96 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %126 = vector.insert %125, %124 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
        %127 = vector.extract_strided_slice %96 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
        %128 = vector.insert %127, %126 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
        %129 = vector.extract %74[0] : f64 from vector<4xf64>
        %130 = vector.insert %129, %cst_5 [0, 0, 0] : f64 into vector<4x4x1xf64>
        %131 = vector.extract %74[1] : f64 from vector<4xf64>
        %132 = vector.insert %131, %130 [0, 1, 0] : f64 into vector<4x4x1xf64>
        %133 = vector.extract %74[2] : f64 from vector<4xf64>
        %134 = vector.insert %133, %132 [0, 2, 0] : f64 into vector<4x4x1xf64>
        %135 = vector.extract %74[3] : f64 from vector<4xf64>
        %136 = vector.insert %135, %134 [0, 3, 0] : f64 into vector<4x4x1xf64>
        %137 = vector.insert %129, %136 [1, 0, 0] : f64 into vector<4x4x1xf64>
        %138 = vector.insert %131, %137 [1, 1, 0] : f64 into vector<4x4x1xf64>
        %139 = vector.insert %133, %138 [1, 2, 0] : f64 into vector<4x4x1xf64>
        %140 = vector.insert %135, %139 [1, 3, 0] : f64 into vector<4x4x1xf64>
        %141 = vector.insert %129, %140 [2, 0, 0] : f64 into vector<4x4x1xf64>
        %142 = vector.insert %131, %141 [2, 1, 0] : f64 into vector<4x4x1xf64>
        %143 = vector.insert %133, %142 [2, 2, 0] : f64 into vector<4x4x1xf64>
        %144 = vector.insert %135, %143 [2, 3, 0] : f64 into vector<4x4x1xf64>
        %145 = vector.insert %129, %144 [3, 0, 0] : f64 into vector<4x4x1xf64>
        %146 = vector.insert %131, %145 [3, 1, 0] : f64 into vector<4x4x1xf64>
        %147 = vector.insert %133, %146 [3, 2, 0] : f64 into vector<4x4x1xf64>
        %148 = vector.insert %135, %147 [3, 3, 0] : f64 into vector<4x4x1xf64>
        %149 = arith.mulf %128, %148 : vector<4x4x1xf64>
        %150 = vector.extract %149[0, 0, 0] : f64 from vector<4x4x1xf64>
        %151 = vector.insert %150, %cst_1 [0, 0] : f64 into vector<4x4xf64>
        %152 = vector.extract %149[0, 1, 0] : f64 from vector<4x4x1xf64>
        %153 = vector.insert %152, %151 [0, 1] : f64 into vector<4x4xf64>
        %154 = vector.extract %149[0, 2, 0] : f64 from vector<4x4x1xf64>
        %155 = vector.insert %154, %153 [0, 2] : f64 into vector<4x4xf64>
        %156 = vector.extract %149[0, 3, 0] : f64 from vector<4x4x1xf64>
        %157 = vector.insert %156, %155 [0, 3] : f64 into vector<4x4xf64>
        %158 = vector.extract %149[1, 0, 0] : f64 from vector<4x4x1xf64>
        %159 = vector.insert %158, %157 [1, 0] : f64 into vector<4x4xf64>
        %160 = vector.extract %149[1, 1, 0] : f64 from vector<4x4x1xf64>
        %161 = vector.insert %160, %159 [1, 1] : f64 into vector<4x4xf64>
        %162 = vector.extract %149[1, 2, 0] : f64 from vector<4x4x1xf64>
        %163 = vector.insert %162, %161 [1, 2] : f64 into vector<4x4xf64>
        %164 = vector.extract %149[1, 3, 0] : f64 from vector<4x4x1xf64>
        %165 = vector.insert %164, %163 [1, 3] : f64 into vector<4x4xf64>
        %166 = vector.extract %149[2, 0, 0] : f64 from vector<4x4x1xf64>
        %167 = vector.insert %166, %165 [2, 0] : f64 into vector<4x4xf64>
        %168 = vector.extract %149[2, 1, 0] : f64 from vector<4x4x1xf64>
        %169 = vector.insert %168, %167 [2, 1] : f64 into vector<4x4xf64>
        %170 = vector.extract %149[2, 2, 0] : f64 from vector<4x4x1xf64>
        %171 = vector.insert %170, %169 [2, 2] : f64 into vector<4x4xf64>
        %172 = vector.extract %149[2, 3, 0] : f64 from vector<4x4x1xf64>
        %173 = vector.insert %172, %171 [2, 3] : f64 into vector<4x4xf64>
        %174 = vector.extract %149[3, 0, 0] : f64 from vector<4x4x1xf64>
        %175 = vector.insert %174, %173 [3, 0] : f64 into vector<4x4xf64>
        %176 = vector.extract %149[3, 1, 0] : f64 from vector<4x4x1xf64>
        %177 = vector.insert %176, %175 [3, 1] : f64 into vector<4x4xf64>
        %178 = vector.extract %149[3, 2, 0] : f64 from vector<4x4x1xf64>
        %179 = vector.insert %178, %177 [3, 2] : f64 into vector<4x4xf64>
        %180 = vector.extract %149[3, 3, 0] : f64 from vector<4x4x1xf64>
        %181 = vector.insert %180, %179 [3, 3] : f64 into vector<4x4xf64>
        %182 = arith.addf %arg15, %181 : vector<4x4xf64>
        scf.yield %182 : vector<4x4xf64>
      }
      %48 = arith.mulf %1, %47 : vector<4x4xf64>
      vector.transfer_write %48, %alloca[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, memref<4x20xf64>
      %49 = vector.transfer_read %alloca_14[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
      %50 = arith.mulf %47, %49 fastmath<contract> : vector<4x4xf64>
      %51 = vector.transfer_read %alloca_17[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
      %52 = vector.extract %50[0] : vector<4xf64> from vector<4x4xf64>
      %53 = arith.addf %52, %51 : vector<4xf64>
      %54 = vector.extract %50[1] : vector<4xf64> from vector<4x4xf64>
      %55 = arith.addf %54, %53 : vector<4xf64>
      %56 = vector.extract %50[2] : vector<4xf64> from vector<4x4xf64>
      %57 = arith.addf %56, %55 : vector<4xf64>
      %58 = vector.extract %50[3] : vector<4xf64> from vector<4x4xf64>
      %59 = arith.addf %58, %57 : vector<4xf64>
      %60 = vector.reduction <add>, %59, %42 : vector<4xf64> into f64
      %61 = vector.splat %60 : vector<f64>
      vector.transfer_write %61, %alloca_18[] : vector<f64>, memref<f64>
      %62 = memref.load %alloca_18[] : memref<f64>
      memref.copy %subview, %subview_12 : memref<2x20xf64, strided<[20, 1]>> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      memref.copy %subview_7, %subview_13 : memref<2x20xf64, strided<[20, 1], offset: 40>> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      %63 = arith.addf %arg13, %62 : f64
      scf.yield %63 : f64
    }
    return %2 : f64
  }
  func.func @vdw_batch_b2_eo_pad20(%arg0: memref<1025x20x20xf64>, %arg1: memref<1025x20x20xf64>, %arg2: memref<16xi64>, %arg3: memref<16xf64>, %arg4: memref<16xf64>, %arg5: memref<16xf64>, %arg6: memref<16xf64>, %arg7: memref<4096x2x20xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c20 = arith.constant 20 : index
    %cst = arith.constant dense<0.000000e+00> : vector<20xf64>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<4x8xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<4x4xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<32xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<4x8x1xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<4x4x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst_6 = arith.constant 0.000000e+00 : f64
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<4x20xf64>
    %subview = memref.subview %alloca[0, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1]>>
    %subview_7 = memref.subview %alloca[2, 0] [2, 20] [1, 1] : memref<4x20xf64> to memref<2x20xf64, strided<[20, 1], offset: 40>>
    %0 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst_6) -> (f64) {
      %1 = memref.load %arg2[%arg11] : memref<16xi64>
      %2 = arith.index_cast %1 : i64 to index
      %3 = arith.addi %2, %c1 : index
      %4 = memref.load %arg3[%arg11] : memref<16xf64>
      %5 = memref.load %arg4[%arg11] : memref<16xf64>
      %6 = memref.load %arg5[%arg11] : memref<16xf64>
      %7 = memref.load %arg6[%arg11] : memref<16xf64>
      %subview_8 = memref.subview %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_9 = memref.subview %arg0[%3, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_10 = memref.subview %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %subview_11 = memref.subview %arg1[%3, 0, 0] [1, 20, 20] [1, 1, 1] : memref<1025x20x20xf64> to memref<20x20xf64, strided<[20, 1], offset: ?>>
      %8 = arith.addi %arg9, %arg11 : index
      %9 = arith.subi %arg8, %8 : index
      %subview_12 = memref.subview %arg7[%8, 0, 0] [1, 2, 20] [1, 1, 1] : memref<4096x2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      %subview_13 = memref.subview %arg7[%9, 0, 0] [1, 2, 20] [1, 1, 1] : memref<4096x2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
      memref.copy %subview_12, %subview : memref<2x20xf64, strided<[20, 1], offset: ?>> to memref<2x20xf64, strided<[20, 1]>>
      memref.copy %subview_13, %subview_7 : memref<2x20xf64, strided<[20, 1], offset: ?>> to memref<2x20xf64, strided<[20, 1], offset: 40>>
      %alloca_14 = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
      vector.transfer_write %cst, %alloca_14[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
      %alloca_15 = memref.alloca() {alignment = 64 : i64} : memref<f64>
      %10 = vector.splat %4 : vector<8xf64>
      %11 = vector.splat %5 : vector<8xf64>
      %12 = vector.splat %6 : vector<8xf64>
      %13 = vector.splat %7 : vector<8xf64>
      %14:2 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst_0, %arg15 = %cst_0) -> (vector<4x8xf64>, vector<4x8xf64>) {
        %59 = vector.transfer_read %subview_8[%arg13, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %60 = vector.transfer_read %subview_9[%arg13, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %61 = vector.transfer_read %subview_10[%arg13, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %62 = vector.transfer_read %subview_11[%arg13, %c8], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %63 = arith.mulf %10, %59 fastmath<contract> : vector<8xf64>
        %64 = arith.mulf %11, %60 fastmath<contract> : vector<8xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<8xf64>
        %66 = arith.mulf %12, %61 fastmath<contract> : vector<8xf64>
        %67 = arith.mulf %13, %62 fastmath<contract> : vector<8xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<8xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<8xf64>
        %70 = vector.transfer_read %alloca[%c0, %arg13], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
        %109 = vector.insert %108, %cst_3 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
        %173 = vector.insert %172, %cst_3 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
        %214 = vector.insert %213, %cst_0 [0, 0] : f64 into vector<4x8xf64>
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
        %278 = vector.transfer_read %subview_8[%arg13, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %279 = vector.transfer_read %subview_9[%arg13, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %280 = vector.transfer_read %subview_10[%arg13, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %281 = vector.transfer_read %subview_11[%arg13, %c0], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<8xf64>
        %282 = arith.mulf %10, %278 fastmath<contract> : vector<8xf64>
        %283 = arith.mulf %11, %279 fastmath<contract> : vector<8xf64>
        %284 = arith.addf %282, %283 fastmath<contract> : vector<8xf64>
        %285 = arith.mulf %12, %280 fastmath<contract> : vector<8xf64>
        %286 = arith.mulf %13, %281 fastmath<contract> : vector<8xf64>
        %287 = arith.addf %285, %286 fastmath<contract> : vector<8xf64>
        %288 = arith.addf %284, %287 fastmath<contract> : vector<8xf64>
        %289 = vector.extract %288[0] : f64 from vector<8xf64>
        %290 = vector.insert %289, %cst_3 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
        %331 = vector.insert %330, %cst_0 [0, 0] : f64 into vector<4x8xf64>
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
      %15 = vector.transfer_read %alloca[%c0, %c0], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
      %16 = arith.mulf %14#1, %15 fastmath<contract> : vector<4x8xf64>
      %17 = vector.transfer_read %alloca_14[%c0], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
      %18 = vector.extract %16[0] : vector<8xf64> from vector<4x8xf64>
      %19 = arith.addf %18, %17 : vector<8xf64>
      %20 = vector.extract %16[1] : vector<8xf64> from vector<4x8xf64>
      %21 = arith.addf %20, %19 : vector<8xf64>
      %22 = vector.extract %16[2] : vector<8xf64> from vector<4x8xf64>
      %23 = arith.addf %22, %21 : vector<8xf64>
      %24 = vector.extract %16[3] : vector<8xf64> from vector<4x8xf64>
      %25 = arith.addf %24, %23 : vector<8xf64>
      %26 = vector.reduction <add>, %25, %cst_6 : vector<8xf64> into f64
      %27 = vector.transfer_read %alloca[%c0, %c8], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x8xf64>
      %28 = arith.mulf %14#0, %27 fastmath<contract> : vector<4x8xf64>
      %29 = vector.transfer_read %alloca_14[%c8], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
      %30 = vector.extract %28[0] : vector<8xf64> from vector<4x8xf64>
      %31 = arith.addf %30, %29 : vector<8xf64>
      %32 = vector.extract %28[1] : vector<8xf64> from vector<4x8xf64>
      %33 = arith.addf %32, %31 : vector<8xf64>
      %34 = vector.extract %28[2] : vector<8xf64> from vector<4x8xf64>
      %35 = arith.addf %34, %33 : vector<8xf64>
      %36 = vector.extract %28[3] : vector<8xf64> from vector<4x8xf64>
      %37 = arith.addf %36, %35 : vector<8xf64>
      %38 = vector.reduction <add>, %37, %26 : vector<8xf64> into f64
      %39 = vector.splat %4 : vector<4xf64>
      %40 = vector.splat %5 : vector<4xf64>
      %41 = vector.splat %6 : vector<4xf64>
      %42 = vector.splat %7 : vector<4xf64>
      %43 = scf.for %arg13 = %c0 to %c20 step %c1 iter_args(%arg14 = %cst_1) -> (vector<4x4xf64>) {
        %59 = vector.transfer_read %subview_8[%arg13, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %60 = vector.transfer_read %subview_9[%arg13, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %61 = vector.transfer_read %subview_10[%arg13, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %62 = vector.transfer_read %subview_11[%arg13, %c16], %cst_6 {in_bounds = [true]} : memref<20x20xf64, strided<[20, 1], offset: ?>>, vector<4xf64>
        %63 = arith.mulf %39, %59 fastmath<contract> : vector<4xf64>
        %64 = arith.mulf %40, %60 fastmath<contract> : vector<4xf64>
        %65 = arith.addf %63, %64 fastmath<contract> : vector<4xf64>
        %66 = arith.mulf %41, %61 fastmath<contract> : vector<4xf64>
        %67 = arith.mulf %42, %62 fastmath<contract> : vector<4xf64>
        %68 = arith.addf %66, %67 fastmath<contract> : vector<4xf64>
        %69 = arith.addf %65, %68 fastmath<contract> : vector<4xf64>
        %70 = vector.transfer_read %alloca[%c0, %arg13], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x1xf64>
        %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
        %72 = vector.insert_strided_slice %71, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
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
        %93 = vector.insert %92, %cst_5 [0, 0] : vector<1xf64> into vector<4x4x1xf64>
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
        %125 = vector.insert %124, %cst_5 [0, 0, 0] : f64 into vector<4x4x1xf64>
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
      %44 = vector.transfer_read %alloca[%c0, %c16], %cst_6 {in_bounds = [true, true]} : memref<4x20xf64>, vector<4x4xf64>
      %45 = arith.mulf %43, %44 fastmath<contract> : vector<4x4xf64>
      %46 = vector.transfer_read %alloca_14[%c16], %cst_6 {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
      %47 = vector.extract %45[0] : vector<4xf64> from vector<4x4xf64>
      %48 = arith.addf %47, %46 : vector<4xf64>
      %49 = vector.extract %45[1] : vector<4xf64> from vector<4x4xf64>
      %50 = arith.addf %49, %48 : vector<4xf64>
      %51 = vector.extract %45[2] : vector<4xf64> from vector<4x4xf64>
      %52 = arith.addf %51, %50 : vector<4xf64>
      %53 = vector.extract %45[3] : vector<4xf64> from vector<4x4xf64>
      %54 = arith.addf %53, %52 : vector<4xf64>
      %55 = vector.reduction <add>, %54, %38 : vector<4xf64> into f64
      %56 = vector.splat %55 : vector<f64>
      vector.transfer_write %56, %alloca_15[] : vector<f64>, memref<f64>
      %57 = memref.load %alloca_15[] : memref<f64>
      %58 = arith.addf %arg12, %57 : f64
      scf.yield %58 : f64
    }
    return %0 : f64
  }
  func.func @vdw_single_b1_inplace_pad20(%arg0: memref<20x20xf64>, %arg1: memref<20x20xf64>, %arg2: memref<20x20xf64>, %arg3: memref<20x20xf64>, %arg4: memref<4096x2x20xf64>, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> f64 {
    %cst = arith.constant 0.000000e+00 : f64
    %c0 = arith.constant 0 : index
    %c20 = arith.constant 20 : index
    %c1 = arith.constant 1 : index
    %cst_0 = arith.constant dense<0.000000e+00> : vector<20xf64>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<2x8xf64>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<2x4xf64>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<16xf64>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<2x8x1xf64>
    %cst_5 = arith.constant dense<0.000000e+00> : vector<8xf64>
    %cst_6 = arith.constant dense<0.000000e+00> : vector<2x4x1xf64>
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %subview = memref.subview %arg4[%arg5, 0, 0] [1, 2, 20] [1, 1, 1] : memref<4096x2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
    %alloca = memref.alloca() {alignment = 64 : i64} : memref<2x20xf64>
    %alloca_7 = memref.alloca() {alignment = 64 : i64} : memref<20xf64>
    vector.transfer_write %cst_0, %alloca_7[%c0] {in_bounds = [true]} : vector<20xf64>, memref<20xf64>
    %alloca_8 = memref.alloca() {alignment = 64 : i64} : memref<f64>
    %0 = vector.splat %arg6 : vector<8xf64>
    %1 = vector.splat %arg7 : vector<8xf64>
    %2 = vector.splat %arg8 : vector<8xf64>
    %3 = vector.splat %arg9 : vector<8xf64>
    %4:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %41 = vector.transfer_read %arg0[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %42 = vector.transfer_read %arg1[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %43 = vector.transfer_read %arg2[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %44 = vector.transfer_read %arg3[%arg11, %c8], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %45 = arith.mulf %0, %41 fastmath<contract> : vector<8xf64>
      %46 = arith.mulf %1, %42 fastmath<contract> : vector<8xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<8xf64>
      %48 = arith.mulf %2, %43 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %3, %44 fastmath<contract> : vector<8xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %47, %50 fastmath<contract> : vector<8xf64>
      %52 = vector.transfer_read %subview[%c0, %arg11], %cst {in_bounds = [true, true]} : memref<2x20xf64, strided<[20, 1], offset: ?>>, vector<2x1xf64>
      %53 = vector.extract %52[0] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %cst_3 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.extract %52[1] : vector<1xf64> from vector<2x1xf64>
      %56 = vector.insert_strided_slice %55, %54 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %53, %56 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %55, %57 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %53, %58 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %55, %59 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %53, %60 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %55, %61 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %53, %62 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %55, %63 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %53, %64 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %55, %65 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %53, %66 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %55, %67 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %53, %68 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %55, %69 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.shuffle %70, %70 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %72 = vector.extract_strided_slice %71 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %cst_4 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %71 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %71 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %71 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %71 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %71 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %71 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %71 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %71 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %71 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %71 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %71 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %71 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract_strided_slice %71 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %100 = vector.extract_strided_slice %71 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %102 = vector.extract_strided_slice %71 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %104 = vector.extract %51[0] : f64 from vector<8xf64>
      %105 = vector.insert %104, %cst_4 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %51[1] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %51[2] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %51[3] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %51[4] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.extract %51[5] : f64 from vector<8xf64>
      %115 = vector.insert %114, %113 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.extract %51[6] : f64 from vector<8xf64>
      %117 = vector.insert %116, %115 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.extract %51[7] : f64 from vector<8xf64>
      %119 = vector.insert %118, %117 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %104, %119 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %106, %120 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %108, %121 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %110, %122 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %112, %123 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %125 = vector.insert %114, %124 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %126 = vector.insert %116, %125 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %127 = vector.insert %118, %126 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %128 = arith.mulf %103, %127 : vector<2x8x1xf64>
      %129 = vector.extract %128[0, 0, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %131 = vector.extract %128[0, 1, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 1] : f64 into vector<2x8xf64>
      %133 = vector.extract %128[0, 2, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 2] : f64 into vector<2x8xf64>
      %135 = vector.extract %128[0, 3, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 3] : f64 into vector<2x8xf64>
      %137 = vector.extract %128[0, 4, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 4] : f64 into vector<2x8xf64>
      %139 = vector.extract %128[0, 5, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [0, 5] : f64 into vector<2x8xf64>
      %141 = vector.extract %128[0, 6, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [0, 6] : f64 into vector<2x8xf64>
      %143 = vector.extract %128[0, 7, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [0, 7] : f64 into vector<2x8xf64>
      %145 = vector.extract %128[1, 0, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 0] : f64 into vector<2x8xf64>
      %147 = vector.extract %128[1, 1, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 1] : f64 into vector<2x8xf64>
      %149 = vector.extract %128[1, 2, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 2] : f64 into vector<2x8xf64>
      %151 = vector.extract %128[1, 3, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 3] : f64 into vector<2x8xf64>
      %153 = vector.extract %128[1, 4, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 4] : f64 into vector<2x8xf64>
      %155 = vector.extract %128[1, 5, 0] : f64 from vector<2x8x1xf64>
      %156 = vector.insert %155, %154 [1, 5] : f64 into vector<2x8xf64>
      %157 = vector.extract %128[1, 6, 0] : f64 from vector<2x8x1xf64>
      %158 = vector.insert %157, %156 [1, 6] : f64 into vector<2x8xf64>
      %159 = vector.extract %128[1, 7, 0] : f64 from vector<2x8x1xf64>
      %160 = vector.insert %159, %158 [1, 7] : f64 into vector<2x8xf64>
      %161 = arith.addf %arg12, %160 : vector<2x8xf64>
      %162 = vector.transfer_read %arg0[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %163 = vector.transfer_read %arg1[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %164 = vector.transfer_read %arg2[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %165 = vector.transfer_read %arg3[%arg11, %c0], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<8xf64>
      %166 = arith.mulf %0, %162 fastmath<contract> : vector<8xf64>
      %167 = arith.mulf %1, %163 fastmath<contract> : vector<8xf64>
      %168 = arith.addf %166, %167 fastmath<contract> : vector<8xf64>
      %169 = arith.mulf %2, %164 fastmath<contract> : vector<8xf64>
      %170 = arith.mulf %3, %165 fastmath<contract> : vector<8xf64>
      %171 = arith.addf %169, %170 fastmath<contract> : vector<8xf64>
      %172 = arith.addf %168, %171 fastmath<contract> : vector<8xf64>
      %173 = vector.extract %172[0] : f64 from vector<8xf64>
      %174 = vector.insert %173, %cst_4 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %175 = vector.extract %172[1] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %177 = vector.extract %172[2] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %179 = vector.extract %172[3] : f64 from vector<8xf64>
      %180 = vector.insert %179, %178 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.extract %172[4] : f64 from vector<8xf64>
      %182 = vector.insert %181, %180 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.extract %172[5] : f64 from vector<8xf64>
      %184 = vector.insert %183, %182 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.extract %172[6] : f64 from vector<8xf64>
      %186 = vector.insert %185, %184 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.extract %172[7] : f64 from vector<8xf64>
      %188 = vector.insert %187, %186 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %173, %188 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %175, %189 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %177, %190 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %192 = vector.insert %179, %191 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.insert %181, %192 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %194 = vector.insert %183, %193 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %195 = vector.insert %185, %194 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %196 = vector.insert %187, %195 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %197 = arith.mulf %103, %196 : vector<2x8x1xf64>
      %198 = vector.extract %197[0, 0, 0] : f64 from vector<2x8x1xf64>
      %199 = vector.insert %198, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %200 = vector.extract %197[0, 1, 0] : f64 from vector<2x8x1xf64>
      %201 = vector.insert %200, %199 [0, 1] : f64 into vector<2x8xf64>
      %202 = vector.extract %197[0, 2, 0] : f64 from vector<2x8x1xf64>
      %203 = vector.insert %202, %201 [0, 2] : f64 into vector<2x8xf64>
      %204 = vector.extract %197[0, 3, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %203 [0, 3] : f64 into vector<2x8xf64>
      %206 = vector.extract %197[0, 4, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [0, 4] : f64 into vector<2x8xf64>
      %208 = vector.extract %197[0, 5, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [0, 5] : f64 into vector<2x8xf64>
      %210 = vector.extract %197[0, 6, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [0, 6] : f64 into vector<2x8xf64>
      %212 = vector.extract %197[0, 7, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [0, 7] : f64 into vector<2x8xf64>
      %214 = vector.extract %197[1, 0, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [1, 0] : f64 into vector<2x8xf64>
      %216 = vector.extract %197[1, 1, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [1, 1] : f64 into vector<2x8xf64>
      %218 = vector.extract %197[1, 2, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [1, 2] : f64 into vector<2x8xf64>
      %220 = vector.extract %197[1, 3, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 3] : f64 into vector<2x8xf64>
      %222 = vector.extract %197[1, 4, 0] : f64 from vector<2x8x1xf64>
      %223 = vector.insert %222, %221 [1, 4] : f64 into vector<2x8xf64>
      %224 = vector.extract %197[1, 5, 0] : f64 from vector<2x8x1xf64>
      %225 = vector.insert %224, %223 [1, 5] : f64 into vector<2x8xf64>
      %226 = vector.extract %197[1, 6, 0] : f64 from vector<2x8x1xf64>
      %227 = vector.insert %226, %225 [1, 6] : f64 into vector<2x8xf64>
      %228 = vector.extract %197[1, 7, 0] : f64 from vector<2x8x1xf64>
      %229 = vector.insert %228, %227 [1, 7] : f64 into vector<2x8xf64>
      %230 = arith.addf %arg13, %229 : vector<2x8xf64>
      scf.yield %161, %230 : vector<2x8xf64>, vector<2x8xf64>
    }
    %5 = vector.splat %arg10 : vector<2x8xf64>
    %6 = arith.mulf %5, %4#1 : vector<2x8xf64>
    vector.transfer_write %6, %alloca[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %7 = vector.transfer_read %subview[%c0, %c0], %cst {in_bounds = [true, true]} : memref<2x20xf64, strided<[20, 1], offset: ?>>, vector<2x8xf64>
    %8 = arith.mulf %4#1, %7 fastmath<contract> : vector<2x8xf64>
    %9 = vector.transfer_read %alloca_7[%c0], %cst {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %10 = vector.extract %8[0] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %8[1] : vector<8xf64> from vector<2x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.reduction <add>, %13, %cst : vector<8xf64> into f64
    %15 = arith.mulf %5, %4#0 : vector<2x8xf64>
    vector.transfer_write %15, %alloca[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, memref<2x20xf64>
    %16 = vector.transfer_read %subview[%c0, %c8], %cst {in_bounds = [true, true]} : memref<2x20xf64, strided<[20, 1], offset: ?>>, vector<2x8xf64>
    %17 = arith.mulf %4#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %alloca_7[%c8], %cst {in_bounds = [true]} : memref<20xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %14 : vector<8xf64> into f64
    %24 = vector.splat %arg6 : vector<4xf64>
    %25 = vector.splat %arg7 : vector<4xf64>
    %26 = vector.splat %arg8 : vector<4xf64>
    %27 = vector.splat %arg9 : vector<4xf64>
    %28 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_2) -> (vector<2x4xf64>) {
      %41 = vector.transfer_read %arg0[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %42 = vector.transfer_read %arg1[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %43 = vector.transfer_read %arg2[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %44 = vector.transfer_read %arg3[%arg11, %c16], %cst {in_bounds = [true]} : memref<20x20xf64>, vector<4xf64>
      %45 = arith.mulf %24, %41 fastmath<contract> : vector<4xf64>
      %46 = arith.mulf %25, %42 fastmath<contract> : vector<4xf64>
      %47 = arith.addf %45, %46 fastmath<contract> : vector<4xf64>
      %48 = arith.mulf %26, %43 fastmath<contract> : vector<4xf64>
      %49 = arith.mulf %27, %44 fastmath<contract> : vector<4xf64>
      %50 = arith.addf %48, %49 fastmath<contract> : vector<4xf64>
      %51 = arith.addf %47, %50 fastmath<contract> : vector<4xf64>
      %52 = vector.transfer_read %subview[%c0, %arg11], %cst {in_bounds = [true, true]} : memref<2x20xf64, strided<[20, 1], offset: ?>>, vector<2x1xf64>
      %53 = vector.extract %52[0] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %cst_5 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.extract %52[1] : vector<1xf64> from vector<2x1xf64>
      %56 = vector.insert_strided_slice %55, %54 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %57 = vector.insert_strided_slice %53, %56 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.insert_strided_slice %55, %57 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %59 = vector.insert_strided_slice %53, %58 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %60 = vector.insert_strided_slice %55, %59 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %61 = vector.insert_strided_slice %53, %60 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %62 = vector.insert_strided_slice %55, %61 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %63 = vector.shuffle %62, %62 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %64 = vector.extract_strided_slice %63 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %65 = vector.insert %64, %cst_6 [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %66 = vector.extract_strided_slice %63 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %67 = vector.insert %66, %65 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %68 = vector.extract_strided_slice %63 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %70 = vector.extract_strided_slice %63 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %72 = vector.extract_strided_slice %63 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %74 = vector.extract_strided_slice %63 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %76 = vector.extract_strided_slice %63 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %78 = vector.extract_strided_slice %63 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %80 = vector.extract %51[0] : f64 from vector<4xf64>
      %81 = vector.insert %80, %cst_6 [0, 0, 0] : f64 into vector<2x4x1xf64>
      %82 = vector.extract %51[1] : f64 from vector<4xf64>
      %83 = vector.insert %82, %81 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %84 = vector.extract %51[2] : f64 from vector<4xf64>
      %85 = vector.insert %84, %83 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %86 = vector.extract %51[3] : f64 from vector<4xf64>
      %87 = vector.insert %86, %85 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %88 = vector.insert %80, %87 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %89 = vector.insert %82, %88 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %90 = vector.insert %84, %89 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %91 = vector.insert %86, %90 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %92 = arith.mulf %79, %91 : vector<2x4x1xf64>
      %93 = vector.extract %92[0, 0, 0] : f64 from vector<2x4x1xf64>
      %94 = vector.insert %93, %cst_2 [0, 0] : f64 into vector<2x4xf64>
      %95 = vector.extract %92[0, 1, 0] : f64 from vector<2x4x1xf64>
      %96 = vector.insert %95, %94 [0, 1] : f64 into vector<2x4xf64>
      %97 = vector.extract %92[0, 2, 0] : f64 from vector<2x4x1xf64>
      %98 = vector.insert %97, %96 [0, 2] : f64 into vector<2x4xf64>
      %99 = vector.extract %92[0, 3, 0] : f64 from vector<2x4x1xf64>
      %100 = vector.insert %99, %98 [0, 3] : f64 into vector<2x4xf64>
      %101 = vector.extract %92[1, 0, 0] : f64 from vector<2x4x1xf64>
      %102 = vector.insert %101, %100 [1, 0] : f64 into vector<2x4xf64>
      %103 = vector.extract %92[1, 1, 0] : f64 from vector<2x4x1xf64>
      %104 = vector.insert %103, %102 [1, 1] : f64 into vector<2x4xf64>
      %105 = vector.extract %92[1, 2, 0] : f64 from vector<2x4x1xf64>
      %106 = vector.insert %105, %104 [1, 2] : f64 into vector<2x4xf64>
      %107 = vector.extract %92[1, 3, 0] : f64 from vector<2x4x1xf64>
      %108 = vector.insert %107, %106 [1, 3] : f64 into vector<2x4xf64>
      %109 = arith.addf %arg12, %108 : vector<2x4xf64>
      scf.yield %109 : vector<2x4xf64>
    }
    %29 = vector.splat %arg10 : vector<2x4xf64>
    %30 = arith.mulf %29, %28 : vector<2x4xf64>
    vector.transfer_write %30, %alloca[%c0, %c16] {in_bounds = [true, true]} : vector<2x4xf64>, memref<2x20xf64>
    %31 = vector.transfer_read %subview[%c0, %c16], %cst {in_bounds = [true, true]} : memref<2x20xf64, strided<[20, 1], offset: ?>>, vector<2x4xf64>
    %32 = arith.mulf %28, %31 fastmath<contract> : vector<2x4xf64>
    %33 = vector.transfer_read %alloca_7[%c16], %cst {in_bounds = [true]} : memref<20xf64>, vector<4xf64>
    %34 = vector.extract %32[0] : vector<4xf64> from vector<2x4xf64>
    %35 = arith.addf %34, %33 : vector<4xf64>
    %36 = vector.extract %32[1] : vector<4xf64> from vector<2x4xf64>
    %37 = arith.addf %36, %35 : vector<4xf64>
    %38 = vector.reduction <add>, %37, %23 : vector<4xf64> into f64
    %39 = vector.splat %38 : vector<f64>
    vector.transfer_write %39, %alloca_8[] : vector<f64>, memref<f64>
    %40 = memref.load %alloca_8[] : memref<f64>
    memref.copy %alloca, %subview : memref<2x20xf64> to memref<2x20xf64, strided<[20, 1], offset: ?>>
    return %40 : f64
  }
}

