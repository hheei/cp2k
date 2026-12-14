module {
  func.func @vdw_core_b2_full_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4x24xf64>, %arg5: tensor<4x24xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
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
    %0 = tensor.empty() : tensor<24xf64>
    %1 = vector.transfer_write %cst_2, %0[%c0] {in_bounds = [true]} : vector<24xf64>, tensor<24xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg6 : vector<8xf64>
    %4 = vector.splat %arg7 : vector<8xf64>
    %5 = vector.splat %arg8 : vector<8xf64>
    %6 = vector.splat %arg9 : vector<8xf64>
    %7:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %54 = vector.transfer_read %arg0[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %55 = vector.transfer_read %arg1[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %56 = vector.transfer_read %arg2[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %57 = vector.transfer_read %arg3[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %58 = arith.mulf %3, %54 fastmath<contract> : vector<8xf64>
      %59 = arith.mulf %4, %55 fastmath<contract> : vector<8xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<8xf64>
      %61 = arith.mulf %5, %56 fastmath<contract> : vector<8xf64>
      %62 = arith.mulf %6, %57 fastmath<contract> : vector<8xf64>
      %63 = arith.addf %61, %62 fastmath<contract> : vector<8xf64>
      %64 = arith.addf %60, %63 fastmath<contract> : vector<8xf64>
      %65 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x1xf64>
      %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
      %104 = vector.insert %103, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
      %168 = vector.insert %167, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %209 = vector.insert %208, %cst_1 [0, 0] : f64 into vector<4x8xf64>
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
      %273 = vector.transfer_read %arg0[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %274 = vector.transfer_read %arg1[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %275 = vector.transfer_read %arg2[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %276 = vector.transfer_read %arg3[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %277 = arith.mulf %3, %273 fastmath<contract> : vector<8xf64>
      %278 = arith.mulf %4, %274 fastmath<contract> : vector<8xf64>
      %279 = arith.addf %277, %278 fastmath<contract> : vector<8xf64>
      %280 = arith.mulf %5, %275 fastmath<contract> : vector<8xf64>
      %281 = arith.mulf %6, %276 fastmath<contract> : vector<8xf64>
      %282 = arith.addf %280, %281 fastmath<contract> : vector<8xf64>
      %283 = arith.addf %279, %282 fastmath<contract> : vector<8xf64>
      %284 = vector.extract %283[0] : f64 from vector<8xf64>
      %285 = vector.insert %284, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %326 = vector.insert %325, %cst_1 [0, 0] : f64 into vector<4x8xf64>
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
    %8 = vector.splat %arg10 : vector<4x8xf64>
    %9 = arith.mulf %8, %7#1 : vector<4x8xf64>
    %10 = vector.transfer_write %9, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x24xf64>
    %11 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %12 = arith.mulf %7#1, %11 fastmath<contract> : vector<4x8xf64>
    %13 = vector.transfer_read %1[%c0], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %14 = vector.extract %12[0] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %12[1] : vector<8xf64> from vector<4x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.extract %12[2] : vector<8xf64> from vector<4x8xf64>
    %19 = arith.addf %18, %17 : vector<8xf64>
    %20 = vector.extract %12[3] : vector<8xf64> from vector<4x8xf64>
    %21 = arith.addf %20, %19 : vector<8xf64>
    %22 = vector.reduction <add>, %21, %cst_3 : vector<8xf64> into f64
    %23 = arith.mulf %8, %7#0 : vector<4x8xf64>
    %24 = vector.transfer_write %23, %10[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x24xf64>
    %25 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %26 = arith.mulf %7#0, %25 fastmath<contract> : vector<4x8xf64>
    %27 = vector.transfer_read %1[%c8], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %28 = vector.extract %26[0] : vector<8xf64> from vector<4x8xf64>
    %29 = arith.addf %28, %27 : vector<8xf64>
    %30 = vector.extract %26[1] : vector<8xf64> from vector<4x8xf64>
    %31 = arith.addf %30, %29 : vector<8xf64>
    %32 = vector.extract %26[2] : vector<8xf64> from vector<4x8xf64>
    %33 = arith.addf %32, %31 : vector<8xf64>
    %34 = vector.extract %26[3] : vector<8xf64> from vector<4x8xf64>
    %35 = arith.addf %34, %33 : vector<8xf64>
    %36 = vector.reduction <add>, %35, %22 : vector<8xf64> into f64
    %37 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<4x8xf64>) {
      %54 = vector.transfer_read %arg0[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %55 = vector.transfer_read %arg1[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %56 = vector.transfer_read %arg2[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %57 = vector.transfer_read %arg3[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %58 = arith.mulf %3, %54 fastmath<contract> : vector<8xf64>
      %59 = arith.mulf %4, %55 fastmath<contract> : vector<8xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<8xf64>
      %61 = arith.mulf %5, %56 fastmath<contract> : vector<8xf64>
      %62 = arith.mulf %6, %57 fastmath<contract> : vector<8xf64>
      %63 = arith.addf %61, %62 fastmath<contract> : vector<8xf64>
      %64 = arith.addf %60, %63 fastmath<contract> : vector<8xf64>
      %65 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x1xf64>
      %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
      %104 = vector.insert %103, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
      %168 = vector.insert %167, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %209 = vector.insert %208, %cst_1 [0, 0] : f64 into vector<4x8xf64>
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
      scf.yield %272 : vector<4x8xf64>
    }
    %38 = arith.mulf %8, %37 : vector<4x8xf64>
    %39 = vector.transfer_write %38, %24[%c0, %c16] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x24xf64>
    %40 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %41 = arith.mulf %37, %40 fastmath<contract> : vector<4x8xf64>
    %42 = vector.transfer_read %1[%c16], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %43 = vector.extract %41[0] : vector<8xf64> from vector<4x8xf64>
    %44 = arith.addf %43, %42 : vector<8xf64>
    %45 = vector.extract %41[1] : vector<8xf64> from vector<4x8xf64>
    %46 = arith.addf %45, %44 : vector<8xf64>
    %47 = vector.extract %41[2] : vector<8xf64> from vector<4x8xf64>
    %48 = arith.addf %47, %46 : vector<8xf64>
    %49 = vector.extract %41[3] : vector<8xf64> from vector<4x8xf64>
    %50 = arith.addf %49, %48 : vector<8xf64>
    %51 = vector.reduction <add>, %50, %36 : vector<8xf64> into f64
    %52 = vector.splat %51 : vector<f64>
    %53 = vector.transfer_write %52, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %53[] : tensor<f64>
    return %39, %extracted : tensor<4x24xf64>, f64
  }
  func.func @vdw_core_b2_eo_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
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
    %0 = tensor.empty() : tensor<24xf64>
    %1 = vector.transfer_write %cst_2, %0[%c0] {in_bounds = [true]} : vector<24xf64>, tensor<24xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg5 : vector<8xf64>
    %4 = vector.splat %arg6 : vector<8xf64>
    %5 = vector.splat %arg7 : vector<8xf64>
    %6 = vector.splat %arg8 : vector<8xf64>
    %7:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1, %arg11 = %cst_1) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %47 = vector.transfer_read %arg0[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %48 = vector.transfer_read %arg1[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg2[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg3[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %51 = arith.mulf %3, %47 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %4, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<8xf64>
      %54 = arith.mulf %5, %49 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %6, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %53, %56 fastmath<contract> : vector<8xf64>
      %58 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x1xf64>
      %59 = vector.extract %58[0] : vector<1xf64> from vector<4x1xf64>
      %60 = vector.insert_strided_slice %59, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %61 = vector.extract %58[1] : vector<1xf64> from vector<4x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %63 = vector.extract %58[2] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %62 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.extract %58[3] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %64 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %59, %66 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %61, %67 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %63, %68 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %65, %69 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %59, %70 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %61, %71 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %63, %72 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %65, %73 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %59, %74 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %61, %75 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %63, %76 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %65, %77 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %59, %78 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %61, %79 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %63, %80 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %65, %81 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %59, %82 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %61, %83 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %63, %84 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %65, %85 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %59, %86 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %61, %87 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %63, %88 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %65, %89 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %59, %90 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %61, %91 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %63, %92 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %65, %93 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.shuffle %94, %94 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %96 = vector.extract_strided_slice %95 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %97 = vector.insert %96, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %98 = vector.extract_strided_slice %95 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %100 = vector.extract_strided_slice %95 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %102 = vector.extract_strided_slice %95 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %104 = vector.extract_strided_slice %95 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %106 = vector.extract_strided_slice %95 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %108 = vector.extract_strided_slice %95 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %110 = vector.extract_strided_slice %95 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %112 = vector.extract_strided_slice %95 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %114 = vector.extract_strided_slice %95 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %116 = vector.extract_strided_slice %95 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %118 = vector.extract_strided_slice %95 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %119 = vector.insert %118, %117 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %120 = vector.extract_strided_slice %95 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %121 = vector.insert %120, %119 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %122 = vector.extract_strided_slice %95 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %123 = vector.insert %122, %121 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %124 = vector.extract_strided_slice %95 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %125 = vector.insert %124, %123 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %126 = vector.extract_strided_slice %95 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %127 = vector.insert %126, %125 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %128 = vector.extract_strided_slice %95 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %129 = vector.insert %128, %127 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %130 = vector.extract_strided_slice %95 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %131 = vector.insert %130, %129 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %132 = vector.extract_strided_slice %95 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %133 = vector.insert %132, %131 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %134 = vector.extract_strided_slice %95 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %135 = vector.insert %134, %133 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %136 = vector.extract_strided_slice %95 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %137 = vector.insert %136, %135 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %138 = vector.extract_strided_slice %95 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %139 = vector.insert %138, %137 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %140 = vector.extract_strided_slice %95 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %141 = vector.insert %140, %139 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %142 = vector.extract_strided_slice %95 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %143 = vector.insert %142, %141 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %144 = vector.extract_strided_slice %95 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %145 = vector.insert %144, %143 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %146 = vector.extract_strided_slice %95 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %147 = vector.insert %146, %145 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %148 = vector.extract_strided_slice %95 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %149 = vector.insert %148, %147 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %150 = vector.extract_strided_slice %95 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %151 = vector.insert %150, %149 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %152 = vector.extract_strided_slice %95 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %153 = vector.insert %152, %151 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %154 = vector.extract_strided_slice %95 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %155 = vector.insert %154, %153 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %156 = vector.extract_strided_slice %95 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %157 = vector.insert %156, %155 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %158 = vector.extract_strided_slice %95 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %159 = vector.insert %158, %157 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %160 = vector.extract %57[0] : f64 from vector<8xf64>
      %161 = vector.insert %160, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %162 = vector.extract %57[1] : f64 from vector<8xf64>
      %163 = vector.insert %162, %161 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %164 = vector.extract %57[2] : f64 from vector<8xf64>
      %165 = vector.insert %164, %163 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %166 = vector.extract %57[3] : f64 from vector<8xf64>
      %167 = vector.insert %166, %165 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %168 = vector.extract %57[4] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %170 = vector.extract %57[5] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %172 = vector.extract %57[6] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.extract %57[7] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %160, %175 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %162, %176 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %164, %177 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %166, %178 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %168, %179 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %170, %180 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %172, %181 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %174, %182 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %160, %183 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %162, %184 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %164, %185 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %166, %186 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %168, %187 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %170, %188 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %172, %189 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %174, %190 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %160, %191 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %162, %192 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %164, %193 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %166, %194 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %168, %195 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %170, %196 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %172, %197 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %174, %198 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %200 = arith.mulf %159, %199 : vector<4x8x1xf64>
      %201 = vector.extract %200[0, 0, 0] : f64 from vector<4x8x1xf64>
      %202 = vector.insert %201, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %203 = vector.extract %200[0, 1, 0] : f64 from vector<4x8x1xf64>
      %204 = vector.insert %203, %202 [0, 1] : f64 into vector<4x8xf64>
      %205 = vector.extract %200[0, 2, 0] : f64 from vector<4x8x1xf64>
      %206 = vector.insert %205, %204 [0, 2] : f64 into vector<4x8xf64>
      %207 = vector.extract %200[0, 3, 0] : f64 from vector<4x8x1xf64>
      %208 = vector.insert %207, %206 [0, 3] : f64 into vector<4x8xf64>
      %209 = vector.extract %200[0, 4, 0] : f64 from vector<4x8x1xf64>
      %210 = vector.insert %209, %208 [0, 4] : f64 into vector<4x8xf64>
      %211 = vector.extract %200[0, 5, 0] : f64 from vector<4x8x1xf64>
      %212 = vector.insert %211, %210 [0, 5] : f64 into vector<4x8xf64>
      %213 = vector.extract %200[0, 6, 0] : f64 from vector<4x8x1xf64>
      %214 = vector.insert %213, %212 [0, 6] : f64 into vector<4x8xf64>
      %215 = vector.extract %200[0, 7, 0] : f64 from vector<4x8x1xf64>
      %216 = vector.insert %215, %214 [0, 7] : f64 into vector<4x8xf64>
      %217 = vector.extract %200[1, 0, 0] : f64 from vector<4x8x1xf64>
      %218 = vector.insert %217, %216 [1, 0] : f64 into vector<4x8xf64>
      %219 = vector.extract %200[1, 1, 0] : f64 from vector<4x8x1xf64>
      %220 = vector.insert %219, %218 [1, 1] : f64 into vector<4x8xf64>
      %221 = vector.extract %200[1, 2, 0] : f64 from vector<4x8x1xf64>
      %222 = vector.insert %221, %220 [1, 2] : f64 into vector<4x8xf64>
      %223 = vector.extract %200[1, 3, 0] : f64 from vector<4x8x1xf64>
      %224 = vector.insert %223, %222 [1, 3] : f64 into vector<4x8xf64>
      %225 = vector.extract %200[1, 4, 0] : f64 from vector<4x8x1xf64>
      %226 = vector.insert %225, %224 [1, 4] : f64 into vector<4x8xf64>
      %227 = vector.extract %200[1, 5, 0] : f64 from vector<4x8x1xf64>
      %228 = vector.insert %227, %226 [1, 5] : f64 into vector<4x8xf64>
      %229 = vector.extract %200[1, 6, 0] : f64 from vector<4x8x1xf64>
      %230 = vector.insert %229, %228 [1, 6] : f64 into vector<4x8xf64>
      %231 = vector.extract %200[1, 7, 0] : f64 from vector<4x8x1xf64>
      %232 = vector.insert %231, %230 [1, 7] : f64 into vector<4x8xf64>
      %233 = vector.extract %200[2, 0, 0] : f64 from vector<4x8x1xf64>
      %234 = vector.insert %233, %232 [2, 0] : f64 into vector<4x8xf64>
      %235 = vector.extract %200[2, 1, 0] : f64 from vector<4x8x1xf64>
      %236 = vector.insert %235, %234 [2, 1] : f64 into vector<4x8xf64>
      %237 = vector.extract %200[2, 2, 0] : f64 from vector<4x8x1xf64>
      %238 = vector.insert %237, %236 [2, 2] : f64 into vector<4x8xf64>
      %239 = vector.extract %200[2, 3, 0] : f64 from vector<4x8x1xf64>
      %240 = vector.insert %239, %238 [2, 3] : f64 into vector<4x8xf64>
      %241 = vector.extract %200[2, 4, 0] : f64 from vector<4x8x1xf64>
      %242 = vector.insert %241, %240 [2, 4] : f64 into vector<4x8xf64>
      %243 = vector.extract %200[2, 5, 0] : f64 from vector<4x8x1xf64>
      %244 = vector.insert %243, %242 [2, 5] : f64 into vector<4x8xf64>
      %245 = vector.extract %200[2, 6, 0] : f64 from vector<4x8x1xf64>
      %246 = vector.insert %245, %244 [2, 6] : f64 into vector<4x8xf64>
      %247 = vector.extract %200[2, 7, 0] : f64 from vector<4x8x1xf64>
      %248 = vector.insert %247, %246 [2, 7] : f64 into vector<4x8xf64>
      %249 = vector.extract %200[3, 0, 0] : f64 from vector<4x8x1xf64>
      %250 = vector.insert %249, %248 [3, 0] : f64 into vector<4x8xf64>
      %251 = vector.extract %200[3, 1, 0] : f64 from vector<4x8x1xf64>
      %252 = vector.insert %251, %250 [3, 1] : f64 into vector<4x8xf64>
      %253 = vector.extract %200[3, 2, 0] : f64 from vector<4x8x1xf64>
      %254 = vector.insert %253, %252 [3, 2] : f64 into vector<4x8xf64>
      %255 = vector.extract %200[3, 3, 0] : f64 from vector<4x8x1xf64>
      %256 = vector.insert %255, %254 [3, 3] : f64 into vector<4x8xf64>
      %257 = vector.extract %200[3, 4, 0] : f64 from vector<4x8x1xf64>
      %258 = vector.insert %257, %256 [3, 4] : f64 into vector<4x8xf64>
      %259 = vector.extract %200[3, 5, 0] : f64 from vector<4x8x1xf64>
      %260 = vector.insert %259, %258 [3, 5] : f64 into vector<4x8xf64>
      %261 = vector.extract %200[3, 6, 0] : f64 from vector<4x8x1xf64>
      %262 = vector.insert %261, %260 [3, 6] : f64 into vector<4x8xf64>
      %263 = vector.extract %200[3, 7, 0] : f64 from vector<4x8x1xf64>
      %264 = vector.insert %263, %262 [3, 7] : f64 into vector<4x8xf64>
      %265 = arith.addf %arg10, %264 : vector<4x8xf64>
      %266 = vector.transfer_read %arg0[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %267 = vector.transfer_read %arg1[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %268 = vector.transfer_read %arg2[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %269 = vector.transfer_read %arg3[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %270 = arith.mulf %3, %266 fastmath<contract> : vector<8xf64>
      %271 = arith.mulf %4, %267 fastmath<contract> : vector<8xf64>
      %272 = arith.addf %270, %271 fastmath<contract> : vector<8xf64>
      %273 = arith.mulf %5, %268 fastmath<contract> : vector<8xf64>
      %274 = arith.mulf %6, %269 fastmath<contract> : vector<8xf64>
      %275 = arith.addf %273, %274 fastmath<contract> : vector<8xf64>
      %276 = arith.addf %272, %275 fastmath<contract> : vector<8xf64>
      %277 = vector.extract %276[0] : f64 from vector<8xf64>
      %278 = vector.insert %277, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %279 = vector.extract %276[1] : f64 from vector<8xf64>
      %280 = vector.insert %279, %278 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %281 = vector.extract %276[2] : f64 from vector<8xf64>
      %282 = vector.insert %281, %280 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %283 = vector.extract %276[3] : f64 from vector<8xf64>
      %284 = vector.insert %283, %282 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %285 = vector.extract %276[4] : f64 from vector<8xf64>
      %286 = vector.insert %285, %284 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %287 = vector.extract %276[5] : f64 from vector<8xf64>
      %288 = vector.insert %287, %286 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %289 = vector.extract %276[6] : f64 from vector<8xf64>
      %290 = vector.insert %289, %288 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %291 = vector.extract %276[7] : f64 from vector<8xf64>
      %292 = vector.insert %291, %290 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.insert %277, %292 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %279, %293 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %281, %294 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %283, %295 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %285, %296 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %287, %297 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %289, %298 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %291, %299 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %277, %300 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %279, %301 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %281, %302 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %283, %303 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %285, %304 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %287, %305 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %289, %306 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %291, %307 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %277, %308 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %279, %309 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %281, %310 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %283, %311 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %285, %312 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %287, %313 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %289, %314 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %291, %315 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %317 = arith.mulf %159, %316 : vector<4x8x1xf64>
      %318 = vector.extract %317[0, 0, 0] : f64 from vector<4x8x1xf64>
      %319 = vector.insert %318, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %320 = vector.extract %317[0, 1, 0] : f64 from vector<4x8x1xf64>
      %321 = vector.insert %320, %319 [0, 1] : f64 into vector<4x8xf64>
      %322 = vector.extract %317[0, 2, 0] : f64 from vector<4x8x1xf64>
      %323 = vector.insert %322, %321 [0, 2] : f64 into vector<4x8xf64>
      %324 = vector.extract %317[0, 3, 0] : f64 from vector<4x8x1xf64>
      %325 = vector.insert %324, %323 [0, 3] : f64 into vector<4x8xf64>
      %326 = vector.extract %317[0, 4, 0] : f64 from vector<4x8x1xf64>
      %327 = vector.insert %326, %325 [0, 4] : f64 into vector<4x8xf64>
      %328 = vector.extract %317[0, 5, 0] : f64 from vector<4x8x1xf64>
      %329 = vector.insert %328, %327 [0, 5] : f64 into vector<4x8xf64>
      %330 = vector.extract %317[0, 6, 0] : f64 from vector<4x8x1xf64>
      %331 = vector.insert %330, %329 [0, 6] : f64 into vector<4x8xf64>
      %332 = vector.extract %317[0, 7, 0] : f64 from vector<4x8x1xf64>
      %333 = vector.insert %332, %331 [0, 7] : f64 into vector<4x8xf64>
      %334 = vector.extract %317[1, 0, 0] : f64 from vector<4x8x1xf64>
      %335 = vector.insert %334, %333 [1, 0] : f64 into vector<4x8xf64>
      %336 = vector.extract %317[1, 1, 0] : f64 from vector<4x8x1xf64>
      %337 = vector.insert %336, %335 [1, 1] : f64 into vector<4x8xf64>
      %338 = vector.extract %317[1, 2, 0] : f64 from vector<4x8x1xf64>
      %339 = vector.insert %338, %337 [1, 2] : f64 into vector<4x8xf64>
      %340 = vector.extract %317[1, 3, 0] : f64 from vector<4x8x1xf64>
      %341 = vector.insert %340, %339 [1, 3] : f64 into vector<4x8xf64>
      %342 = vector.extract %317[1, 4, 0] : f64 from vector<4x8x1xf64>
      %343 = vector.insert %342, %341 [1, 4] : f64 into vector<4x8xf64>
      %344 = vector.extract %317[1, 5, 0] : f64 from vector<4x8x1xf64>
      %345 = vector.insert %344, %343 [1, 5] : f64 into vector<4x8xf64>
      %346 = vector.extract %317[1, 6, 0] : f64 from vector<4x8x1xf64>
      %347 = vector.insert %346, %345 [1, 6] : f64 into vector<4x8xf64>
      %348 = vector.extract %317[1, 7, 0] : f64 from vector<4x8x1xf64>
      %349 = vector.insert %348, %347 [1, 7] : f64 into vector<4x8xf64>
      %350 = vector.extract %317[2, 0, 0] : f64 from vector<4x8x1xf64>
      %351 = vector.insert %350, %349 [2, 0] : f64 into vector<4x8xf64>
      %352 = vector.extract %317[2, 1, 0] : f64 from vector<4x8x1xf64>
      %353 = vector.insert %352, %351 [2, 1] : f64 into vector<4x8xf64>
      %354 = vector.extract %317[2, 2, 0] : f64 from vector<4x8x1xf64>
      %355 = vector.insert %354, %353 [2, 2] : f64 into vector<4x8xf64>
      %356 = vector.extract %317[2, 3, 0] : f64 from vector<4x8x1xf64>
      %357 = vector.insert %356, %355 [2, 3] : f64 into vector<4x8xf64>
      %358 = vector.extract %317[2, 4, 0] : f64 from vector<4x8x1xf64>
      %359 = vector.insert %358, %357 [2, 4] : f64 into vector<4x8xf64>
      %360 = vector.extract %317[2, 5, 0] : f64 from vector<4x8x1xf64>
      %361 = vector.insert %360, %359 [2, 5] : f64 into vector<4x8xf64>
      %362 = vector.extract %317[2, 6, 0] : f64 from vector<4x8x1xf64>
      %363 = vector.insert %362, %361 [2, 6] : f64 into vector<4x8xf64>
      %364 = vector.extract %317[2, 7, 0] : f64 from vector<4x8x1xf64>
      %365 = vector.insert %364, %363 [2, 7] : f64 into vector<4x8xf64>
      %366 = vector.extract %317[3, 0, 0] : f64 from vector<4x8x1xf64>
      %367 = vector.insert %366, %365 [3, 0] : f64 into vector<4x8xf64>
      %368 = vector.extract %317[3, 1, 0] : f64 from vector<4x8x1xf64>
      %369 = vector.insert %368, %367 [3, 1] : f64 into vector<4x8xf64>
      %370 = vector.extract %317[3, 2, 0] : f64 from vector<4x8x1xf64>
      %371 = vector.insert %370, %369 [3, 2] : f64 into vector<4x8xf64>
      %372 = vector.extract %317[3, 3, 0] : f64 from vector<4x8x1xf64>
      %373 = vector.insert %372, %371 [3, 3] : f64 into vector<4x8xf64>
      %374 = vector.extract %317[3, 4, 0] : f64 from vector<4x8x1xf64>
      %375 = vector.insert %374, %373 [3, 4] : f64 into vector<4x8xf64>
      %376 = vector.extract %317[3, 5, 0] : f64 from vector<4x8x1xf64>
      %377 = vector.insert %376, %375 [3, 5] : f64 into vector<4x8xf64>
      %378 = vector.extract %317[3, 6, 0] : f64 from vector<4x8x1xf64>
      %379 = vector.insert %378, %377 [3, 6] : f64 into vector<4x8xf64>
      %380 = vector.extract %317[3, 7, 0] : f64 from vector<4x8x1xf64>
      %381 = vector.insert %380, %379 [3, 7] : f64 into vector<4x8xf64>
      %382 = arith.addf %arg11, %381 : vector<4x8xf64>
      scf.yield %265, %382 : vector<4x8xf64>, vector<4x8xf64>
    }
    %8 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %9 = arith.mulf %7#1, %8 fastmath<contract> : vector<4x8xf64>
    %10 = vector.transfer_read %1[%c0], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %11 = vector.extract %9[0] : vector<8xf64> from vector<4x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %9[1] : vector<8xf64> from vector<4x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.extract %9[2] : vector<8xf64> from vector<4x8xf64>
    %16 = arith.addf %15, %14 : vector<8xf64>
    %17 = vector.extract %9[3] : vector<8xf64> from vector<4x8xf64>
    %18 = arith.addf %17, %16 : vector<8xf64>
    %19 = vector.reduction <add>, %18, %cst_3 : vector<8xf64> into f64
    %20 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %21 = arith.mulf %7#0, %20 fastmath<contract> : vector<4x8xf64>
    %22 = vector.transfer_read %1[%c8], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %23 = vector.extract %21[0] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %21[1] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %21[2] : vector<8xf64> from vector<4x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.extract %21[3] : vector<8xf64> from vector<4x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.reduction <add>, %30, %19 : vector<8xf64> into f64
    %32 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1) -> (vector<4x8xf64>) {
      %47 = vector.transfer_read %arg0[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %48 = vector.transfer_read %arg1[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg2[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg3[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %51 = arith.mulf %3, %47 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %4, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<8xf64>
      %54 = arith.mulf %5, %49 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %6, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %53, %56 fastmath<contract> : vector<8xf64>
      %58 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x1xf64>
      %59 = vector.extract %58[0] : vector<1xf64> from vector<4x1xf64>
      %60 = vector.insert_strided_slice %59, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %61 = vector.extract %58[1] : vector<1xf64> from vector<4x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %63 = vector.extract %58[2] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %62 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.extract %58[3] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %64 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %59, %66 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %61, %67 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %63, %68 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %65, %69 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %59, %70 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %61, %71 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %63, %72 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %65, %73 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %59, %74 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %61, %75 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %63, %76 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %65, %77 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %59, %78 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %61, %79 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %63, %80 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %65, %81 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %59, %82 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %61, %83 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %63, %84 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %65, %85 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %59, %86 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %61, %87 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %63, %88 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %65, %89 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %59, %90 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %61, %91 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %63, %92 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %65, %93 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.shuffle %94, %94 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %96 = vector.extract_strided_slice %95 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %97 = vector.insert %96, %cst [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %98 = vector.extract_strided_slice %95 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %100 = vector.extract_strided_slice %95 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %102 = vector.extract_strided_slice %95 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %104 = vector.extract_strided_slice %95 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %106 = vector.extract_strided_slice %95 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %108 = vector.extract_strided_slice %95 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %110 = vector.extract_strided_slice %95 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %112 = vector.extract_strided_slice %95 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %114 = vector.extract_strided_slice %95 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %116 = vector.extract_strided_slice %95 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %118 = vector.extract_strided_slice %95 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %119 = vector.insert %118, %117 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %120 = vector.extract_strided_slice %95 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %121 = vector.insert %120, %119 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %122 = vector.extract_strided_slice %95 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %123 = vector.insert %122, %121 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %124 = vector.extract_strided_slice %95 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %125 = vector.insert %124, %123 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %126 = vector.extract_strided_slice %95 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %127 = vector.insert %126, %125 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %128 = vector.extract_strided_slice %95 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %129 = vector.insert %128, %127 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %130 = vector.extract_strided_slice %95 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %131 = vector.insert %130, %129 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %132 = vector.extract_strided_slice %95 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %133 = vector.insert %132, %131 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %134 = vector.extract_strided_slice %95 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %135 = vector.insert %134, %133 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %136 = vector.extract_strided_slice %95 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %137 = vector.insert %136, %135 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %138 = vector.extract_strided_slice %95 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %139 = vector.insert %138, %137 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %140 = vector.extract_strided_slice %95 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %141 = vector.insert %140, %139 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %142 = vector.extract_strided_slice %95 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %143 = vector.insert %142, %141 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %144 = vector.extract_strided_slice %95 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %145 = vector.insert %144, %143 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %146 = vector.extract_strided_slice %95 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %147 = vector.insert %146, %145 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %148 = vector.extract_strided_slice %95 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %149 = vector.insert %148, %147 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %150 = vector.extract_strided_slice %95 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %151 = vector.insert %150, %149 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %152 = vector.extract_strided_slice %95 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %153 = vector.insert %152, %151 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %154 = vector.extract_strided_slice %95 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %155 = vector.insert %154, %153 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %156 = vector.extract_strided_slice %95 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %157 = vector.insert %156, %155 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %158 = vector.extract_strided_slice %95 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %159 = vector.insert %158, %157 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %160 = vector.extract %57[0] : f64 from vector<8xf64>
      %161 = vector.insert %160, %cst [0, 0, 0] : f64 into vector<4x8x1xf64>
      %162 = vector.extract %57[1] : f64 from vector<8xf64>
      %163 = vector.insert %162, %161 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %164 = vector.extract %57[2] : f64 from vector<8xf64>
      %165 = vector.insert %164, %163 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %166 = vector.extract %57[3] : f64 from vector<8xf64>
      %167 = vector.insert %166, %165 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %168 = vector.extract %57[4] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %170 = vector.extract %57[5] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %172 = vector.extract %57[6] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.extract %57[7] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %160, %175 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %162, %176 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %164, %177 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %166, %178 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %168, %179 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %170, %180 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %172, %181 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %174, %182 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %160, %183 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %162, %184 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %164, %185 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %166, %186 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %168, %187 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %170, %188 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %172, %189 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %174, %190 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %160, %191 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %162, %192 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %164, %193 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %166, %194 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %168, %195 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %170, %196 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %172, %197 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %174, %198 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %200 = arith.mulf %159, %199 : vector<4x8x1xf64>
      %201 = vector.extract %200[0, 0, 0] : f64 from vector<4x8x1xf64>
      %202 = vector.insert %201, %cst_1 [0, 0] : f64 into vector<4x8xf64>
      %203 = vector.extract %200[0, 1, 0] : f64 from vector<4x8x1xf64>
      %204 = vector.insert %203, %202 [0, 1] : f64 into vector<4x8xf64>
      %205 = vector.extract %200[0, 2, 0] : f64 from vector<4x8x1xf64>
      %206 = vector.insert %205, %204 [0, 2] : f64 into vector<4x8xf64>
      %207 = vector.extract %200[0, 3, 0] : f64 from vector<4x8x1xf64>
      %208 = vector.insert %207, %206 [0, 3] : f64 into vector<4x8xf64>
      %209 = vector.extract %200[0, 4, 0] : f64 from vector<4x8x1xf64>
      %210 = vector.insert %209, %208 [0, 4] : f64 into vector<4x8xf64>
      %211 = vector.extract %200[0, 5, 0] : f64 from vector<4x8x1xf64>
      %212 = vector.insert %211, %210 [0, 5] : f64 into vector<4x8xf64>
      %213 = vector.extract %200[0, 6, 0] : f64 from vector<4x8x1xf64>
      %214 = vector.insert %213, %212 [0, 6] : f64 into vector<4x8xf64>
      %215 = vector.extract %200[0, 7, 0] : f64 from vector<4x8x1xf64>
      %216 = vector.insert %215, %214 [0, 7] : f64 into vector<4x8xf64>
      %217 = vector.extract %200[1, 0, 0] : f64 from vector<4x8x1xf64>
      %218 = vector.insert %217, %216 [1, 0] : f64 into vector<4x8xf64>
      %219 = vector.extract %200[1, 1, 0] : f64 from vector<4x8x1xf64>
      %220 = vector.insert %219, %218 [1, 1] : f64 into vector<4x8xf64>
      %221 = vector.extract %200[1, 2, 0] : f64 from vector<4x8x1xf64>
      %222 = vector.insert %221, %220 [1, 2] : f64 into vector<4x8xf64>
      %223 = vector.extract %200[1, 3, 0] : f64 from vector<4x8x1xf64>
      %224 = vector.insert %223, %222 [1, 3] : f64 into vector<4x8xf64>
      %225 = vector.extract %200[1, 4, 0] : f64 from vector<4x8x1xf64>
      %226 = vector.insert %225, %224 [1, 4] : f64 into vector<4x8xf64>
      %227 = vector.extract %200[1, 5, 0] : f64 from vector<4x8x1xf64>
      %228 = vector.insert %227, %226 [1, 5] : f64 into vector<4x8xf64>
      %229 = vector.extract %200[1, 6, 0] : f64 from vector<4x8x1xf64>
      %230 = vector.insert %229, %228 [1, 6] : f64 into vector<4x8xf64>
      %231 = vector.extract %200[1, 7, 0] : f64 from vector<4x8x1xf64>
      %232 = vector.insert %231, %230 [1, 7] : f64 into vector<4x8xf64>
      %233 = vector.extract %200[2, 0, 0] : f64 from vector<4x8x1xf64>
      %234 = vector.insert %233, %232 [2, 0] : f64 into vector<4x8xf64>
      %235 = vector.extract %200[2, 1, 0] : f64 from vector<4x8x1xf64>
      %236 = vector.insert %235, %234 [2, 1] : f64 into vector<4x8xf64>
      %237 = vector.extract %200[2, 2, 0] : f64 from vector<4x8x1xf64>
      %238 = vector.insert %237, %236 [2, 2] : f64 into vector<4x8xf64>
      %239 = vector.extract %200[2, 3, 0] : f64 from vector<4x8x1xf64>
      %240 = vector.insert %239, %238 [2, 3] : f64 into vector<4x8xf64>
      %241 = vector.extract %200[2, 4, 0] : f64 from vector<4x8x1xf64>
      %242 = vector.insert %241, %240 [2, 4] : f64 into vector<4x8xf64>
      %243 = vector.extract %200[2, 5, 0] : f64 from vector<4x8x1xf64>
      %244 = vector.insert %243, %242 [2, 5] : f64 into vector<4x8xf64>
      %245 = vector.extract %200[2, 6, 0] : f64 from vector<4x8x1xf64>
      %246 = vector.insert %245, %244 [2, 6] : f64 into vector<4x8xf64>
      %247 = vector.extract %200[2, 7, 0] : f64 from vector<4x8x1xf64>
      %248 = vector.insert %247, %246 [2, 7] : f64 into vector<4x8xf64>
      %249 = vector.extract %200[3, 0, 0] : f64 from vector<4x8x1xf64>
      %250 = vector.insert %249, %248 [3, 0] : f64 into vector<4x8xf64>
      %251 = vector.extract %200[3, 1, 0] : f64 from vector<4x8x1xf64>
      %252 = vector.insert %251, %250 [3, 1] : f64 into vector<4x8xf64>
      %253 = vector.extract %200[3, 2, 0] : f64 from vector<4x8x1xf64>
      %254 = vector.insert %253, %252 [3, 2] : f64 into vector<4x8xf64>
      %255 = vector.extract %200[3, 3, 0] : f64 from vector<4x8x1xf64>
      %256 = vector.insert %255, %254 [3, 3] : f64 into vector<4x8xf64>
      %257 = vector.extract %200[3, 4, 0] : f64 from vector<4x8x1xf64>
      %258 = vector.insert %257, %256 [3, 4] : f64 into vector<4x8xf64>
      %259 = vector.extract %200[3, 5, 0] : f64 from vector<4x8x1xf64>
      %260 = vector.insert %259, %258 [3, 5] : f64 into vector<4x8xf64>
      %261 = vector.extract %200[3, 6, 0] : f64 from vector<4x8x1xf64>
      %262 = vector.insert %261, %260 [3, 6] : f64 into vector<4x8xf64>
      %263 = vector.extract %200[3, 7, 0] : f64 from vector<4x8x1xf64>
      %264 = vector.insert %263, %262 [3, 7] : f64 into vector<4x8xf64>
      %265 = arith.addf %arg10, %264 : vector<4x8xf64>
      scf.yield %265 : vector<4x8xf64>
    }
    %33 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : tensor<4x24xf64>, vector<4x8xf64>
    %34 = arith.mulf %32, %33 fastmath<contract> : vector<4x8xf64>
    %35 = vector.transfer_read %1[%c16], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %36 = vector.extract %34[0] : vector<8xf64> from vector<4x8xf64>
    %37 = arith.addf %36, %35 : vector<8xf64>
    %38 = vector.extract %34[1] : vector<8xf64> from vector<4x8xf64>
    %39 = arith.addf %38, %37 : vector<8xf64>
    %40 = vector.extract %34[2] : vector<8xf64> from vector<4x8xf64>
    %41 = arith.addf %40, %39 : vector<8xf64>
    %42 = vector.extract %34[3] : vector<8xf64> from vector<4x8xf64>
    %43 = arith.addf %42, %41 : vector<8xf64>
    %44 = vector.reduction <add>, %43, %31 : vector<8xf64> into f64
    %45 = vector.splat %44 : vector<f64>
    %46 = vector.transfer_write %45, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %46[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_core_b1_full_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<2x24xf64>, %arg5: tensor<2x24xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x24xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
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
    %0 = tensor.empty() : tensor<24xf64>
    %1 = vector.transfer_write %cst_2, %0[%c0] {in_bounds = [true]} : vector<24xf64>, tensor<24xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg6 : vector<8xf64>
    %4 = vector.splat %arg7 : vector<8xf64>
    %5 = vector.splat %arg8 : vector<8xf64>
    %6 = vector.splat %arg9 : vector<8xf64>
    %7:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1, %arg13 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %42 = vector.transfer_read %arg0[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %43 = vector.transfer_read %arg1[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %44 = vector.transfer_read %arg2[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %45 = vector.transfer_read %arg3[%arg11, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %46 = arith.mulf %3, %42 fastmath<contract> : vector<8xf64>
      %47 = arith.mulf %4, %43 fastmath<contract> : vector<8xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %5, %44 fastmath<contract> : vector<8xf64>
      %50 = arith.mulf %6, %45 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<8xf64>
      %52 = arith.addf %48, %51 fastmath<contract> : vector<8xf64>
      %53 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x1xf64>
      %54 = vector.extract %53[0] : vector<1xf64> from vector<2x1xf64>
      %55 = vector.insert_strided_slice %54, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.extract %53[1] : vector<1xf64> from vector<2x1xf64>
      %57 = vector.insert_strided_slice %56, %55 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %54, %57 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %56, %58 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %54, %59 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %56, %60 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %54, %61 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %56, %62 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %54, %63 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %56, %64 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %54, %65 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %56, %66 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %54, %67 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %56, %68 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %54, %69 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %56, %70 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.shuffle %71, %71 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %73 = vector.extract_strided_slice %72 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %72 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %72 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %72 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %72 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %72 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %72 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %72 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %72 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %72 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %72 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %72 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %72 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract_strided_slice %72 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %101 = vector.extract_strided_slice %72 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %103 = vector.extract_strided_slice %72 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %105 = vector.extract %52[0] : f64 from vector<8xf64>
      %106 = vector.insert %105, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %52[1] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %52[2] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %52[3] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %52[4] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.extract %52[5] : f64 from vector<8xf64>
      %116 = vector.insert %115, %114 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.extract %52[6] : f64 from vector<8xf64>
      %118 = vector.insert %117, %116 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.extract %52[7] : f64 from vector<8xf64>
      %120 = vector.insert %119, %118 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %105, %120 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %107, %121 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %109, %122 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %111, %123 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %125 = vector.insert %113, %124 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %126 = vector.insert %115, %125 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %127 = vector.insert %117, %126 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %128 = vector.insert %119, %127 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %129 = arith.mulf %104, %128 : vector<2x8x1xf64>
      %130 = vector.extract %129[0, 0, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %132 = vector.extract %129[0, 1, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 1] : f64 into vector<2x8xf64>
      %134 = vector.extract %129[0, 2, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 2] : f64 into vector<2x8xf64>
      %136 = vector.extract %129[0, 3, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 3] : f64 into vector<2x8xf64>
      %138 = vector.extract %129[0, 4, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 4] : f64 into vector<2x8xf64>
      %140 = vector.extract %129[0, 5, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [0, 5] : f64 into vector<2x8xf64>
      %142 = vector.extract %129[0, 6, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [0, 6] : f64 into vector<2x8xf64>
      %144 = vector.extract %129[0, 7, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [0, 7] : f64 into vector<2x8xf64>
      %146 = vector.extract %129[1, 0, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 0] : f64 into vector<2x8xf64>
      %148 = vector.extract %129[1, 1, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 1] : f64 into vector<2x8xf64>
      %150 = vector.extract %129[1, 2, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 2] : f64 into vector<2x8xf64>
      %152 = vector.extract %129[1, 3, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 3] : f64 into vector<2x8xf64>
      %154 = vector.extract %129[1, 4, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 4] : f64 into vector<2x8xf64>
      %156 = vector.extract %129[1, 5, 0] : f64 from vector<2x8x1xf64>
      %157 = vector.insert %156, %155 [1, 5] : f64 into vector<2x8xf64>
      %158 = vector.extract %129[1, 6, 0] : f64 from vector<2x8x1xf64>
      %159 = vector.insert %158, %157 [1, 6] : f64 into vector<2x8xf64>
      %160 = vector.extract %129[1, 7, 0] : f64 from vector<2x8x1xf64>
      %161 = vector.insert %160, %159 [1, 7] : f64 into vector<2x8xf64>
      %162 = arith.addf %arg12, %161 : vector<2x8xf64>
      %163 = vector.transfer_read %arg0[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %164 = vector.transfer_read %arg1[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %165 = vector.transfer_read %arg2[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %166 = vector.transfer_read %arg3[%arg11, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %167 = arith.mulf %3, %163 fastmath<contract> : vector<8xf64>
      %168 = arith.mulf %4, %164 fastmath<contract> : vector<8xf64>
      %169 = arith.addf %167, %168 fastmath<contract> : vector<8xf64>
      %170 = arith.mulf %5, %165 fastmath<contract> : vector<8xf64>
      %171 = arith.mulf %6, %166 fastmath<contract> : vector<8xf64>
      %172 = arith.addf %170, %171 fastmath<contract> : vector<8xf64>
      %173 = arith.addf %169, %172 fastmath<contract> : vector<8xf64>
      %174 = vector.extract %173[0] : f64 from vector<8xf64>
      %175 = vector.insert %174, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %173[1] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %173[2] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %173[3] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.extract %173[4] : f64 from vector<8xf64>
      %183 = vector.insert %182, %181 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.extract %173[5] : f64 from vector<8xf64>
      %185 = vector.insert %184, %183 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.extract %173[6] : f64 from vector<8xf64>
      %187 = vector.insert %186, %185 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.extract %173[7] : f64 from vector<8xf64>
      %189 = vector.insert %188, %187 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %174, %189 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %176, %190 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %192 = vector.insert %178, %191 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.insert %180, %192 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %194 = vector.insert %182, %193 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %195 = vector.insert %184, %194 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %196 = vector.insert %186, %195 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %197 = vector.insert %188, %196 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %198 = arith.mulf %104, %197 : vector<2x8x1xf64>
      %199 = vector.extract %198[0, 0, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %201 = vector.extract %198[0, 1, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 1] : f64 into vector<2x8xf64>
      %203 = vector.extract %198[0, 2, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 2] : f64 into vector<2x8xf64>
      %205 = vector.extract %198[0, 3, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 3] : f64 into vector<2x8xf64>
      %207 = vector.extract %198[0, 4, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [0, 4] : f64 into vector<2x8xf64>
      %209 = vector.extract %198[0, 5, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [0, 5] : f64 into vector<2x8xf64>
      %211 = vector.extract %198[0, 6, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [0, 6] : f64 into vector<2x8xf64>
      %213 = vector.extract %198[0, 7, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [0, 7] : f64 into vector<2x8xf64>
      %215 = vector.extract %198[1, 0, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 0] : f64 into vector<2x8xf64>
      %217 = vector.extract %198[1, 1, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 1] : f64 into vector<2x8xf64>
      %219 = vector.extract %198[1, 2, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 2] : f64 into vector<2x8xf64>
      %221 = vector.extract %198[1, 3, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 3] : f64 into vector<2x8xf64>
      %223 = vector.extract %198[1, 4, 0] : f64 from vector<2x8x1xf64>
      %224 = vector.insert %223, %222 [1, 4] : f64 into vector<2x8xf64>
      %225 = vector.extract %198[1, 5, 0] : f64 from vector<2x8x1xf64>
      %226 = vector.insert %225, %224 [1, 5] : f64 into vector<2x8xf64>
      %227 = vector.extract %198[1, 6, 0] : f64 from vector<2x8x1xf64>
      %228 = vector.insert %227, %226 [1, 6] : f64 into vector<2x8xf64>
      %229 = vector.extract %198[1, 7, 0] : f64 from vector<2x8x1xf64>
      %230 = vector.insert %229, %228 [1, 7] : f64 into vector<2x8xf64>
      %231 = arith.addf %arg13, %230 : vector<2x8xf64>
      scf.yield %162, %231 : vector<2x8xf64>, vector<2x8xf64>
    }
    %8 = vector.splat %arg10 : vector<2x8xf64>
    %9 = arith.mulf %8, %7#1 : vector<2x8xf64>
    %10 = vector.transfer_write %9, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x24xf64>
    %11 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %12 = arith.mulf %7#1, %11 fastmath<contract> : vector<2x8xf64>
    %13 = vector.transfer_read %1[%c0], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %14 = vector.extract %12[0] : vector<8xf64> from vector<2x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %12[1] : vector<8xf64> from vector<2x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.reduction <add>, %17, %cst_3 : vector<8xf64> into f64
    %19 = arith.mulf %8, %7#0 : vector<2x8xf64>
    %20 = vector.transfer_write %19, %10[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x24xf64>
    %21 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %22 = arith.mulf %7#0, %21 fastmath<contract> : vector<2x8xf64>
    %23 = vector.transfer_read %1[%c8], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %24 = vector.extract %22[0] : vector<8xf64> from vector<2x8xf64>
    %25 = arith.addf %24, %23 : vector<8xf64>
    %26 = vector.extract %22[1] : vector<8xf64> from vector<2x8xf64>
    %27 = arith.addf %26, %25 : vector<8xf64>
    %28 = vector.reduction <add>, %27, %18 : vector<8xf64> into f64
    %29 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_1) -> (vector<2x8xf64>) {
      %42 = vector.transfer_read %arg0[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %43 = vector.transfer_read %arg1[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %44 = vector.transfer_read %arg2[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %45 = vector.transfer_read %arg3[%arg11, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %46 = arith.mulf %3, %42 fastmath<contract> : vector<8xf64>
      %47 = arith.mulf %4, %43 fastmath<contract> : vector<8xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %5, %44 fastmath<contract> : vector<8xf64>
      %50 = arith.mulf %6, %45 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<8xf64>
      %52 = arith.addf %48, %51 fastmath<contract> : vector<8xf64>
      %53 = vector.transfer_read %arg4[%c0, %arg11], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x1xf64>
      %54 = vector.extract %53[0] : vector<1xf64> from vector<2x1xf64>
      %55 = vector.insert_strided_slice %54, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.extract %53[1] : vector<1xf64> from vector<2x1xf64>
      %57 = vector.insert_strided_slice %56, %55 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %54, %57 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %56, %58 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %54, %59 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %56, %60 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %54, %61 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %56, %62 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %54, %63 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %56, %64 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %54, %65 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %56, %66 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %54, %67 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %56, %68 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %54, %69 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %56, %70 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.shuffle %71, %71 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %73 = vector.extract_strided_slice %72 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %72 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %72 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %72 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %72 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %72 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %72 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %72 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %72 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %72 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %72 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %72 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract_strided_slice %72 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %99 = vector.extract_strided_slice %72 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %101 = vector.extract_strided_slice %72 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %103 = vector.extract_strided_slice %72 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %105 = vector.extract %52[0] : f64 from vector<8xf64>
      %106 = vector.insert %105, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %52[1] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %52[2] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %52[3] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.extract %52[4] : f64 from vector<8xf64>
      %114 = vector.insert %113, %112 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.extract %52[5] : f64 from vector<8xf64>
      %116 = vector.insert %115, %114 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.extract %52[6] : f64 from vector<8xf64>
      %118 = vector.insert %117, %116 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.extract %52[7] : f64 from vector<8xf64>
      %120 = vector.insert %119, %118 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %105, %120 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %107, %121 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %109, %122 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %111, %123 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %125 = vector.insert %113, %124 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %126 = vector.insert %115, %125 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %127 = vector.insert %117, %126 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %128 = vector.insert %119, %127 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %129 = arith.mulf %104, %128 : vector<2x8x1xf64>
      %130 = vector.extract %129[0, 0, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %132 = vector.extract %129[0, 1, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 1] : f64 into vector<2x8xf64>
      %134 = vector.extract %129[0, 2, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 2] : f64 into vector<2x8xf64>
      %136 = vector.extract %129[0, 3, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 3] : f64 into vector<2x8xf64>
      %138 = vector.extract %129[0, 4, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [0, 4] : f64 into vector<2x8xf64>
      %140 = vector.extract %129[0, 5, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [0, 5] : f64 into vector<2x8xf64>
      %142 = vector.extract %129[0, 6, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [0, 6] : f64 into vector<2x8xf64>
      %144 = vector.extract %129[0, 7, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [0, 7] : f64 into vector<2x8xf64>
      %146 = vector.extract %129[1, 0, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 0] : f64 into vector<2x8xf64>
      %148 = vector.extract %129[1, 1, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 1] : f64 into vector<2x8xf64>
      %150 = vector.extract %129[1, 2, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 2] : f64 into vector<2x8xf64>
      %152 = vector.extract %129[1, 3, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 3] : f64 into vector<2x8xf64>
      %154 = vector.extract %129[1, 4, 0] : f64 from vector<2x8x1xf64>
      %155 = vector.insert %154, %153 [1, 4] : f64 into vector<2x8xf64>
      %156 = vector.extract %129[1, 5, 0] : f64 from vector<2x8x1xf64>
      %157 = vector.insert %156, %155 [1, 5] : f64 into vector<2x8xf64>
      %158 = vector.extract %129[1, 6, 0] : f64 from vector<2x8x1xf64>
      %159 = vector.insert %158, %157 [1, 6] : f64 into vector<2x8xf64>
      %160 = vector.extract %129[1, 7, 0] : f64 from vector<2x8x1xf64>
      %161 = vector.insert %160, %159 [1, 7] : f64 into vector<2x8xf64>
      %162 = arith.addf %arg12, %161 : vector<2x8xf64>
      scf.yield %162 : vector<2x8xf64>
    }
    %30 = arith.mulf %8, %29 : vector<2x8xf64>
    %31 = vector.transfer_write %30, %20[%c0, %c16] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x24xf64>
    %32 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %33 = arith.mulf %29, %32 fastmath<contract> : vector<2x8xf64>
    %34 = vector.transfer_read %1[%c16], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %35 = vector.extract %33[0] : vector<8xf64> from vector<2x8xf64>
    %36 = arith.addf %35, %34 : vector<8xf64>
    %37 = vector.extract %33[1] : vector<8xf64> from vector<2x8xf64>
    %38 = arith.addf %37, %36 : vector<8xf64>
    %39 = vector.reduction <add>, %38, %28 : vector<8xf64> into f64
    %40 = vector.splat %39 : vector<f64>
    %41 = vector.transfer_write %40, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %41[] : tensor<f64>
    return %31, %extracted : tensor<2x24xf64>, f64
  }
  func.func @vdw_core_b1_eo_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<2x24xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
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
    %0 = tensor.empty() : tensor<24xf64>
    %1 = vector.transfer_write %cst_2, %0[%c0] {in_bounds = [true]} : vector<24xf64>, tensor<24xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg5 : vector<8xf64>
    %4 = vector.splat %arg6 : vector<8xf64>
    %5 = vector.splat %arg7 : vector<8xf64>
    %6 = vector.splat %arg8 : vector<8xf64>
    %7:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1, %arg11 = %cst_1) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %35 = vector.transfer_read %arg0[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %36 = vector.transfer_read %arg1[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg2[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg3[%arg9, %c8], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %39 = arith.mulf %3, %35 fastmath<contract> : vector<8xf64>
      %40 = arith.mulf %4, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.addf %39, %40 fastmath<contract> : vector<8xf64>
      %42 = arith.mulf %5, %37 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %6, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.addf %42, %43 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %41, %44 fastmath<contract> : vector<8xf64>
      %46 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x1xf64>
      %47 = vector.extract %46[0] : vector<1xf64> from vector<2x1xf64>
      %48 = vector.insert_strided_slice %47, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %49 = vector.extract %46[1] : vector<1xf64> from vector<2x1xf64>
      %50 = vector.insert_strided_slice %49, %48 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %47, %50 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %49, %51 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %47, %52 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %49, %53 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %47, %54 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %49, %55 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %47, %56 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %49, %57 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %47, %58 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %49, %59 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %47, %60 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %49, %61 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %47, %62 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %49, %63 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.shuffle %64, %64 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %66 = vector.extract_strided_slice %65 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %67 = vector.insert %66, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %68 = vector.extract_strided_slice %65 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %70 = vector.extract_strided_slice %65 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %72 = vector.extract_strided_slice %65 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %65 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %65 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %65 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %65 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %65 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %65 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %65 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %65 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %65 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %65 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %65 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %65 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract %45[0] : f64 from vector<8xf64>
      %99 = vector.insert %98, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %100 = vector.extract %45[1] : f64 from vector<8xf64>
      %101 = vector.insert %100, %99 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %102 = vector.extract %45[2] : f64 from vector<8xf64>
      %103 = vector.insert %102, %101 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %104 = vector.extract %45[3] : f64 from vector<8xf64>
      %105 = vector.insert %104, %103 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %45[4] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %45[5] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %45[6] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %45[7] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %98, %113 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %100, %114 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %102, %115 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %104, %116 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %106, %117 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %108, %118 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %110, %119 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %112, %120 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %122 = arith.mulf %97, %121 : vector<2x8x1xf64>
      %123 = vector.extract %122[0, 0, 0] : f64 from vector<2x8x1xf64>
      %124 = vector.insert %123, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %125 = vector.extract %122[0, 1, 0] : f64 from vector<2x8x1xf64>
      %126 = vector.insert %125, %124 [0, 1] : f64 into vector<2x8xf64>
      %127 = vector.extract %122[0, 2, 0] : f64 from vector<2x8x1xf64>
      %128 = vector.insert %127, %126 [0, 2] : f64 into vector<2x8xf64>
      %129 = vector.extract %122[0, 3, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %128 [0, 3] : f64 into vector<2x8xf64>
      %131 = vector.extract %122[0, 4, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 4] : f64 into vector<2x8xf64>
      %133 = vector.extract %122[0, 5, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 5] : f64 into vector<2x8xf64>
      %135 = vector.extract %122[0, 6, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 6] : f64 into vector<2x8xf64>
      %137 = vector.extract %122[0, 7, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 7] : f64 into vector<2x8xf64>
      %139 = vector.extract %122[1, 0, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [1, 0] : f64 into vector<2x8xf64>
      %141 = vector.extract %122[1, 1, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [1, 1] : f64 into vector<2x8xf64>
      %143 = vector.extract %122[1, 2, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [1, 2] : f64 into vector<2x8xf64>
      %145 = vector.extract %122[1, 3, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 3] : f64 into vector<2x8xf64>
      %147 = vector.extract %122[1, 4, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 4] : f64 into vector<2x8xf64>
      %149 = vector.extract %122[1, 5, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 5] : f64 into vector<2x8xf64>
      %151 = vector.extract %122[1, 6, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 6] : f64 into vector<2x8xf64>
      %153 = vector.extract %122[1, 7, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 7] : f64 into vector<2x8xf64>
      %155 = arith.addf %arg10, %154 : vector<2x8xf64>
      %156 = vector.transfer_read %arg0[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %157 = vector.transfer_read %arg1[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %158 = vector.transfer_read %arg2[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %159 = vector.transfer_read %arg3[%arg9, %c0], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %160 = arith.mulf %3, %156 fastmath<contract> : vector<8xf64>
      %161 = arith.mulf %4, %157 fastmath<contract> : vector<8xf64>
      %162 = arith.addf %160, %161 fastmath<contract> : vector<8xf64>
      %163 = arith.mulf %5, %158 fastmath<contract> : vector<8xf64>
      %164 = arith.mulf %6, %159 fastmath<contract> : vector<8xf64>
      %165 = arith.addf %163, %164 fastmath<contract> : vector<8xf64>
      %166 = arith.addf %162, %165 fastmath<contract> : vector<8xf64>
      %167 = vector.extract %166[0] : f64 from vector<8xf64>
      %168 = vector.insert %167, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %169 = vector.extract %166[1] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %171 = vector.extract %166[2] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %173 = vector.extract %166[3] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %175 = vector.extract %166[4] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %177 = vector.extract %166[5] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %179 = vector.extract %166[6] : f64 from vector<8xf64>
      %180 = vector.insert %179, %178 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.extract %166[7] : f64 from vector<8xf64>
      %182 = vector.insert %181, %180 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.insert %167, %182 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %169, %183 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %171, %184 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %173, %185 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %175, %186 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %177, %187 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %179, %188 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %181, %189 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %191 = arith.mulf %97, %190 : vector<2x8x1xf64>
      %192 = vector.extract %191[0, 0, 0] : f64 from vector<2x8x1xf64>
      %193 = vector.insert %192, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %194 = vector.extract %191[0, 1, 0] : f64 from vector<2x8x1xf64>
      %195 = vector.insert %194, %193 [0, 1] : f64 into vector<2x8xf64>
      %196 = vector.extract %191[0, 2, 0] : f64 from vector<2x8x1xf64>
      %197 = vector.insert %196, %195 [0, 2] : f64 into vector<2x8xf64>
      %198 = vector.extract %191[0, 3, 0] : f64 from vector<2x8x1xf64>
      %199 = vector.insert %198, %197 [0, 3] : f64 into vector<2x8xf64>
      %200 = vector.extract %191[0, 4, 0] : f64 from vector<2x8x1xf64>
      %201 = vector.insert %200, %199 [0, 4] : f64 into vector<2x8xf64>
      %202 = vector.extract %191[0, 5, 0] : f64 from vector<2x8x1xf64>
      %203 = vector.insert %202, %201 [0, 5] : f64 into vector<2x8xf64>
      %204 = vector.extract %191[0, 6, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %203 [0, 6] : f64 into vector<2x8xf64>
      %206 = vector.extract %191[0, 7, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [0, 7] : f64 into vector<2x8xf64>
      %208 = vector.extract %191[1, 0, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [1, 0] : f64 into vector<2x8xf64>
      %210 = vector.extract %191[1, 1, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [1, 1] : f64 into vector<2x8xf64>
      %212 = vector.extract %191[1, 2, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [1, 2] : f64 into vector<2x8xf64>
      %214 = vector.extract %191[1, 3, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [1, 3] : f64 into vector<2x8xf64>
      %216 = vector.extract %191[1, 4, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [1, 4] : f64 into vector<2x8xf64>
      %218 = vector.extract %191[1, 5, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [1, 5] : f64 into vector<2x8xf64>
      %220 = vector.extract %191[1, 6, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 6] : f64 into vector<2x8xf64>
      %222 = vector.extract %191[1, 7, 0] : f64 from vector<2x8x1xf64>
      %223 = vector.insert %222, %221 [1, 7] : f64 into vector<2x8xf64>
      %224 = arith.addf %arg11, %223 : vector<2x8xf64>
      scf.yield %155, %224 : vector<2x8xf64>, vector<2x8xf64>
    }
    %8 = vector.transfer_read %arg4[%c0, %c0], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %9 = arith.mulf %7#1, %8 fastmath<contract> : vector<2x8xf64>
    %10 = vector.transfer_read %1[%c0], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %11 = vector.extract %9[0] : vector<8xf64> from vector<2x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %9[1] : vector<8xf64> from vector<2x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.reduction <add>, %14, %cst_3 : vector<8xf64> into f64
    %16 = vector.transfer_read %arg4[%c0, %c8], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %17 = arith.mulf %7#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %1[%c8], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %15 : vector<8xf64> into f64
    %24 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_1) -> (vector<2x8xf64>) {
      %35 = vector.transfer_read %arg0[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %36 = vector.transfer_read %arg1[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg2[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %38 = vector.transfer_read %arg3[%arg9, %c16], %cst_3 {in_bounds = [true]} : tensor<20x24xf64>, vector<8xf64>
      %39 = arith.mulf %3, %35 fastmath<contract> : vector<8xf64>
      %40 = arith.mulf %4, %36 fastmath<contract> : vector<8xf64>
      %41 = arith.addf %39, %40 fastmath<contract> : vector<8xf64>
      %42 = arith.mulf %5, %37 fastmath<contract> : vector<8xf64>
      %43 = arith.mulf %6, %38 fastmath<contract> : vector<8xf64>
      %44 = arith.addf %42, %43 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %41, %44 fastmath<contract> : vector<8xf64>
      %46 = vector.transfer_read %arg4[%c0, %arg9], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x1xf64>
      %47 = vector.extract %46[0] : vector<1xf64> from vector<2x1xf64>
      %48 = vector.insert_strided_slice %47, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %49 = vector.extract %46[1] : vector<1xf64> from vector<2x1xf64>
      %50 = vector.insert_strided_slice %49, %48 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %47, %50 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %49, %51 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %47, %52 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %49, %53 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %47, %54 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %49, %55 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %47, %56 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %49, %57 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %47, %58 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %49, %59 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %47, %60 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %49, %61 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %47, %62 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %49, %63 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.shuffle %64, %64 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %66 = vector.extract_strided_slice %65 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %67 = vector.insert %66, %cst [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %68 = vector.extract_strided_slice %65 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %70 = vector.extract_strided_slice %65 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %72 = vector.extract_strided_slice %65 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %65 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %65 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %65 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %65 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %65 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %65 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %65 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %65 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %65 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %65 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %65 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %65 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract %45[0] : f64 from vector<8xf64>
      %99 = vector.insert %98, %cst [0, 0, 0] : f64 into vector<2x8x1xf64>
      %100 = vector.extract %45[1] : f64 from vector<8xf64>
      %101 = vector.insert %100, %99 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %102 = vector.extract %45[2] : f64 from vector<8xf64>
      %103 = vector.insert %102, %101 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %104 = vector.extract %45[3] : f64 from vector<8xf64>
      %105 = vector.insert %104, %103 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %45[4] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %45[5] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %45[6] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %45[7] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %98, %113 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %100, %114 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %102, %115 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %104, %116 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %106, %117 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %108, %118 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %110, %119 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %112, %120 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %122 = arith.mulf %97, %121 : vector<2x8x1xf64>
      %123 = vector.extract %122[0, 0, 0] : f64 from vector<2x8x1xf64>
      %124 = vector.insert %123, %cst_1 [0, 0] : f64 into vector<2x8xf64>
      %125 = vector.extract %122[0, 1, 0] : f64 from vector<2x8x1xf64>
      %126 = vector.insert %125, %124 [0, 1] : f64 into vector<2x8xf64>
      %127 = vector.extract %122[0, 2, 0] : f64 from vector<2x8x1xf64>
      %128 = vector.insert %127, %126 [0, 2] : f64 into vector<2x8xf64>
      %129 = vector.extract %122[0, 3, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %128 [0, 3] : f64 into vector<2x8xf64>
      %131 = vector.extract %122[0, 4, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 4] : f64 into vector<2x8xf64>
      %133 = vector.extract %122[0, 5, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 5] : f64 into vector<2x8xf64>
      %135 = vector.extract %122[0, 6, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 6] : f64 into vector<2x8xf64>
      %137 = vector.extract %122[0, 7, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 7] : f64 into vector<2x8xf64>
      %139 = vector.extract %122[1, 0, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [1, 0] : f64 into vector<2x8xf64>
      %141 = vector.extract %122[1, 1, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [1, 1] : f64 into vector<2x8xf64>
      %143 = vector.extract %122[1, 2, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [1, 2] : f64 into vector<2x8xf64>
      %145 = vector.extract %122[1, 3, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 3] : f64 into vector<2x8xf64>
      %147 = vector.extract %122[1, 4, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 4] : f64 into vector<2x8xf64>
      %149 = vector.extract %122[1, 5, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 5] : f64 into vector<2x8xf64>
      %151 = vector.extract %122[1, 6, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 6] : f64 into vector<2x8xf64>
      %153 = vector.extract %122[1, 7, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 7] : f64 into vector<2x8xf64>
      %155 = arith.addf %arg10, %154 : vector<2x8xf64>
      scf.yield %155 : vector<2x8xf64>
    }
    %25 = vector.transfer_read %arg4[%c0, %c16], %cst_3 {in_bounds = [true, true]} : tensor<2x24xf64>, vector<2x8xf64>
    %26 = arith.mulf %24, %25 fastmath<contract> : vector<2x8xf64>
    %27 = vector.transfer_read %1[%c16], %cst_3 {in_bounds = [true]} : tensor<24xf64>, vector<8xf64>
    %28 = vector.extract %26[0] : vector<8xf64> from vector<2x8xf64>
    %29 = arith.addf %28, %27 : vector<8xf64>
    %30 = vector.extract %26[1] : vector<8xf64> from vector<2x8xf64>
    %31 = arith.addf %30, %29 : vector<8xf64>
    %32 = vector.reduction <add>, %31, %23 : vector<8xf64> into f64
    %33 = vector.splat %32 : vector<f64>
    %34 = vector.transfer_write %33, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %34[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_inplace_pad24(%arg0: tensor<1025x20x24xf64>, %arg1: tensor<1025x20x24xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x24xf64> {bufferization.writable = true}, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> (tensor<4096x2x24xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<4x24xf64>
    %1:2 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %arg7, %arg14 = %cst) -> (tensor<4096x2x24xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg12] : tensor<16xi64>
      %2 = arith.index_cast %extracted : i64 to index
      %3 = arith.addi %2, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg12] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg12] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg12] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg12] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%3, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%3, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %4 = arith.addi %arg9, %arg12 : index
      %5 = arith.subi %arg8, %4 : index
      %extracted_slice_7 = tensor.extract_slice %arg13[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %extracted_slice_8 = tensor.extract_slice %arg13[%5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %0[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %6:2 = func.call @vdw_core_b2_full_pad24(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %0, %extracted_0, %extracted_1, %extracted_2, %extracted_3, %arg11) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<4x24xf64>, tensor<4x24xf64>, f64, f64, f64, f64, f64) -> (tensor<4x24xf64>, f64)
      %extracted_slice_10 = tensor.extract_slice %6#0[0, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %extracted_slice_11 = tensor.extract_slice %6#0[2, 0] [2, 24] [1, 1] : tensor<4x24xf64> to tensor<2x24xf64>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_10 into %arg13[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %inserted_slice_13 = tensor.insert_slice %extracted_slice_11 into %inserted_slice_12[%5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
      %7 = arith.addf %arg14, %6#1 : f64
      scf.yield %inserted_slice_13, %7 : tensor<4096x2x24xf64>, f64
    }
    return %1#0, %1#1 : tensor<4096x2x24xf64>, f64
  }
  func.func @vdw_batch_b2_eo_pad24(%arg0: tensor<1025x20x24xf64>, %arg1: tensor<1025x20x24xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x24xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<4x24xf64>
    %1 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %2 = arith.index_cast %extracted : i64 to index
      %3 = arith.addi %2, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%3, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%3, 0, 0] [1, 20, 24] [1, 1, 1] : tensor<1025x20x24xf64> to tensor<20x24xf64>
      %4 = arith.addi %arg9, %arg11 : index
      %5 = arith.subi %arg8, %4 : index
      %extracted_slice_7 = tensor.extract_slice %arg7[%4, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %extracted_slice_8 = tensor.extract_slice %arg7[%5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %0[0, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 24] [1, 1] : tensor<2x24xf64> into tensor<4x24xf64>
      %6 = func.call @vdw_core_b2_eo_pad24(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %extracted_0, %extracted_1, %extracted_2, %extracted_3) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<4x24xf64>, f64, f64, f64, f64) -> f64
      %7 = arith.addf %arg12, %6 : f64
      scf.yield %7 : f64
    }
    return %1 : f64
  }
  func.func @vdw_single_b1_inplace_pad24(%arg0: tensor<20x24xf64>, %arg1: tensor<20x24xf64>, %arg2: tensor<20x24xf64>, %arg3: tensor<20x24xf64>, %arg4: tensor<4096x2x24xf64> {bufferization.writable = true}, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4096x2x24xf64>, f64) {
    %extracted_slice = tensor.extract_slice %arg4[%arg5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<4096x2x24xf64> to tensor<2x24xf64>
    %0 = tensor.empty() : tensor<2x24xf64>
    %1:2 = call @vdw_core_b1_full_pad24(%arg0, %arg1, %arg2, %arg3, %extracted_slice, %0, %arg6, %arg7, %arg8, %arg9, %arg10) : (tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<20x24xf64>, tensor<2x24xf64>, tensor<2x24xf64>, f64, f64, f64, f64, f64) -> (tensor<2x24xf64>, f64)
    %inserted_slice = tensor.insert_slice %1#0 into %arg4[%arg5, 0, 0] [1, 2, 24] [1, 1, 1] : tensor<2x24xf64> into tensor<4096x2x24xf64>
    return %inserted_slice, %1#1 : tensor<4096x2x24xf64>, f64
  }
  func.func @vdw_core_b2_full_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: tensor<4x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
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
    %0 = tensor.empty() : tensor<20xf64>
    %1 = vector.transfer_write %cst_5, %0[%c0] {in_bounds = [true]} : vector<20xf64>, tensor<20xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg6 : vector<8xf64>
    %4 = vector.splat %arg7 : vector<8xf64>
    %5 = vector.splat %arg8 : vector<8xf64>
    %6 = vector.splat %arg9 : vector<8xf64>
    %7:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4, %arg13 = %cst_4) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %59 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %60 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %61 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %62 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %63 = arith.mulf %3, %59 fastmath<contract> : vector<8xf64>
      %64 = arith.mulf %4, %60 fastmath<contract> : vector<8xf64>
      %65 = arith.addf %63, %64 fastmath<contract> : vector<8xf64>
      %66 = arith.mulf %5, %61 fastmath<contract> : vector<8xf64>
      %67 = arith.mulf %6, %62 fastmath<contract> : vector<8xf64>
      %68 = arith.addf %66, %67 fastmath<contract> : vector<8xf64>
      %69 = arith.addf %65, %68 fastmath<contract> : vector<8xf64>
      %70 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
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
      %109 = vector.insert %108, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
      %173 = vector.insert %172, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %214 = vector.insert %213, %cst_4 [0, 0] : f64 into vector<4x8xf64>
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
      %277 = arith.addf %arg12, %276 : vector<4x8xf64>
      %278 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %279 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %280 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %281 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %282 = arith.mulf %3, %278 fastmath<contract> : vector<8xf64>
      %283 = arith.mulf %4, %279 fastmath<contract> : vector<8xf64>
      %284 = arith.addf %282, %283 fastmath<contract> : vector<8xf64>
      %285 = arith.mulf %5, %280 fastmath<contract> : vector<8xf64>
      %286 = arith.mulf %6, %281 fastmath<contract> : vector<8xf64>
      %287 = arith.addf %285, %286 fastmath<contract> : vector<8xf64>
      %288 = arith.addf %284, %287 fastmath<contract> : vector<8xf64>
      %289 = vector.extract %288[0] : f64 from vector<8xf64>
      %290 = vector.insert %289, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %331 = vector.insert %330, %cst_4 [0, 0] : f64 into vector<4x8xf64>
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
      %394 = arith.addf %arg13, %393 : vector<4x8xf64>
      scf.yield %277, %394 : vector<4x8xf64>, vector<4x8xf64>
    }
    %8 = vector.splat %arg10 : vector<4x8xf64>
    %9 = arith.mulf %8, %7#1 : vector<4x8xf64>
    %10 = vector.transfer_write %9, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x20xf64>
    %11 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %12 = arith.mulf %7#1, %11 fastmath<contract> : vector<4x8xf64>
    %13 = vector.transfer_read %1[%c0], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %14 = vector.extract %12[0] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %12[1] : vector<8xf64> from vector<4x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.extract %12[2] : vector<8xf64> from vector<4x8xf64>
    %19 = arith.addf %18, %17 : vector<8xf64>
    %20 = vector.extract %12[3] : vector<8xf64> from vector<4x8xf64>
    %21 = arith.addf %20, %19 : vector<8xf64>
    %22 = vector.reduction <add>, %21, %cst_6 : vector<8xf64> into f64
    %23 = arith.mulf %8, %7#0 : vector<4x8xf64>
    %24 = vector.transfer_write %23, %10[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x20xf64>
    %25 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %26 = arith.mulf %7#0, %25 fastmath<contract> : vector<4x8xf64>
    %27 = vector.transfer_read %1[%c8], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %28 = vector.extract %26[0] : vector<8xf64> from vector<4x8xf64>
    %29 = arith.addf %28, %27 : vector<8xf64>
    %30 = vector.extract %26[1] : vector<8xf64> from vector<4x8xf64>
    %31 = arith.addf %30, %29 : vector<8xf64>
    %32 = vector.extract %26[2] : vector<8xf64> from vector<4x8xf64>
    %33 = arith.addf %32, %31 : vector<8xf64>
    %34 = vector.extract %26[3] : vector<8xf64> from vector<4x8xf64>
    %35 = arith.addf %34, %33 : vector<8xf64>
    %36 = vector.reduction <add>, %35, %22 : vector<8xf64> into f64
    %37 = vector.splat %arg6 : vector<4xf64>
    %38 = vector.splat %arg7 : vector<4xf64>
    %39 = vector.splat %arg8 : vector<4xf64>
    %40 = vector.splat %arg9 : vector<4xf64>
    %41 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<4x4xf64>) {
      %59 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %60 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %61 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %62 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %63 = arith.mulf %37, %59 fastmath<contract> : vector<4xf64>
      %64 = arith.mulf %38, %60 fastmath<contract> : vector<4xf64>
      %65 = arith.addf %63, %64 fastmath<contract> : vector<4xf64>
      %66 = arith.mulf %39, %61 fastmath<contract> : vector<4xf64>
      %67 = arith.mulf %40, %62 fastmath<contract> : vector<4xf64>
      %68 = arith.addf %66, %67 fastmath<contract> : vector<4xf64>
      %69 = arith.addf %65, %68 fastmath<contract> : vector<4xf64>
      %70 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %71 = vector.extract %70[0] : vector<1xf64> from vector<4x1xf64>
      %72 = vector.insert_strided_slice %71, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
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
      %93 = vector.insert %92, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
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
      %125 = vector.insert %124, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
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
      %146 = vector.insert %145, %cst_3 [0, 0] : f64 into vector<4x4xf64>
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
      %177 = arith.addf %arg12, %176 : vector<4x4xf64>
      scf.yield %177 : vector<4x4xf64>
    }
    %42 = vector.splat %arg10 : vector<4x4xf64>
    %43 = arith.mulf %42, %41 : vector<4x4xf64>
    %44 = vector.transfer_write %43, %24[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, tensor<4x20xf64>
    %45 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x4xf64>
    %46 = arith.mulf %41, %45 fastmath<contract> : vector<4x4xf64>
    %47 = vector.transfer_read %1[%c16], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<4xf64>
    %48 = vector.extract %46[0] : vector<4xf64> from vector<4x4xf64>
    %49 = arith.addf %48, %47 : vector<4xf64>
    %50 = vector.extract %46[1] : vector<4xf64> from vector<4x4xf64>
    %51 = arith.addf %50, %49 : vector<4xf64>
    %52 = vector.extract %46[2] : vector<4xf64> from vector<4x4xf64>
    %53 = arith.addf %52, %51 : vector<4xf64>
    %54 = vector.extract %46[3] : vector<4xf64> from vector<4x4xf64>
    %55 = arith.addf %54, %53 : vector<4xf64>
    %56 = vector.reduction <add>, %55, %36 : vector<4xf64> into f64
    %57 = vector.splat %56 : vector<f64>
    %58 = vector.transfer_write %57, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %58[] : tensor<f64>
    return %44, %extracted : tensor<4x20xf64>, f64
  }
  func.func @vdw_core_b2_eo_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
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
    %0 = tensor.empty() : tensor<20xf64>
    %1 = vector.transfer_write %cst_5, %0[%c0] {in_bounds = [true]} : vector<20xf64>, tensor<20xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg5 : vector<8xf64>
    %4 = vector.splat %arg6 : vector<8xf64>
    %5 = vector.splat %arg7 : vector<8xf64>
    %6 = vector.splat %arg8 : vector<8xf64>
    %7:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4, %arg11 = %cst_4) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %51 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %52 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %53 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %54 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %55 = arith.mulf %3, %51 fastmath<contract> : vector<8xf64>
      %56 = arith.mulf %4, %52 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<8xf64>
      %58 = arith.mulf %5, %53 fastmath<contract> : vector<8xf64>
      %59 = arith.mulf %6, %54 fastmath<contract> : vector<8xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<8xf64>
      %61 = arith.addf %57, %60 fastmath<contract> : vector<8xf64>
      %62 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %63 = vector.extract %62[0] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %65 = vector.extract %62[1] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %64 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.extract %62[2] : vector<1xf64> from vector<4x1xf64>
      %68 = vector.insert_strided_slice %67, %66 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.extract %62[3] : vector<1xf64> from vector<4x1xf64>
      %70 = vector.insert_strided_slice %69, %68 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %63, %70 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %65, %71 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %67, %72 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %69, %73 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %63, %74 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %65, %75 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %67, %76 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %69, %77 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %63, %78 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %65, %79 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %67, %80 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %69, %81 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %63, %82 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %65, %83 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %67, %84 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %69, %85 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %63, %86 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %65, %87 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %67, %88 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %69, %89 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %63, %90 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %65, %91 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %67, %92 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.insert_strided_slice %69, %93 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %95 = vector.insert_strided_slice %63, %94 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %96 = vector.insert_strided_slice %65, %95 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %97 = vector.insert_strided_slice %67, %96 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %98 = vector.insert_strided_slice %69, %97 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %99 = vector.shuffle %98, %98 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %100 = vector.extract_strided_slice %99 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %101 = vector.insert %100, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %102 = vector.extract_strided_slice %99 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %104 = vector.extract_strided_slice %99 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %106 = vector.extract_strided_slice %99 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %108 = vector.extract_strided_slice %99 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %110 = vector.extract_strided_slice %99 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %112 = vector.extract_strided_slice %99 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %114 = vector.extract_strided_slice %99 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %116 = vector.extract_strided_slice %99 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %117 = vector.insert %116, %115 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %118 = vector.extract_strided_slice %99 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %119 = vector.insert %118, %117 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %120 = vector.extract_strided_slice %99 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %121 = vector.insert %120, %119 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %122 = vector.extract_strided_slice %99 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %123 = vector.insert %122, %121 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %124 = vector.extract_strided_slice %99 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %125 = vector.insert %124, %123 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %126 = vector.extract_strided_slice %99 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %127 = vector.insert %126, %125 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %128 = vector.extract_strided_slice %99 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %129 = vector.insert %128, %127 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %130 = vector.extract_strided_slice %99 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %131 = vector.insert %130, %129 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %132 = vector.extract_strided_slice %99 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %133 = vector.insert %132, %131 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %134 = vector.extract_strided_slice %99 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %135 = vector.insert %134, %133 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %136 = vector.extract_strided_slice %99 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %137 = vector.insert %136, %135 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %138 = vector.extract_strided_slice %99 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %139 = vector.insert %138, %137 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %140 = vector.extract_strided_slice %99 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %141 = vector.insert %140, %139 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %142 = vector.extract_strided_slice %99 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %143 = vector.insert %142, %141 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %144 = vector.extract_strided_slice %99 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %145 = vector.insert %144, %143 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %146 = vector.extract_strided_slice %99 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %147 = vector.insert %146, %145 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %148 = vector.extract_strided_slice %99 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %149 = vector.insert %148, %147 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %150 = vector.extract_strided_slice %99 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %151 = vector.insert %150, %149 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %152 = vector.extract_strided_slice %99 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %153 = vector.insert %152, %151 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %154 = vector.extract_strided_slice %99 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %155 = vector.insert %154, %153 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %156 = vector.extract_strided_slice %99 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %157 = vector.insert %156, %155 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %158 = vector.extract_strided_slice %99 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %159 = vector.insert %158, %157 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %160 = vector.extract_strided_slice %99 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %161 = vector.insert %160, %159 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %162 = vector.extract_strided_slice %99 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %163 = vector.insert %162, %161 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %164 = vector.extract %61[0] : f64 from vector<8xf64>
      %165 = vector.insert %164, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %166 = vector.extract %61[1] : f64 from vector<8xf64>
      %167 = vector.insert %166, %165 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %168 = vector.extract %61[2] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %170 = vector.extract %61[3] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %172 = vector.extract %61[4] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %174 = vector.extract %61[5] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.extract %61[6] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.extract %61[7] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %164, %179 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %166, %180 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %168, %181 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %170, %182 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %172, %183 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %174, %184 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %176, %185 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %178, %186 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %164, %187 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %166, %188 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %168, %189 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %170, %190 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %172, %191 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %174, %192 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %176, %193 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %178, %194 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %164, %195 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %166, %196 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %168, %197 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %199 = vector.insert %170, %198 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %200 = vector.insert %172, %199 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %201 = vector.insert %174, %200 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %202 = vector.insert %176, %201 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %203 = vector.insert %178, %202 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %204 = arith.mulf %163, %203 : vector<4x8x1xf64>
      %205 = vector.extract %204[0, 0, 0] : f64 from vector<4x8x1xf64>
      %206 = vector.insert %205, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %207 = vector.extract %204[0, 1, 0] : f64 from vector<4x8x1xf64>
      %208 = vector.insert %207, %206 [0, 1] : f64 into vector<4x8xf64>
      %209 = vector.extract %204[0, 2, 0] : f64 from vector<4x8x1xf64>
      %210 = vector.insert %209, %208 [0, 2] : f64 into vector<4x8xf64>
      %211 = vector.extract %204[0, 3, 0] : f64 from vector<4x8x1xf64>
      %212 = vector.insert %211, %210 [0, 3] : f64 into vector<4x8xf64>
      %213 = vector.extract %204[0, 4, 0] : f64 from vector<4x8x1xf64>
      %214 = vector.insert %213, %212 [0, 4] : f64 into vector<4x8xf64>
      %215 = vector.extract %204[0, 5, 0] : f64 from vector<4x8x1xf64>
      %216 = vector.insert %215, %214 [0, 5] : f64 into vector<4x8xf64>
      %217 = vector.extract %204[0, 6, 0] : f64 from vector<4x8x1xf64>
      %218 = vector.insert %217, %216 [0, 6] : f64 into vector<4x8xf64>
      %219 = vector.extract %204[0, 7, 0] : f64 from vector<4x8x1xf64>
      %220 = vector.insert %219, %218 [0, 7] : f64 into vector<4x8xf64>
      %221 = vector.extract %204[1, 0, 0] : f64 from vector<4x8x1xf64>
      %222 = vector.insert %221, %220 [1, 0] : f64 into vector<4x8xf64>
      %223 = vector.extract %204[1, 1, 0] : f64 from vector<4x8x1xf64>
      %224 = vector.insert %223, %222 [1, 1] : f64 into vector<4x8xf64>
      %225 = vector.extract %204[1, 2, 0] : f64 from vector<4x8x1xf64>
      %226 = vector.insert %225, %224 [1, 2] : f64 into vector<4x8xf64>
      %227 = vector.extract %204[1, 3, 0] : f64 from vector<4x8x1xf64>
      %228 = vector.insert %227, %226 [1, 3] : f64 into vector<4x8xf64>
      %229 = vector.extract %204[1, 4, 0] : f64 from vector<4x8x1xf64>
      %230 = vector.insert %229, %228 [1, 4] : f64 into vector<4x8xf64>
      %231 = vector.extract %204[1, 5, 0] : f64 from vector<4x8x1xf64>
      %232 = vector.insert %231, %230 [1, 5] : f64 into vector<4x8xf64>
      %233 = vector.extract %204[1, 6, 0] : f64 from vector<4x8x1xf64>
      %234 = vector.insert %233, %232 [1, 6] : f64 into vector<4x8xf64>
      %235 = vector.extract %204[1, 7, 0] : f64 from vector<4x8x1xf64>
      %236 = vector.insert %235, %234 [1, 7] : f64 into vector<4x8xf64>
      %237 = vector.extract %204[2, 0, 0] : f64 from vector<4x8x1xf64>
      %238 = vector.insert %237, %236 [2, 0] : f64 into vector<4x8xf64>
      %239 = vector.extract %204[2, 1, 0] : f64 from vector<4x8x1xf64>
      %240 = vector.insert %239, %238 [2, 1] : f64 into vector<4x8xf64>
      %241 = vector.extract %204[2, 2, 0] : f64 from vector<4x8x1xf64>
      %242 = vector.insert %241, %240 [2, 2] : f64 into vector<4x8xf64>
      %243 = vector.extract %204[2, 3, 0] : f64 from vector<4x8x1xf64>
      %244 = vector.insert %243, %242 [2, 3] : f64 into vector<4x8xf64>
      %245 = vector.extract %204[2, 4, 0] : f64 from vector<4x8x1xf64>
      %246 = vector.insert %245, %244 [2, 4] : f64 into vector<4x8xf64>
      %247 = vector.extract %204[2, 5, 0] : f64 from vector<4x8x1xf64>
      %248 = vector.insert %247, %246 [2, 5] : f64 into vector<4x8xf64>
      %249 = vector.extract %204[2, 6, 0] : f64 from vector<4x8x1xf64>
      %250 = vector.insert %249, %248 [2, 6] : f64 into vector<4x8xf64>
      %251 = vector.extract %204[2, 7, 0] : f64 from vector<4x8x1xf64>
      %252 = vector.insert %251, %250 [2, 7] : f64 into vector<4x8xf64>
      %253 = vector.extract %204[3, 0, 0] : f64 from vector<4x8x1xf64>
      %254 = vector.insert %253, %252 [3, 0] : f64 into vector<4x8xf64>
      %255 = vector.extract %204[3, 1, 0] : f64 from vector<4x8x1xf64>
      %256 = vector.insert %255, %254 [3, 1] : f64 into vector<4x8xf64>
      %257 = vector.extract %204[3, 2, 0] : f64 from vector<4x8x1xf64>
      %258 = vector.insert %257, %256 [3, 2] : f64 into vector<4x8xf64>
      %259 = vector.extract %204[3, 3, 0] : f64 from vector<4x8x1xf64>
      %260 = vector.insert %259, %258 [3, 3] : f64 into vector<4x8xf64>
      %261 = vector.extract %204[3, 4, 0] : f64 from vector<4x8x1xf64>
      %262 = vector.insert %261, %260 [3, 4] : f64 into vector<4x8xf64>
      %263 = vector.extract %204[3, 5, 0] : f64 from vector<4x8x1xf64>
      %264 = vector.insert %263, %262 [3, 5] : f64 into vector<4x8xf64>
      %265 = vector.extract %204[3, 6, 0] : f64 from vector<4x8x1xf64>
      %266 = vector.insert %265, %264 [3, 6] : f64 into vector<4x8xf64>
      %267 = vector.extract %204[3, 7, 0] : f64 from vector<4x8x1xf64>
      %268 = vector.insert %267, %266 [3, 7] : f64 into vector<4x8xf64>
      %269 = arith.addf %arg10, %268 : vector<4x8xf64>
      %270 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %271 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %272 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %273 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %274 = arith.mulf %3, %270 fastmath<contract> : vector<8xf64>
      %275 = arith.mulf %4, %271 fastmath<contract> : vector<8xf64>
      %276 = arith.addf %274, %275 fastmath<contract> : vector<8xf64>
      %277 = arith.mulf %5, %272 fastmath<contract> : vector<8xf64>
      %278 = arith.mulf %6, %273 fastmath<contract> : vector<8xf64>
      %279 = arith.addf %277, %278 fastmath<contract> : vector<8xf64>
      %280 = arith.addf %276, %279 fastmath<contract> : vector<8xf64>
      %281 = vector.extract %280[0] : f64 from vector<8xf64>
      %282 = vector.insert %281, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %283 = vector.extract %280[1] : f64 from vector<8xf64>
      %284 = vector.insert %283, %282 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %285 = vector.extract %280[2] : f64 from vector<8xf64>
      %286 = vector.insert %285, %284 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %287 = vector.extract %280[3] : f64 from vector<8xf64>
      %288 = vector.insert %287, %286 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %289 = vector.extract %280[4] : f64 from vector<8xf64>
      %290 = vector.insert %289, %288 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %291 = vector.extract %280[5] : f64 from vector<8xf64>
      %292 = vector.insert %291, %290 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.extract %280[6] : f64 from vector<8xf64>
      %294 = vector.insert %293, %292 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.extract %280[7] : f64 from vector<8xf64>
      %296 = vector.insert %295, %294 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %281, %296 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %283, %297 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %285, %298 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %287, %299 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %289, %300 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %291, %301 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %293, %302 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %295, %303 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %281, %304 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %283, %305 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %285, %306 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %287, %307 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %289, %308 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %291, %309 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %293, %310 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %295, %311 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %281, %312 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %283, %313 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %285, %314 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %316 = vector.insert %287, %315 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %317 = vector.insert %289, %316 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %318 = vector.insert %291, %317 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %319 = vector.insert %293, %318 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %320 = vector.insert %295, %319 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %321 = arith.mulf %163, %320 : vector<4x8x1xf64>
      %322 = vector.extract %321[0, 0, 0] : f64 from vector<4x8x1xf64>
      %323 = vector.insert %322, %cst_4 [0, 0] : f64 into vector<4x8xf64>
      %324 = vector.extract %321[0, 1, 0] : f64 from vector<4x8x1xf64>
      %325 = vector.insert %324, %323 [0, 1] : f64 into vector<4x8xf64>
      %326 = vector.extract %321[0, 2, 0] : f64 from vector<4x8x1xf64>
      %327 = vector.insert %326, %325 [0, 2] : f64 into vector<4x8xf64>
      %328 = vector.extract %321[0, 3, 0] : f64 from vector<4x8x1xf64>
      %329 = vector.insert %328, %327 [0, 3] : f64 into vector<4x8xf64>
      %330 = vector.extract %321[0, 4, 0] : f64 from vector<4x8x1xf64>
      %331 = vector.insert %330, %329 [0, 4] : f64 into vector<4x8xf64>
      %332 = vector.extract %321[0, 5, 0] : f64 from vector<4x8x1xf64>
      %333 = vector.insert %332, %331 [0, 5] : f64 into vector<4x8xf64>
      %334 = vector.extract %321[0, 6, 0] : f64 from vector<4x8x1xf64>
      %335 = vector.insert %334, %333 [0, 6] : f64 into vector<4x8xf64>
      %336 = vector.extract %321[0, 7, 0] : f64 from vector<4x8x1xf64>
      %337 = vector.insert %336, %335 [0, 7] : f64 into vector<4x8xf64>
      %338 = vector.extract %321[1, 0, 0] : f64 from vector<4x8x1xf64>
      %339 = vector.insert %338, %337 [1, 0] : f64 into vector<4x8xf64>
      %340 = vector.extract %321[1, 1, 0] : f64 from vector<4x8x1xf64>
      %341 = vector.insert %340, %339 [1, 1] : f64 into vector<4x8xf64>
      %342 = vector.extract %321[1, 2, 0] : f64 from vector<4x8x1xf64>
      %343 = vector.insert %342, %341 [1, 2] : f64 into vector<4x8xf64>
      %344 = vector.extract %321[1, 3, 0] : f64 from vector<4x8x1xf64>
      %345 = vector.insert %344, %343 [1, 3] : f64 into vector<4x8xf64>
      %346 = vector.extract %321[1, 4, 0] : f64 from vector<4x8x1xf64>
      %347 = vector.insert %346, %345 [1, 4] : f64 into vector<4x8xf64>
      %348 = vector.extract %321[1, 5, 0] : f64 from vector<4x8x1xf64>
      %349 = vector.insert %348, %347 [1, 5] : f64 into vector<4x8xf64>
      %350 = vector.extract %321[1, 6, 0] : f64 from vector<4x8x1xf64>
      %351 = vector.insert %350, %349 [1, 6] : f64 into vector<4x8xf64>
      %352 = vector.extract %321[1, 7, 0] : f64 from vector<4x8x1xf64>
      %353 = vector.insert %352, %351 [1, 7] : f64 into vector<4x8xf64>
      %354 = vector.extract %321[2, 0, 0] : f64 from vector<4x8x1xf64>
      %355 = vector.insert %354, %353 [2, 0] : f64 into vector<4x8xf64>
      %356 = vector.extract %321[2, 1, 0] : f64 from vector<4x8x1xf64>
      %357 = vector.insert %356, %355 [2, 1] : f64 into vector<4x8xf64>
      %358 = vector.extract %321[2, 2, 0] : f64 from vector<4x8x1xf64>
      %359 = vector.insert %358, %357 [2, 2] : f64 into vector<4x8xf64>
      %360 = vector.extract %321[2, 3, 0] : f64 from vector<4x8x1xf64>
      %361 = vector.insert %360, %359 [2, 3] : f64 into vector<4x8xf64>
      %362 = vector.extract %321[2, 4, 0] : f64 from vector<4x8x1xf64>
      %363 = vector.insert %362, %361 [2, 4] : f64 into vector<4x8xf64>
      %364 = vector.extract %321[2, 5, 0] : f64 from vector<4x8x1xf64>
      %365 = vector.insert %364, %363 [2, 5] : f64 into vector<4x8xf64>
      %366 = vector.extract %321[2, 6, 0] : f64 from vector<4x8x1xf64>
      %367 = vector.insert %366, %365 [2, 6] : f64 into vector<4x8xf64>
      %368 = vector.extract %321[2, 7, 0] : f64 from vector<4x8x1xf64>
      %369 = vector.insert %368, %367 [2, 7] : f64 into vector<4x8xf64>
      %370 = vector.extract %321[3, 0, 0] : f64 from vector<4x8x1xf64>
      %371 = vector.insert %370, %369 [3, 0] : f64 into vector<4x8xf64>
      %372 = vector.extract %321[3, 1, 0] : f64 from vector<4x8x1xf64>
      %373 = vector.insert %372, %371 [3, 1] : f64 into vector<4x8xf64>
      %374 = vector.extract %321[3, 2, 0] : f64 from vector<4x8x1xf64>
      %375 = vector.insert %374, %373 [3, 2] : f64 into vector<4x8xf64>
      %376 = vector.extract %321[3, 3, 0] : f64 from vector<4x8x1xf64>
      %377 = vector.insert %376, %375 [3, 3] : f64 into vector<4x8xf64>
      %378 = vector.extract %321[3, 4, 0] : f64 from vector<4x8x1xf64>
      %379 = vector.insert %378, %377 [3, 4] : f64 into vector<4x8xf64>
      %380 = vector.extract %321[3, 5, 0] : f64 from vector<4x8x1xf64>
      %381 = vector.insert %380, %379 [3, 5] : f64 into vector<4x8xf64>
      %382 = vector.extract %321[3, 6, 0] : f64 from vector<4x8x1xf64>
      %383 = vector.insert %382, %381 [3, 6] : f64 into vector<4x8xf64>
      %384 = vector.extract %321[3, 7, 0] : f64 from vector<4x8x1xf64>
      %385 = vector.insert %384, %383 [3, 7] : f64 into vector<4x8xf64>
      %386 = arith.addf %arg11, %385 : vector<4x8xf64>
      scf.yield %269, %386 : vector<4x8xf64>, vector<4x8xf64>
    }
    %8 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %9 = arith.mulf %7#1, %8 fastmath<contract> : vector<4x8xf64>
    %10 = vector.transfer_read %1[%c0], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %11 = vector.extract %9[0] : vector<8xf64> from vector<4x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %9[1] : vector<8xf64> from vector<4x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.extract %9[2] : vector<8xf64> from vector<4x8xf64>
    %16 = arith.addf %15, %14 : vector<8xf64>
    %17 = vector.extract %9[3] : vector<8xf64> from vector<4x8xf64>
    %18 = arith.addf %17, %16 : vector<8xf64>
    %19 = vector.reduction <add>, %18, %cst_6 : vector<8xf64> into f64
    %20 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %21 = arith.mulf %7#0, %20 fastmath<contract> : vector<4x8xf64>
    %22 = vector.transfer_read %1[%c8], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %23 = vector.extract %21[0] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %21[1] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.extract %21[2] : vector<8xf64> from vector<4x8xf64>
    %28 = arith.addf %27, %26 : vector<8xf64>
    %29 = vector.extract %21[3] : vector<8xf64> from vector<4x8xf64>
    %30 = arith.addf %29, %28 : vector<8xf64>
    %31 = vector.reduction <add>, %30, %19 : vector<8xf64> into f64
    %32 = vector.splat %arg5 : vector<4xf64>
    %33 = vector.splat %arg6 : vector<4xf64>
    %34 = vector.splat %arg7 : vector<4xf64>
    %35 = vector.splat %arg8 : vector<4xf64>
    %36 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<4x4xf64>) {
      %51 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %52 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %53 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %54 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %55 = arith.mulf %32, %51 fastmath<contract> : vector<4xf64>
      %56 = arith.mulf %33, %52 fastmath<contract> : vector<4xf64>
      %57 = arith.addf %55, %56 fastmath<contract> : vector<4xf64>
      %58 = arith.mulf %34, %53 fastmath<contract> : vector<4xf64>
      %59 = arith.mulf %35, %54 fastmath<contract> : vector<4xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<4xf64>
      %61 = arith.addf %57, %60 fastmath<contract> : vector<4xf64>
      %62 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %63 = vector.extract %62[0] : vector<1xf64> from vector<4x1xf64>
      %64 = vector.insert_strided_slice %63, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.extract %62[1] : vector<1xf64> from vector<4x1xf64>
      %66 = vector.insert_strided_slice %65, %64 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.extract %62[2] : vector<1xf64> from vector<4x1xf64>
      %68 = vector.insert_strided_slice %67, %66 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.extract %62[3] : vector<1xf64> from vector<4x1xf64>
      %70 = vector.insert_strided_slice %69, %68 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %63, %70 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %65, %71 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %67, %72 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %69, %73 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %63, %74 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %65, %75 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.insert_strided_slice %67, %76 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %78 = vector.insert_strided_slice %69, %77 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %79 = vector.insert_strided_slice %63, %78 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %80 = vector.insert_strided_slice %65, %79 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %81 = vector.insert_strided_slice %67, %80 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %82 = vector.insert_strided_slice %69, %81 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %83 = vector.shuffle %82, %82 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %84 = vector.extract_strided_slice %83 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %86 = vector.extract_strided_slice %83 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %88 = vector.extract_strided_slice %83 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %90 = vector.extract_strided_slice %83 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %92 = vector.extract_strided_slice %83 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %94 = vector.extract_strided_slice %83 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %96 = vector.extract_strided_slice %83 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %98 = vector.extract_strided_slice %83 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %100 = vector.extract_strided_slice %83 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %102 = vector.extract_strided_slice %83 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %104 = vector.extract_strided_slice %83 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %106 = vector.extract_strided_slice %83 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %108 = vector.extract_strided_slice %83 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %110 = vector.extract_strided_slice %83 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %111 = vector.insert %110, %109 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %112 = vector.extract_strided_slice %83 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %113 = vector.insert %112, %111 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %114 = vector.extract_strided_slice %83 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %115 = vector.insert %114, %113 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %116 = vector.extract %61[0] : f64 from vector<4xf64>
      %117 = vector.insert %116, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %118 = vector.extract %61[1] : f64 from vector<4xf64>
      %119 = vector.insert %118, %117 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %120 = vector.extract %61[2] : f64 from vector<4xf64>
      %121 = vector.insert %120, %119 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %122 = vector.extract %61[3] : f64 from vector<4xf64>
      %123 = vector.insert %122, %121 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.insert %116, %123 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %125 = vector.insert %118, %124 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %120, %125 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %122, %126 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %116, %127 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %118, %128 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %130 = vector.insert %120, %129 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %131 = vector.insert %122, %130 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %132 = vector.insert %116, %131 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %133 = vector.insert %118, %132 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %134 = vector.insert %120, %133 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %135 = vector.insert %122, %134 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %136 = arith.mulf %115, %135 : vector<4x4x1xf64>
      %137 = vector.extract %136[0, 0, 0] : f64 from vector<4x4x1xf64>
      %138 = vector.insert %137, %cst_3 [0, 0] : f64 into vector<4x4xf64>
      %139 = vector.extract %136[0, 1, 0] : f64 from vector<4x4x1xf64>
      %140 = vector.insert %139, %138 [0, 1] : f64 into vector<4x4xf64>
      %141 = vector.extract %136[0, 2, 0] : f64 from vector<4x4x1xf64>
      %142 = vector.insert %141, %140 [0, 2] : f64 into vector<4x4xf64>
      %143 = vector.extract %136[0, 3, 0] : f64 from vector<4x4x1xf64>
      %144 = vector.insert %143, %142 [0, 3] : f64 into vector<4x4xf64>
      %145 = vector.extract %136[1, 0, 0] : f64 from vector<4x4x1xf64>
      %146 = vector.insert %145, %144 [1, 0] : f64 into vector<4x4xf64>
      %147 = vector.extract %136[1, 1, 0] : f64 from vector<4x4x1xf64>
      %148 = vector.insert %147, %146 [1, 1] : f64 into vector<4x4xf64>
      %149 = vector.extract %136[1, 2, 0] : f64 from vector<4x4x1xf64>
      %150 = vector.insert %149, %148 [1, 2] : f64 into vector<4x4xf64>
      %151 = vector.extract %136[1, 3, 0] : f64 from vector<4x4x1xf64>
      %152 = vector.insert %151, %150 [1, 3] : f64 into vector<4x4xf64>
      %153 = vector.extract %136[2, 0, 0] : f64 from vector<4x4x1xf64>
      %154 = vector.insert %153, %152 [2, 0] : f64 into vector<4x4xf64>
      %155 = vector.extract %136[2, 1, 0] : f64 from vector<4x4x1xf64>
      %156 = vector.insert %155, %154 [2, 1] : f64 into vector<4x4xf64>
      %157 = vector.extract %136[2, 2, 0] : f64 from vector<4x4x1xf64>
      %158 = vector.insert %157, %156 [2, 2] : f64 into vector<4x4xf64>
      %159 = vector.extract %136[2, 3, 0] : f64 from vector<4x4x1xf64>
      %160 = vector.insert %159, %158 [2, 3] : f64 into vector<4x4xf64>
      %161 = vector.extract %136[3, 0, 0] : f64 from vector<4x4x1xf64>
      %162 = vector.insert %161, %160 [3, 0] : f64 into vector<4x4xf64>
      %163 = vector.extract %136[3, 1, 0] : f64 from vector<4x4x1xf64>
      %164 = vector.insert %163, %162 [3, 1] : f64 into vector<4x4xf64>
      %165 = vector.extract %136[3, 2, 0] : f64 from vector<4x4x1xf64>
      %166 = vector.insert %165, %164 [3, 2] : f64 into vector<4x4xf64>
      %167 = vector.extract %136[3, 3, 0] : f64 from vector<4x4x1xf64>
      %168 = vector.insert %167, %166 [3, 3] : f64 into vector<4x4xf64>
      %169 = arith.addf %arg10, %168 : vector<4x4xf64>
      scf.yield %169 : vector<4x4xf64>
    }
    %37 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x4xf64>
    %38 = arith.mulf %36, %37 fastmath<contract> : vector<4x4xf64>
    %39 = vector.transfer_read %1[%c16], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<4xf64>
    %40 = vector.extract %38[0] : vector<4xf64> from vector<4x4xf64>
    %41 = arith.addf %40, %39 : vector<4xf64>
    %42 = vector.extract %38[1] : vector<4xf64> from vector<4x4xf64>
    %43 = arith.addf %42, %41 : vector<4xf64>
    %44 = vector.extract %38[2] : vector<4xf64> from vector<4x4xf64>
    %45 = arith.addf %44, %43 : vector<4xf64>
    %46 = vector.extract %38[3] : vector<4xf64> from vector<4x4xf64>
    %47 = arith.addf %46, %45 : vector<4xf64>
    %48 = vector.reduction <add>, %47, %31 : vector<4xf64> into f64
    %49 = vector.splat %48 : vector<f64>
    %50 = vector.transfer_write %49, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %50[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_core_b1_full_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: tensor<2x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x20xf64>, f64) attributes {pilot.pattern = "contraction_2cons"} {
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
    %0 = tensor.empty() : tensor<20xf64>
    %1 = vector.transfer_write %cst_5, %0[%c0] {in_bounds = [true]} : vector<20xf64>, tensor<20xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg6 : vector<8xf64>
    %4 = vector.splat %arg7 : vector<8xf64>
    %5 = vector.splat %arg8 : vector<8xf64>
    %6 = vector.splat %arg9 : vector<8xf64>
    %7:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4, %arg13 = %cst_4) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %47 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %48 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %50 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %51 = arith.mulf %3, %47 fastmath<contract> : vector<8xf64>
      %52 = arith.mulf %4, %48 fastmath<contract> : vector<8xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<8xf64>
      %54 = arith.mulf %5, %49 fastmath<contract> : vector<8xf64>
      %55 = arith.mulf %6, %50 fastmath<contract> : vector<8xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<8xf64>
      %57 = arith.addf %53, %56 fastmath<contract> : vector<8xf64>
      %58 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %59 = vector.extract %58[0] : vector<1xf64> from vector<2x1xf64>
      %60 = vector.insert_strided_slice %59, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.extract %58[1] : vector<1xf64> from vector<2x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %59, %62 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %61, %63 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %59, %64 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %61, %65 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %59, %66 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %61, %67 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %59, %68 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %61, %69 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %59, %70 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %61, %71 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %59, %72 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %61, %73 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %59, %74 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %61, %75 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.shuffle %76, %76 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %78 = vector.extract_strided_slice %77 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %cst_1 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %77 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %77 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %77 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %77 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %77 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %77 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %77 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %77 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %77 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract_strided_slice %77 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %100 = vector.extract_strided_slice %77 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %102 = vector.extract_strided_slice %77 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %103 = vector.insert %102, %101 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %104 = vector.extract_strided_slice %77 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %105 = vector.insert %104, %103 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %106 = vector.extract_strided_slice %77 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %107 = vector.insert %106, %105 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %108 = vector.extract_strided_slice %77 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %109 = vector.insert %108, %107 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %110 = vector.extract %57[0] : f64 from vector<8xf64>
      %111 = vector.insert %110, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %57[1] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.extract %57[2] : f64 from vector<8xf64>
      %115 = vector.insert %114, %113 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.extract %57[3] : f64 from vector<8xf64>
      %117 = vector.insert %116, %115 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.extract %57[4] : f64 from vector<8xf64>
      %119 = vector.insert %118, %117 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.extract %57[5] : f64 from vector<8xf64>
      %121 = vector.insert %120, %119 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.extract %57[6] : f64 from vector<8xf64>
      %123 = vector.insert %122, %121 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.extract %57[7] : f64 from vector<8xf64>
      %125 = vector.insert %124, %123 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %126 = vector.insert %110, %125 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %127 = vector.insert %112, %126 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %128 = vector.insert %114, %127 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %129 = vector.insert %116, %128 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %130 = vector.insert %118, %129 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %131 = vector.insert %120, %130 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %132 = vector.insert %122, %131 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %133 = vector.insert %124, %132 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %134 = arith.mulf %109, %133 : vector<2x8x1xf64>
      %135 = vector.extract %134[0, 0, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %137 = vector.extract %134[0, 1, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 1] : f64 into vector<2x8xf64>
      %139 = vector.extract %134[0, 2, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [0, 2] : f64 into vector<2x8xf64>
      %141 = vector.extract %134[0, 3, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [0, 3] : f64 into vector<2x8xf64>
      %143 = vector.extract %134[0, 4, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [0, 4] : f64 into vector<2x8xf64>
      %145 = vector.extract %134[0, 5, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [0, 5] : f64 into vector<2x8xf64>
      %147 = vector.extract %134[0, 6, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [0, 6] : f64 into vector<2x8xf64>
      %149 = vector.extract %134[0, 7, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [0, 7] : f64 into vector<2x8xf64>
      %151 = vector.extract %134[1, 0, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 0] : f64 into vector<2x8xf64>
      %153 = vector.extract %134[1, 1, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 1] : f64 into vector<2x8xf64>
      %155 = vector.extract %134[1, 2, 0] : f64 from vector<2x8x1xf64>
      %156 = vector.insert %155, %154 [1, 2] : f64 into vector<2x8xf64>
      %157 = vector.extract %134[1, 3, 0] : f64 from vector<2x8x1xf64>
      %158 = vector.insert %157, %156 [1, 3] : f64 into vector<2x8xf64>
      %159 = vector.extract %134[1, 4, 0] : f64 from vector<2x8x1xf64>
      %160 = vector.insert %159, %158 [1, 4] : f64 into vector<2x8xf64>
      %161 = vector.extract %134[1, 5, 0] : f64 from vector<2x8x1xf64>
      %162 = vector.insert %161, %160 [1, 5] : f64 into vector<2x8xf64>
      %163 = vector.extract %134[1, 6, 0] : f64 from vector<2x8x1xf64>
      %164 = vector.insert %163, %162 [1, 6] : f64 into vector<2x8xf64>
      %165 = vector.extract %134[1, 7, 0] : f64 from vector<2x8x1xf64>
      %166 = vector.insert %165, %164 [1, 7] : f64 into vector<2x8xf64>
      %167 = arith.addf %arg12, %166 : vector<2x8xf64>
      %168 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %169 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %170 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %171 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %172 = arith.mulf %3, %168 fastmath<contract> : vector<8xf64>
      %173 = arith.mulf %4, %169 fastmath<contract> : vector<8xf64>
      %174 = arith.addf %172, %173 fastmath<contract> : vector<8xf64>
      %175 = arith.mulf %5, %170 fastmath<contract> : vector<8xf64>
      %176 = arith.mulf %6, %171 fastmath<contract> : vector<8xf64>
      %177 = arith.addf %175, %176 fastmath<contract> : vector<8xf64>
      %178 = arith.addf %174, %177 fastmath<contract> : vector<8xf64>
      %179 = vector.extract %178[0] : f64 from vector<8xf64>
      %180 = vector.insert %179, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.extract %178[1] : f64 from vector<8xf64>
      %182 = vector.insert %181, %180 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.extract %178[2] : f64 from vector<8xf64>
      %184 = vector.insert %183, %182 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.extract %178[3] : f64 from vector<8xf64>
      %186 = vector.insert %185, %184 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.extract %178[4] : f64 from vector<8xf64>
      %188 = vector.insert %187, %186 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.extract %178[5] : f64 from vector<8xf64>
      %190 = vector.insert %189, %188 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.extract %178[6] : f64 from vector<8xf64>
      %192 = vector.insert %191, %190 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.extract %178[7] : f64 from vector<8xf64>
      %194 = vector.insert %193, %192 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %195 = vector.insert %179, %194 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %196 = vector.insert %181, %195 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %197 = vector.insert %183, %196 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %198 = vector.insert %185, %197 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %199 = vector.insert %187, %198 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %200 = vector.insert %189, %199 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %201 = vector.insert %191, %200 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %202 = vector.insert %193, %201 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %203 = arith.mulf %109, %202 : vector<2x8x1xf64>
      %204 = vector.extract %203[0, 0, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %206 = vector.extract %203[0, 1, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [0, 1] : f64 into vector<2x8xf64>
      %208 = vector.extract %203[0, 2, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [0, 2] : f64 into vector<2x8xf64>
      %210 = vector.extract %203[0, 3, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [0, 3] : f64 into vector<2x8xf64>
      %212 = vector.extract %203[0, 4, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [0, 4] : f64 into vector<2x8xf64>
      %214 = vector.extract %203[0, 5, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [0, 5] : f64 into vector<2x8xf64>
      %216 = vector.extract %203[0, 6, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [0, 6] : f64 into vector<2x8xf64>
      %218 = vector.extract %203[0, 7, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [0, 7] : f64 into vector<2x8xf64>
      %220 = vector.extract %203[1, 0, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 0] : f64 into vector<2x8xf64>
      %222 = vector.extract %203[1, 1, 0] : f64 from vector<2x8x1xf64>
      %223 = vector.insert %222, %221 [1, 1] : f64 into vector<2x8xf64>
      %224 = vector.extract %203[1, 2, 0] : f64 from vector<2x8x1xf64>
      %225 = vector.insert %224, %223 [1, 2] : f64 into vector<2x8xf64>
      %226 = vector.extract %203[1, 3, 0] : f64 from vector<2x8x1xf64>
      %227 = vector.insert %226, %225 [1, 3] : f64 into vector<2x8xf64>
      %228 = vector.extract %203[1, 4, 0] : f64 from vector<2x8x1xf64>
      %229 = vector.insert %228, %227 [1, 4] : f64 into vector<2x8xf64>
      %230 = vector.extract %203[1, 5, 0] : f64 from vector<2x8x1xf64>
      %231 = vector.insert %230, %229 [1, 5] : f64 into vector<2x8xf64>
      %232 = vector.extract %203[1, 6, 0] : f64 from vector<2x8x1xf64>
      %233 = vector.insert %232, %231 [1, 6] : f64 into vector<2x8xf64>
      %234 = vector.extract %203[1, 7, 0] : f64 from vector<2x8x1xf64>
      %235 = vector.insert %234, %233 [1, 7] : f64 into vector<2x8xf64>
      %236 = arith.addf %arg13, %235 : vector<2x8xf64>
      scf.yield %167, %236 : vector<2x8xf64>, vector<2x8xf64>
    }
    %8 = vector.splat %arg10 : vector<2x8xf64>
    %9 = arith.mulf %8, %7#1 : vector<2x8xf64>
    %10 = vector.transfer_write %9, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x20xf64>
    %11 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %12 = arith.mulf %7#1, %11 fastmath<contract> : vector<2x8xf64>
    %13 = vector.transfer_read %1[%c0], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %14 = vector.extract %12[0] : vector<8xf64> from vector<2x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.extract %12[1] : vector<8xf64> from vector<2x8xf64>
    %17 = arith.addf %16, %15 : vector<8xf64>
    %18 = vector.reduction <add>, %17, %cst_6 : vector<8xf64> into f64
    %19 = arith.mulf %8, %7#0 : vector<2x8xf64>
    %20 = vector.transfer_write %19, %10[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x20xf64>
    %21 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %22 = arith.mulf %7#0, %21 fastmath<contract> : vector<2x8xf64>
    %23 = vector.transfer_read %1[%c8], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %24 = vector.extract %22[0] : vector<8xf64> from vector<2x8xf64>
    %25 = arith.addf %24, %23 : vector<8xf64>
    %26 = vector.extract %22[1] : vector<8xf64> from vector<2x8xf64>
    %27 = arith.addf %26, %25 : vector<8xf64>
    %28 = vector.reduction <add>, %27, %18 : vector<8xf64> into f64
    %29 = vector.splat %arg6 : vector<4xf64>
    %30 = vector.splat %arg7 : vector<4xf64>
    %31 = vector.splat %arg8 : vector<4xf64>
    %32 = vector.splat %arg9 : vector<4xf64>
    %33 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<2x4xf64>) {
      %47 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %48 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %49 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %50 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %51 = arith.mulf %29, %47 fastmath<contract> : vector<4xf64>
      %52 = arith.mulf %30, %48 fastmath<contract> : vector<4xf64>
      %53 = arith.addf %51, %52 fastmath<contract> : vector<4xf64>
      %54 = arith.mulf %31, %49 fastmath<contract> : vector<4xf64>
      %55 = arith.mulf %32, %50 fastmath<contract> : vector<4xf64>
      %56 = arith.addf %54, %55 fastmath<contract> : vector<4xf64>
      %57 = arith.addf %53, %56 fastmath<contract> : vector<4xf64>
      %58 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %59 = vector.extract %58[0] : vector<1xf64> from vector<2x1xf64>
      %60 = vector.insert_strided_slice %59, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %61 = vector.extract %58[1] : vector<1xf64> from vector<2x1xf64>
      %62 = vector.insert_strided_slice %61, %60 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %63 = vector.insert_strided_slice %59, %62 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %64 = vector.insert_strided_slice %61, %63 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %65 = vector.insert_strided_slice %59, %64 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %66 = vector.insert_strided_slice %61, %65 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %67 = vector.insert_strided_slice %59, %66 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %68 = vector.insert_strided_slice %61, %67 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %69 = vector.shuffle %68, %68 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %70 = vector.extract_strided_slice %69 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %71 = vector.insert %70, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %72 = vector.extract_strided_slice %69 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %74 = vector.extract_strided_slice %69 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %76 = vector.extract_strided_slice %69 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %78 = vector.extract_strided_slice %69 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %80 = vector.extract_strided_slice %69 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %82 = vector.extract_strided_slice %69 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %84 = vector.extract_strided_slice %69 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %86 = vector.extract %57[0] : f64 from vector<4xf64>
      %87 = vector.insert %86, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %88 = vector.extract %57[1] : f64 from vector<4xf64>
      %89 = vector.insert %88, %87 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %90 = vector.extract %57[2] : f64 from vector<4xf64>
      %91 = vector.insert %90, %89 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %92 = vector.extract %57[3] : f64 from vector<4xf64>
      %93 = vector.insert %92, %91 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %94 = vector.insert %86, %93 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %95 = vector.insert %88, %94 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %96 = vector.insert %90, %95 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %97 = vector.insert %92, %96 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %98 = arith.mulf %85, %97 : vector<2x4x1xf64>
      %99 = vector.extract %98[0, 0, 0] : f64 from vector<2x4x1xf64>
      %100 = vector.insert %99, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %101 = vector.extract %98[0, 1, 0] : f64 from vector<2x4x1xf64>
      %102 = vector.insert %101, %100 [0, 1] : f64 into vector<2x4xf64>
      %103 = vector.extract %98[0, 2, 0] : f64 from vector<2x4x1xf64>
      %104 = vector.insert %103, %102 [0, 2] : f64 into vector<2x4xf64>
      %105 = vector.extract %98[0, 3, 0] : f64 from vector<2x4x1xf64>
      %106 = vector.insert %105, %104 [0, 3] : f64 into vector<2x4xf64>
      %107 = vector.extract %98[1, 0, 0] : f64 from vector<2x4x1xf64>
      %108 = vector.insert %107, %106 [1, 0] : f64 into vector<2x4xf64>
      %109 = vector.extract %98[1, 1, 0] : f64 from vector<2x4x1xf64>
      %110 = vector.insert %109, %108 [1, 1] : f64 into vector<2x4xf64>
      %111 = vector.extract %98[1, 2, 0] : f64 from vector<2x4x1xf64>
      %112 = vector.insert %111, %110 [1, 2] : f64 into vector<2x4xf64>
      %113 = vector.extract %98[1, 3, 0] : f64 from vector<2x4x1xf64>
      %114 = vector.insert %113, %112 [1, 3] : f64 into vector<2x4xf64>
      %115 = arith.addf %arg12, %114 : vector<2x4xf64>
      scf.yield %115 : vector<2x4xf64>
    }
    %34 = vector.splat %arg10 : vector<2x4xf64>
    %35 = arith.mulf %34, %33 : vector<2x4xf64>
    %36 = vector.transfer_write %35, %20[%c0, %c16] {in_bounds = [true, true]} : vector<2x4xf64>, tensor<2x20xf64>
    %37 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x4xf64>
    %38 = arith.mulf %33, %37 fastmath<contract> : vector<2x4xf64>
    %39 = vector.transfer_read %1[%c16], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<4xf64>
    %40 = vector.extract %38[0] : vector<4xf64> from vector<2x4xf64>
    %41 = arith.addf %40, %39 : vector<4xf64>
    %42 = vector.extract %38[1] : vector<4xf64> from vector<2x4xf64>
    %43 = arith.addf %42, %41 : vector<4xf64>
    %44 = vector.reduction <add>, %43, %28 : vector<4xf64> into f64
    %45 = vector.splat %44 : vector<f64>
    %46 = vector.transfer_write %45, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %46[] : tensor<f64>
    return %36, %extracted : tensor<2x20xf64>, f64
  }
  func.func @vdw_core_b1_eo_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 attributes {pilot.pattern = "contraction_1cons"} {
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
    %0 = tensor.empty() : tensor<20xf64>
    %1 = vector.transfer_write %cst_5, %0[%c0] {in_bounds = [true]} : vector<20xf64>, tensor<20xf64>
    %2 = tensor.empty() : tensor<f64>
    %3 = vector.splat %arg5 : vector<8xf64>
    %4 = vector.splat %arg6 : vector<8xf64>
    %5 = vector.splat %arg7 : vector<8xf64>
    %6 = vector.splat %arg8 : vector<8xf64>
    %7:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4, %arg11 = %cst_4) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %39 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %40 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %41 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %42 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %43 = arith.mulf %3, %39 fastmath<contract> : vector<8xf64>
      %44 = arith.mulf %4, %40 fastmath<contract> : vector<8xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<8xf64>
      %46 = arith.mulf %5, %41 fastmath<contract> : vector<8xf64>
      %47 = arith.mulf %6, %42 fastmath<contract> : vector<8xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<8xf64>
      %49 = arith.addf %45, %48 fastmath<contract> : vector<8xf64>
      %50 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %51 = vector.extract %50[0] : vector<1xf64> from vector<2x1xf64>
      %52 = vector.insert_strided_slice %51, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.extract %50[1] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %52 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %51, %54 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %53, %55 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %51, %56 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %53, %57 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %51, %58 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %53, %59 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %51, %60 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %53, %61 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %51, %62 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.insert_strided_slice %53, %63 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %65 = vector.insert_strided_slice %51, %64 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %53, %65 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %51, %66 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %53, %67 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.shuffle %68, %68 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %70 = vector.extract_strided_slice %69 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %71 = vector.insert %70, %cst_1 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %72 = vector.extract_strided_slice %69 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %74 = vector.extract_strided_slice %69 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %76 = vector.extract_strided_slice %69 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %78 = vector.extract_strided_slice %69 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %79 = vector.insert %78, %77 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %80 = vector.extract_strided_slice %69 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %81 = vector.insert %80, %79 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %82 = vector.extract_strided_slice %69 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %83 = vector.insert %82, %81 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %84 = vector.extract_strided_slice %69 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %85 = vector.insert %84, %83 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %86 = vector.extract_strided_slice %69 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %87 = vector.insert %86, %85 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %88 = vector.extract_strided_slice %69 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %89 = vector.insert %88, %87 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %90 = vector.extract_strided_slice %69 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %91 = vector.insert %90, %89 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %92 = vector.extract_strided_slice %69 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %93 = vector.insert %92, %91 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %94 = vector.extract_strided_slice %69 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %95 = vector.insert %94, %93 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %96 = vector.extract_strided_slice %69 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %97 = vector.insert %96, %95 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %98 = vector.extract_strided_slice %69 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %99 = vector.insert %98, %97 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %100 = vector.extract_strided_slice %69 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %101 = vector.insert %100, %99 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %102 = vector.extract %49[0] : f64 from vector<8xf64>
      %103 = vector.insert %102, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %104 = vector.extract %49[1] : f64 from vector<8xf64>
      %105 = vector.insert %104, %103 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %106 = vector.extract %49[2] : f64 from vector<8xf64>
      %107 = vector.insert %106, %105 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %108 = vector.extract %49[3] : f64 from vector<8xf64>
      %109 = vector.insert %108, %107 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %110 = vector.extract %49[4] : f64 from vector<8xf64>
      %111 = vector.insert %110, %109 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %112 = vector.extract %49[5] : f64 from vector<8xf64>
      %113 = vector.insert %112, %111 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.extract %49[6] : f64 from vector<8xf64>
      %115 = vector.insert %114, %113 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.extract %49[7] : f64 from vector<8xf64>
      %117 = vector.insert %116, %115 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %102, %117 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %104, %118 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %106, %119 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %121 = vector.insert %108, %120 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %122 = vector.insert %110, %121 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %123 = vector.insert %112, %122 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %124 = vector.insert %114, %123 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %125 = vector.insert %116, %124 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %126 = arith.mulf %101, %125 : vector<2x8x1xf64>
      %127 = vector.extract %126[0, 0, 0] : f64 from vector<2x8x1xf64>
      %128 = vector.insert %127, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %129 = vector.extract %126[0, 1, 0] : f64 from vector<2x8x1xf64>
      %130 = vector.insert %129, %128 [0, 1] : f64 into vector<2x8xf64>
      %131 = vector.extract %126[0, 2, 0] : f64 from vector<2x8x1xf64>
      %132 = vector.insert %131, %130 [0, 2] : f64 into vector<2x8xf64>
      %133 = vector.extract %126[0, 3, 0] : f64 from vector<2x8x1xf64>
      %134 = vector.insert %133, %132 [0, 3] : f64 into vector<2x8xf64>
      %135 = vector.extract %126[0, 4, 0] : f64 from vector<2x8x1xf64>
      %136 = vector.insert %135, %134 [0, 4] : f64 into vector<2x8xf64>
      %137 = vector.extract %126[0, 5, 0] : f64 from vector<2x8x1xf64>
      %138 = vector.insert %137, %136 [0, 5] : f64 into vector<2x8xf64>
      %139 = vector.extract %126[0, 6, 0] : f64 from vector<2x8x1xf64>
      %140 = vector.insert %139, %138 [0, 6] : f64 into vector<2x8xf64>
      %141 = vector.extract %126[0, 7, 0] : f64 from vector<2x8x1xf64>
      %142 = vector.insert %141, %140 [0, 7] : f64 into vector<2x8xf64>
      %143 = vector.extract %126[1, 0, 0] : f64 from vector<2x8x1xf64>
      %144 = vector.insert %143, %142 [1, 0] : f64 into vector<2x8xf64>
      %145 = vector.extract %126[1, 1, 0] : f64 from vector<2x8x1xf64>
      %146 = vector.insert %145, %144 [1, 1] : f64 into vector<2x8xf64>
      %147 = vector.extract %126[1, 2, 0] : f64 from vector<2x8x1xf64>
      %148 = vector.insert %147, %146 [1, 2] : f64 into vector<2x8xf64>
      %149 = vector.extract %126[1, 3, 0] : f64 from vector<2x8x1xf64>
      %150 = vector.insert %149, %148 [1, 3] : f64 into vector<2x8xf64>
      %151 = vector.extract %126[1, 4, 0] : f64 from vector<2x8x1xf64>
      %152 = vector.insert %151, %150 [1, 4] : f64 into vector<2x8xf64>
      %153 = vector.extract %126[1, 5, 0] : f64 from vector<2x8x1xf64>
      %154 = vector.insert %153, %152 [1, 5] : f64 into vector<2x8xf64>
      %155 = vector.extract %126[1, 6, 0] : f64 from vector<2x8x1xf64>
      %156 = vector.insert %155, %154 [1, 6] : f64 into vector<2x8xf64>
      %157 = vector.extract %126[1, 7, 0] : f64 from vector<2x8x1xf64>
      %158 = vector.insert %157, %156 [1, 7] : f64 into vector<2x8xf64>
      %159 = arith.addf %arg10, %158 : vector<2x8xf64>
      %160 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %161 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %162 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %163 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %164 = arith.mulf %3, %160 fastmath<contract> : vector<8xf64>
      %165 = arith.mulf %4, %161 fastmath<contract> : vector<8xf64>
      %166 = arith.addf %164, %165 fastmath<contract> : vector<8xf64>
      %167 = arith.mulf %5, %162 fastmath<contract> : vector<8xf64>
      %168 = arith.mulf %6, %163 fastmath<contract> : vector<8xf64>
      %169 = arith.addf %167, %168 fastmath<contract> : vector<8xf64>
      %170 = arith.addf %166, %169 fastmath<contract> : vector<8xf64>
      %171 = vector.extract %170[0] : f64 from vector<8xf64>
      %172 = vector.insert %171, %cst_1 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %173 = vector.extract %170[1] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %175 = vector.extract %170[2] : f64 from vector<8xf64>
      %176 = vector.insert %175, %174 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %177 = vector.extract %170[3] : f64 from vector<8xf64>
      %178 = vector.insert %177, %176 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %179 = vector.extract %170[4] : f64 from vector<8xf64>
      %180 = vector.insert %179, %178 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %181 = vector.extract %170[5] : f64 from vector<8xf64>
      %182 = vector.insert %181, %180 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.extract %170[6] : f64 from vector<8xf64>
      %184 = vector.insert %183, %182 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.extract %170[7] : f64 from vector<8xf64>
      %186 = vector.insert %185, %184 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %171, %186 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %173, %187 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %175, %188 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %190 = vector.insert %177, %189 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %191 = vector.insert %179, %190 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %192 = vector.insert %181, %191 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %193 = vector.insert %183, %192 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %194 = vector.insert %185, %193 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %195 = arith.mulf %101, %194 : vector<2x8x1xf64>
      %196 = vector.extract %195[0, 0, 0] : f64 from vector<2x8x1xf64>
      %197 = vector.insert %196, %cst_4 [0, 0] : f64 into vector<2x8xf64>
      %198 = vector.extract %195[0, 1, 0] : f64 from vector<2x8x1xf64>
      %199 = vector.insert %198, %197 [0, 1] : f64 into vector<2x8xf64>
      %200 = vector.extract %195[0, 2, 0] : f64 from vector<2x8x1xf64>
      %201 = vector.insert %200, %199 [0, 2] : f64 into vector<2x8xf64>
      %202 = vector.extract %195[0, 3, 0] : f64 from vector<2x8x1xf64>
      %203 = vector.insert %202, %201 [0, 3] : f64 into vector<2x8xf64>
      %204 = vector.extract %195[0, 4, 0] : f64 from vector<2x8x1xf64>
      %205 = vector.insert %204, %203 [0, 4] : f64 into vector<2x8xf64>
      %206 = vector.extract %195[0, 5, 0] : f64 from vector<2x8x1xf64>
      %207 = vector.insert %206, %205 [0, 5] : f64 into vector<2x8xf64>
      %208 = vector.extract %195[0, 6, 0] : f64 from vector<2x8x1xf64>
      %209 = vector.insert %208, %207 [0, 6] : f64 into vector<2x8xf64>
      %210 = vector.extract %195[0, 7, 0] : f64 from vector<2x8x1xf64>
      %211 = vector.insert %210, %209 [0, 7] : f64 into vector<2x8xf64>
      %212 = vector.extract %195[1, 0, 0] : f64 from vector<2x8x1xf64>
      %213 = vector.insert %212, %211 [1, 0] : f64 into vector<2x8xf64>
      %214 = vector.extract %195[1, 1, 0] : f64 from vector<2x8x1xf64>
      %215 = vector.insert %214, %213 [1, 1] : f64 into vector<2x8xf64>
      %216 = vector.extract %195[1, 2, 0] : f64 from vector<2x8x1xf64>
      %217 = vector.insert %216, %215 [1, 2] : f64 into vector<2x8xf64>
      %218 = vector.extract %195[1, 3, 0] : f64 from vector<2x8x1xf64>
      %219 = vector.insert %218, %217 [1, 3] : f64 into vector<2x8xf64>
      %220 = vector.extract %195[1, 4, 0] : f64 from vector<2x8x1xf64>
      %221 = vector.insert %220, %219 [1, 4] : f64 into vector<2x8xf64>
      %222 = vector.extract %195[1, 5, 0] : f64 from vector<2x8x1xf64>
      %223 = vector.insert %222, %221 [1, 5] : f64 into vector<2x8xf64>
      %224 = vector.extract %195[1, 6, 0] : f64 from vector<2x8x1xf64>
      %225 = vector.insert %224, %223 [1, 6] : f64 into vector<2x8xf64>
      %226 = vector.extract %195[1, 7, 0] : f64 from vector<2x8x1xf64>
      %227 = vector.insert %226, %225 [1, 7] : f64 into vector<2x8xf64>
      %228 = arith.addf %arg11, %227 : vector<2x8xf64>
      scf.yield %159, %228 : vector<2x8xf64>, vector<2x8xf64>
    }
    %8 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %9 = arith.mulf %7#1, %8 fastmath<contract> : vector<2x8xf64>
    %10 = vector.transfer_read %1[%c0], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %11 = vector.extract %9[0] : vector<8xf64> from vector<2x8xf64>
    %12 = arith.addf %11, %10 : vector<8xf64>
    %13 = vector.extract %9[1] : vector<8xf64> from vector<2x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.reduction <add>, %14, %cst_6 : vector<8xf64> into f64
    %16 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %17 = arith.mulf %7#0, %16 fastmath<contract> : vector<2x8xf64>
    %18 = vector.transfer_read %1[%c8], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<8xf64>
    %19 = vector.extract %17[0] : vector<8xf64> from vector<2x8xf64>
    %20 = arith.addf %19, %18 : vector<8xf64>
    %21 = vector.extract %17[1] : vector<8xf64> from vector<2x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.reduction <add>, %22, %15 : vector<8xf64> into f64
    %24 = vector.splat %arg5 : vector<4xf64>
    %25 = vector.splat %arg6 : vector<4xf64>
    %26 = vector.splat %arg7 : vector<4xf64>
    %27 = vector.splat %arg8 : vector<4xf64>
    %28 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<2x4xf64>) {
      %39 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %40 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %41 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %42 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %43 = arith.mulf %24, %39 fastmath<contract> : vector<4xf64>
      %44 = arith.mulf %25, %40 fastmath<contract> : vector<4xf64>
      %45 = arith.addf %43, %44 fastmath<contract> : vector<4xf64>
      %46 = arith.mulf %26, %41 fastmath<contract> : vector<4xf64>
      %47 = arith.mulf %27, %42 fastmath<contract> : vector<4xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<4xf64>
      %49 = arith.addf %45, %48 fastmath<contract> : vector<4xf64>
      %50 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %51 = vector.extract %50[0] : vector<1xf64> from vector<2x1xf64>
      %52 = vector.insert_strided_slice %51, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %53 = vector.extract %50[1] : vector<1xf64> from vector<2x1xf64>
      %54 = vector.insert_strided_slice %53, %52 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.insert_strided_slice %51, %54 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %56 = vector.insert_strided_slice %53, %55 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %57 = vector.insert_strided_slice %51, %56 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.insert_strided_slice %53, %57 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %59 = vector.insert_strided_slice %51, %58 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %60 = vector.insert_strided_slice %53, %59 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %61 = vector.shuffle %60, %60 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %62 = vector.extract_strided_slice %61 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %63 = vector.insert %62, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %64 = vector.extract_strided_slice %61 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %65 = vector.insert %64, %63 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %66 = vector.extract_strided_slice %61 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %67 = vector.insert %66, %65 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %68 = vector.extract_strided_slice %61 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %69 = vector.insert %68, %67 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %70 = vector.extract_strided_slice %61 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %71 = vector.insert %70, %69 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %72 = vector.extract_strided_slice %61 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %73 = vector.insert %72, %71 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %74 = vector.extract_strided_slice %61 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %75 = vector.insert %74, %73 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %76 = vector.extract_strided_slice %61 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %77 = vector.insert %76, %75 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %78 = vector.extract %49[0] : f64 from vector<4xf64>
      %79 = vector.insert %78, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %80 = vector.extract %49[1] : f64 from vector<4xf64>
      %81 = vector.insert %80, %79 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %82 = vector.extract %49[2] : f64 from vector<4xf64>
      %83 = vector.insert %82, %81 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %84 = vector.extract %49[3] : f64 from vector<4xf64>
      %85 = vector.insert %84, %83 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %86 = vector.insert %78, %85 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %87 = vector.insert %80, %86 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %88 = vector.insert %82, %87 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %89 = vector.insert %84, %88 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %90 = arith.mulf %77, %89 : vector<2x4x1xf64>
      %91 = vector.extract %90[0, 0, 0] : f64 from vector<2x4x1xf64>
      %92 = vector.insert %91, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %93 = vector.extract %90[0, 1, 0] : f64 from vector<2x4x1xf64>
      %94 = vector.insert %93, %92 [0, 1] : f64 into vector<2x4xf64>
      %95 = vector.extract %90[0, 2, 0] : f64 from vector<2x4x1xf64>
      %96 = vector.insert %95, %94 [0, 2] : f64 into vector<2x4xf64>
      %97 = vector.extract %90[0, 3, 0] : f64 from vector<2x4x1xf64>
      %98 = vector.insert %97, %96 [0, 3] : f64 into vector<2x4xf64>
      %99 = vector.extract %90[1, 0, 0] : f64 from vector<2x4x1xf64>
      %100 = vector.insert %99, %98 [1, 0] : f64 into vector<2x4xf64>
      %101 = vector.extract %90[1, 1, 0] : f64 from vector<2x4x1xf64>
      %102 = vector.insert %101, %100 [1, 1] : f64 into vector<2x4xf64>
      %103 = vector.extract %90[1, 2, 0] : f64 from vector<2x4x1xf64>
      %104 = vector.insert %103, %102 [1, 2] : f64 into vector<2x4xf64>
      %105 = vector.extract %90[1, 3, 0] : f64 from vector<2x4x1xf64>
      %106 = vector.insert %105, %104 [1, 3] : f64 into vector<2x4xf64>
      %107 = arith.addf %arg10, %106 : vector<2x4xf64>
      scf.yield %107 : vector<2x4xf64>
    }
    %29 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x4xf64>
    %30 = arith.mulf %28, %29 fastmath<contract> : vector<2x4xf64>
    %31 = vector.transfer_read %1[%c16], %cst_6 {in_bounds = [true]} : tensor<20xf64>, vector<4xf64>
    %32 = vector.extract %30[0] : vector<4xf64> from vector<2x4xf64>
    %33 = arith.addf %32, %31 : vector<4xf64>
    %34 = vector.extract %30[1] : vector<4xf64> from vector<2x4xf64>
    %35 = arith.addf %34, %33 : vector<4xf64>
    %36 = vector.reduction <add>, %35, %23 : vector<4xf64> into f64
    %37 = vector.splat %36 : vector<f64>
    %38 = vector.transfer_write %37, %2[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %38[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_inplace_pad20(%arg0: tensor<1025x20x20xf64>, %arg1: tensor<1025x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x20xf64> {bufferization.writable = true}, %arg8: index, %arg9: index, %arg10: index, %arg11: f64) -> (tensor<4096x2x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<4x20xf64>
    %1:2 = scf.for %arg12 = %c0 to %arg10 step %c1 iter_args(%arg13 = %arg7, %arg14 = %cst) -> (tensor<4096x2x20xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg12] : tensor<16xi64>
      %2 = arith.index_cast %extracted : i64 to index
      %3 = arith.addi %2, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg12] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg12] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg12] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg12] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%3, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%3, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %4 = arith.addi %arg9, %arg12 : index
      %5 = arith.subi %arg8, %4 : index
      %extracted_slice_7 = tensor.extract_slice %arg13[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %extracted_slice_8 = tensor.extract_slice %arg13[%5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %0[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %6:2 = func.call @vdw_core_b2_full_pad20(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %0, %extracted_0, %extracted_1, %extracted_2, %extracted_3, %arg11) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64) -> (tensor<4x20xf64>, f64)
      %extracted_slice_10 = tensor.extract_slice %6#0[0, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %extracted_slice_11 = tensor.extract_slice %6#0[2, 0] [2, 20] [1, 1] : tensor<4x20xf64> to tensor<2x20xf64>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_10 into %arg13[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %inserted_slice_13 = tensor.insert_slice %extracted_slice_11 into %inserted_slice_12[%5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
      %7 = arith.addf %arg14, %6#1 : f64
      scf.yield %inserted_slice_13, %7 : tensor<4096x2x20xf64>, f64
    }
    return %1#0, %1#1 : tensor<4096x2x20xf64>, f64
  }
  func.func @vdw_batch_b2_eo_pad20(%arg0: tensor<1025x20x20xf64>, %arg1: tensor<1025x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<4096x2x20xf64>, %arg8: index, %arg9: index, %arg10: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = tensor.empty() : tensor<4x20xf64>
    %1 = scf.for %arg11 = %c0 to %arg10 step %c1 iter_args(%arg12 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %2 = arith.index_cast %extracted : i64 to index
      %3 = arith.addi %2, %c1 : index
      %extracted_0 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_1 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_2 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_3 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %extracted_slice = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg0[%3, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_5 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_6 = tensor.extract_slice %arg1[%3, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<1025x20x20xf64> to tensor<20x20xf64>
      %4 = arith.addi %arg9, %arg11 : index
      %5 = arith.subi %arg8, %4 : index
      %extracted_slice_7 = tensor.extract_slice %arg7[%4, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %extracted_slice_8 = tensor.extract_slice %arg7[%5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
      %inserted_slice = tensor.insert_slice %extracted_slice_7 into %0[0, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %inserted_slice_9 = tensor.insert_slice %extracted_slice_8 into %inserted_slice[2, 0] [2, 20] [1, 1] : tensor<2x20xf64> into tensor<4x20xf64>
      %6 = func.call @vdw_core_b2_eo_pad20(%extracted_slice, %extracted_slice_4, %extracted_slice_5, %extracted_slice_6, %inserted_slice_9, %extracted_0, %extracted_1, %extracted_2, %extracted_3) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %7 = arith.addf %arg12, %6 : f64
      scf.yield %7 : f64
    }
    return %1 : f64
  }
  func.func @vdw_single_b1_inplace_pad20(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4096x2x20xf64> {bufferization.writable = true}, %arg5: index, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4096x2x20xf64>, f64) {
    %extracted_slice = tensor.extract_slice %arg4[%arg5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<4096x2x20xf64> to tensor<2x20xf64>
    %0 = tensor.empty() : tensor<2x20xf64>
    %1:2 = call @vdw_core_b1_full_pad20(%arg0, %arg1, %arg2, %arg3, %extracted_slice, %0, %arg6, %arg7, %arg8, %arg9, %arg10) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<2x20xf64>, tensor<2x20xf64>, f64, f64, f64, f64, f64) -> (tensor<2x20xf64>, f64)
    %inserted_slice = tensor.insert_slice %1#0 into %arg4[%arg5, 0, 0] [1, 2, 20] [1, 1, 1] : tensor<2x20xf64> into tensor<4096x2x20xf64>
    return %inserted_slice, %1#1 : tensor<4096x2x20xf64>, f64
  }
}

