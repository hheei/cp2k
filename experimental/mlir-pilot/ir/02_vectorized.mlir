module {
  func.func @vdw_kernel_b2_full(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: tensor<4x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<4x20xf64>, f64) {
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
    %0 = tensor.empty() : tensor<f64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4 = vector.splat %arg9 : vector<8xf64>
    %5:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_6, %arg13 = %cst_6) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %54 = vector.transfer_read %arg0[%arg11, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %55 = vector.transfer_read %arg1[%arg11, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %56 = vector.transfer_read %arg2[%arg11, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %57 = vector.transfer_read %arg3[%arg11, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %58 = arith.mulf %1, %54 fastmath<contract> : vector<8xf64>
      %59 = arith.mulf %2, %55 fastmath<contract> : vector<8xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<8xf64>
      %61 = arith.mulf %3, %56 fastmath<contract> : vector<8xf64>
      %62 = arith.mulf %4, %57 fastmath<contract> : vector<8xf64>
      %63 = arith.addf %61, %62 fastmath<contract> : vector<8xf64>
      %64 = arith.addf %60, %63 fastmath<contract> : vector<8xf64>
      %65 = vector.transfer_read %arg4[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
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
      %104 = vector.insert %103, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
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
      %168 = vector.insert %167, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %209 = vector.insert %208, %cst_6 [0, 0] : f64 into vector<4x8xf64>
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
      %273 = vector.transfer_read %arg0[%arg11, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %274 = vector.transfer_read %arg1[%arg11, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %275 = vector.transfer_read %arg2[%arg11, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %276 = vector.transfer_read %arg3[%arg11, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %277 = arith.mulf %1, %273 fastmath<contract> : vector<8xf64>
      %278 = arith.mulf %2, %274 fastmath<contract> : vector<8xf64>
      %279 = arith.addf %277, %278 fastmath<contract> : vector<8xf64>
      %280 = arith.mulf %3, %275 fastmath<contract> : vector<8xf64>
      %281 = arith.mulf %4, %276 fastmath<contract> : vector<8xf64>
      %282 = arith.addf %280, %281 fastmath<contract> : vector<8xf64>
      %283 = arith.addf %279, %282 fastmath<contract> : vector<8xf64>
      %284 = vector.extract %283[0] : f64 from vector<8xf64>
      %285 = vector.insert %284, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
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
      %326 = vector.insert %325, %cst_6 [0, 0] : f64 into vector<4x8xf64>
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
    %6 = vector.splat %arg10 : vector<4x8xf64>
    %7 = arith.mulf %6, %5#1 : vector<4x8xf64>
    %8 = vector.transfer_write %7, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x20xf64>
    %9 = vector.transfer_read %arg4[%c0, %c0], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %10 = arith.mulf %5#1, %9 : vector<4x8xf64>
    %11 = vector.extract %10[0] : vector<8xf64> from vector<4x8xf64>
    %12 = arith.addf %11, %cst_5 : vector<8xf64>
    %13 = vector.extract %10[1] : vector<8xf64> from vector<4x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.extract %10[2] : vector<8xf64> from vector<4x8xf64>
    %16 = arith.addf %15, %14 : vector<8xf64>
    %17 = vector.extract %10[3] : vector<8xf64> from vector<4x8xf64>
    %18 = arith.addf %17, %16 : vector<8xf64>
    %19 = vector.reduction <add>, %18, %cst_7 : vector<8xf64> into f64
    %20 = arith.mulf %6, %5#0 : vector<4x8xf64>
    %21 = vector.transfer_write %20, %8[%c0, %c8] {in_bounds = [true, true]} : vector<4x8xf64>, tensor<4x20xf64>
    %22 = vector.transfer_read %arg4[%c0, %c8], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %23 = arith.mulf %5#0, %22 : vector<4x8xf64>
    %24 = vector.extract %23[0] : vector<8xf64> from vector<4x8xf64>
    %25 = arith.addf %24, %cst_5 : vector<8xf64>
    %26 = vector.extract %23[1] : vector<8xf64> from vector<4x8xf64>
    %27 = arith.addf %26, %25 : vector<8xf64>
    %28 = vector.extract %23[2] : vector<8xf64> from vector<4x8xf64>
    %29 = arith.addf %28, %27 : vector<8xf64>
    %30 = vector.extract %23[3] : vector<8xf64> from vector<4x8xf64>
    %31 = arith.addf %30, %29 : vector<8xf64>
    %32 = vector.reduction <add>, %31, %19 : vector<8xf64> into f64
    %33 = vector.splat %arg6 : vector<4xf64>
    %34 = vector.splat %arg7 : vector<4xf64>
    %35 = vector.splat %arg8 : vector<4xf64>
    %36 = vector.splat %arg9 : vector<4xf64>
    %37 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_4) -> (vector<4x4xf64>) {
      %54 = vector.transfer_read %arg0[%arg11, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %55 = vector.transfer_read %arg1[%arg11, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %56 = vector.transfer_read %arg2[%arg11, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %57 = vector.transfer_read %arg3[%arg11, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %58 = arith.mulf %33, %54 fastmath<contract> : vector<4xf64>
      %59 = arith.mulf %34, %55 fastmath<contract> : vector<4xf64>
      %60 = arith.addf %58, %59 fastmath<contract> : vector<4xf64>
      %61 = arith.mulf %35, %56 fastmath<contract> : vector<4xf64>
      %62 = arith.mulf %36, %57 fastmath<contract> : vector<4xf64>
      %63 = arith.addf %61, %62 fastmath<contract> : vector<4xf64>
      %64 = arith.addf %60, %63 fastmath<contract> : vector<4xf64>
      %65 = vector.transfer_read %arg4[%c0, %arg11], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %66 = vector.extract %65[0] : vector<1xf64> from vector<4x1xf64>
      %67 = vector.insert_strided_slice %66, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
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
      %88 = vector.insert %87, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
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
      %120 = vector.insert %119, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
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
      %141 = vector.insert %140, %cst_4 [0, 0] : f64 into vector<4x4xf64>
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
    %38 = vector.splat %arg10 : vector<4x4xf64>
    %39 = arith.mulf %38, %37 : vector<4x4xf64>
    %40 = vector.transfer_write %39, %21[%c0, %c16] {in_bounds = [true, true]} : vector<4x4xf64>, tensor<4x20xf64>
    %41 = vector.transfer_read %arg4[%c0, %c16], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x4xf64>
    %42 = arith.mulf %37, %41 : vector<4x4xf64>
    %43 = vector.extract %42[0] : vector<4xf64> from vector<4x4xf64>
    %44 = arith.addf %43, %cst_3 : vector<4xf64>
    %45 = vector.extract %42[1] : vector<4xf64> from vector<4x4xf64>
    %46 = arith.addf %45, %44 : vector<4xf64>
    %47 = vector.extract %42[2] : vector<4xf64> from vector<4x4xf64>
    %48 = arith.addf %47, %46 : vector<4xf64>
    %49 = vector.extract %42[3] : vector<4xf64> from vector<4x4xf64>
    %50 = arith.addf %49, %48 : vector<4xf64>
    %51 = vector.reduction <add>, %50, %32 : vector<4xf64> into f64
    %52 = vector.splat %51 : vector<f64>
    %53 = vector.transfer_write %52, %0[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %53[] : tensor<f64>
    return %40, %extracted : tensor<4x20xf64>, f64
  }
  func.func @vdw_kernel_b2_eo(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<4x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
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
    %0 = tensor.empty() : tensor<f64>
    %1 = vector.splat %arg5 : vector<8xf64>
    %2 = vector.splat %arg6 : vector<8xf64>
    %3 = vector.splat %arg7 : vector<8xf64>
    %4 = vector.splat %arg8 : vector<8xf64>
    %5:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_6, %arg11 = %cst_6) -> (vector<4x8xf64>, vector<4x8xf64>) {
      %46 = vector.transfer_read %arg0[%arg9, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %47 = vector.transfer_read %arg1[%arg9, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %48 = vector.transfer_read %arg2[%arg9, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %49 = vector.transfer_read %arg3[%arg9, %c8], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %50 = arith.mulf %1, %46 fastmath<contract> : vector<8xf64>
      %51 = arith.mulf %2, %47 fastmath<contract> : vector<8xf64>
      %52 = arith.addf %50, %51 fastmath<contract> : vector<8xf64>
      %53 = arith.mulf %3, %48 fastmath<contract> : vector<8xf64>
      %54 = arith.mulf %4, %49 fastmath<contract> : vector<8xf64>
      %55 = arith.addf %53, %54 fastmath<contract> : vector<8xf64>
      %56 = arith.addf %52, %55 fastmath<contract> : vector<8xf64>
      %57 = vector.transfer_read %arg4[%c0, %arg9], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %58 = vector.extract %57[0] : vector<1xf64> from vector<4x1xf64>
      %59 = vector.insert_strided_slice %58, %cst_2 {offsets = [0], strides = [1]} : vector<1xf64> into vector<32xf64>
      %60 = vector.extract %57[1] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %59 {offsets = [1], strides = [1]} : vector<1xf64> into vector<32xf64>
      %62 = vector.extract %57[2] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [2], strides = [1]} : vector<1xf64> into vector<32xf64>
      %64 = vector.extract %57[3] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [3], strides = [1]} : vector<1xf64> into vector<32xf64>
      %66 = vector.insert_strided_slice %58, %65 {offsets = [4], strides = [1]} : vector<1xf64> into vector<32xf64>
      %67 = vector.insert_strided_slice %60, %66 {offsets = [5], strides = [1]} : vector<1xf64> into vector<32xf64>
      %68 = vector.insert_strided_slice %62, %67 {offsets = [6], strides = [1]} : vector<1xf64> into vector<32xf64>
      %69 = vector.insert_strided_slice %64, %68 {offsets = [7], strides = [1]} : vector<1xf64> into vector<32xf64>
      %70 = vector.insert_strided_slice %58, %69 {offsets = [8], strides = [1]} : vector<1xf64> into vector<32xf64>
      %71 = vector.insert_strided_slice %60, %70 {offsets = [9], strides = [1]} : vector<1xf64> into vector<32xf64>
      %72 = vector.insert_strided_slice %62, %71 {offsets = [10], strides = [1]} : vector<1xf64> into vector<32xf64>
      %73 = vector.insert_strided_slice %64, %72 {offsets = [11], strides = [1]} : vector<1xf64> into vector<32xf64>
      %74 = vector.insert_strided_slice %58, %73 {offsets = [12], strides = [1]} : vector<1xf64> into vector<32xf64>
      %75 = vector.insert_strided_slice %60, %74 {offsets = [13], strides = [1]} : vector<1xf64> into vector<32xf64>
      %76 = vector.insert_strided_slice %62, %75 {offsets = [14], strides = [1]} : vector<1xf64> into vector<32xf64>
      %77 = vector.insert_strided_slice %64, %76 {offsets = [15], strides = [1]} : vector<1xf64> into vector<32xf64>
      %78 = vector.insert_strided_slice %58, %77 {offsets = [16], strides = [1]} : vector<1xf64> into vector<32xf64>
      %79 = vector.insert_strided_slice %60, %78 {offsets = [17], strides = [1]} : vector<1xf64> into vector<32xf64>
      %80 = vector.insert_strided_slice %62, %79 {offsets = [18], strides = [1]} : vector<1xf64> into vector<32xf64>
      %81 = vector.insert_strided_slice %64, %80 {offsets = [19], strides = [1]} : vector<1xf64> into vector<32xf64>
      %82 = vector.insert_strided_slice %58, %81 {offsets = [20], strides = [1]} : vector<1xf64> into vector<32xf64>
      %83 = vector.insert_strided_slice %60, %82 {offsets = [21], strides = [1]} : vector<1xf64> into vector<32xf64>
      %84 = vector.insert_strided_slice %62, %83 {offsets = [22], strides = [1]} : vector<1xf64> into vector<32xf64>
      %85 = vector.insert_strided_slice %64, %84 {offsets = [23], strides = [1]} : vector<1xf64> into vector<32xf64>
      %86 = vector.insert_strided_slice %58, %85 {offsets = [24], strides = [1]} : vector<1xf64> into vector<32xf64>
      %87 = vector.insert_strided_slice %60, %86 {offsets = [25], strides = [1]} : vector<1xf64> into vector<32xf64>
      %88 = vector.insert_strided_slice %62, %87 {offsets = [26], strides = [1]} : vector<1xf64> into vector<32xf64>
      %89 = vector.insert_strided_slice %64, %88 {offsets = [27], strides = [1]} : vector<1xf64> into vector<32xf64>
      %90 = vector.insert_strided_slice %58, %89 {offsets = [28], strides = [1]} : vector<1xf64> into vector<32xf64>
      %91 = vector.insert_strided_slice %60, %90 {offsets = [29], strides = [1]} : vector<1xf64> into vector<32xf64>
      %92 = vector.insert_strided_slice %62, %91 {offsets = [30], strides = [1]} : vector<1xf64> into vector<32xf64>
      %93 = vector.insert_strided_slice %64, %92 {offsets = [31], strides = [1]} : vector<1xf64> into vector<32xf64>
      %94 = vector.shuffle %93, %93 [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31] : vector<32xf64>, vector<32xf64>
      %95 = vector.extract_strided_slice %94 {offsets = [0], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %96 = vector.insert %95, %cst_1 [0, 0] : vector<1xf64> into vector<4x8x1xf64>
      %97 = vector.extract_strided_slice %94 {offsets = [1], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [0, 1] : vector<1xf64> into vector<4x8x1xf64>
      %99 = vector.extract_strided_slice %94 {offsets = [2], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [0, 2] : vector<1xf64> into vector<4x8x1xf64>
      %101 = vector.extract_strided_slice %94 {offsets = [3], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [0, 3] : vector<1xf64> into vector<4x8x1xf64>
      %103 = vector.extract_strided_slice %94 {offsets = [4], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [0, 4] : vector<1xf64> into vector<4x8x1xf64>
      %105 = vector.extract_strided_slice %94 {offsets = [5], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [0, 5] : vector<1xf64> into vector<4x8x1xf64>
      %107 = vector.extract_strided_slice %94 {offsets = [6], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [0, 6] : vector<1xf64> into vector<4x8x1xf64>
      %109 = vector.extract_strided_slice %94 {offsets = [7], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [0, 7] : vector<1xf64> into vector<4x8x1xf64>
      %111 = vector.extract_strided_slice %94 {offsets = [8], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %112 = vector.insert %111, %110 [1, 0] : vector<1xf64> into vector<4x8x1xf64>
      %113 = vector.extract_strided_slice %94 {offsets = [9], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %114 = vector.insert %113, %112 [1, 1] : vector<1xf64> into vector<4x8x1xf64>
      %115 = vector.extract_strided_slice %94 {offsets = [10], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %116 = vector.insert %115, %114 [1, 2] : vector<1xf64> into vector<4x8x1xf64>
      %117 = vector.extract_strided_slice %94 {offsets = [11], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %118 = vector.insert %117, %116 [1, 3] : vector<1xf64> into vector<4x8x1xf64>
      %119 = vector.extract_strided_slice %94 {offsets = [12], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %120 = vector.insert %119, %118 [1, 4] : vector<1xf64> into vector<4x8x1xf64>
      %121 = vector.extract_strided_slice %94 {offsets = [13], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %122 = vector.insert %121, %120 [1, 5] : vector<1xf64> into vector<4x8x1xf64>
      %123 = vector.extract_strided_slice %94 {offsets = [14], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %124 = vector.insert %123, %122 [1, 6] : vector<1xf64> into vector<4x8x1xf64>
      %125 = vector.extract_strided_slice %94 {offsets = [15], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %126 = vector.insert %125, %124 [1, 7] : vector<1xf64> into vector<4x8x1xf64>
      %127 = vector.extract_strided_slice %94 {offsets = [16], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %128 = vector.insert %127, %126 [2, 0] : vector<1xf64> into vector<4x8x1xf64>
      %129 = vector.extract_strided_slice %94 {offsets = [17], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %130 = vector.insert %129, %128 [2, 1] : vector<1xf64> into vector<4x8x1xf64>
      %131 = vector.extract_strided_slice %94 {offsets = [18], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %132 = vector.insert %131, %130 [2, 2] : vector<1xf64> into vector<4x8x1xf64>
      %133 = vector.extract_strided_slice %94 {offsets = [19], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %134 = vector.insert %133, %132 [2, 3] : vector<1xf64> into vector<4x8x1xf64>
      %135 = vector.extract_strided_slice %94 {offsets = [20], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %136 = vector.insert %135, %134 [2, 4] : vector<1xf64> into vector<4x8x1xf64>
      %137 = vector.extract_strided_slice %94 {offsets = [21], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %138 = vector.insert %137, %136 [2, 5] : vector<1xf64> into vector<4x8x1xf64>
      %139 = vector.extract_strided_slice %94 {offsets = [22], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %140 = vector.insert %139, %138 [2, 6] : vector<1xf64> into vector<4x8x1xf64>
      %141 = vector.extract_strided_slice %94 {offsets = [23], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %142 = vector.insert %141, %140 [2, 7] : vector<1xf64> into vector<4x8x1xf64>
      %143 = vector.extract_strided_slice %94 {offsets = [24], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %144 = vector.insert %143, %142 [3, 0] : vector<1xf64> into vector<4x8x1xf64>
      %145 = vector.extract_strided_slice %94 {offsets = [25], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %146 = vector.insert %145, %144 [3, 1] : vector<1xf64> into vector<4x8x1xf64>
      %147 = vector.extract_strided_slice %94 {offsets = [26], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %148 = vector.insert %147, %146 [3, 2] : vector<1xf64> into vector<4x8x1xf64>
      %149 = vector.extract_strided_slice %94 {offsets = [27], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %150 = vector.insert %149, %148 [3, 3] : vector<1xf64> into vector<4x8x1xf64>
      %151 = vector.extract_strided_slice %94 {offsets = [28], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %152 = vector.insert %151, %150 [3, 4] : vector<1xf64> into vector<4x8x1xf64>
      %153 = vector.extract_strided_slice %94 {offsets = [29], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %154 = vector.insert %153, %152 [3, 5] : vector<1xf64> into vector<4x8x1xf64>
      %155 = vector.extract_strided_slice %94 {offsets = [30], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %156 = vector.insert %155, %154 [3, 6] : vector<1xf64> into vector<4x8x1xf64>
      %157 = vector.extract_strided_slice %94 {offsets = [31], sizes = [1], strides = [1]} : vector<32xf64> to vector<1xf64>
      %158 = vector.insert %157, %156 [3, 7] : vector<1xf64> into vector<4x8x1xf64>
      %159 = vector.extract %56[0] : f64 from vector<8xf64>
      %160 = vector.insert %159, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %161 = vector.extract %56[1] : f64 from vector<8xf64>
      %162 = vector.insert %161, %160 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %163 = vector.extract %56[2] : f64 from vector<8xf64>
      %164 = vector.insert %163, %162 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %165 = vector.extract %56[3] : f64 from vector<8xf64>
      %166 = vector.insert %165, %164 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %167 = vector.extract %56[4] : f64 from vector<8xf64>
      %168 = vector.insert %167, %166 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %169 = vector.extract %56[5] : f64 from vector<8xf64>
      %170 = vector.insert %169, %168 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %171 = vector.extract %56[6] : f64 from vector<8xf64>
      %172 = vector.insert %171, %170 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %173 = vector.extract %56[7] : f64 from vector<8xf64>
      %174 = vector.insert %173, %172 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %175 = vector.insert %159, %174 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %176 = vector.insert %161, %175 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %177 = vector.insert %163, %176 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %178 = vector.insert %165, %177 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %179 = vector.insert %167, %178 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %180 = vector.insert %169, %179 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %181 = vector.insert %171, %180 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %182 = vector.insert %173, %181 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %183 = vector.insert %159, %182 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %184 = vector.insert %161, %183 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %185 = vector.insert %163, %184 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %186 = vector.insert %165, %185 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %187 = vector.insert %167, %186 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %188 = vector.insert %169, %187 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %189 = vector.insert %171, %188 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %190 = vector.insert %173, %189 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %191 = vector.insert %159, %190 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %192 = vector.insert %161, %191 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %193 = vector.insert %163, %192 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %194 = vector.insert %165, %193 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %195 = vector.insert %167, %194 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %196 = vector.insert %169, %195 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %197 = vector.insert %171, %196 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %198 = vector.insert %173, %197 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %199 = arith.mulf %158, %198 : vector<4x8x1xf64>
      %200 = vector.extract %199[0, 0, 0] : f64 from vector<4x8x1xf64>
      %201 = vector.insert %200, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %202 = vector.extract %199[0, 1, 0] : f64 from vector<4x8x1xf64>
      %203 = vector.insert %202, %201 [0, 1] : f64 into vector<4x8xf64>
      %204 = vector.extract %199[0, 2, 0] : f64 from vector<4x8x1xf64>
      %205 = vector.insert %204, %203 [0, 2] : f64 into vector<4x8xf64>
      %206 = vector.extract %199[0, 3, 0] : f64 from vector<4x8x1xf64>
      %207 = vector.insert %206, %205 [0, 3] : f64 into vector<4x8xf64>
      %208 = vector.extract %199[0, 4, 0] : f64 from vector<4x8x1xf64>
      %209 = vector.insert %208, %207 [0, 4] : f64 into vector<4x8xf64>
      %210 = vector.extract %199[0, 5, 0] : f64 from vector<4x8x1xf64>
      %211 = vector.insert %210, %209 [0, 5] : f64 into vector<4x8xf64>
      %212 = vector.extract %199[0, 6, 0] : f64 from vector<4x8x1xf64>
      %213 = vector.insert %212, %211 [0, 6] : f64 into vector<4x8xf64>
      %214 = vector.extract %199[0, 7, 0] : f64 from vector<4x8x1xf64>
      %215 = vector.insert %214, %213 [0, 7] : f64 into vector<4x8xf64>
      %216 = vector.extract %199[1, 0, 0] : f64 from vector<4x8x1xf64>
      %217 = vector.insert %216, %215 [1, 0] : f64 into vector<4x8xf64>
      %218 = vector.extract %199[1, 1, 0] : f64 from vector<4x8x1xf64>
      %219 = vector.insert %218, %217 [1, 1] : f64 into vector<4x8xf64>
      %220 = vector.extract %199[1, 2, 0] : f64 from vector<4x8x1xf64>
      %221 = vector.insert %220, %219 [1, 2] : f64 into vector<4x8xf64>
      %222 = vector.extract %199[1, 3, 0] : f64 from vector<4x8x1xf64>
      %223 = vector.insert %222, %221 [1, 3] : f64 into vector<4x8xf64>
      %224 = vector.extract %199[1, 4, 0] : f64 from vector<4x8x1xf64>
      %225 = vector.insert %224, %223 [1, 4] : f64 into vector<4x8xf64>
      %226 = vector.extract %199[1, 5, 0] : f64 from vector<4x8x1xf64>
      %227 = vector.insert %226, %225 [1, 5] : f64 into vector<4x8xf64>
      %228 = vector.extract %199[1, 6, 0] : f64 from vector<4x8x1xf64>
      %229 = vector.insert %228, %227 [1, 6] : f64 into vector<4x8xf64>
      %230 = vector.extract %199[1, 7, 0] : f64 from vector<4x8x1xf64>
      %231 = vector.insert %230, %229 [1, 7] : f64 into vector<4x8xf64>
      %232 = vector.extract %199[2, 0, 0] : f64 from vector<4x8x1xf64>
      %233 = vector.insert %232, %231 [2, 0] : f64 into vector<4x8xf64>
      %234 = vector.extract %199[2, 1, 0] : f64 from vector<4x8x1xf64>
      %235 = vector.insert %234, %233 [2, 1] : f64 into vector<4x8xf64>
      %236 = vector.extract %199[2, 2, 0] : f64 from vector<4x8x1xf64>
      %237 = vector.insert %236, %235 [2, 2] : f64 into vector<4x8xf64>
      %238 = vector.extract %199[2, 3, 0] : f64 from vector<4x8x1xf64>
      %239 = vector.insert %238, %237 [2, 3] : f64 into vector<4x8xf64>
      %240 = vector.extract %199[2, 4, 0] : f64 from vector<4x8x1xf64>
      %241 = vector.insert %240, %239 [2, 4] : f64 into vector<4x8xf64>
      %242 = vector.extract %199[2, 5, 0] : f64 from vector<4x8x1xf64>
      %243 = vector.insert %242, %241 [2, 5] : f64 into vector<4x8xf64>
      %244 = vector.extract %199[2, 6, 0] : f64 from vector<4x8x1xf64>
      %245 = vector.insert %244, %243 [2, 6] : f64 into vector<4x8xf64>
      %246 = vector.extract %199[2, 7, 0] : f64 from vector<4x8x1xf64>
      %247 = vector.insert %246, %245 [2, 7] : f64 into vector<4x8xf64>
      %248 = vector.extract %199[3, 0, 0] : f64 from vector<4x8x1xf64>
      %249 = vector.insert %248, %247 [3, 0] : f64 into vector<4x8xf64>
      %250 = vector.extract %199[3, 1, 0] : f64 from vector<4x8x1xf64>
      %251 = vector.insert %250, %249 [3, 1] : f64 into vector<4x8xf64>
      %252 = vector.extract %199[3, 2, 0] : f64 from vector<4x8x1xf64>
      %253 = vector.insert %252, %251 [3, 2] : f64 into vector<4x8xf64>
      %254 = vector.extract %199[3, 3, 0] : f64 from vector<4x8x1xf64>
      %255 = vector.insert %254, %253 [3, 3] : f64 into vector<4x8xf64>
      %256 = vector.extract %199[3, 4, 0] : f64 from vector<4x8x1xf64>
      %257 = vector.insert %256, %255 [3, 4] : f64 into vector<4x8xf64>
      %258 = vector.extract %199[3, 5, 0] : f64 from vector<4x8x1xf64>
      %259 = vector.insert %258, %257 [3, 5] : f64 into vector<4x8xf64>
      %260 = vector.extract %199[3, 6, 0] : f64 from vector<4x8x1xf64>
      %261 = vector.insert %260, %259 [3, 6] : f64 into vector<4x8xf64>
      %262 = vector.extract %199[3, 7, 0] : f64 from vector<4x8x1xf64>
      %263 = vector.insert %262, %261 [3, 7] : f64 into vector<4x8xf64>
      %264 = arith.addf %arg10, %263 : vector<4x8xf64>
      %265 = vector.transfer_read %arg0[%arg9, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %266 = vector.transfer_read %arg1[%arg9, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %267 = vector.transfer_read %arg2[%arg9, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %268 = vector.transfer_read %arg3[%arg9, %c0], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %269 = arith.mulf %1, %265 fastmath<contract> : vector<8xf64>
      %270 = arith.mulf %2, %266 fastmath<contract> : vector<8xf64>
      %271 = arith.addf %269, %270 fastmath<contract> : vector<8xf64>
      %272 = arith.mulf %3, %267 fastmath<contract> : vector<8xf64>
      %273 = arith.mulf %4, %268 fastmath<contract> : vector<8xf64>
      %274 = arith.addf %272, %273 fastmath<contract> : vector<8xf64>
      %275 = arith.addf %271, %274 fastmath<contract> : vector<8xf64>
      %276 = vector.extract %275[0] : f64 from vector<8xf64>
      %277 = vector.insert %276, %cst_1 [0, 0, 0] : f64 into vector<4x8x1xf64>
      %278 = vector.extract %275[1] : f64 from vector<8xf64>
      %279 = vector.insert %278, %277 [0, 1, 0] : f64 into vector<4x8x1xf64>
      %280 = vector.extract %275[2] : f64 from vector<8xf64>
      %281 = vector.insert %280, %279 [0, 2, 0] : f64 into vector<4x8x1xf64>
      %282 = vector.extract %275[3] : f64 from vector<8xf64>
      %283 = vector.insert %282, %281 [0, 3, 0] : f64 into vector<4x8x1xf64>
      %284 = vector.extract %275[4] : f64 from vector<8xf64>
      %285 = vector.insert %284, %283 [0, 4, 0] : f64 into vector<4x8x1xf64>
      %286 = vector.extract %275[5] : f64 from vector<8xf64>
      %287 = vector.insert %286, %285 [0, 5, 0] : f64 into vector<4x8x1xf64>
      %288 = vector.extract %275[6] : f64 from vector<8xf64>
      %289 = vector.insert %288, %287 [0, 6, 0] : f64 into vector<4x8x1xf64>
      %290 = vector.extract %275[7] : f64 from vector<8xf64>
      %291 = vector.insert %290, %289 [0, 7, 0] : f64 into vector<4x8x1xf64>
      %292 = vector.insert %276, %291 [1, 0, 0] : f64 into vector<4x8x1xf64>
      %293 = vector.insert %278, %292 [1, 1, 0] : f64 into vector<4x8x1xf64>
      %294 = vector.insert %280, %293 [1, 2, 0] : f64 into vector<4x8x1xf64>
      %295 = vector.insert %282, %294 [1, 3, 0] : f64 into vector<4x8x1xf64>
      %296 = vector.insert %284, %295 [1, 4, 0] : f64 into vector<4x8x1xf64>
      %297 = vector.insert %286, %296 [1, 5, 0] : f64 into vector<4x8x1xf64>
      %298 = vector.insert %288, %297 [1, 6, 0] : f64 into vector<4x8x1xf64>
      %299 = vector.insert %290, %298 [1, 7, 0] : f64 into vector<4x8x1xf64>
      %300 = vector.insert %276, %299 [2, 0, 0] : f64 into vector<4x8x1xf64>
      %301 = vector.insert %278, %300 [2, 1, 0] : f64 into vector<4x8x1xf64>
      %302 = vector.insert %280, %301 [2, 2, 0] : f64 into vector<4x8x1xf64>
      %303 = vector.insert %282, %302 [2, 3, 0] : f64 into vector<4x8x1xf64>
      %304 = vector.insert %284, %303 [2, 4, 0] : f64 into vector<4x8x1xf64>
      %305 = vector.insert %286, %304 [2, 5, 0] : f64 into vector<4x8x1xf64>
      %306 = vector.insert %288, %305 [2, 6, 0] : f64 into vector<4x8x1xf64>
      %307 = vector.insert %290, %306 [2, 7, 0] : f64 into vector<4x8x1xf64>
      %308 = vector.insert %276, %307 [3, 0, 0] : f64 into vector<4x8x1xf64>
      %309 = vector.insert %278, %308 [3, 1, 0] : f64 into vector<4x8x1xf64>
      %310 = vector.insert %280, %309 [3, 2, 0] : f64 into vector<4x8x1xf64>
      %311 = vector.insert %282, %310 [3, 3, 0] : f64 into vector<4x8x1xf64>
      %312 = vector.insert %284, %311 [3, 4, 0] : f64 into vector<4x8x1xf64>
      %313 = vector.insert %286, %312 [3, 5, 0] : f64 into vector<4x8x1xf64>
      %314 = vector.insert %288, %313 [3, 6, 0] : f64 into vector<4x8x1xf64>
      %315 = vector.insert %290, %314 [3, 7, 0] : f64 into vector<4x8x1xf64>
      %316 = arith.mulf %158, %315 : vector<4x8x1xf64>
      %317 = vector.extract %316[0, 0, 0] : f64 from vector<4x8x1xf64>
      %318 = vector.insert %317, %cst_6 [0, 0] : f64 into vector<4x8xf64>
      %319 = vector.extract %316[0, 1, 0] : f64 from vector<4x8x1xf64>
      %320 = vector.insert %319, %318 [0, 1] : f64 into vector<4x8xf64>
      %321 = vector.extract %316[0, 2, 0] : f64 from vector<4x8x1xf64>
      %322 = vector.insert %321, %320 [0, 2] : f64 into vector<4x8xf64>
      %323 = vector.extract %316[0, 3, 0] : f64 from vector<4x8x1xf64>
      %324 = vector.insert %323, %322 [0, 3] : f64 into vector<4x8xf64>
      %325 = vector.extract %316[0, 4, 0] : f64 from vector<4x8x1xf64>
      %326 = vector.insert %325, %324 [0, 4] : f64 into vector<4x8xf64>
      %327 = vector.extract %316[0, 5, 0] : f64 from vector<4x8x1xf64>
      %328 = vector.insert %327, %326 [0, 5] : f64 into vector<4x8xf64>
      %329 = vector.extract %316[0, 6, 0] : f64 from vector<4x8x1xf64>
      %330 = vector.insert %329, %328 [0, 6] : f64 into vector<4x8xf64>
      %331 = vector.extract %316[0, 7, 0] : f64 from vector<4x8x1xf64>
      %332 = vector.insert %331, %330 [0, 7] : f64 into vector<4x8xf64>
      %333 = vector.extract %316[1, 0, 0] : f64 from vector<4x8x1xf64>
      %334 = vector.insert %333, %332 [1, 0] : f64 into vector<4x8xf64>
      %335 = vector.extract %316[1, 1, 0] : f64 from vector<4x8x1xf64>
      %336 = vector.insert %335, %334 [1, 1] : f64 into vector<4x8xf64>
      %337 = vector.extract %316[1, 2, 0] : f64 from vector<4x8x1xf64>
      %338 = vector.insert %337, %336 [1, 2] : f64 into vector<4x8xf64>
      %339 = vector.extract %316[1, 3, 0] : f64 from vector<4x8x1xf64>
      %340 = vector.insert %339, %338 [1, 3] : f64 into vector<4x8xf64>
      %341 = vector.extract %316[1, 4, 0] : f64 from vector<4x8x1xf64>
      %342 = vector.insert %341, %340 [1, 4] : f64 into vector<4x8xf64>
      %343 = vector.extract %316[1, 5, 0] : f64 from vector<4x8x1xf64>
      %344 = vector.insert %343, %342 [1, 5] : f64 into vector<4x8xf64>
      %345 = vector.extract %316[1, 6, 0] : f64 from vector<4x8x1xf64>
      %346 = vector.insert %345, %344 [1, 6] : f64 into vector<4x8xf64>
      %347 = vector.extract %316[1, 7, 0] : f64 from vector<4x8x1xf64>
      %348 = vector.insert %347, %346 [1, 7] : f64 into vector<4x8xf64>
      %349 = vector.extract %316[2, 0, 0] : f64 from vector<4x8x1xf64>
      %350 = vector.insert %349, %348 [2, 0] : f64 into vector<4x8xf64>
      %351 = vector.extract %316[2, 1, 0] : f64 from vector<4x8x1xf64>
      %352 = vector.insert %351, %350 [2, 1] : f64 into vector<4x8xf64>
      %353 = vector.extract %316[2, 2, 0] : f64 from vector<4x8x1xf64>
      %354 = vector.insert %353, %352 [2, 2] : f64 into vector<4x8xf64>
      %355 = vector.extract %316[2, 3, 0] : f64 from vector<4x8x1xf64>
      %356 = vector.insert %355, %354 [2, 3] : f64 into vector<4x8xf64>
      %357 = vector.extract %316[2, 4, 0] : f64 from vector<4x8x1xf64>
      %358 = vector.insert %357, %356 [2, 4] : f64 into vector<4x8xf64>
      %359 = vector.extract %316[2, 5, 0] : f64 from vector<4x8x1xf64>
      %360 = vector.insert %359, %358 [2, 5] : f64 into vector<4x8xf64>
      %361 = vector.extract %316[2, 6, 0] : f64 from vector<4x8x1xf64>
      %362 = vector.insert %361, %360 [2, 6] : f64 into vector<4x8xf64>
      %363 = vector.extract %316[2, 7, 0] : f64 from vector<4x8x1xf64>
      %364 = vector.insert %363, %362 [2, 7] : f64 into vector<4x8xf64>
      %365 = vector.extract %316[3, 0, 0] : f64 from vector<4x8x1xf64>
      %366 = vector.insert %365, %364 [3, 0] : f64 into vector<4x8xf64>
      %367 = vector.extract %316[3, 1, 0] : f64 from vector<4x8x1xf64>
      %368 = vector.insert %367, %366 [3, 1] : f64 into vector<4x8xf64>
      %369 = vector.extract %316[3, 2, 0] : f64 from vector<4x8x1xf64>
      %370 = vector.insert %369, %368 [3, 2] : f64 into vector<4x8xf64>
      %371 = vector.extract %316[3, 3, 0] : f64 from vector<4x8x1xf64>
      %372 = vector.insert %371, %370 [3, 3] : f64 into vector<4x8xf64>
      %373 = vector.extract %316[3, 4, 0] : f64 from vector<4x8x1xf64>
      %374 = vector.insert %373, %372 [3, 4] : f64 into vector<4x8xf64>
      %375 = vector.extract %316[3, 5, 0] : f64 from vector<4x8x1xf64>
      %376 = vector.insert %375, %374 [3, 5] : f64 into vector<4x8xf64>
      %377 = vector.extract %316[3, 6, 0] : f64 from vector<4x8x1xf64>
      %378 = vector.insert %377, %376 [3, 6] : f64 into vector<4x8xf64>
      %379 = vector.extract %316[3, 7, 0] : f64 from vector<4x8x1xf64>
      %380 = vector.insert %379, %378 [3, 7] : f64 into vector<4x8xf64>
      %381 = arith.addf %arg11, %380 : vector<4x8xf64>
      scf.yield %264, %381 : vector<4x8xf64>, vector<4x8xf64>
    }
    %6 = vector.transfer_read %arg4[%c0, %c0], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %7 = arith.mulf %5#1, %6 : vector<4x8xf64>
    %8 = vector.extract %7[0] : vector<8xf64> from vector<4x8xf64>
    %9 = arith.addf %8, %cst_5 : vector<8xf64>
    %10 = vector.extract %7[1] : vector<8xf64> from vector<4x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.extract %7[2] : vector<8xf64> from vector<4x8xf64>
    %13 = arith.addf %12, %11 : vector<8xf64>
    %14 = vector.extract %7[3] : vector<8xf64> from vector<4x8xf64>
    %15 = arith.addf %14, %13 : vector<8xf64>
    %16 = vector.reduction <add>, %15, %cst_7 : vector<8xf64> into f64
    %17 = vector.transfer_read %arg4[%c0, %c8], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x8xf64>
    %18 = arith.mulf %5#0, %17 : vector<4x8xf64>
    %19 = vector.extract %18[0] : vector<8xf64> from vector<4x8xf64>
    %20 = arith.addf %19, %cst_5 : vector<8xf64>
    %21 = vector.extract %18[1] : vector<8xf64> from vector<4x8xf64>
    %22 = arith.addf %21, %20 : vector<8xf64>
    %23 = vector.extract %18[2] : vector<8xf64> from vector<4x8xf64>
    %24 = arith.addf %23, %22 : vector<8xf64>
    %25 = vector.extract %18[3] : vector<8xf64> from vector<4x8xf64>
    %26 = arith.addf %25, %24 : vector<8xf64>
    %27 = vector.reduction <add>, %26, %16 : vector<8xf64> into f64
    %28 = vector.splat %arg5 : vector<4xf64>
    %29 = vector.splat %arg6 : vector<4xf64>
    %30 = vector.splat %arg7 : vector<4xf64>
    %31 = vector.splat %arg8 : vector<4xf64>
    %32 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_4) -> (vector<4x4xf64>) {
      %46 = vector.transfer_read %arg0[%arg9, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %47 = vector.transfer_read %arg1[%arg9, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %48 = vector.transfer_read %arg2[%arg9, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %49 = vector.transfer_read %arg3[%arg9, %c16], %cst_7 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %50 = arith.mulf %28, %46 fastmath<contract> : vector<4xf64>
      %51 = arith.mulf %29, %47 fastmath<contract> : vector<4xf64>
      %52 = arith.addf %50, %51 fastmath<contract> : vector<4xf64>
      %53 = arith.mulf %30, %48 fastmath<contract> : vector<4xf64>
      %54 = arith.mulf %31, %49 fastmath<contract> : vector<4xf64>
      %55 = arith.addf %53, %54 fastmath<contract> : vector<4xf64>
      %56 = arith.addf %52, %55 fastmath<contract> : vector<4xf64>
      %57 = vector.transfer_read %arg4[%c0, %arg9], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x1xf64>
      %58 = vector.extract %57[0] : vector<1xf64> from vector<4x1xf64>
      %59 = vector.insert_strided_slice %58, %cst_0 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.extract %57[1] : vector<1xf64> from vector<4x1xf64>
      %61 = vector.insert_strided_slice %60, %59 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.extract %57[2] : vector<1xf64> from vector<4x1xf64>
      %63 = vector.insert_strided_slice %62, %61 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.extract %57[3] : vector<1xf64> from vector<4x1xf64>
      %65 = vector.insert_strided_slice %64, %63 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %66 = vector.insert_strided_slice %58, %65 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %67 = vector.insert_strided_slice %60, %66 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %68 = vector.insert_strided_slice %62, %67 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %69 = vector.insert_strided_slice %64, %68 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %70 = vector.insert_strided_slice %58, %69 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %71 = vector.insert_strided_slice %60, %70 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %72 = vector.insert_strided_slice %62, %71 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %73 = vector.insert_strided_slice %64, %72 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %74 = vector.insert_strided_slice %58, %73 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %75 = vector.insert_strided_slice %60, %74 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %76 = vector.insert_strided_slice %62, %75 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %77 = vector.insert_strided_slice %64, %76 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %78 = vector.shuffle %77, %77 [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15] : vector<16xf64>, vector<16xf64>
      %79 = vector.extract_strided_slice %78 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %cst [0, 0] : vector<1xf64> into vector<4x4x1xf64>
      %81 = vector.extract_strided_slice %78 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [0, 1] : vector<1xf64> into vector<4x4x1xf64>
      %83 = vector.extract_strided_slice %78 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [0, 2] : vector<1xf64> into vector<4x4x1xf64>
      %85 = vector.extract_strided_slice %78 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [0, 3] : vector<1xf64> into vector<4x4x1xf64>
      %87 = vector.extract_strided_slice %78 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 0] : vector<1xf64> into vector<4x4x1xf64>
      %89 = vector.extract_strided_slice %78 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 1] : vector<1xf64> into vector<4x4x1xf64>
      %91 = vector.extract_strided_slice %78 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 2] : vector<1xf64> into vector<4x4x1xf64>
      %93 = vector.extract_strided_slice %78 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 3] : vector<1xf64> into vector<4x4x1xf64>
      %95 = vector.extract_strided_slice %78 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [2, 0] : vector<1xf64> into vector<4x4x1xf64>
      %97 = vector.extract_strided_slice %78 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %98 = vector.insert %97, %96 [2, 1] : vector<1xf64> into vector<4x4x1xf64>
      %99 = vector.extract_strided_slice %78 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %100 = vector.insert %99, %98 [2, 2] : vector<1xf64> into vector<4x4x1xf64>
      %101 = vector.extract_strided_slice %78 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %102 = vector.insert %101, %100 [2, 3] : vector<1xf64> into vector<4x4x1xf64>
      %103 = vector.extract_strided_slice %78 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %104 = vector.insert %103, %102 [3, 0] : vector<1xf64> into vector<4x4x1xf64>
      %105 = vector.extract_strided_slice %78 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %106 = vector.insert %105, %104 [3, 1] : vector<1xf64> into vector<4x4x1xf64>
      %107 = vector.extract_strided_slice %78 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %108 = vector.insert %107, %106 [3, 2] : vector<1xf64> into vector<4x4x1xf64>
      %109 = vector.extract_strided_slice %78 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %110 = vector.insert %109, %108 [3, 3] : vector<1xf64> into vector<4x4x1xf64>
      %111 = vector.extract %56[0] : f64 from vector<4xf64>
      %112 = vector.insert %111, %cst [0, 0, 0] : f64 into vector<4x4x1xf64>
      %113 = vector.extract %56[1] : f64 from vector<4xf64>
      %114 = vector.insert %113, %112 [0, 1, 0] : f64 into vector<4x4x1xf64>
      %115 = vector.extract %56[2] : f64 from vector<4xf64>
      %116 = vector.insert %115, %114 [0, 2, 0] : f64 into vector<4x4x1xf64>
      %117 = vector.extract %56[3] : f64 from vector<4xf64>
      %118 = vector.insert %117, %116 [0, 3, 0] : f64 into vector<4x4x1xf64>
      %119 = vector.insert %111, %118 [1, 0, 0] : f64 into vector<4x4x1xf64>
      %120 = vector.insert %113, %119 [1, 1, 0] : f64 into vector<4x4x1xf64>
      %121 = vector.insert %115, %120 [1, 2, 0] : f64 into vector<4x4x1xf64>
      %122 = vector.insert %117, %121 [1, 3, 0] : f64 into vector<4x4x1xf64>
      %123 = vector.insert %111, %122 [2, 0, 0] : f64 into vector<4x4x1xf64>
      %124 = vector.insert %113, %123 [2, 1, 0] : f64 into vector<4x4x1xf64>
      %125 = vector.insert %115, %124 [2, 2, 0] : f64 into vector<4x4x1xf64>
      %126 = vector.insert %117, %125 [2, 3, 0] : f64 into vector<4x4x1xf64>
      %127 = vector.insert %111, %126 [3, 0, 0] : f64 into vector<4x4x1xf64>
      %128 = vector.insert %113, %127 [3, 1, 0] : f64 into vector<4x4x1xf64>
      %129 = vector.insert %115, %128 [3, 2, 0] : f64 into vector<4x4x1xf64>
      %130 = vector.insert %117, %129 [3, 3, 0] : f64 into vector<4x4x1xf64>
      %131 = arith.mulf %110, %130 : vector<4x4x1xf64>
      %132 = vector.extract %131[0, 0, 0] : f64 from vector<4x4x1xf64>
      %133 = vector.insert %132, %cst_4 [0, 0] : f64 into vector<4x4xf64>
      %134 = vector.extract %131[0, 1, 0] : f64 from vector<4x4x1xf64>
      %135 = vector.insert %134, %133 [0, 1] : f64 into vector<4x4xf64>
      %136 = vector.extract %131[0, 2, 0] : f64 from vector<4x4x1xf64>
      %137 = vector.insert %136, %135 [0, 2] : f64 into vector<4x4xf64>
      %138 = vector.extract %131[0, 3, 0] : f64 from vector<4x4x1xf64>
      %139 = vector.insert %138, %137 [0, 3] : f64 into vector<4x4xf64>
      %140 = vector.extract %131[1, 0, 0] : f64 from vector<4x4x1xf64>
      %141 = vector.insert %140, %139 [1, 0] : f64 into vector<4x4xf64>
      %142 = vector.extract %131[1, 1, 0] : f64 from vector<4x4x1xf64>
      %143 = vector.insert %142, %141 [1, 1] : f64 into vector<4x4xf64>
      %144 = vector.extract %131[1, 2, 0] : f64 from vector<4x4x1xf64>
      %145 = vector.insert %144, %143 [1, 2] : f64 into vector<4x4xf64>
      %146 = vector.extract %131[1, 3, 0] : f64 from vector<4x4x1xf64>
      %147 = vector.insert %146, %145 [1, 3] : f64 into vector<4x4xf64>
      %148 = vector.extract %131[2, 0, 0] : f64 from vector<4x4x1xf64>
      %149 = vector.insert %148, %147 [2, 0] : f64 into vector<4x4xf64>
      %150 = vector.extract %131[2, 1, 0] : f64 from vector<4x4x1xf64>
      %151 = vector.insert %150, %149 [2, 1] : f64 into vector<4x4xf64>
      %152 = vector.extract %131[2, 2, 0] : f64 from vector<4x4x1xf64>
      %153 = vector.insert %152, %151 [2, 2] : f64 into vector<4x4xf64>
      %154 = vector.extract %131[2, 3, 0] : f64 from vector<4x4x1xf64>
      %155 = vector.insert %154, %153 [2, 3] : f64 into vector<4x4xf64>
      %156 = vector.extract %131[3, 0, 0] : f64 from vector<4x4x1xf64>
      %157 = vector.insert %156, %155 [3, 0] : f64 into vector<4x4xf64>
      %158 = vector.extract %131[3, 1, 0] : f64 from vector<4x4x1xf64>
      %159 = vector.insert %158, %157 [3, 1] : f64 into vector<4x4xf64>
      %160 = vector.extract %131[3, 2, 0] : f64 from vector<4x4x1xf64>
      %161 = vector.insert %160, %159 [3, 2] : f64 into vector<4x4xf64>
      %162 = vector.extract %131[3, 3, 0] : f64 from vector<4x4x1xf64>
      %163 = vector.insert %162, %161 [3, 3] : f64 into vector<4x4xf64>
      %164 = arith.addf %arg10, %163 : vector<4x4xf64>
      scf.yield %164 : vector<4x4xf64>
    }
    %33 = vector.transfer_read %arg4[%c0, %c16], %cst_7 {in_bounds = [true, true]} : tensor<4x20xf64>, vector<4x4xf64>
    %34 = arith.mulf %32, %33 : vector<4x4xf64>
    %35 = vector.extract %34[0] : vector<4xf64> from vector<4x4xf64>
    %36 = arith.addf %35, %cst_3 : vector<4xf64>
    %37 = vector.extract %34[1] : vector<4xf64> from vector<4x4xf64>
    %38 = arith.addf %37, %36 : vector<4xf64>
    %39 = vector.extract %34[2] : vector<4xf64> from vector<4x4xf64>
    %40 = arith.addf %39, %38 : vector<4xf64>
    %41 = vector.extract %34[3] : vector<4xf64> from vector<4x4xf64>
    %42 = arith.addf %41, %40 : vector<4xf64>
    %43 = vector.reduction <add>, %42, %27 : vector<4xf64> into f64
    %44 = vector.splat %43 : vector<f64>
    %45 = vector.transfer_write %44, %0[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %45[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_kernel_b1_full(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: tensor<2x20xf64> {bufferization.writable = true}, %arg6: f64, %arg7: f64, %arg8: f64, %arg9: f64, %arg10: f64) -> (tensor<2x20xf64>, f64) {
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
    %0 = tensor.empty() : tensor<f64>
    %1 = vector.splat %arg6 : vector<8xf64>
    %2 = vector.splat %arg7 : vector<8xf64>
    %3 = vector.splat %arg8 : vector<8xf64>
    %4 = vector.splat %arg9 : vector<8xf64>
    %5:2 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_5, %arg13 = %cst_5) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %42 = vector.transfer_read %arg0[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %43 = vector.transfer_read %arg1[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %44 = vector.transfer_read %arg2[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %45 = vector.transfer_read %arg3[%arg11, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %46 = arith.mulf %1, %42 fastmath<contract> : vector<8xf64>
      %47 = arith.mulf %2, %43 fastmath<contract> : vector<8xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<8xf64>
      %49 = arith.mulf %3, %44 fastmath<contract> : vector<8xf64>
      %50 = arith.mulf %4, %45 fastmath<contract> : vector<8xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<8xf64>
      %52 = arith.addf %48, %51 fastmath<contract> : vector<8xf64>
      %53 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %54 = vector.extract %53[0] : vector<1xf64> from vector<2x1xf64>
      %55 = vector.insert_strided_slice %54, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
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
      %74 = vector.insert %73, %cst_0 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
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
      %106 = vector.insert %105, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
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
      %131 = vector.insert %130, %cst_5 [0, 0] : f64 into vector<2x8xf64>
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
      %163 = vector.transfer_read %arg0[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %164 = vector.transfer_read %arg1[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %165 = vector.transfer_read %arg2[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %166 = vector.transfer_read %arg3[%arg11, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %167 = arith.mulf %1, %163 fastmath<contract> : vector<8xf64>
      %168 = arith.mulf %2, %164 fastmath<contract> : vector<8xf64>
      %169 = arith.addf %167, %168 fastmath<contract> : vector<8xf64>
      %170 = arith.mulf %3, %165 fastmath<contract> : vector<8xf64>
      %171 = arith.mulf %4, %166 fastmath<contract> : vector<8xf64>
      %172 = arith.addf %170, %171 fastmath<contract> : vector<8xf64>
      %173 = arith.addf %169, %172 fastmath<contract> : vector<8xf64>
      %174 = vector.extract %173[0] : f64 from vector<8xf64>
      %175 = vector.insert %174, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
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
      %200 = vector.insert %199, %cst_5 [0, 0] : f64 into vector<2x8xf64>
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
    %6 = vector.splat %arg10 : vector<2x8xf64>
    %7 = arith.mulf %6, %5#1 : vector<2x8xf64>
    %8 = vector.transfer_write %7, %arg5[%c0, %c0] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x20xf64>
    %9 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %10 = arith.mulf %5#1, %9 : vector<2x8xf64>
    %11 = vector.extract %10[0] : vector<8xf64> from vector<2x8xf64>
    %12 = arith.addf %11, %cst_4 : vector<8xf64>
    %13 = vector.extract %10[1] : vector<8xf64> from vector<2x8xf64>
    %14 = arith.addf %13, %12 : vector<8xf64>
    %15 = vector.reduction <add>, %14, %cst_6 : vector<8xf64> into f64
    %16 = arith.mulf %6, %5#0 : vector<2x8xf64>
    %17 = vector.transfer_write %16, %8[%c0, %c8] {in_bounds = [true, true]} : vector<2x8xf64>, tensor<2x20xf64>
    %18 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %19 = arith.mulf %5#0, %18 : vector<2x8xf64>
    %20 = vector.extract %19[0] : vector<8xf64> from vector<2x8xf64>
    %21 = arith.addf %20, %cst_4 : vector<8xf64>
    %22 = vector.extract %19[1] : vector<8xf64> from vector<2x8xf64>
    %23 = arith.addf %22, %21 : vector<8xf64>
    %24 = vector.reduction <add>, %23, %15 : vector<8xf64> into f64
    %25 = vector.splat %arg6 : vector<4xf64>
    %26 = vector.splat %arg7 : vector<4xf64>
    %27 = vector.splat %arg8 : vector<4xf64>
    %28 = vector.splat %arg9 : vector<4xf64>
    %29 = scf.for %arg11 = %c0 to %c20 step %c1 iter_args(%arg12 = %cst_3) -> (vector<2x4xf64>) {
      %42 = vector.transfer_read %arg0[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %43 = vector.transfer_read %arg1[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %44 = vector.transfer_read %arg2[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %45 = vector.transfer_read %arg3[%arg11, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %46 = arith.mulf %25, %42 fastmath<contract> : vector<4xf64>
      %47 = arith.mulf %26, %43 fastmath<contract> : vector<4xf64>
      %48 = arith.addf %46, %47 fastmath<contract> : vector<4xf64>
      %49 = arith.mulf %27, %44 fastmath<contract> : vector<4xf64>
      %50 = arith.mulf %28, %45 fastmath<contract> : vector<4xf64>
      %51 = arith.addf %49, %50 fastmath<contract> : vector<4xf64>
      %52 = arith.addf %48, %51 fastmath<contract> : vector<4xf64>
      %53 = vector.transfer_read %arg4[%c0, %arg11], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %54 = vector.extract %53[0] : vector<1xf64> from vector<2x1xf64>
      %55 = vector.insert_strided_slice %54, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %56 = vector.extract %53[1] : vector<1xf64> from vector<2x1xf64>
      %57 = vector.insert_strided_slice %56, %55 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %58 = vector.insert_strided_slice %54, %57 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %59 = vector.insert_strided_slice %56, %58 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %60 = vector.insert_strided_slice %54, %59 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %61 = vector.insert_strided_slice %56, %60 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %62 = vector.insert_strided_slice %54, %61 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %63 = vector.insert_strided_slice %56, %62 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %64 = vector.shuffle %63, %63 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %65 = vector.extract_strided_slice %64 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %66 = vector.insert %65, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %67 = vector.extract_strided_slice %64 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %69 = vector.extract_strided_slice %64 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %71 = vector.extract_strided_slice %64 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %73 = vector.extract_strided_slice %64 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %75 = vector.extract_strided_slice %64 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %77 = vector.extract_strided_slice %64 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %79 = vector.extract_strided_slice %64 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %81 = vector.extract %52[0] : f64 from vector<4xf64>
      %82 = vector.insert %81, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %83 = vector.extract %52[1] : f64 from vector<4xf64>
      %84 = vector.insert %83, %82 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %85 = vector.extract %52[2] : f64 from vector<4xf64>
      %86 = vector.insert %85, %84 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %87 = vector.extract %52[3] : f64 from vector<4xf64>
      %88 = vector.insert %87, %86 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %89 = vector.insert %81, %88 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %90 = vector.insert %83, %89 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %91 = vector.insert %85, %90 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %92 = vector.insert %87, %91 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %93 = arith.mulf %80, %92 : vector<2x4x1xf64>
      %94 = vector.extract %93[0, 0, 0] : f64 from vector<2x4x1xf64>
      %95 = vector.insert %94, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %96 = vector.extract %93[0, 1, 0] : f64 from vector<2x4x1xf64>
      %97 = vector.insert %96, %95 [0, 1] : f64 into vector<2x4xf64>
      %98 = vector.extract %93[0, 2, 0] : f64 from vector<2x4x1xf64>
      %99 = vector.insert %98, %97 [0, 2] : f64 into vector<2x4xf64>
      %100 = vector.extract %93[0, 3, 0] : f64 from vector<2x4x1xf64>
      %101 = vector.insert %100, %99 [0, 3] : f64 into vector<2x4xf64>
      %102 = vector.extract %93[1, 0, 0] : f64 from vector<2x4x1xf64>
      %103 = vector.insert %102, %101 [1, 0] : f64 into vector<2x4xf64>
      %104 = vector.extract %93[1, 1, 0] : f64 from vector<2x4x1xf64>
      %105 = vector.insert %104, %103 [1, 1] : f64 into vector<2x4xf64>
      %106 = vector.extract %93[1, 2, 0] : f64 from vector<2x4x1xf64>
      %107 = vector.insert %106, %105 [1, 2] : f64 into vector<2x4xf64>
      %108 = vector.extract %93[1, 3, 0] : f64 from vector<2x4x1xf64>
      %109 = vector.insert %108, %107 [1, 3] : f64 into vector<2x4xf64>
      %110 = arith.addf %arg12, %109 : vector<2x4xf64>
      scf.yield %110 : vector<2x4xf64>
    }
    %30 = vector.splat %arg10 : vector<2x4xf64>
    %31 = arith.mulf %30, %29 : vector<2x4xf64>
    %32 = vector.transfer_write %31, %17[%c0, %c16] {in_bounds = [true, true]} : vector<2x4xf64>, tensor<2x20xf64>
    %33 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x4xf64>
    %34 = arith.mulf %29, %33 : vector<2x4xf64>
    %35 = vector.extract %34[0] : vector<4xf64> from vector<2x4xf64>
    %36 = arith.addf %35, %cst_2 : vector<4xf64>
    %37 = vector.extract %34[1] : vector<4xf64> from vector<2x4xf64>
    %38 = arith.addf %37, %36 : vector<4xf64>
    %39 = vector.reduction <add>, %38, %24 : vector<4xf64> into f64
    %40 = vector.splat %39 : vector<f64>
    %41 = vector.transfer_write %40, %0[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %41[] : tensor<f64>
    return %32, %extracted : tensor<2x20xf64>, f64
  }
  func.func @vdw_kernel_b1_eo(%arg0: tensor<20x20xf64>, %arg1: tensor<20x20xf64>, %arg2: tensor<20x20xf64>, %arg3: tensor<20x20xf64>, %arg4: tensor<2x20xf64>, %arg5: f64, %arg6: f64, %arg7: f64, %arg8: f64) -> f64 {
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
    %0 = tensor.empty() : tensor<f64>
    %1 = vector.splat %arg5 : vector<8xf64>
    %2 = vector.splat %arg6 : vector<8xf64>
    %3 = vector.splat %arg7 : vector<8xf64>
    %4 = vector.splat %arg8 : vector<8xf64>
    %5:2 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_5, %arg11 = %cst_5) -> (vector<2x8xf64>, vector<2x8xf64>) {
      %34 = vector.transfer_read %arg0[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %35 = vector.transfer_read %arg1[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %36 = vector.transfer_read %arg2[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %37 = vector.transfer_read %arg3[%arg9, %c8], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %38 = arith.mulf %1, %34 fastmath<contract> : vector<8xf64>
      %39 = arith.mulf %2, %35 fastmath<contract> : vector<8xf64>
      %40 = arith.addf %38, %39 fastmath<contract> : vector<8xf64>
      %41 = arith.mulf %3, %36 fastmath<contract> : vector<8xf64>
      %42 = arith.mulf %4, %37 fastmath<contract> : vector<8xf64>
      %43 = arith.addf %41, %42 fastmath<contract> : vector<8xf64>
      %44 = arith.addf %40, %43 fastmath<contract> : vector<8xf64>
      %45 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %46 = vector.extract %45[0] : vector<1xf64> from vector<2x1xf64>
      %47 = vector.insert_strided_slice %46, %cst_1 {offsets = [0], strides = [1]} : vector<1xf64> into vector<16xf64>
      %48 = vector.extract %45[1] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %47 {offsets = [1], strides = [1]} : vector<1xf64> into vector<16xf64>
      %50 = vector.insert_strided_slice %46, %49 {offsets = [2], strides = [1]} : vector<1xf64> into vector<16xf64>
      %51 = vector.insert_strided_slice %48, %50 {offsets = [3], strides = [1]} : vector<1xf64> into vector<16xf64>
      %52 = vector.insert_strided_slice %46, %51 {offsets = [4], strides = [1]} : vector<1xf64> into vector<16xf64>
      %53 = vector.insert_strided_slice %48, %52 {offsets = [5], strides = [1]} : vector<1xf64> into vector<16xf64>
      %54 = vector.insert_strided_slice %46, %53 {offsets = [6], strides = [1]} : vector<1xf64> into vector<16xf64>
      %55 = vector.insert_strided_slice %48, %54 {offsets = [7], strides = [1]} : vector<1xf64> into vector<16xf64>
      %56 = vector.insert_strided_slice %46, %55 {offsets = [8], strides = [1]} : vector<1xf64> into vector<16xf64>
      %57 = vector.insert_strided_slice %48, %56 {offsets = [9], strides = [1]} : vector<1xf64> into vector<16xf64>
      %58 = vector.insert_strided_slice %46, %57 {offsets = [10], strides = [1]} : vector<1xf64> into vector<16xf64>
      %59 = vector.insert_strided_slice %48, %58 {offsets = [11], strides = [1]} : vector<1xf64> into vector<16xf64>
      %60 = vector.insert_strided_slice %46, %59 {offsets = [12], strides = [1]} : vector<1xf64> into vector<16xf64>
      %61 = vector.insert_strided_slice %48, %60 {offsets = [13], strides = [1]} : vector<1xf64> into vector<16xf64>
      %62 = vector.insert_strided_slice %46, %61 {offsets = [14], strides = [1]} : vector<1xf64> into vector<16xf64>
      %63 = vector.insert_strided_slice %48, %62 {offsets = [15], strides = [1]} : vector<1xf64> into vector<16xf64>
      %64 = vector.shuffle %63, %63 [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15] : vector<16xf64>, vector<16xf64>
      %65 = vector.extract_strided_slice %64 {offsets = [0], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %66 = vector.insert %65, %cst_0 [0, 0] : vector<1xf64> into vector<2x8x1xf64>
      %67 = vector.extract_strided_slice %64 {offsets = [1], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [0, 1] : vector<1xf64> into vector<2x8x1xf64>
      %69 = vector.extract_strided_slice %64 {offsets = [2], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [0, 2] : vector<1xf64> into vector<2x8x1xf64>
      %71 = vector.extract_strided_slice %64 {offsets = [3], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [0, 3] : vector<1xf64> into vector<2x8x1xf64>
      %73 = vector.extract_strided_slice %64 {offsets = [4], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %74 = vector.insert %73, %72 [0, 4] : vector<1xf64> into vector<2x8x1xf64>
      %75 = vector.extract_strided_slice %64 {offsets = [5], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %76 = vector.insert %75, %74 [0, 5] : vector<1xf64> into vector<2x8x1xf64>
      %77 = vector.extract_strided_slice %64 {offsets = [6], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %78 = vector.insert %77, %76 [0, 6] : vector<1xf64> into vector<2x8x1xf64>
      %79 = vector.extract_strided_slice %64 {offsets = [7], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %80 = vector.insert %79, %78 [0, 7] : vector<1xf64> into vector<2x8x1xf64>
      %81 = vector.extract_strided_slice %64 {offsets = [8], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %82 = vector.insert %81, %80 [1, 0] : vector<1xf64> into vector<2x8x1xf64>
      %83 = vector.extract_strided_slice %64 {offsets = [9], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %84 = vector.insert %83, %82 [1, 1] : vector<1xf64> into vector<2x8x1xf64>
      %85 = vector.extract_strided_slice %64 {offsets = [10], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %86 = vector.insert %85, %84 [1, 2] : vector<1xf64> into vector<2x8x1xf64>
      %87 = vector.extract_strided_slice %64 {offsets = [11], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %88 = vector.insert %87, %86 [1, 3] : vector<1xf64> into vector<2x8x1xf64>
      %89 = vector.extract_strided_slice %64 {offsets = [12], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %90 = vector.insert %89, %88 [1, 4] : vector<1xf64> into vector<2x8x1xf64>
      %91 = vector.extract_strided_slice %64 {offsets = [13], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %92 = vector.insert %91, %90 [1, 5] : vector<1xf64> into vector<2x8x1xf64>
      %93 = vector.extract_strided_slice %64 {offsets = [14], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %94 = vector.insert %93, %92 [1, 6] : vector<1xf64> into vector<2x8x1xf64>
      %95 = vector.extract_strided_slice %64 {offsets = [15], sizes = [1], strides = [1]} : vector<16xf64> to vector<1xf64>
      %96 = vector.insert %95, %94 [1, 7] : vector<1xf64> into vector<2x8x1xf64>
      %97 = vector.extract %44[0] : f64 from vector<8xf64>
      %98 = vector.insert %97, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %99 = vector.extract %44[1] : f64 from vector<8xf64>
      %100 = vector.insert %99, %98 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %101 = vector.extract %44[2] : f64 from vector<8xf64>
      %102 = vector.insert %101, %100 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %103 = vector.extract %44[3] : f64 from vector<8xf64>
      %104 = vector.insert %103, %102 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %105 = vector.extract %44[4] : f64 from vector<8xf64>
      %106 = vector.insert %105, %104 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %107 = vector.extract %44[5] : f64 from vector<8xf64>
      %108 = vector.insert %107, %106 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %109 = vector.extract %44[6] : f64 from vector<8xf64>
      %110 = vector.insert %109, %108 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %111 = vector.extract %44[7] : f64 from vector<8xf64>
      %112 = vector.insert %111, %110 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %113 = vector.insert %97, %112 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %114 = vector.insert %99, %113 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %115 = vector.insert %101, %114 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %116 = vector.insert %103, %115 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %117 = vector.insert %105, %116 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %118 = vector.insert %107, %117 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %119 = vector.insert %109, %118 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %120 = vector.insert %111, %119 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %121 = arith.mulf %96, %120 : vector<2x8x1xf64>
      %122 = vector.extract %121[0, 0, 0] : f64 from vector<2x8x1xf64>
      %123 = vector.insert %122, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %124 = vector.extract %121[0, 1, 0] : f64 from vector<2x8x1xf64>
      %125 = vector.insert %124, %123 [0, 1] : f64 into vector<2x8xf64>
      %126 = vector.extract %121[0, 2, 0] : f64 from vector<2x8x1xf64>
      %127 = vector.insert %126, %125 [0, 2] : f64 into vector<2x8xf64>
      %128 = vector.extract %121[0, 3, 0] : f64 from vector<2x8x1xf64>
      %129 = vector.insert %128, %127 [0, 3] : f64 into vector<2x8xf64>
      %130 = vector.extract %121[0, 4, 0] : f64 from vector<2x8x1xf64>
      %131 = vector.insert %130, %129 [0, 4] : f64 into vector<2x8xf64>
      %132 = vector.extract %121[0, 5, 0] : f64 from vector<2x8x1xf64>
      %133 = vector.insert %132, %131 [0, 5] : f64 into vector<2x8xf64>
      %134 = vector.extract %121[0, 6, 0] : f64 from vector<2x8x1xf64>
      %135 = vector.insert %134, %133 [0, 6] : f64 into vector<2x8xf64>
      %136 = vector.extract %121[0, 7, 0] : f64 from vector<2x8x1xf64>
      %137 = vector.insert %136, %135 [0, 7] : f64 into vector<2x8xf64>
      %138 = vector.extract %121[1, 0, 0] : f64 from vector<2x8x1xf64>
      %139 = vector.insert %138, %137 [1, 0] : f64 into vector<2x8xf64>
      %140 = vector.extract %121[1, 1, 0] : f64 from vector<2x8x1xf64>
      %141 = vector.insert %140, %139 [1, 1] : f64 into vector<2x8xf64>
      %142 = vector.extract %121[1, 2, 0] : f64 from vector<2x8x1xf64>
      %143 = vector.insert %142, %141 [1, 2] : f64 into vector<2x8xf64>
      %144 = vector.extract %121[1, 3, 0] : f64 from vector<2x8x1xf64>
      %145 = vector.insert %144, %143 [1, 3] : f64 into vector<2x8xf64>
      %146 = vector.extract %121[1, 4, 0] : f64 from vector<2x8x1xf64>
      %147 = vector.insert %146, %145 [1, 4] : f64 into vector<2x8xf64>
      %148 = vector.extract %121[1, 5, 0] : f64 from vector<2x8x1xf64>
      %149 = vector.insert %148, %147 [1, 5] : f64 into vector<2x8xf64>
      %150 = vector.extract %121[1, 6, 0] : f64 from vector<2x8x1xf64>
      %151 = vector.insert %150, %149 [1, 6] : f64 into vector<2x8xf64>
      %152 = vector.extract %121[1, 7, 0] : f64 from vector<2x8x1xf64>
      %153 = vector.insert %152, %151 [1, 7] : f64 into vector<2x8xf64>
      %154 = arith.addf %arg10, %153 : vector<2x8xf64>
      %155 = vector.transfer_read %arg0[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %156 = vector.transfer_read %arg1[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %157 = vector.transfer_read %arg2[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %158 = vector.transfer_read %arg3[%arg9, %c0], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<8xf64>
      %159 = arith.mulf %1, %155 fastmath<contract> : vector<8xf64>
      %160 = arith.mulf %2, %156 fastmath<contract> : vector<8xf64>
      %161 = arith.addf %159, %160 fastmath<contract> : vector<8xf64>
      %162 = arith.mulf %3, %157 fastmath<contract> : vector<8xf64>
      %163 = arith.mulf %4, %158 fastmath<contract> : vector<8xf64>
      %164 = arith.addf %162, %163 fastmath<contract> : vector<8xf64>
      %165 = arith.addf %161, %164 fastmath<contract> : vector<8xf64>
      %166 = vector.extract %165[0] : f64 from vector<8xf64>
      %167 = vector.insert %166, %cst_0 [0, 0, 0] : f64 into vector<2x8x1xf64>
      %168 = vector.extract %165[1] : f64 from vector<8xf64>
      %169 = vector.insert %168, %167 [0, 1, 0] : f64 into vector<2x8x1xf64>
      %170 = vector.extract %165[2] : f64 from vector<8xf64>
      %171 = vector.insert %170, %169 [0, 2, 0] : f64 into vector<2x8x1xf64>
      %172 = vector.extract %165[3] : f64 from vector<8xf64>
      %173 = vector.insert %172, %171 [0, 3, 0] : f64 into vector<2x8x1xf64>
      %174 = vector.extract %165[4] : f64 from vector<8xf64>
      %175 = vector.insert %174, %173 [0, 4, 0] : f64 into vector<2x8x1xf64>
      %176 = vector.extract %165[5] : f64 from vector<8xf64>
      %177 = vector.insert %176, %175 [0, 5, 0] : f64 into vector<2x8x1xf64>
      %178 = vector.extract %165[6] : f64 from vector<8xf64>
      %179 = vector.insert %178, %177 [0, 6, 0] : f64 into vector<2x8x1xf64>
      %180 = vector.extract %165[7] : f64 from vector<8xf64>
      %181 = vector.insert %180, %179 [0, 7, 0] : f64 into vector<2x8x1xf64>
      %182 = vector.insert %166, %181 [1, 0, 0] : f64 into vector<2x8x1xf64>
      %183 = vector.insert %168, %182 [1, 1, 0] : f64 into vector<2x8x1xf64>
      %184 = vector.insert %170, %183 [1, 2, 0] : f64 into vector<2x8x1xf64>
      %185 = vector.insert %172, %184 [1, 3, 0] : f64 into vector<2x8x1xf64>
      %186 = vector.insert %174, %185 [1, 4, 0] : f64 into vector<2x8x1xf64>
      %187 = vector.insert %176, %186 [1, 5, 0] : f64 into vector<2x8x1xf64>
      %188 = vector.insert %178, %187 [1, 6, 0] : f64 into vector<2x8x1xf64>
      %189 = vector.insert %180, %188 [1, 7, 0] : f64 into vector<2x8x1xf64>
      %190 = arith.mulf %96, %189 : vector<2x8x1xf64>
      %191 = vector.extract %190[0, 0, 0] : f64 from vector<2x8x1xf64>
      %192 = vector.insert %191, %cst_5 [0, 0] : f64 into vector<2x8xf64>
      %193 = vector.extract %190[0, 1, 0] : f64 from vector<2x8x1xf64>
      %194 = vector.insert %193, %192 [0, 1] : f64 into vector<2x8xf64>
      %195 = vector.extract %190[0, 2, 0] : f64 from vector<2x8x1xf64>
      %196 = vector.insert %195, %194 [0, 2] : f64 into vector<2x8xf64>
      %197 = vector.extract %190[0, 3, 0] : f64 from vector<2x8x1xf64>
      %198 = vector.insert %197, %196 [0, 3] : f64 into vector<2x8xf64>
      %199 = vector.extract %190[0, 4, 0] : f64 from vector<2x8x1xf64>
      %200 = vector.insert %199, %198 [0, 4] : f64 into vector<2x8xf64>
      %201 = vector.extract %190[0, 5, 0] : f64 from vector<2x8x1xf64>
      %202 = vector.insert %201, %200 [0, 5] : f64 into vector<2x8xf64>
      %203 = vector.extract %190[0, 6, 0] : f64 from vector<2x8x1xf64>
      %204 = vector.insert %203, %202 [0, 6] : f64 into vector<2x8xf64>
      %205 = vector.extract %190[0, 7, 0] : f64 from vector<2x8x1xf64>
      %206 = vector.insert %205, %204 [0, 7] : f64 into vector<2x8xf64>
      %207 = vector.extract %190[1, 0, 0] : f64 from vector<2x8x1xf64>
      %208 = vector.insert %207, %206 [1, 0] : f64 into vector<2x8xf64>
      %209 = vector.extract %190[1, 1, 0] : f64 from vector<2x8x1xf64>
      %210 = vector.insert %209, %208 [1, 1] : f64 into vector<2x8xf64>
      %211 = vector.extract %190[1, 2, 0] : f64 from vector<2x8x1xf64>
      %212 = vector.insert %211, %210 [1, 2] : f64 into vector<2x8xf64>
      %213 = vector.extract %190[1, 3, 0] : f64 from vector<2x8x1xf64>
      %214 = vector.insert %213, %212 [1, 3] : f64 into vector<2x8xf64>
      %215 = vector.extract %190[1, 4, 0] : f64 from vector<2x8x1xf64>
      %216 = vector.insert %215, %214 [1, 4] : f64 into vector<2x8xf64>
      %217 = vector.extract %190[1, 5, 0] : f64 from vector<2x8x1xf64>
      %218 = vector.insert %217, %216 [1, 5] : f64 into vector<2x8xf64>
      %219 = vector.extract %190[1, 6, 0] : f64 from vector<2x8x1xf64>
      %220 = vector.insert %219, %218 [1, 6] : f64 into vector<2x8xf64>
      %221 = vector.extract %190[1, 7, 0] : f64 from vector<2x8x1xf64>
      %222 = vector.insert %221, %220 [1, 7] : f64 into vector<2x8xf64>
      %223 = arith.addf %arg11, %222 : vector<2x8xf64>
      scf.yield %154, %223 : vector<2x8xf64>, vector<2x8xf64>
    }
    %6 = vector.transfer_read %arg4[%c0, %c0], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %7 = arith.mulf %5#1, %6 : vector<2x8xf64>
    %8 = vector.extract %7[0] : vector<8xf64> from vector<2x8xf64>
    %9 = arith.addf %8, %cst_4 : vector<8xf64>
    %10 = vector.extract %7[1] : vector<8xf64> from vector<2x8xf64>
    %11 = arith.addf %10, %9 : vector<8xf64>
    %12 = vector.reduction <add>, %11, %cst_6 : vector<8xf64> into f64
    %13 = vector.transfer_read %arg4[%c0, %c8], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x8xf64>
    %14 = arith.mulf %5#0, %13 : vector<2x8xf64>
    %15 = vector.extract %14[0] : vector<8xf64> from vector<2x8xf64>
    %16 = arith.addf %15, %cst_4 : vector<8xf64>
    %17 = vector.extract %14[1] : vector<8xf64> from vector<2x8xf64>
    %18 = arith.addf %17, %16 : vector<8xf64>
    %19 = vector.reduction <add>, %18, %12 : vector<8xf64> into f64
    %20 = vector.splat %arg5 : vector<4xf64>
    %21 = vector.splat %arg6 : vector<4xf64>
    %22 = vector.splat %arg7 : vector<4xf64>
    %23 = vector.splat %arg8 : vector<4xf64>
    %24 = scf.for %arg9 = %c0 to %c20 step %c1 iter_args(%arg10 = %cst_3) -> (vector<2x4xf64>) {
      %34 = vector.transfer_read %arg0[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %35 = vector.transfer_read %arg1[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %36 = vector.transfer_read %arg2[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %37 = vector.transfer_read %arg3[%arg9, %c16], %cst_6 {in_bounds = [true]} : tensor<20x20xf64>, vector<4xf64>
      %38 = arith.mulf %20, %34 fastmath<contract> : vector<4xf64>
      %39 = arith.mulf %21, %35 fastmath<contract> : vector<4xf64>
      %40 = arith.addf %38, %39 fastmath<contract> : vector<4xf64>
      %41 = arith.mulf %22, %36 fastmath<contract> : vector<4xf64>
      %42 = arith.mulf %23, %37 fastmath<contract> : vector<4xf64>
      %43 = arith.addf %41, %42 fastmath<contract> : vector<4xf64>
      %44 = arith.addf %40, %43 fastmath<contract> : vector<4xf64>
      %45 = vector.transfer_read %arg4[%c0, %arg9], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x1xf64>
      %46 = vector.extract %45[0] : vector<1xf64> from vector<2x1xf64>
      %47 = vector.insert_strided_slice %46, %cst_4 {offsets = [0], strides = [1]} : vector<1xf64> into vector<8xf64>
      %48 = vector.extract %45[1] : vector<1xf64> from vector<2x1xf64>
      %49 = vector.insert_strided_slice %48, %47 {offsets = [1], strides = [1]} : vector<1xf64> into vector<8xf64>
      %50 = vector.insert_strided_slice %46, %49 {offsets = [2], strides = [1]} : vector<1xf64> into vector<8xf64>
      %51 = vector.insert_strided_slice %48, %50 {offsets = [3], strides = [1]} : vector<1xf64> into vector<8xf64>
      %52 = vector.insert_strided_slice %46, %51 {offsets = [4], strides = [1]} : vector<1xf64> into vector<8xf64>
      %53 = vector.insert_strided_slice %48, %52 {offsets = [5], strides = [1]} : vector<1xf64> into vector<8xf64>
      %54 = vector.insert_strided_slice %46, %53 {offsets = [6], strides = [1]} : vector<1xf64> into vector<8xf64>
      %55 = vector.insert_strided_slice %48, %54 {offsets = [7], strides = [1]} : vector<1xf64> into vector<8xf64>
      %56 = vector.shuffle %55, %55 [0, 2, 4, 6, 1, 3, 5, 7] : vector<8xf64>, vector<8xf64>
      %57 = vector.extract_strided_slice %56 {offsets = [0], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %58 = vector.insert %57, %cst [0, 0] : vector<1xf64> into vector<2x4x1xf64>
      %59 = vector.extract_strided_slice %56 {offsets = [1], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %60 = vector.insert %59, %58 [0, 1] : vector<1xf64> into vector<2x4x1xf64>
      %61 = vector.extract_strided_slice %56 {offsets = [2], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %62 = vector.insert %61, %60 [0, 2] : vector<1xf64> into vector<2x4x1xf64>
      %63 = vector.extract_strided_slice %56 {offsets = [3], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %64 = vector.insert %63, %62 [0, 3] : vector<1xf64> into vector<2x4x1xf64>
      %65 = vector.extract_strided_slice %56 {offsets = [4], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %66 = vector.insert %65, %64 [1, 0] : vector<1xf64> into vector<2x4x1xf64>
      %67 = vector.extract_strided_slice %56 {offsets = [5], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %68 = vector.insert %67, %66 [1, 1] : vector<1xf64> into vector<2x4x1xf64>
      %69 = vector.extract_strided_slice %56 {offsets = [6], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %70 = vector.insert %69, %68 [1, 2] : vector<1xf64> into vector<2x4x1xf64>
      %71 = vector.extract_strided_slice %56 {offsets = [7], sizes = [1], strides = [1]} : vector<8xf64> to vector<1xf64>
      %72 = vector.insert %71, %70 [1, 3] : vector<1xf64> into vector<2x4x1xf64>
      %73 = vector.extract %44[0] : f64 from vector<4xf64>
      %74 = vector.insert %73, %cst [0, 0, 0] : f64 into vector<2x4x1xf64>
      %75 = vector.extract %44[1] : f64 from vector<4xf64>
      %76 = vector.insert %75, %74 [0, 1, 0] : f64 into vector<2x4x1xf64>
      %77 = vector.extract %44[2] : f64 from vector<4xf64>
      %78 = vector.insert %77, %76 [0, 2, 0] : f64 into vector<2x4x1xf64>
      %79 = vector.extract %44[3] : f64 from vector<4xf64>
      %80 = vector.insert %79, %78 [0, 3, 0] : f64 into vector<2x4x1xf64>
      %81 = vector.insert %73, %80 [1, 0, 0] : f64 into vector<2x4x1xf64>
      %82 = vector.insert %75, %81 [1, 1, 0] : f64 into vector<2x4x1xf64>
      %83 = vector.insert %77, %82 [1, 2, 0] : f64 into vector<2x4x1xf64>
      %84 = vector.insert %79, %83 [1, 3, 0] : f64 into vector<2x4x1xf64>
      %85 = arith.mulf %72, %84 : vector<2x4x1xf64>
      %86 = vector.extract %85[0, 0, 0] : f64 from vector<2x4x1xf64>
      %87 = vector.insert %86, %cst_3 [0, 0] : f64 into vector<2x4xf64>
      %88 = vector.extract %85[0, 1, 0] : f64 from vector<2x4x1xf64>
      %89 = vector.insert %88, %87 [0, 1] : f64 into vector<2x4xf64>
      %90 = vector.extract %85[0, 2, 0] : f64 from vector<2x4x1xf64>
      %91 = vector.insert %90, %89 [0, 2] : f64 into vector<2x4xf64>
      %92 = vector.extract %85[0, 3, 0] : f64 from vector<2x4x1xf64>
      %93 = vector.insert %92, %91 [0, 3] : f64 into vector<2x4xf64>
      %94 = vector.extract %85[1, 0, 0] : f64 from vector<2x4x1xf64>
      %95 = vector.insert %94, %93 [1, 0] : f64 into vector<2x4xf64>
      %96 = vector.extract %85[1, 1, 0] : f64 from vector<2x4x1xf64>
      %97 = vector.insert %96, %95 [1, 1] : f64 into vector<2x4xf64>
      %98 = vector.extract %85[1, 2, 0] : f64 from vector<2x4x1xf64>
      %99 = vector.insert %98, %97 [1, 2] : f64 into vector<2x4xf64>
      %100 = vector.extract %85[1, 3, 0] : f64 from vector<2x4x1xf64>
      %101 = vector.insert %100, %99 [1, 3] : f64 into vector<2x4xf64>
      %102 = arith.addf %arg10, %101 : vector<2x4xf64>
      scf.yield %102 : vector<2x4xf64>
    }
    %25 = vector.transfer_read %arg4[%c0, %c16], %cst_6 {in_bounds = [true, true]} : tensor<2x20xf64>, vector<2x4xf64>
    %26 = arith.mulf %24, %25 : vector<2x4xf64>
    %27 = vector.extract %26[0] : vector<4xf64> from vector<2x4xf64>
    %28 = arith.addf %27, %cst_2 : vector<4xf64>
    %29 = vector.extract %26[1] : vector<4xf64> from vector<2x4xf64>
    %30 = arith.addf %29, %28 : vector<4xf64>
    %31 = vector.reduction <add>, %30, %19 : vector<4xf64> into f64
    %32 = vector.splat %31 : vector<f64>
    %33 = vector.transfer_write %32, %0[] : vector<f64>, tensor<f64>
    %extracted = tensor.extract %33[] : tensor<f64>
    return %extracted : f64
  }
  func.func @vdw_batch_b2_full(%arg0: tensor<65536x20x20xf64>, %arg1: tensor<65536x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<16x4x20xf64>, %arg8: tensor<16x4x20xf64> {bufferization.writable = true}, %arg9: index, %arg10: f64) -> (tensor<16x4x20xf64>, f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0:2 = scf.for %arg11 = %c0 to %arg9 step %c1 iter_args(%arg12 = %arg8, %arg13 = %cst) -> (tensor<16x4x20xf64>, f64) {
      %extracted = tensor.extract %arg2[%arg11] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_0 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_1 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_2 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_3 = tensor.extract_slice %arg7[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_slice_4 = tensor.extract_slice %arg12[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_5 = tensor.extract %arg3[%arg11] : tensor<16xf64>
      %extracted_6 = tensor.extract %arg4[%arg11] : tensor<16xf64>
      %extracted_7 = tensor.extract %arg5[%arg11] : tensor<16xf64>
      %extracted_8 = tensor.extract %arg6[%arg11] : tensor<16xf64>
      %3:2 = func.call @vdw_kernel_b2_full(%extracted_slice, %extracted_slice_0, %extracted_slice_1, %extracted_slice_2, %extracted_slice_3, %extracted_slice_4, %extracted_5, %extracted_6, %extracted_7, %extracted_8, %arg10) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64, f64) -> (tensor<4x20xf64>, f64)
      %inserted_slice = tensor.insert_slice %3#0 into %arg12[%arg11, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<4x20xf64> into tensor<16x4x20xf64>
      %4 = arith.addf %arg13, %3#1 : f64
      scf.yield %inserted_slice, %4 : tensor<16x4x20xf64>, f64
    }
    return %0#0, %0#1 : tensor<16x4x20xf64>, f64
  }
  func.func @vdw_batch_b2_eo(%arg0: tensor<65536x20x20xf64>, %arg1: tensor<65536x20x20xf64>, %arg2: tensor<16xi64>, %arg3: tensor<16xf64>, %arg4: tensor<16xf64>, %arg5: tensor<16xf64>, %arg6: tensor<16xf64>, %arg7: tensor<16x4x20xf64>, %arg8: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %0 = scf.for %arg9 = %c0 to %arg8 step %c1 iter_args(%arg10 = %cst) -> (f64) {
      %extracted = tensor.extract %arg2[%arg9] : tensor<16xi64>
      %1 = arith.index_cast %extracted : i64 to index
      %2 = arith.addi %1, %c1 : index
      %extracted_slice = tensor.extract_slice %arg0[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_0 = tensor.extract_slice %arg0[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_1 = tensor.extract_slice %arg1[%1, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_2 = tensor.extract_slice %arg1[%2, 0, 0] [1, 20, 20] [1, 1, 1] : tensor<65536x20x20xf64> to tensor<20x20xf64>
      %extracted_slice_3 = tensor.extract_slice %arg7[%arg9, 0, 0] [1, 4, 20] [1, 1, 1] : tensor<16x4x20xf64> to tensor<4x20xf64>
      %extracted_4 = tensor.extract %arg3[%arg9] : tensor<16xf64>
      %extracted_5 = tensor.extract %arg4[%arg9] : tensor<16xf64>
      %extracted_6 = tensor.extract %arg5[%arg9] : tensor<16xf64>
      %extracted_7 = tensor.extract %arg6[%arg9] : tensor<16xf64>
      %3 = func.call @vdw_kernel_b2_eo(%extracted_slice, %extracted_slice_0, %extracted_slice_1, %extracted_slice_2, %extracted_slice_3, %extracted_4, %extracted_5, %extracted_6, %extracted_7) : (tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<20x20xf64>, tensor<4x20xf64>, f64, f64, f64, f64) -> f64
      %4 = arith.addf %arg10, %3 : f64
      scf.yield %4 : f64
    }
    return %0 : f64
  }
}

