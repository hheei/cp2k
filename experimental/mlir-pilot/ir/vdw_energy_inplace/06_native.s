	.file	"LLVMDialectModule"
	.text
	.globl	vdw_core_b2_full_pad24          # -- Begin function vdw_core_b2_full_pad24
	.p2align	4
	.type	vdw_core_b2_full_pad24,@function
vdw_core_b2_full_pad24:                 # @vdw_core_b2_full_pad24
# %bb.0:
	vbroadcastsd	%xmm0, %zmm5
	vbroadcastsd	%xmm1, %zmm7
	vbroadcastsd	%xmm2, %zmm8
	vbroadcastsd	%xmm3, %zmm9
	movq	$-1, %rax
	movl	$8, %r10d
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm1, %xmm1, %xmm1
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm7, %zmm13
	vmulpd	(%rcx,%r10,8), %zmm9, %zmm14
	vmulpd	-64(%rsi,%r10,8), %zmm7, %zmm19
	vbroadcastsd	8(%r8,%rax,8), %zmm15
	vbroadcastsd	200(%r8,%rax,8), %zmm16
	vbroadcastsd	392(%r8,%rax,8), %zmm17
	vbroadcastsd	584(%r8,%rax,8), %zmm18
	incq	%rax
	vfmadd231pd	(%rdi,%r10,8), %zmm5, %zmm13 # zmm13 = (zmm5 * mem) + zmm13
	vfmadd231pd	(%rdx,%r10,8), %zmm8, %zmm14 # zmm14 = (zmm8 * mem) + zmm14
	vfmadd231pd	-64(%rdi,%r10,8), %zmm5, %zmm19 # zmm19 = (zmm5 * mem) + zmm19
	vaddpd	%zmm14, %zmm13, %zmm13
	vmulpd	-64(%rcx,%r10,8), %zmm9, %zmm14
	vfmadd231pd	-64(%rdx,%r10,8), %zmm8, %zmm14 # zmm14 = (zmm8 * mem) + zmm14
	vfmadd231pd	%zmm13, %zmm15, %zmm3   # zmm3 = (zmm15 * zmm13) + zmm3
	vfmadd231pd	%zmm13, %zmm16, %zmm2   # zmm2 = (zmm16 * zmm13) + zmm2
	vfmadd231pd	%zmm13, %zmm17, %zmm1   # zmm1 = (zmm17 * zmm13) + zmm1
	vfmadd231pd	%zmm13, %zmm18, %zmm0   # zmm0 = (zmm18 * zmm13) + zmm0
	addq	$24, %r10
	vaddpd	%zmm14, %zmm19, %zmm13
	vfmadd231pd	%zmm15, %zmm13, %zmm6   # zmm6 = (zmm13 * zmm15) + zmm6
	vfmadd231pd	%zmm16, %zmm13, %zmm12  # zmm12 = (zmm13 * zmm16) + zmm12
	vfmadd231pd	%zmm17, %zmm13, %zmm11  # zmm11 = (zmm13 * zmm17) + zmm11
	vfmadd231pd	%zmm13, %zmm18, %zmm10  # zmm10 = (zmm18 * zmm13) + zmm10
	cmpq	$19, %rax
	jb	.LBB0_1
# %bb.2:
	vbroadcastsd	%xmm4, %zmm4
	movq	$-1, %rax
	movl	$16, %r10d
	vmulpd	%zmm6, %zmm4, %zmm13
	vmulpd	%zmm12, %zmm4, %zmm14
	vmulpd	%zmm11, %zmm4, %zmm15
	vmulpd	%zmm10, %zmm4, %zmm16
	vmovupd	%zmm13, (%r9)
	vmovupd	%zmm14, 192(%r9)
	vmovupd	%zmm15, 384(%r9)
	vmovupd	%zmm16, 576(%r9)
	vmulpd	%zmm3, %zmm4, %zmm13
	vmulpd	%zmm2, %zmm4, %zmm14
	vmulpd	%zmm1, %zmm4, %zmm15
	vmulpd	%zmm0, %zmm4, %zmm16
	vmovupd	(%r8), %zmm24
	vmovupd	192(%r8), %zmm23
	vmovupd	384(%r8), %zmm22
	vmovupd	576(%r8), %zmm21
	vmovupd	%zmm13, 64(%r9)
	vmovupd	%zmm14, 256(%r9)
	vmovupd	%zmm15, 448(%r9)
	vmovupd	%zmm16, 640(%r9)
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm16, %xmm16, %xmm16
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm14, %xmm14, %xmm14
	vmovupd	64(%r8), %zmm20
	vmovupd	256(%r8), %zmm19
	vmovupd	448(%r8), %zmm18
	vmovupd	640(%r8), %zmm17
	.p2align	4
.LBB0_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm7, %zmm25
	vmulpd	(%rcx,%r10,8), %zmm9, %zmm26
	vfmadd231pd	(%rdi,%r10,8), %zmm5, %zmm25 # zmm25 = (zmm5 * mem) + zmm25
	vfmadd231pd	(%rdx,%r10,8), %zmm8, %zmm26 # zmm26 = (zmm8 * mem) + zmm26
	addq	$24, %r10
	vaddpd	%zmm26, %zmm25, %zmm25
	vfmadd231pd	8(%r8,%rax,8){1to8}, %zmm25, %zmm13 # zmm13 = (zmm25 * mem) + zmm13
	vfmadd231pd	200(%r8,%rax,8){1to8}, %zmm25, %zmm16 # zmm16 = (zmm25 * mem) + zmm16
	vfmadd231pd	392(%r8,%rax,8){1to8}, %zmm25, %zmm15 # zmm15 = (zmm25 * mem) + zmm15
	vfmadd231pd	584(%r8,%rax,8){1to8}, %zmm25, %zmm14 # zmm14 = (zmm25 * mem) + zmm14
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB0_3
# %bb.4:
	vxorpd	%xmm5, %xmm5, %xmm5
	vfmadd213pd	%zmm5, %zmm6, %zmm24    # zmm24 = (zmm6 * zmm24) + zmm5
	vfmadd213pd	%zmm5, %zmm3, %zmm20    # zmm20 = (zmm3 * zmm20) + zmm5
	vmulpd	%zmm15, %zmm4, %zmm3
	vfmadd213pd	%zmm24, %zmm12, %zmm23  # zmm23 = (zmm12 * zmm23) + zmm24
	vfmadd213pd	%zmm20, %zmm2, %zmm19   # zmm19 = (zmm2 * zmm19) + zmm20
	vmulpd	%zmm16, %zmm4, %zmm2
	vfmadd213pd	%zmm23, %zmm11, %zmm22  # zmm22 = (zmm11 * zmm22) + zmm23
	vfmadd213pd	%zmm19, %zmm1, %zmm18   # zmm18 = (zmm1 * zmm18) + zmm19
	vfmadd213pd	%zmm22, %zmm10, %zmm21  # zmm21 = (zmm10 * zmm21) + zmm22
	vfmadd213pd	%zmm18, %zmm0, %zmm17   # zmm17 = (zmm0 * zmm17) + zmm18
	vextractf64x4	$1, %zmm21, %ymm6
	vextractf64x4	$1, %zmm17, %ymm0
	vaddpd	%zmm6, %zmm21, %zmm6
	vaddpd	%zmm0, %zmm17, %zmm0
	vextractf128	$1, %ymm6, %xmm7
	vextractf128	$1, %ymm0, %xmm1
	vaddpd	%xmm7, %xmm6, %xmm6
	vaddpd	%xmm1, %xmm0, %xmm0
	vshufpd	$1, %xmm6, %xmm6, %xmm7         # xmm7 = xmm6[1,0]
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm7, %xmm6, %xmm6
	vxorpd	%xmm7, %xmm7, %xmm7
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm7, %xmm6, %xmm6
	vaddsd	%xmm0, %xmm6, %xmm0
	vmulpd	%zmm13, %zmm4, %zmm6
	vmulpd	%zmm14, %zmm4, %zmm4
	vmovupd	%zmm6, 128(%r9)
	vmovupd	%zmm2, 320(%r9)
	vmovupd	%zmm3, 512(%r9)
	vmovupd	%zmm4, 704(%r9)
	vfmadd231pd	128(%r8), %zmm13, %zmm5 # zmm5 = (zmm13 * mem) + zmm5
	vfmadd231pd	320(%r8), %zmm16, %zmm5 # zmm5 = (zmm16 * mem) + zmm5
	vfmadd231pd	512(%r8), %zmm15, %zmm5 # zmm5 = (zmm15 * mem) + zmm5
	vfmadd231pd	704(%r8), %zmm14, %zmm5 # zmm5 = (zmm14 * mem) + zmm5
	vextractf64x4	$1, %zmm5, %ymm1
	vaddpd	%zmm1, %zmm5, %zmm1
	vextractf128	$1, %ymm1, %xmm2
	vaddpd	%xmm2, %xmm1, %xmm1
	vshufpd	$1, %xmm1, %xmm1, %xmm2         # xmm2 = xmm1[1,0]
	vaddsd	%xmm2, %xmm1, %xmm1
	vaddsd	%xmm1, %xmm0, %xmm0
	vzeroupper
	retq
.Lfunc_end0:
	.size	vdw_core_b2_full_pad24, .Lfunc_end0-vdw_core_b2_full_pad24
                                        # -- End function
	.globl	vdw_core_b2_eo_pad24            # -- Begin function vdw_core_b2_eo_pad24
	.p2align	4
	.type	vdw_core_b2_eo_pad24,@function
vdw_core_b2_eo_pad24:                   # @vdw_core_b2_eo_pad24
# %bb.0:
	vbroadcastsd	%xmm0, %zmm4
	vbroadcastsd	%xmm1, %zmm6
	vbroadcastsd	%xmm2, %zmm7
	vbroadcastsd	%xmm3, %zmm8
	movq	$-1, %rax
	movl	$8, %r9d
	vxorpd	%xmm5, %xmm5, %xmm5
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm1, %xmm1, %xmm1
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB1_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm6, %zmm12
	vmulpd	(%rcx,%r9,8), %zmm8, %zmm13
	vmulpd	-64(%rsi,%r9,8), %zmm6, %zmm18
	vbroadcastsd	8(%r8,%rax,8), %zmm14
	vbroadcastsd	200(%r8,%rax,8), %zmm15
	vbroadcastsd	392(%r8,%rax,8), %zmm16
	vbroadcastsd	584(%r8,%rax,8), %zmm17
	incq	%rax
	vfmadd231pd	(%rdi,%r9,8), %zmm4, %zmm12 # zmm12 = (zmm4 * mem) + zmm12
	vfmadd231pd	(%rdx,%r9,8), %zmm7, %zmm13 # zmm13 = (zmm7 * mem) + zmm13
	vfmadd231pd	-64(%rdi,%r9,8), %zmm4, %zmm18 # zmm18 = (zmm4 * mem) + zmm18
	vaddpd	%zmm13, %zmm12, %zmm12
	vmulpd	-64(%rcx,%r9,8), %zmm8, %zmm13
	vfmadd231pd	-64(%rdx,%r9,8), %zmm7, %zmm13 # zmm13 = (zmm7 * mem) + zmm13
	vfmadd231pd	%zmm12, %zmm14, %zmm3   # zmm3 = (zmm14 * zmm12) + zmm3
	vfmadd231pd	%zmm12, %zmm15, %zmm2   # zmm2 = (zmm15 * zmm12) + zmm2
	vfmadd231pd	%zmm12, %zmm16, %zmm1   # zmm1 = (zmm16 * zmm12) + zmm1
	vfmadd231pd	%zmm12, %zmm17, %zmm0   # zmm0 = (zmm17 * zmm12) + zmm0
	addq	$24, %r9
	vaddpd	%zmm13, %zmm18, %zmm12
	vfmadd231pd	%zmm14, %zmm12, %zmm5   # zmm5 = (zmm12 * zmm14) + zmm5
	vfmadd231pd	%zmm15, %zmm12, %zmm11  # zmm11 = (zmm12 * zmm15) + zmm11
	vfmadd231pd	%zmm16, %zmm12, %zmm10  # zmm10 = (zmm12 * zmm16) + zmm10
	vfmadd231pd	%zmm12, %zmm17, %zmm9   # zmm9 = (zmm17 * zmm12) + zmm9
	cmpq	$19, %rax
	jb	.LBB1_1
# %bb.2:
	vmovupd	(%r8), %zmm21
	vmovupd	64(%r8), %zmm17
	vmovupd	192(%r8), %zmm22
	vmovupd	256(%r8), %zmm18
	vmovupd	384(%r8), %zmm23
	vmovupd	576(%r8), %zmm20
	vmovupd	448(%r8), %zmm19
	vmovupd	640(%r8), %zmm16
	movq	$-1, %rax
	movl	$16, %r9d
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm14, %xmm14, %xmm14
	vxorpd	%xmm13, %xmm13, %xmm13
	.p2align	4
.LBB1_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm6, %zmm24
	vmulpd	(%rcx,%r9,8), %zmm8, %zmm25
	vfmadd231pd	(%rdi,%r9,8), %zmm4, %zmm24 # zmm24 = (zmm4 * mem) + zmm24
	vfmadd231pd	(%rdx,%r9,8), %zmm7, %zmm25 # zmm25 = (zmm7 * mem) + zmm25
	addq	$24, %r9
	vaddpd	%zmm25, %zmm24, %zmm24
	vfmadd231pd	8(%r8,%rax,8){1to8}, %zmm24, %zmm12 # zmm12 = (zmm24 * mem) + zmm12
	vfmadd231pd	200(%r8,%rax,8){1to8}, %zmm24, %zmm15 # zmm15 = (zmm24 * mem) + zmm15
	vfmadd231pd	392(%r8,%rax,8){1to8}, %zmm24, %zmm14 # zmm14 = (zmm24 * mem) + zmm14
	vfmadd231pd	584(%r8,%rax,8){1to8}, %zmm24, %zmm13 # zmm13 = (zmm24 * mem) + zmm13
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB1_3
# %bb.4:
	vxorpd	%xmm4, %xmm4, %xmm4
	vfmadd213pd	%zmm4, %zmm3, %zmm17    # zmm17 = (zmm3 * zmm17) + zmm4
	vfmadd132pd	128(%r8), %zmm4, %zmm12 # zmm12 = (zmm12 * mem) + zmm4
	vfmadd213pd	%zmm4, %zmm5, %zmm21    # zmm21 = (zmm5 * zmm21) + zmm4
	vfmadd213pd	%zmm17, %zmm2, %zmm18   # zmm18 = (zmm2 * zmm18) + zmm17
	vfmadd231pd	320(%r8), %zmm15, %zmm12 # zmm12 = (zmm15 * mem) + zmm12
	vfmadd213pd	%zmm21, %zmm11, %zmm22  # zmm22 = (zmm11 * zmm22) + zmm21
	vfmadd213pd	%zmm18, %zmm1, %zmm19   # zmm19 = (zmm1 * zmm19) + zmm18
	vfmadd231pd	512(%r8), %zmm14, %zmm12 # zmm12 = (zmm14 * mem) + zmm12
	vfmadd213pd	%zmm22, %zmm10, %zmm23  # zmm23 = (zmm10 * zmm23) + zmm22
	vfmadd213pd	%zmm19, %zmm0, %zmm16   # zmm16 = (zmm0 * zmm16) + zmm19
	vfmadd231pd	704(%r8), %zmm13, %zmm12 # zmm12 = (zmm13 * mem) + zmm12
	vfmadd213pd	%zmm23, %zmm9, %zmm20   # zmm20 = (zmm9 * zmm20) + zmm23
	vextractf64x4	$1, %zmm16, %ymm0
	vextractf64x4	$1, %zmm20, %ymm5
	vaddpd	%zmm0, %zmm16, %zmm0
	vaddpd	%zmm5, %zmm20, %zmm5
	vextractf128	$1, %ymm0, %xmm1
	vextractf128	$1, %ymm5, %xmm6
	vaddpd	%xmm1, %xmm0, %xmm0
	vaddpd	%xmm6, %xmm5, %xmm5
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vshufpd	$1, %xmm5, %xmm5, %xmm6         # xmm6 = xmm5[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vextractf64x4	$1, %zmm12, %ymm1
	vaddsd	%xmm6, %xmm5, %xmm5
	vxorpd	%xmm6, %xmm6, %xmm6
	vaddpd	%zmm1, %zmm12, %zmm1
	vaddsd	%xmm6, %xmm5, %xmm5
	vextractf128	$1, %ymm1, %xmm2
	vaddsd	%xmm0, %xmm5, %xmm0
	vaddpd	%xmm2, %xmm1, %xmm1
	vshufpd	$1, %xmm1, %xmm1, %xmm2         # xmm2 = xmm1[1,0]
	vaddsd	%xmm2, %xmm1, %xmm1
	vaddsd	%xmm1, %xmm0, %xmm0
	vzeroupper
	retq
.Lfunc_end1:
	.size	vdw_core_b2_eo_pad24, .Lfunc_end1-vdw_core_b2_eo_pad24
                                        # -- End function
	.globl	vdw_core_b1_full_pad24          # -- Begin function vdw_core_b1_full_pad24
	.p2align	4
	.type	vdw_core_b1_full_pad24,@function
vdw_core_b1_full_pad24:                 # @vdw_core_b1_full_pad24
# %bb.0:
	vbroadcastsd	%xmm0, %zmm5
	vbroadcastsd	%xmm1, %zmm6
	vbroadcastsd	%xmm2, %zmm7
	vbroadcastsd	%xmm3, %zmm3
	movq	$-1, %rax
	movl	$8, %r10d
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm1, %xmm1, %xmm1
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB2_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm6, %zmm9
	vmulpd	(%rcx,%r10,8), %zmm3, %zmm10
	vmulpd	-64(%rsi,%r10,8), %zmm6, %zmm13
	vmulpd	-64(%rcx,%r10,8), %zmm3, %zmm12
	vbroadcastsd	8(%r8,%rax,8), %zmm14
	vbroadcastsd	200(%r8,%rax,8), %zmm11
	incq	%rax
	vfmadd231pd	(%rdi,%r10,8), %zmm5, %zmm9 # zmm9 = (zmm5 * mem) + zmm9
	vfmadd231pd	(%rdx,%r10,8), %zmm7, %zmm10 # zmm10 = (zmm7 * mem) + zmm10
	vfmadd231pd	-64(%rdi,%r10,8), %zmm5, %zmm13 # zmm13 = (zmm5 * mem) + zmm13
	vfmadd231pd	-64(%rdx,%r10,8), %zmm7, %zmm12 # zmm12 = (zmm7 * mem) + zmm12
	addq	$24, %r10
	vaddpd	%zmm10, %zmm9, %zmm9
	vfmadd231pd	%zmm9, %zmm14, %zmm1    # zmm1 = (zmm14 * zmm9) + zmm1
	vfmadd231pd	%zmm9, %zmm11, %zmm0    # zmm0 = (zmm11 * zmm9) + zmm0
	vaddpd	%zmm12, %zmm13, %zmm9
	vfmadd231pd	%zmm14, %zmm9, %zmm2    # zmm2 = (zmm9 * zmm14) + zmm2
	vfmadd231pd	%zmm9, %zmm11, %zmm8    # zmm8 = (zmm11 * zmm9) + zmm8
	cmpq	$19, %rax
	jb	.LBB2_1
# %bb.2:
	vbroadcastsd	%xmm4, %zmm4
	movq	$-1, %rax
	movl	$16, %r10d
	vmulpd	%zmm2, %zmm4, %zmm9
	vmulpd	%zmm8, %zmm4, %zmm10
	vmovupd	%zmm9, (%r9)
	vmovupd	%zmm10, 192(%r9)
	vmulpd	%zmm1, %zmm4, %zmm9
	vmulpd	%zmm0, %zmm4, %zmm10
	vmovupd	(%r8), %zmm14
	vmovupd	192(%r8), %zmm13
	vmovupd	%zmm9, 64(%r9)
	vmovupd	%zmm10, 256(%r9)
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm10, %xmm10, %xmm10
	vmovupd	64(%r8), %zmm12
	vmovupd	256(%r8), %zmm11
	.p2align	4
.LBB2_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm6, %zmm15
	vmulpd	(%rcx,%r10,8), %zmm3, %zmm16
	vfmadd231pd	(%rdi,%r10,8), %zmm5, %zmm15 # zmm15 = (zmm5 * mem) + zmm15
	vfmadd231pd	(%rdx,%r10,8), %zmm7, %zmm16 # zmm16 = (zmm7 * mem) + zmm16
	addq	$24, %r10
	vaddpd	%zmm16, %zmm15, %zmm15
	vfmadd231pd	8(%r8,%rax,8){1to8}, %zmm15, %zmm9 # zmm9 = (zmm15 * mem) + zmm9
	vfmadd231pd	200(%r8,%rax,8){1to8}, %zmm15, %zmm10 # zmm10 = (zmm15 * mem) + zmm10
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB2_3
# %bb.4:
	vxorpd	%xmm3, %xmm3, %xmm3
	vfmadd213pd	%zmm3, %zmm2, %zmm14    # zmm14 = (zmm2 * zmm14) + zmm3
	vfmadd213pd	%zmm3, %zmm1, %zmm12    # zmm12 = (zmm1 * zmm12) + zmm3
	vfmadd213pd	%zmm14, %zmm8, %zmm13   # zmm13 = (zmm8 * zmm13) + zmm14
	vfmadd213pd	%zmm12, %zmm0, %zmm11   # zmm11 = (zmm0 * zmm11) + zmm12
	vextractf64x4	$1, %zmm13, %ymm2
	vextractf64x4	$1, %zmm11, %ymm0
	vaddpd	%zmm2, %zmm13, %zmm2
	vaddpd	%zmm0, %zmm11, %zmm0
	vextractf128	$1, %ymm2, %xmm5
	vextractf128	$1, %ymm0, %xmm1
	vaddpd	%xmm5, %xmm2, %xmm2
	vaddpd	%xmm1, %xmm0, %xmm0
	vshufpd	$1, %xmm2, %xmm2, %xmm5         # xmm5 = xmm2[1,0]
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm5, %xmm2, %xmm2
	vxorpd	%xmm5, %xmm5, %xmm5
	vaddsd	%xmm1, %xmm0, %xmm0
	vmulpd	%zmm9, %zmm4, %zmm1
	vaddsd	%xmm5, %xmm2, %xmm2
	vmovupd	%zmm1, 128(%r9)
	vaddsd	%xmm0, %xmm2, %xmm0
	vmulpd	%zmm10, %zmm4, %zmm2
	vmovupd	%zmm2, 320(%r9)
	vfmadd231pd	128(%r8), %zmm9, %zmm3  # zmm3 = (zmm9 * mem) + zmm3
	vfmadd231pd	320(%r8), %zmm10, %zmm3 # zmm3 = (zmm10 * mem) + zmm3
	vextractf64x4	$1, %zmm3, %ymm1
	vaddpd	%zmm1, %zmm3, %zmm1
	vextractf128	$1, %ymm1, %xmm2
	vaddpd	%xmm2, %xmm1, %xmm1
	vshufpd	$1, %xmm1, %xmm1, %xmm2         # xmm2 = xmm1[1,0]
	vaddsd	%xmm2, %xmm1, %xmm1
	vaddsd	%xmm1, %xmm0, %xmm0
	vzeroupper
	retq
.Lfunc_end2:
	.size	vdw_core_b1_full_pad24, .Lfunc_end2-vdw_core_b1_full_pad24
                                        # -- End function
	.globl	vdw_core_b1_eo_pad24            # -- Begin function vdw_core_b1_eo_pad24
	.p2align	4
	.type	vdw_core_b1_eo_pad24,@function
vdw_core_b1_eo_pad24:                   # @vdw_core_b1_eo_pad24
# %bb.0:
	vbroadcastsd	%xmm0, %zmm4
	vbroadcastsd	%xmm1, %zmm5
	vbroadcastsd	%xmm2, %zmm6
	vbroadcastsd	%xmm3, %zmm3
	movq	$-1, %rax
	movl	$8, %r9d
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm1, %xmm1, %xmm1
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB3_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm5, %zmm8
	vmulpd	(%rcx,%r9,8), %zmm3, %zmm9
	vmulpd	-64(%rsi,%r9,8), %zmm5, %zmm12
	vmulpd	-64(%rcx,%r9,8), %zmm3, %zmm11
	vbroadcastsd	8(%r8,%rax,8), %zmm13
	vbroadcastsd	200(%r8,%rax,8), %zmm10
	incq	%rax
	vfmadd231pd	(%rdi,%r9,8), %zmm4, %zmm8 # zmm8 = (zmm4 * mem) + zmm8
	vfmadd231pd	(%rdx,%r9,8), %zmm6, %zmm9 # zmm9 = (zmm6 * mem) + zmm9
	vfmadd231pd	-64(%rdi,%r9,8), %zmm4, %zmm12 # zmm12 = (zmm4 * mem) + zmm12
	vfmadd231pd	-64(%rdx,%r9,8), %zmm6, %zmm11 # zmm11 = (zmm6 * mem) + zmm11
	addq	$24, %r9
	vaddpd	%zmm9, %zmm8, %zmm8
	vfmadd231pd	%zmm8, %zmm13, %zmm1    # zmm1 = (zmm13 * zmm8) + zmm1
	vfmadd231pd	%zmm8, %zmm10, %zmm0    # zmm0 = (zmm10 * zmm8) + zmm0
	vaddpd	%zmm11, %zmm12, %zmm8
	vfmadd231pd	%zmm13, %zmm8, %zmm2    # zmm2 = (zmm8 * zmm13) + zmm2
	vfmadd231pd	%zmm8, %zmm10, %zmm7    # zmm7 = (zmm10 * zmm8) + zmm7
	cmpq	$19, %rax
	jb	.LBB3_1
# %bb.2:
	vmovupd	(%r8), %zmm13
	vmovupd	64(%r8), %zmm11
	vmovupd	192(%r8), %zmm12
	vmovupd	256(%r8), %zmm10
	movq	$-1, %rax
	movl	$16, %r9d
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm9, %xmm9, %xmm9
	.p2align	4
.LBB3_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm5, %zmm14
	vmulpd	(%rcx,%r9,8), %zmm3, %zmm15
	vfmadd231pd	(%rdi,%r9,8), %zmm4, %zmm14 # zmm14 = (zmm4 * mem) + zmm14
	vfmadd231pd	(%rdx,%r9,8), %zmm6, %zmm15 # zmm15 = (zmm6 * mem) + zmm15
	addq	$24, %r9
	vaddpd	%zmm15, %zmm14, %zmm14
	vfmadd231pd	8(%r8,%rax,8){1to8}, %zmm14, %zmm8 # zmm8 = (zmm14 * mem) + zmm8
	vfmadd231pd	200(%r8,%rax,8){1to8}, %zmm14, %zmm9 # zmm9 = (zmm14 * mem) + zmm9
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB3_3
# %bb.4:
	vxorpd	%xmm3, %xmm3, %xmm3
	vfmadd213pd	%zmm3, %zmm2, %zmm13    # zmm13 = (zmm2 * zmm13) + zmm3
	vfmadd213pd	%zmm3, %zmm1, %zmm11    # zmm11 = (zmm1 * zmm11) + zmm3
	vfmadd132pd	128(%r8), %zmm3, %zmm8  # zmm8 = (zmm8 * mem) + zmm3
	vfmadd213pd	%zmm13, %zmm7, %zmm12   # zmm12 = (zmm7 * zmm12) + zmm13
	vfmadd213pd	%zmm11, %zmm0, %zmm10   # zmm10 = (zmm0 * zmm10) + zmm11
	vfmadd231pd	320(%r8), %zmm9, %zmm8  # zmm8 = (zmm9 * mem) + zmm8
	vextractf64x4	$1, %zmm12, %ymm2
	vextractf64x4	$1, %zmm10, %ymm0
	vaddpd	%zmm2, %zmm12, %zmm2
	vaddpd	%zmm0, %zmm10, %zmm0
	vextractf128	$1, %ymm2, %xmm4
	vextractf128	$1, %ymm0, %xmm1
	vaddpd	%xmm4, %xmm2, %xmm2
	vaddpd	%xmm1, %xmm0, %xmm0
	vshufpd	$1, %xmm2, %xmm2, %xmm4         # xmm4 = xmm2[1,0]
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm4, %xmm2, %xmm2
	vaddsd	%xmm1, %xmm0, %xmm0
	vextractf64x4	$1, %zmm8, %ymm1
	vxorpd	%xmm4, %xmm4, %xmm4
	vaddpd	%zmm1, %zmm8, %zmm1
	vaddsd	%xmm4, %xmm2, %xmm2
	vaddsd	%xmm0, %xmm2, %xmm0
	vextractf128	$1, %ymm1, %xmm2
	vaddpd	%xmm2, %xmm1, %xmm1
	vshufpd	$1, %xmm1, %xmm1, %xmm2         # xmm2 = xmm1[1,0]
	vaddsd	%xmm2, %xmm1, %xmm1
	vaddsd	%xmm1, %xmm0, %xmm0
	vzeroupper
	retq
.Lfunc_end3:
	.size	vdw_core_b1_eo_pad24, .Lfunc_end3-vdw_core_b1_eo_pad24
                                        # -- End function
	.globl	vdw_batch_b2_inplace_pad24      # -- Begin function vdw_batch_b2_inplace_pad24
	.p2align	4
	.type	vdw_batch_b2_inplace_pad24,@function
vdw_batch_b2_inplace_pad24:             # @vdw_batch_b2_inplace_pad24
# %bb.0:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-256, %rsp
	subq	$512, %rsp                      # imm = 0x200
	movq	%rsp, %rbx
	cmpq	$0, 48(%rbp)
	movq	%r9, 248(%rbx)                  # 8-byte Spill
	movq	%r8, 240(%rbx)                  # 8-byte Spill
	jle	.LBB4_1
# %bb.2:                                # %.lr.ph.preheader
	movq	24(%rbp), %r8
	vbroadcastsd	%xmm0, %zmm1
	vxorpd	%xmm2, %xmm2, %xmm2
	xorl	%r12d, %r12d
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB4_3:                                # %.lr.ph
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB4_4 Depth 2
                                        #     Child Loop BB4_6 Depth 2
	movq	40(%rbp), %rax
	movq	16(%rbp), %r10
	vbroadcastsd	(%rcx,%r12,8), %zmm3
	imulq	$3840, (%rdx,%r12,8), %r11      # imm = 0xF00
	leaq	(%r12,%rax), %r9
	movq	240(%rbx), %rax                 # 8-byte Reload
	vbroadcastsd	(%r10,%r12,8), %zmm6
	movq	%rsp, %r10
	addq	$-768, %r10                     # imm = 0xFD00
	andq	$-64, %r10
	vbroadcastsd	(%rax,%r12,8), %zmm4
	movq	248(%rbx), %rax                 # 8-byte Reload
	vbroadcastsd	(%rax,%r12,8), %zmm5
	movq	32(%rbp), %rax
	subq	%r9, %rax
	movq	%r10, %rsp
	leaq	(%r9,%r9,2), %r9
	leaq	(%rax,%rax,2), %rax
	shlq	$7, %r9
	shlq	$7, %rax
	vmovups	320(%r8,%r9), %zmm7
	leaq	(%r8,%rax), %r15
	leaq	(%r8,%r9), %r13
	vmovups	%zmm7, 320(%r10)
	vmovups	256(%r8,%r9), %zmm7
	vmovups	%zmm7, 256(%r10)
	vmovups	(%r8,%r9), %zmm7
	vmovups	64(%r8,%r9), %zmm8
	vmovups	128(%r8,%r9), %zmm9
	vmovups	192(%r8,%r9), %zmm10
	vmovups	%zmm10, 192(%r10)
	vmovups	%zmm9, 128(%r10)
	vmovups	%zmm8, 64(%r10)
	vmovups	%zmm7, (%r10)
	vmovups	(%r8,%rax), %zmm7
	vmovupd	64(%r8,%rax), %zmm8
	vmovupd	128(%r8,%rax), %zmm9
	vmovupd	192(%r8,%rax), %zmm10
	vmovups	%zmm7, 384(%r10)
	vmovupd	%zmm8, 448(%r10)
	vmovupd	%zmm9, 512(%r10)
	vmovupd	%zmm10, 576(%r10)
	vmovups	256(%r8,%rax), %zmm7
	vmovups	%zmm7, 640(%r10)
	vmovupd	320(%r8,%rax), %zmm7
	movq	%rsp, %rax
	addq	$-192, %rax
	andq	$-256, %rax
	vmovupd	%zmm7, 704(%r10)
	movq	%rax, %rsp
	leaq	3904(%r11), %r14
	movq	$-1, %r9
	vxorpd	%xmm13, %xmm13, %xmm13
	vmovapd	%zmm13, 128(%rax)
	vmovapd	%zmm13, 64(%rax)
	vmovapd	%zmm13, (%rax)
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm14, %xmm14, %xmm14
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm16, %xmm16, %xmm16
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm8, %xmm8, %xmm8
	.p2align	4
.LBB4_4:                                #   Parent Loop BB4_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%r14), %zmm4, %zmm11
	vmulpd	(%rsi,%r14), %zmm6, %zmm12
	vmulpd	-64(%rdi,%r14), %zmm4, %zmm21
	vbroadcastsd	8(%r10,%r9,8), %zmm17
	vbroadcastsd	200(%r10,%r9,8), %zmm18
	vbroadcastsd	392(%r10,%r9,8), %zmm19
	vbroadcastsd	584(%r10,%r9,8), %zmm20
	incq	%r9
	vfmadd231pd	-3840(%rdi,%r14), %zmm3, %zmm11 # zmm11 = (zmm3 * mem) + zmm11
	vfmadd231pd	-3840(%rsi,%r14), %zmm5, %zmm12 # zmm12 = (zmm5 * mem) + zmm12
	vfmadd231pd	-3904(%rdi,%r14), %zmm3, %zmm21 # zmm21 = (zmm3 * mem) + zmm21
	vaddpd	%zmm12, %zmm11, %zmm11
	vmulpd	-64(%rsi,%r14), %zmm6, %zmm12
	vfmadd231pd	-3904(%rsi,%r14), %zmm5, %zmm12 # zmm12 = (zmm5 * mem) + zmm12
	vfmadd231pd	%zmm11, %zmm17, %zmm16  # zmm16 = (zmm17 * zmm11) + zmm16
	vfmadd231pd	%zmm11, %zmm18, %zmm7   # zmm7 = (zmm18 * zmm11) + zmm7
	vfmadd231pd	%zmm11, %zmm19, %zmm15  # zmm15 = (zmm19 * zmm11) + zmm15
	vfmadd231pd	%zmm11, %zmm20, %zmm8   # zmm8 = (zmm20 * zmm11) + zmm8
	addq	$192, %r14
	vaddpd	%zmm12, %zmm21, %zmm11
	vfmadd231pd	%zmm17, %zmm11, %zmm13  # zmm13 = (zmm11 * zmm17) + zmm13
	vfmadd231pd	%zmm18, %zmm11, %zmm9   # zmm9 = (zmm11 * zmm18) + zmm9
	vfmadd231pd	%zmm19, %zmm11, %zmm14  # zmm14 = (zmm11 * zmm19) + zmm14
	vfmadd231pd	%zmm11, %zmm20, %zmm10  # zmm10 = (zmm20 * zmm11) + zmm10
	cmpq	$19, %r9
	jb	.LBB4_4
# %bb.5:                                #   in Loop: Header=BB4_3 Depth=1
	vmovapd	(%r10), %zmm19
	vmovapd	64(%r10), %zmm17
	vmulpd	%zmm13, %zmm1, %zmm12
	vmulpd	%zmm14, %zmm1, %zmm11
	subq	$-128, %r11
	movq	$-1, %r9
	vxorpd	%xmm20, %xmm20, %xmm20
	vxorpd	%xmm18, %xmm18, %xmm18
	vfmadd213pd	(%rax), %zmm13, %zmm19  # zmm19 = (zmm13 * zmm19) + mem
	vfmadd213pd	64(%rax), %zmm16, %zmm17 # zmm17 = (zmm16 * zmm17) + mem
	vmulpd	%zmm15, %zmm1, %zmm13
	vfmadd231pd	192(%r10), %zmm9, %zmm19 # zmm19 = (zmm9 * mem) + zmm19
	vfmadd231pd	256(%r10), %zmm7, %zmm17 # zmm17 = (zmm7 * mem) + zmm17
	vfmadd231pd	384(%r10), %zmm14, %zmm19 # zmm19 = (zmm14 * mem) + zmm19
	vfmadd231pd	448(%r10), %zmm15, %zmm17 # zmm17 = (zmm15 * mem) + zmm17
	vmulpd	%zmm16, %zmm1, %zmm14
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm16, %xmm16, %xmm16
	vfmadd231pd	576(%r10), %zmm10, %zmm19 # zmm19 = (zmm10 * mem) + zmm19
	vfmadd231pd	640(%r10), %zmm8, %zmm17 # zmm17 = (zmm8 * mem) + zmm17
	.p2align	4
.LBB4_6:                                #   Parent Loop BB4_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3840(%rdi,%r11), %zmm4, %zmm21
	vmulpd	3840(%rsi,%r11), %zmm6, %zmm22
	vfmadd231pd	(%rdi,%r11), %zmm3, %zmm21 # zmm21 = (zmm3 * mem) + zmm21
	vfmadd231pd	(%rsi,%r11), %zmm5, %zmm22 # zmm22 = (zmm5 * mem) + zmm22
	addq	$192, %r11
	vaddpd	%zmm22, %zmm21, %zmm21
	vfmadd231pd	8(%r10,%r9,8){1to8}, %zmm21, %zmm15 # zmm15 = (zmm21 * mem) + zmm15
	vfmadd231pd	200(%r10,%r9,8){1to8}, %zmm21, %zmm20 # zmm20 = (zmm21 * mem) + zmm20
	vfmadd231pd	392(%r10,%r9,8){1to8}, %zmm21, %zmm18 # zmm18 = (zmm21 * mem) + zmm18
	vfmadd231pd	584(%r10,%r9,8){1to8}, %zmm21, %zmm16 # zmm16 = (zmm21 * mem) + zmm16
	incq	%r9
	cmpq	$19, %r9
	jb	.LBB4_6
# %bb.7:                                #   in Loop: Header=BB4_3 Depth=1
	vextractf64x4	$1, %zmm19, %ymm5
	vmovapd	128(%r10), %zmm21
	vmulpd	%zmm9, %zmm1, %zmm3
	vmulpd	%zmm10, %zmm1, %zmm4
	vmulpd	%zmm18, %zmm1, %zmm10
	incq	%r12
	vfmadd213pd	128(%rax), %zmm15, %zmm21 # zmm21 = (zmm15 * zmm21) + mem
	vaddpd	%zmm5, %zmm19, %zmm5
	vextractf128	$1, %ymm5, %xmm6
	vfmadd231pd	320(%r10), %zmm20, %zmm21 # zmm21 = (zmm20 * mem) + zmm21
	vaddpd	%xmm6, %xmm5, %xmm5
	vfmadd231pd	512(%r10), %zmm18, %zmm21 # zmm21 = (zmm18 * mem) + zmm21
	vshufpd	$1, %xmm5, %xmm5, %xmm6         # xmm6 = xmm5[1,0]
	vaddsd	%xmm6, %xmm5, %xmm5
	vmulpd	%zmm7, %zmm1, %zmm6
	vmulpd	%zmm8, %zmm1, %zmm7
	vextractf64x4	$1, %zmm17, %ymm8
	vaddpd	%zmm8, %zmm17, %zmm8
	vfmadd231pd	704(%r10), %zmm16, %zmm21 # zmm21 = (zmm16 * mem) + zmm21
	vmulpd	%zmm16, %zmm1, %zmm17
	vmovupd	%zmm12, (%r13)
	vmovupd	%zmm14, 64(%r13)
	vaddsd	%xmm2, %xmm5, %xmm5
	vextractf128	$1, %ymm8, %xmm9
	vaddpd	%xmm9, %xmm8, %xmm8
	vshufpd	$1, %xmm8, %xmm8, %xmm9         # xmm9 = xmm8[1,0]
	vaddsd	%xmm9, %xmm8, %xmm8
	vmulpd	%zmm20, %zmm1, %zmm9
	vaddsd	%xmm5, %xmm8, %xmm5
	vmulpd	%zmm15, %zmm1, %zmm8
	vextractf64x4	$1, %zmm21, %ymm15
	vaddpd	%zmm15, %zmm21, %zmm15
	vmovupd	%zmm8, 128(%r13)
	vmovupd	%zmm3, 192(%r13)
	vmovupd	%zmm6, 256(%r13)
	vmovupd	%zmm9, 320(%r13)
	vmovupd	%zmm11, (%r15)
	vmovupd	%zmm13, 64(%r15)
	vmovupd	%zmm10, 128(%r15)
	vmovupd	%zmm4, 192(%r15)
	vmovupd	%zmm7, 256(%r15)
	vmovupd	%zmm17, 320(%r15)
	vextractf32x4	$1, %ymm15, %xmm16
	vaddpd	%xmm16, %xmm15, %xmm15
	vshufpd	$1, %xmm15, %xmm15, %xmm16      # xmm16 = xmm15[1,0]
	vaddsd	%xmm16, %xmm15, %xmm15
	vaddsd	%xmm5, %xmm15, %xmm5
	vaddsd	%xmm5, %xmm0, %xmm0
	cmpq	48(%rbp), %r12
	jl	.LBB4_3
	jmp	.LBB4_8
.LBB4_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB4_8:                                # %._crit_edge
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end4:
	.size	vdw_batch_b2_inplace_pad24, .Lfunc_end4-vdw_batch_b2_inplace_pad24
                                        # -- End function
	.globl	vdw_batch_b2_eo_pad24           # -- Begin function vdw_batch_b2_eo_pad24
	.p2align	4
	.type	vdw_batch_b2_eo_pad24,@function
vdw_batch_b2_eo_pad24:                  # @vdw_batch_b2_eo_pad24
# %bb.0:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-256, %rsp
	subq	$1024, %rsp                     # imm = 0x400
	movq	%rsp, %rbx
	cmpq	$0, 48(%rbp)
	jle	.LBB5_1
# %bb.2:                                # %.lr.ph
	movq	24(%rbp), %r14
	leaq	384(%rbx), %r12
	vxorpd	%xmm1, %xmm1, %xmm1
	xorl	%r13d, %r13d
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB5_3:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB5_4 Depth 2
                                        #     Child Loop BB5_6 Depth 2
	movq	40(%rbp), %rax
	movq	32(%rbp), %r11
	vbroadcastsd	(%rcx,%r13,8), %zmm2
	vbroadcastsd	(%r8,%r13,8), %zmm3
	vbroadcastsd	(%r9,%r13,8), %zmm4
	imulq	$3840, (%rdx,%r13,8), %r10      # imm = 0xF00
	addq	%r13, %rax
	leaq	(%rax,%rax,2), %r15
	subq	%rax, %r11
	movq	16(%rbp), %rax
	shlq	$7, %r15
	vmovups	320(%r14,%r15), %zmm6
	vbroadcastsd	(%rax,%r13,8), %zmm5
	leaq	(%r11,%r11,2), %rax
	shlq	$7, %rax
	vmovaps	%zmm6, 320(%rbx)
	vmovups	256(%r14,%r15), %zmm6
	vmovaps	%zmm6, 256(%rbx)
	vmovups	(%r14,%r15), %zmm6
	vmovups	64(%r14,%r15), %zmm7
	vmovups	128(%r14,%r15), %zmm8
	vmovups	192(%r14,%r15), %zmm9
	movq	%rsp, %r15
	addq	$-192, %r15
	andq	$-256, %r15
	vmovaps	%zmm9, 192(%rbx)
	vmovaps	%zmm8, 128(%rbx)
	vmovaps	%zmm7, 64(%rbx)
	vmovaps	%zmm6, (%rbx)
	vmovups	320(%r14,%rax), %zmm6
	vmovups	%zmm6, 320(%r12)
	vmovups	256(%r14,%rax), %zmm6
	vmovups	%zmm6, 256(%r12)
	vmovupd	(%r14,%rax), %zmm6
	vmovupd	64(%r14,%rax), %zmm7
	vmovupd	128(%r14,%rax), %zmm8
	vmovupd	192(%r14,%rax), %zmm9
	vmovupd	%zmm9, 192(%r12)
	vmovupd	%zmm8, 128(%r12)
	vmovupd	%zmm7, 64(%r12)
	vmovupd	%zmm6, (%r12)
	movq	%r15, %rsp
	leaq	3904(%r10), %r11
	movq	$-1, %rax
	vxorpd	%xmm6, %xmm6, %xmm6
	vmovapd	%zmm6, 128(%r15)
	vmovapd	%zmm6, 64(%r15)
	vmovapd	%zmm6, (%r15)
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm7, %xmm7, %xmm7
	.p2align	4
.LBB5_4:                                #   Parent Loop BB5_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%r11), %zmm3, %zmm14
	vmulpd	(%rsi,%r11), %zmm5, %zmm15
	vmulpd	-64(%rdi,%r11), %zmm3, %zmm20
	vbroadcastsd	8(%rbx,%rax,8), %zmm16
	vbroadcastsd	200(%rbx,%rax,8), %zmm17
	vbroadcastsd	392(%rbx,%rax,8), %zmm18
	vbroadcastsd	584(%rbx,%rax,8), %zmm19
	incq	%rax
	vfmadd231pd	-3840(%rdi,%r11), %zmm2, %zmm14 # zmm14 = (zmm2 * mem) + zmm14
	vfmadd231pd	-3840(%rsi,%r11), %zmm4, %zmm15 # zmm15 = (zmm4 * mem) + zmm15
	vfmadd231pd	-3904(%rdi,%r11), %zmm2, %zmm20 # zmm20 = (zmm2 * mem) + zmm20
	vaddpd	%zmm15, %zmm14, %zmm14
	vmulpd	-64(%rsi,%r11), %zmm5, %zmm15
	vfmadd231pd	-3904(%rsi,%r11), %zmm4, %zmm15 # zmm15 = (zmm4 * mem) + zmm15
	vfmadd231pd	%zmm14, %zmm16, %zmm10  # zmm10 = (zmm16 * zmm14) + zmm10
	vfmadd231pd	%zmm14, %zmm17, %zmm9   # zmm9 = (zmm17 * zmm14) + zmm9
	vfmadd231pd	%zmm14, %zmm18, %zmm8   # zmm8 = (zmm18 * zmm14) + zmm8
	vfmadd231pd	%zmm14, %zmm19, %zmm7   # zmm7 = (zmm19 * zmm14) + zmm7
	addq	$192, %r11
	vaddpd	%zmm15, %zmm20, %zmm14
	vfmadd231pd	%zmm16, %zmm14, %zmm6   # zmm6 = (zmm14 * zmm16) + zmm6
	vfmadd231pd	%zmm17, %zmm14, %zmm13  # zmm13 = (zmm14 * zmm17) + zmm13
	vfmadd231pd	%zmm18, %zmm14, %zmm12  # zmm12 = (zmm14 * zmm18) + zmm12
	vfmadd231pd	%zmm14, %zmm19, %zmm11  # zmm11 = (zmm19 * zmm14) + zmm11
	cmpq	$19, %rax
	jb	.LBB5_4
# %bb.5:                                #   in Loop: Header=BB5_3 Depth=1
	vmovapd	(%rbx), %zmm15
	vmovapd	64(%rbx), %zmm14
	subq	$-128, %r10
	movq	$-1, %rax
	vfmadd213pd	(%r15), %zmm6, %zmm15   # zmm15 = (zmm6 * zmm15) + mem
	vfmadd213pd	64(%r15), %zmm10, %zmm14 # zmm14 = (zmm10 * zmm14) + mem
	vxorpd	%xmm6, %xmm6, %xmm6
	vfmadd231pd	256(%rbx), %zmm9, %zmm14 # zmm14 = (zmm9 * mem) + zmm14
	vfmadd231pd	192(%rbx), %zmm13, %zmm15 # zmm15 = (zmm13 * mem) + zmm15
	vxorpd	%xmm9, %xmm9, %xmm9
	vfmadd231pd	448(%rbx), %zmm8, %zmm14 # zmm14 = (zmm8 * mem) + zmm14
	vfmadd231pd	384(%rbx), %zmm12, %zmm15 # zmm15 = (zmm12 * mem) + zmm15
	vxorpd	%xmm8, %xmm8, %xmm8
	vfmadd231pd	640(%rbx), %zmm7, %zmm14 # zmm14 = (zmm7 * mem) + zmm14
	vfmadd231pd	576(%rbx), %zmm11, %zmm15 # zmm15 = (zmm11 * mem) + zmm15
	vxorpd	%xmm7, %xmm7, %xmm7
	.p2align	4
.LBB5_6:                                #   Parent Loop BB5_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3840(%rdi,%r10), %zmm3, %zmm10
	vmulpd	3840(%rsi,%r10), %zmm5, %zmm11
	vfmadd231pd	(%rdi,%r10), %zmm2, %zmm10 # zmm10 = (zmm2 * mem) + zmm10
	vfmadd231pd	(%rsi,%r10), %zmm4, %zmm11 # zmm11 = (zmm4 * mem) + zmm11
	addq	$192, %r10
	vaddpd	%zmm11, %zmm10, %zmm10
	vfmadd231pd	8(%rbx,%rax,8){1to8}, %zmm10, %zmm6 # zmm6 = (zmm10 * mem) + zmm6
	vfmadd231pd	200(%rbx,%rax,8){1to8}, %zmm10, %zmm9 # zmm9 = (zmm10 * mem) + zmm9
	vfmadd231pd	392(%rbx,%rax,8){1to8}, %zmm10, %zmm8 # zmm8 = (zmm10 * mem) + zmm8
	vfmadd231pd	584(%rbx,%rax,8){1to8}, %zmm10, %zmm7 # zmm7 = (zmm10 * mem) + zmm7
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB5_6
# %bb.7:                                #   in Loop: Header=BB5_3 Depth=1
	vmovapd	128(%rbx), %zmm5
	vextractf64x4	$1, %zmm15, %ymm2
	incq	%r13
	vfmadd213pd	128(%r15), %zmm6, %zmm5 # zmm5 = (zmm6 * zmm5) + mem
	vaddpd	%zmm2, %zmm15, %zmm2
	vfmadd231pd	320(%rbx), %zmm9, %zmm5 # zmm5 = (zmm9 * mem) + zmm5
	vextractf128	$1, %ymm2, %xmm3
	vaddpd	%xmm3, %xmm2, %xmm2
	vfmadd231pd	512(%rbx), %zmm8, %zmm5 # zmm5 = (zmm8 * mem) + zmm5
	vshufpd	$1, %xmm2, %xmm2, %xmm3         # xmm3 = xmm2[1,0]
	vaddsd	%xmm3, %xmm2, %xmm2
	vextractf64x4	$1, %zmm14, %ymm3
	vfmadd231pd	704(%rbx), %zmm7, %zmm5 # zmm5 = (zmm7 * mem) + zmm5
	vaddpd	%zmm3, %zmm14, %zmm3
	vaddsd	%xmm1, %xmm2, %xmm2
	vextractf128	$1, %ymm3, %xmm4
	vaddpd	%xmm4, %xmm3, %xmm3
	vshufpd	$1, %xmm3, %xmm3, %xmm4         # xmm4 = xmm3[1,0]
	vaddsd	%xmm4, %xmm3, %xmm3
	vextractf64x4	$1, %zmm5, %ymm4
	vaddsd	%xmm3, %xmm2, %xmm2
	vaddpd	%zmm4, %zmm5, %zmm3
	vextractf128	$1, %ymm3, %xmm4
	vaddpd	%xmm4, %xmm3, %xmm3
	vshufpd	$1, %xmm3, %xmm3, %xmm4         # xmm4 = xmm3[1,0]
	vaddsd	%xmm4, %xmm3, %xmm3
	vaddsd	%xmm3, %xmm2, %xmm2
	vaddsd	%xmm2, %xmm0, %xmm0
	cmpq	48(%rbp), %r13
	jl	.LBB5_3
	jmp	.LBB5_8
.LBB5_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB5_8:                                # %._crit_edge
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end5:
	.size	vdw_batch_b2_eo_pad24, .Lfunc_end5-vdw_batch_b2_eo_pad24
                                        # -- End function
	.globl	vdw_single_b1_inplace_pad24     # -- Begin function vdw_single_b1_inplace_pad24
	.p2align	4
	.type	vdw_single_b1_inplace_pad24,@function
vdw_single_b1_inplace_pad24:            # @vdw_single_b1_inplace_pad24
# %bb.0:
	leaq	(%r9,%r9,2), %rax
	vbroadcastsd	%xmm0, %zmm5
	vbroadcastsd	%xmm1, %zmm6
	vbroadcastsd	%xmm2, %zmm7
	vbroadcastsd	%xmm3, %zmm3
	movl	$8, %r9d
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm1, %xmm1, %xmm1
	vxorpd	%xmm0, %xmm0, %xmm0
	shlq	$7, %rax
	addq	%r8, %rax
	movq	$-1, %r8
	.p2align	4
.LBB6_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm6, %zmm9
	vmulpd	(%rcx,%r9,8), %zmm3, %zmm10
	vmulpd	-64(%rsi,%r9,8), %zmm6, %zmm13
	vmulpd	-64(%rcx,%r9,8), %zmm3, %zmm12
	vbroadcastsd	8(%rax,%r8,8), %zmm14
	vbroadcastsd	200(%rax,%r8,8), %zmm11
	incq	%r8
	vfmadd231pd	(%rdi,%r9,8), %zmm5, %zmm9 # zmm9 = (zmm5 * mem) + zmm9
	vfmadd231pd	(%rdx,%r9,8), %zmm7, %zmm10 # zmm10 = (zmm7 * mem) + zmm10
	vfmadd231pd	-64(%rdi,%r9,8), %zmm5, %zmm13 # zmm13 = (zmm5 * mem) + zmm13
	vfmadd231pd	-64(%rdx,%r9,8), %zmm7, %zmm12 # zmm12 = (zmm7 * mem) + zmm12
	addq	$24, %r9
	vaddpd	%zmm10, %zmm9, %zmm9
	vfmadd231pd	%zmm9, %zmm14, %zmm1    # zmm1 = (zmm14 * zmm9) + zmm1
	vfmadd231pd	%zmm9, %zmm11, %zmm0    # zmm0 = (zmm11 * zmm9) + zmm0
	vaddpd	%zmm12, %zmm13, %zmm9
	vfmadd231pd	%zmm14, %zmm9, %zmm2    # zmm2 = (zmm9 * zmm14) + zmm2
	vfmadd231pd	%zmm9, %zmm11, %zmm8    # zmm8 = (zmm11 * zmm9) + zmm8
	cmpq	$19, %r8
	jb	.LBB6_1
# %bb.2:
	vmovupd	(%rax), %zmm14
	vmovupd	64(%rax), %zmm12
	vmovupd	192(%rax), %zmm13
	vmovupd	256(%rax), %zmm11
	movq	$-1, %r8
	movl	$16, %r9d
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm10, %xmm10, %xmm10
	.p2align	4
.LBB6_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm6, %zmm15
	vmulpd	(%rcx,%r9,8), %zmm3, %zmm16
	vfmadd231pd	(%rdi,%r9,8), %zmm5, %zmm15 # zmm15 = (zmm5 * mem) + zmm15
	vfmadd231pd	(%rdx,%r9,8), %zmm7, %zmm16 # zmm16 = (zmm7 * mem) + zmm16
	addq	$24, %r9
	vaddpd	%zmm16, %zmm15, %zmm15
	vfmadd231pd	8(%rax,%r8,8){1to8}, %zmm15, %zmm9 # zmm9 = (zmm15 * mem) + zmm9
	vfmadd231pd	200(%rax,%r8,8){1to8}, %zmm15, %zmm10 # zmm10 = (zmm15 * mem) + zmm10
	incq	%r8
	cmpq	$19, %r8
	jb	.LBB6_3
# %bb.4:
	vxorpd	%xmm15, %xmm15, %xmm15
	vfmadd213pd	%zmm15, %zmm1, %zmm12   # zmm12 = (zmm1 * zmm12) + zmm15
	vfmadd213pd	%zmm15, %zmm2, %zmm14   # zmm14 = (zmm2 * zmm14) + zmm15
	vfmadd231pd	128(%rax), %zmm9, %zmm15 # zmm15 = (zmm9 * mem) + zmm15
	vbroadcastsd	%xmm4, %zmm3
	vmulpd	%zmm0, %zmm3, %zmm4
	vmulpd	%zmm2, %zmm3, %zmm7
	vmulpd	%zmm1, %zmm3, %zmm5
	vmulpd	%zmm8, %zmm3, %zmm6
	vfmadd213pd	%zmm12, %zmm0, %zmm11   # zmm11 = (zmm0 * zmm11) + zmm12
	vfmadd213pd	%zmm14, %zmm8, %zmm13   # zmm13 = (zmm8 * zmm13) + zmm14
	vfmadd231pd	320(%rax), %zmm10, %zmm15 # zmm15 = (zmm10 * mem) + zmm15
	vmovupd	%zmm7, (%rax)
	vmovupd	%zmm5, 64(%rax)
	vextractf64x4	$1, %zmm11, %ymm0
	vextractf64x4	$1, %zmm13, %ymm2
	vaddpd	%zmm0, %zmm11, %zmm0
	vaddpd	%zmm2, %zmm13, %zmm2
	vmulpd	%zmm10, %zmm3, %zmm11
	vextractf128	$1, %ymm0, %xmm1
	vextractf128	$1, %ymm2, %xmm8
	vaddpd	%xmm1, %xmm0, %xmm0
	vaddpd	%xmm2, %xmm8, %xmm2
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vshufpd	$1, %xmm2, %xmm2, %xmm8         # xmm8 = xmm2[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vmulpd	%zmm9, %zmm3, %zmm1
	vextractf64x4	$1, %zmm15, %ymm3
	vaddsd	%xmm2, %xmm8, %xmm2
	vxorpd	%xmm8, %xmm8, %xmm8
	vaddpd	%zmm3, %zmm15, %zmm3
	vaddsd	%xmm2, %xmm8, %xmm2
	vmovupd	%zmm1, 128(%rax)
	vmovupd	%zmm6, 192(%rax)
	vmovupd	%zmm4, 256(%rax)
	vmovupd	%zmm11, 320(%rax)
	vextractf128	$1, %ymm3, %xmm8
	vaddsd	%xmm0, %xmm2, %xmm0
	vaddpd	%xmm3, %xmm8, %xmm3
	vshufpd	$1, %xmm3, %xmm3, %xmm8         # xmm8 = xmm3[1,0]
	vaddsd	%xmm3, %xmm8, %xmm3
	vaddsd	%xmm3, %xmm0, %xmm0
	vzeroupper
	retq
.Lfunc_end6:
	.size	vdw_single_b1_inplace_pad24, .Lfunc_end6-vdw_single_b1_inplace_pad24
                                        # -- End function
	.globl	vdw_core_b2_full_pad20          # -- Begin function vdw_core_b2_full_pad20
	.p2align	4
	.type	vdw_core_b2_full_pad20,@function
vdw_core_b2_full_pad20:                 # @vdw_core_b2_full_pad20
# %bb.0:
	vbroadcastsd	%xmm0, %zmm13
	vbroadcastsd	%xmm1, %zmm14
	vbroadcastsd	%xmm2, %zmm15
	vbroadcastsd	%xmm3, %zmm16
	movq	$-1, %rax
	movl	$8, %r10d
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm5, %xmm5, %xmm5
	.p2align	4
.LBB7_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm14, %zmm17
	vmulpd	(%rcx,%r10,8), %zmm16, %zmm18
	vmulpd	-64(%rsi,%r10,8), %zmm14, %zmm23
	vbroadcastsd	8(%r8,%rax,8), %zmm19
	vbroadcastsd	168(%r8,%rax,8), %zmm20
	vbroadcastsd	328(%r8,%rax,8), %zmm21
	vbroadcastsd	488(%r8,%rax,8), %zmm22
	incq	%rax
	vfmadd231pd	(%rdi,%r10,8), %zmm13, %zmm17 # zmm17 = (zmm13 * mem) + zmm17
	vfmadd231pd	(%rdx,%r10,8), %zmm15, %zmm18 # zmm18 = (zmm15 * mem) + zmm18
	vfmadd231pd	-64(%rdi,%r10,8), %zmm13, %zmm23 # zmm23 = (zmm13 * mem) + zmm23
	vaddpd	%zmm18, %zmm17, %zmm17
	vmulpd	-64(%rcx,%r10,8), %zmm16, %zmm18
	vfmadd231pd	-64(%rdx,%r10,8), %zmm15, %zmm18 # zmm18 = (zmm15 * mem) + zmm18
	vfmadd231pd	%zmm17, %zmm19, %zmm8   # zmm8 = (zmm19 * zmm17) + zmm8
	vfmadd231pd	%zmm17, %zmm20, %zmm7   # zmm7 = (zmm20 * zmm17) + zmm7
	vfmadd231pd	%zmm17, %zmm21, %zmm6   # zmm6 = (zmm21 * zmm17) + zmm6
	vfmadd231pd	%zmm17, %zmm22, %zmm5   # zmm5 = (zmm22 * zmm17) + zmm5
	addq	$20, %r10
	vaddpd	%zmm18, %zmm23, %zmm17
	vfmadd231pd	%zmm19, %zmm17, %zmm9   # zmm9 = (zmm17 * zmm19) + zmm9
	vfmadd231pd	%zmm20, %zmm17, %zmm12  # zmm12 = (zmm17 * zmm20) + zmm12
	vfmadd231pd	%zmm21, %zmm17, %zmm11  # zmm11 = (zmm17 * zmm21) + zmm11
	vfmadd231pd	%zmm17, %zmm22, %zmm10  # zmm10 = (zmm22 * zmm17) + zmm10
	cmpq	$19, %rax
	jb	.LBB7_1
# %bb.2:
	vbroadcastsd	%xmm4, %zmm13
	vbroadcastsd	%xmm0, %ymm21
	vbroadcastsd	%xmm1, %ymm22
	vbroadcastsd	%xmm2, %ymm23
	vbroadcastsd	%xmm3, %ymm24
	movq	$-1, %rax
	movl	$16, %r10d
	vxorpd	%xmm0, %xmm0, %xmm0
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm1, %xmm1, %xmm1
	vmulpd	%zmm9, %zmm13, %zmm14
	vmulpd	%zmm12, %zmm13, %zmm15
	vmulpd	%zmm11, %zmm13, %zmm16
	vmulpd	%zmm10, %zmm13, %zmm17
	vmulpd	%zmm8, %zmm13, %zmm25
	vmovupd	%zmm14, (%r9)
	vmovupd	%zmm15, 160(%r9)
	vmovupd	%zmm16, 320(%r9)
	vmulpd	%zmm7, %zmm13, %zmm15
	vmulpd	%zmm6, %zmm13, %zmm16
	vmulpd	%zmm5, %zmm13, %zmm13
	vmovupd	%zmm17, 480(%r9)
	vmovupd	(%r8), %zmm20
	vmovupd	160(%r8), %zmm19
	vmovupd	320(%r8), %zmm18
	vmovupd	480(%r8), %zmm17
	vmovupd	%zmm25, 64(%r9)
	vmovupd	%zmm15, 224(%r9)
	vmovupd	%zmm16, 384(%r9)
	vmovupd	%zmm13, 544(%r9)
	vmovupd	64(%r8), %zmm16
	vmovupd	224(%r8), %zmm15
	vmovupd	384(%r8), %zmm14
	vmovupd	544(%r8), %zmm13
	.p2align	4
.LBB7_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %ymm22, %ymm25
	vmulpd	(%rcx,%r10,8), %ymm24, %ymm26
	vfmadd231pd	(%rdi,%r10,8), %ymm21, %ymm25 # ymm25 = (ymm21 * mem) + ymm25
	vfmadd231pd	(%rdx,%r10,8), %ymm23, %ymm26 # ymm26 = (ymm23 * mem) + ymm26
	addq	$20, %r10
	vaddpd	%ymm26, %ymm25, %ymm25
	vfmadd231pd	8(%r8,%rax,8){1to4}, %ymm25, %ymm0 # ymm0 = (ymm25 * mem) + ymm0
	vfmadd231pd	168(%r8,%rax,8){1to4}, %ymm25, %ymm3 # ymm3 = (ymm25 * mem) + ymm3
	vfmadd231pd	328(%r8,%rax,8){1to4}, %ymm25, %ymm2 # ymm2 = (ymm25 * mem) + ymm2
	vfmadd231pd	488(%r8,%rax,8){1to4}, %ymm25, %ymm1 # ymm1 = (ymm25 * mem) + ymm1
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB7_3
# %bb.4:
	vxorpd	%xmm21, %xmm21, %xmm21
	vfmadd213pd	%zmm21, %zmm9, %zmm20   # zmm20 = (zmm9 * zmm20) + zmm21
	vfmadd213pd	%zmm21, %zmm8, %zmm16   # zmm16 = (zmm8 * zmm16) + zmm21
	vbroadcastsd	%xmm4, %ymm4
	vmulpd	%ymm2, %ymm4, %ymm8
	vfmadd213pd	%zmm20, %zmm12, %zmm19  # zmm19 = (zmm12 * zmm19) + zmm20
	vfmadd213pd	%zmm16, %zmm7, %zmm15   # zmm15 = (zmm7 * zmm15) + zmm16
	vmulpd	%ymm3, %ymm4, %ymm7
	vfmadd213pd	%zmm19, %zmm11, %zmm18  # zmm18 = (zmm11 * zmm18) + zmm19
	vfmadd213pd	%zmm15, %zmm6, %zmm14   # zmm14 = (zmm6 * zmm14) + zmm15
	vfmadd213pd	%zmm18, %zmm10, %zmm17  # zmm17 = (zmm10 * zmm17) + zmm18
	vfmadd213pd	%zmm14, %zmm5, %zmm13   # zmm13 = (zmm5 * zmm13) + zmm14
	vextractf64x4	$1, %zmm17, %ymm9
	vextractf64x4	$1, %zmm13, %ymm5
	vaddpd	%zmm9, %zmm17, %zmm9
	vaddpd	%zmm5, %zmm13, %zmm5
	vextractf128	$1, %ymm9, %xmm10
	vextractf128	$1, %ymm5, %xmm6
	vaddpd	%xmm10, %xmm9, %xmm9
	vaddpd	%xmm6, %xmm5, %xmm5
	vshufpd	$1, %xmm9, %xmm9, %xmm10        # xmm10 = xmm9[1,0]
	vshufpd	$1, %xmm5, %xmm5, %xmm6         # xmm6 = xmm5[1,0]
	vaddsd	%xmm10, %xmm9, %xmm9
	vxorpd	%xmm10, %xmm10, %xmm10
	vaddsd	%xmm6, %xmm5, %xmm5
	vaddsd	%xmm10, %xmm9, %xmm9
	vaddsd	%xmm5, %xmm9, %xmm5
	vmulpd	%ymm0, %ymm4, %ymm9
	vmulpd	%ymm1, %ymm4, %ymm4
	vmovupd	%ymm9, 128(%r9)
	vmovupd	%ymm7, 288(%r9)
	vmovupd	%ymm8, 448(%r9)
	vmovupd	%ymm4, 608(%r9)
	vxorpd	%xmm4, %xmm4, %xmm4
	vfmadd231pd	128(%r8), %ymm0, %ymm4  # ymm4 = (ymm0 * mem) + ymm4
	vfmadd231pd	288(%r8), %ymm3, %ymm4  # ymm4 = (ymm3 * mem) + ymm4
	vfmadd231pd	448(%r8), %ymm2, %ymm4  # ymm4 = (ymm2 * mem) + ymm4
	vfmadd231pd	608(%r8), %ymm1, %ymm4  # ymm4 = (ymm1 * mem) + ymm4
	vextractf128	$1, %ymm4, %xmm0
	vaddpd	%xmm0, %xmm4, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm0, %xmm5, %xmm0
	vzeroupper
	retq
.Lfunc_end7:
	.size	vdw_core_b2_full_pad20, .Lfunc_end7-vdw_core_b2_full_pad20
                                        # -- End function
	.globl	vdw_core_b2_eo_pad20            # -- Begin function vdw_core_b2_eo_pad20
	.p2align	4
	.type	vdw_core_b2_eo_pad20,@function
vdw_core_b2_eo_pad20:                   # @vdw_core_b2_eo_pad20
# %bb.0:
	vbroadcastsd	%xmm0, %zmm12
	vbroadcastsd	%xmm1, %zmm13
	vbroadcastsd	%xmm2, %zmm14
	vbroadcastsd	%xmm3, %zmm15
	movq	$-1, %rax
	movl	$8, %r9d
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm5, %xmm5, %xmm5
	vxorpd	%xmm4, %xmm4, %xmm4
	.p2align	4
.LBB8_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm13, %zmm16
	vmulpd	(%rcx,%r9,8), %zmm15, %zmm17
	vmulpd	-64(%rsi,%r9,8), %zmm13, %zmm22
	vbroadcastsd	8(%r8,%rax,8), %zmm18
	vbroadcastsd	168(%r8,%rax,8), %zmm19
	vbroadcastsd	328(%r8,%rax,8), %zmm20
	vbroadcastsd	488(%r8,%rax,8), %zmm21
	incq	%rax
	vfmadd231pd	(%rdi,%r9,8), %zmm12, %zmm16 # zmm16 = (zmm12 * mem) + zmm16
	vfmadd231pd	(%rdx,%r9,8), %zmm14, %zmm17 # zmm17 = (zmm14 * mem) + zmm17
	vfmadd231pd	-64(%rdi,%r9,8), %zmm12, %zmm22 # zmm22 = (zmm12 * mem) + zmm22
	vaddpd	%zmm17, %zmm16, %zmm16
	vmulpd	-64(%rcx,%r9,8), %zmm15, %zmm17
	vfmadd231pd	-64(%rdx,%r9,8), %zmm14, %zmm17 # zmm17 = (zmm14 * mem) + zmm17
	vfmadd231pd	%zmm16, %zmm18, %zmm7   # zmm7 = (zmm18 * zmm16) + zmm7
	vfmadd231pd	%zmm16, %zmm19, %zmm6   # zmm6 = (zmm19 * zmm16) + zmm6
	vfmadd231pd	%zmm16, %zmm20, %zmm5   # zmm5 = (zmm20 * zmm16) + zmm5
	vfmadd231pd	%zmm16, %zmm21, %zmm4   # zmm4 = (zmm21 * zmm16) + zmm4
	addq	$20, %r9
	vaddpd	%zmm17, %zmm22, %zmm16
	vfmadd231pd	%zmm18, %zmm16, %zmm8   # zmm8 = (zmm16 * zmm18) + zmm8
	vfmadd231pd	%zmm19, %zmm16, %zmm11  # zmm11 = (zmm16 * zmm19) + zmm11
	vfmadd231pd	%zmm20, %zmm16, %zmm10  # zmm10 = (zmm16 * zmm20) + zmm10
	vfmadd231pd	%zmm16, %zmm21, %zmm9   # zmm9 = (zmm21 * zmm16) + zmm9
	cmpq	$19, %rax
	jb	.LBB8_1
# %bb.2:
	vmovupd	(%r8), %zmm17
	vmovupd	64(%r8), %zmm13
	vmovupd	160(%r8), %zmm18
	vmovupd	224(%r8), %zmm14
	vmovupd	320(%r8), %zmm19
	vmovupd	480(%r8), %zmm16
	vmovupd	384(%r8), %zmm15
	vmovupd	544(%r8), %zmm12
	vbroadcastsd	%xmm0, %ymm20
	vbroadcastsd	%xmm1, %ymm21
	vbroadcastsd	%xmm2, %ymm22
	vbroadcastsd	%xmm3, %ymm23
	movq	$-1, %rax
	movl	$16, %r9d
	vxorpd	%xmm0, %xmm0, %xmm0
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm1, %xmm1, %xmm1
	.p2align	4
.LBB8_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %ymm21, %ymm24
	vmulpd	(%rcx,%r9,8), %ymm23, %ymm25
	vfmadd231pd	(%rdi,%r9,8), %ymm20, %ymm24 # ymm24 = (ymm20 * mem) + ymm24
	vfmadd231pd	(%rdx,%r9,8), %ymm22, %ymm25 # ymm25 = (ymm22 * mem) + ymm25
	addq	$20, %r9
	vaddpd	%ymm25, %ymm24, %ymm24
	vfmadd231pd	8(%r8,%rax,8){1to4}, %ymm24, %ymm0 # ymm0 = (ymm24 * mem) + ymm0
	vfmadd231pd	168(%r8,%rax,8){1to4}, %ymm24, %ymm3 # ymm3 = (ymm24 * mem) + ymm3
	vfmadd231pd	328(%r8,%rax,8){1to4}, %ymm24, %ymm2 # ymm2 = (ymm24 * mem) + ymm2
	vfmadd231pd	488(%r8,%rax,8){1to4}, %ymm24, %ymm1 # ymm1 = (ymm24 * mem) + ymm1
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB8_3
# %bb.4:
	vxorpd	%xmm20, %xmm20, %xmm20
	vfmadd213pd	%zmm20, %zmm7, %zmm13   # zmm13 = (zmm7 * zmm13) + zmm20
	vfmadd213pd	%zmm20, %zmm8, %zmm17   # zmm17 = (zmm8 * zmm17) + zmm20
	vfmadd213pd	%zmm13, %zmm6, %zmm14   # zmm14 = (zmm6 * zmm14) + zmm13
	vfmadd213pd	%zmm17, %zmm11, %zmm18  # zmm18 = (zmm11 * zmm18) + zmm17
	vfmadd213pd	%zmm14, %zmm5, %zmm15   # zmm15 = (zmm5 * zmm15) + zmm14
	vfmadd213pd	%zmm18, %zmm10, %zmm19  # zmm19 = (zmm10 * zmm19) + zmm18
	vfmadd213pd	%zmm15, %zmm4, %zmm12   # zmm12 = (zmm4 * zmm12) + zmm15
	vfmadd213pd	%zmm19, %zmm9, %zmm16   # zmm16 = (zmm9 * zmm16) + zmm19
	vextractf64x4	$1, %zmm12, %ymm4
	vextractf64x4	$1, %zmm16, %ymm8
	vaddpd	%zmm4, %zmm12, %zmm4
	vaddpd	%zmm8, %zmm16, %zmm8
	vextractf128	$1, %ymm4, %xmm5
	vextractf128	$1, %ymm8, %xmm9
	vaddpd	%xmm5, %xmm4, %xmm4
	vaddpd	%xmm9, %xmm8, %xmm8
	vshufpd	$1, %xmm4, %xmm4, %xmm5         # xmm5 = xmm4[1,0]
	vshufpd	$1, %xmm8, %xmm8, %xmm9         # xmm9 = xmm8[1,0]
	vaddsd	%xmm5, %xmm4, %xmm4
	vxorpd	%xmm5, %xmm5, %xmm5
	vfmadd231pd	128(%r8), %ymm0, %ymm5  # ymm5 = (ymm0 * mem) + ymm5
	vaddsd	%xmm9, %xmm8, %xmm8
	vxorpd	%xmm9, %xmm9, %xmm9
	vaddsd	%xmm9, %xmm8, %xmm8
	vfmadd231pd	288(%r8), %ymm3, %ymm5  # ymm5 = (ymm3 * mem) + ymm5
	vaddsd	%xmm4, %xmm8, %xmm4
	vfmadd231pd	448(%r8), %ymm2, %ymm5  # ymm5 = (ymm2 * mem) + ymm5
	vfmadd231pd	608(%r8), %ymm1, %ymm5  # ymm5 = (ymm1 * mem) + ymm5
	vextractf128	$1, %ymm5, %xmm0
	vaddpd	%xmm0, %xmm5, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm0, %xmm4, %xmm0
	vzeroupper
	retq
.Lfunc_end8:
	.size	vdw_core_b2_eo_pad20, .Lfunc_end8-vdw_core_b2_eo_pad20
                                        # -- End function
	.globl	vdw_core_b1_full_pad20          # -- Begin function vdw_core_b1_full_pad20
	.p2align	4
	.type	vdw_core_b1_full_pad20,@function
vdw_core_b1_full_pad20:                 # @vdw_core_b1_full_pad20
# %bb.0:
	vbroadcastsd	%xmm0, %zmm9
	vbroadcastsd	%xmm1, %zmm10
	vbroadcastsd	%xmm2, %zmm11
	vbroadcastsd	%xmm3, %zmm12
	movq	$-1, %rax
	movl	$8, %r10d
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm5, %xmm5, %xmm5
	.p2align	4
.LBB9_1:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %zmm10, %zmm13
	vmulpd	(%rcx,%r10,8), %zmm12, %zmm14
	vmulpd	-64(%rsi,%r10,8), %zmm10, %zmm17
	vmulpd	-64(%rcx,%r10,8), %zmm12, %zmm16
	vbroadcastsd	8(%r8,%rax,8), %zmm18
	vbroadcastsd	168(%r8,%rax,8), %zmm15
	incq	%rax
	vfmadd231pd	(%rdi,%r10,8), %zmm9, %zmm13 # zmm13 = (zmm9 * mem) + zmm13
	vfmadd231pd	(%rdx,%r10,8), %zmm11, %zmm14 # zmm14 = (zmm11 * mem) + zmm14
	vfmadd231pd	-64(%rdi,%r10,8), %zmm9, %zmm17 # zmm17 = (zmm9 * mem) + zmm17
	vfmadd231pd	-64(%rdx,%r10,8), %zmm11, %zmm16 # zmm16 = (zmm11 * mem) + zmm16
	addq	$20, %r10
	vaddpd	%zmm14, %zmm13, %zmm13
	vfmadd231pd	%zmm13, %zmm18, %zmm6   # zmm6 = (zmm18 * zmm13) + zmm6
	vfmadd231pd	%zmm13, %zmm15, %zmm5   # zmm5 = (zmm15 * zmm13) + zmm5
	vaddpd	%zmm16, %zmm17, %zmm13
	vfmadd231pd	%zmm18, %zmm13, %zmm7   # zmm7 = (zmm13 * zmm18) + zmm7
	vfmadd231pd	%zmm13, %zmm15, %zmm8   # zmm8 = (zmm15 * zmm13) + zmm8
	cmpq	$19, %rax
	jb	.LBB9_1
# %bb.2:
	vbroadcastsd	%xmm4, %zmm9
	vbroadcastsd	%xmm0, %ymm13
	vbroadcastsd	%xmm1, %ymm14
	vbroadcastsd	%xmm2, %ymm2
	vbroadcastsd	%xmm3, %ymm3
	movq	$-1, %rax
	movl	$16, %r10d
	vxorpd	%xmm0, %xmm0, %xmm0
	vxorpd	%xmm1, %xmm1, %xmm1
	vmulpd	%zmm7, %zmm9, %zmm10
	vmulpd	%zmm8, %zmm9, %zmm11
	vmulpd	%zmm6, %zmm9, %zmm15
	vmulpd	%zmm5, %zmm9, %zmm9
	vmovupd	%zmm10, (%r9)
	vmovupd	%zmm11, 160(%r9)
	vmovupd	(%r8), %zmm12
	vmovupd	160(%r8), %zmm11
	vmovupd	%zmm15, 64(%r9)
	vmovupd	%zmm9, 224(%r9)
	vmovupd	64(%r8), %zmm10
	vmovupd	224(%r8), %zmm9
	.p2align	4
.LBB9_3:                                # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r10,8), %ymm14, %ymm15
	vmulpd	(%rcx,%r10,8), %ymm3, %ymm16
	vfmadd231pd	(%rdi,%r10,8), %ymm13, %ymm15 # ymm15 = (ymm13 * mem) + ymm15
	vfmadd231pd	(%rdx,%r10,8), %ymm2, %ymm16 # ymm16 = (ymm2 * mem) + ymm16
	addq	$20, %r10
	vaddpd	%ymm16, %ymm15, %ymm15
	vfmadd231pd	8(%r8,%rax,8){1to4}, %ymm15, %ymm0 # ymm0 = (ymm15 * mem) + ymm0
	vfmadd231pd	168(%r8,%rax,8){1to4}, %ymm15, %ymm1 # ymm1 = (ymm15 * mem) + ymm1
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB9_3
# %bb.4:
	vxorpd	%xmm2, %xmm2, %xmm2
	vfmadd213pd	%zmm2, %zmm7, %zmm12    # zmm12 = (zmm7 * zmm12) + zmm2
	vfmadd213pd	%zmm2, %zmm6, %zmm10    # zmm10 = (zmm6 * zmm10) + zmm2
	vfmadd213pd	%zmm12, %zmm8, %zmm11   # zmm11 = (zmm8 * zmm11) + zmm12
	vfmadd213pd	%zmm10, %zmm5, %zmm9    # zmm9 = (zmm5 * zmm9) + zmm10
	vextractf64x4	$1, %zmm11, %ymm3
	vextractf64x4	$1, %zmm9, %ymm2
	vaddpd	%zmm3, %zmm11, %zmm3
	vaddpd	%zmm2, %zmm9, %zmm2
	vextractf128	$1, %ymm3, %xmm7
	vextractf128	$1, %ymm2, %xmm5
	vaddpd	%xmm7, %xmm3, %xmm3
	vaddpd	%xmm5, %xmm2, %xmm2
	vshufpd	$1, %xmm3, %xmm3, %xmm7         # xmm7 = xmm3[1,0]
	vshufpd	$1, %xmm2, %xmm2, %xmm5         # xmm5 = xmm2[1,0]
	vaddsd	%xmm7, %xmm3, %xmm3
	vxorpd	%xmm7, %xmm7, %xmm7
	vaddsd	%xmm5, %xmm2, %xmm2
	vaddsd	%xmm7, %xmm3, %xmm3
	vaddsd	%xmm2, %xmm3, %xmm2
	vbroadcastsd	%xmm4, %ymm3
	vmulpd	%ymm0, %ymm3, %ymm4
	vmulpd	%ymm1, %ymm3, %ymm3
	vmovupd	%ymm4, 128(%r9)
	vmovupd	%ymm3, 288(%r9)
	vxorpd	%xmm3, %xmm3, %xmm3
	vfmadd231pd	128(%r8), %ymm0, %ymm3  # ymm3 = (ymm0 * mem) + ymm3
	vfmadd231pd	288(%r8), %ymm1, %ymm3  # ymm3 = (ymm1 * mem) + ymm3
	vextractf128	$1, %ymm3, %xmm0
	vaddpd	%xmm0, %xmm3, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm0, %xmm2, %xmm0
	vzeroupper
	retq
.Lfunc_end9:
	.size	vdw_core_b1_full_pad20, .Lfunc_end9-vdw_core_b1_full_pad20
                                        # -- End function
	.globl	vdw_core_b1_eo_pad20            # -- Begin function vdw_core_b1_eo_pad20
	.p2align	4
	.type	vdw_core_b1_eo_pad20,@function
vdw_core_b1_eo_pad20:                   # @vdw_core_b1_eo_pad20
# %bb.0:
	vbroadcastsd	%xmm0, %zmm8
	vbroadcastsd	%xmm1, %zmm9
	vbroadcastsd	%xmm2, %zmm10
	vbroadcastsd	%xmm3, %zmm11
	movq	$-1, %rax
	movl	$8, %r9d
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm5, %xmm5, %xmm5
	vxorpd	%xmm4, %xmm4, %xmm4
	.p2align	4
.LBB10_1:                               # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm9, %zmm12
	vmulpd	(%rcx,%r9,8), %zmm11, %zmm13
	vmulpd	-64(%rsi,%r9,8), %zmm9, %zmm16
	vmulpd	-64(%rcx,%r9,8), %zmm11, %zmm15
	vbroadcastsd	8(%r8,%rax,8), %zmm17
	vbroadcastsd	168(%r8,%rax,8), %zmm14
	incq	%rax
	vfmadd231pd	(%rdi,%r9,8), %zmm8, %zmm12 # zmm12 = (zmm8 * mem) + zmm12
	vfmadd231pd	(%rdx,%r9,8), %zmm10, %zmm13 # zmm13 = (zmm10 * mem) + zmm13
	vfmadd231pd	-64(%rdi,%r9,8), %zmm8, %zmm16 # zmm16 = (zmm8 * mem) + zmm16
	vfmadd231pd	-64(%rdx,%r9,8), %zmm10, %zmm15 # zmm15 = (zmm10 * mem) + zmm15
	addq	$20, %r9
	vaddpd	%zmm13, %zmm12, %zmm12
	vfmadd231pd	%zmm12, %zmm17, %zmm5   # zmm5 = (zmm17 * zmm12) + zmm5
	vfmadd231pd	%zmm12, %zmm14, %zmm4   # zmm4 = (zmm14 * zmm12) + zmm4
	vaddpd	%zmm15, %zmm16, %zmm12
	vfmadd231pd	%zmm17, %zmm12, %zmm6   # zmm6 = (zmm12 * zmm17) + zmm6
	vfmadd231pd	%zmm12, %zmm14, %zmm7   # zmm7 = (zmm14 * zmm12) + zmm7
	cmpq	$19, %rax
	jb	.LBB10_1
# %bb.2:
	vmovupd	(%r8), %zmm11
	vmovupd	64(%r8), %zmm9
	vmovupd	160(%r8), %zmm10
	vmovupd	224(%r8), %zmm8
	vbroadcastsd	%xmm0, %ymm12
	vbroadcastsd	%xmm1, %ymm13
	vbroadcastsd	%xmm2, %ymm2
	vbroadcastsd	%xmm3, %ymm3
	movq	$-1, %rax
	movl	$16, %r9d
	vxorpd	%xmm0, %xmm0, %xmm0
	vxorpd	%xmm1, %xmm1, %xmm1
	.p2align	4
.LBB10_3:                               # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %ymm13, %ymm14
	vmulpd	(%rcx,%r9,8), %ymm3, %ymm15
	vfmadd231pd	(%rdi,%r9,8), %ymm12, %ymm14 # ymm14 = (ymm12 * mem) + ymm14
	vfmadd231pd	(%rdx,%r9,8), %ymm2, %ymm15 # ymm15 = (ymm2 * mem) + ymm15
	addq	$20, %r9
	vaddpd	%ymm15, %ymm14, %ymm14
	vfmadd231pd	8(%r8,%rax,8){1to4}, %ymm14, %ymm0 # ymm0 = (ymm14 * mem) + ymm0
	vfmadd231pd	168(%r8,%rax,8){1to4}, %ymm14, %ymm1 # ymm1 = (ymm14 * mem) + ymm1
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB10_3
# %bb.4:
	vxorpd	%xmm2, %xmm2, %xmm2
	vfmadd213pd	%zmm2, %zmm6, %zmm11    # zmm11 = (zmm6 * zmm11) + zmm2
	vfmadd213pd	%zmm2, %zmm5, %zmm9     # zmm9 = (zmm5 * zmm9) + zmm2
	vfmadd213pd	%zmm11, %zmm7, %zmm10   # zmm10 = (zmm7 * zmm10) + zmm11
	vfmadd213pd	%zmm9, %zmm4, %zmm8     # zmm8 = (zmm4 * zmm8) + zmm9
	vextractf64x4	$1, %zmm10, %ymm3
	vextractf64x4	$1, %zmm8, %ymm2
	vaddpd	%zmm3, %zmm10, %zmm3
	vaddpd	%zmm2, %zmm8, %zmm2
	vextractf128	$1, %ymm3, %xmm6
	vextractf128	$1, %ymm2, %xmm4
	vaddpd	%xmm6, %xmm3, %xmm3
	vaddpd	%xmm4, %xmm2, %xmm2
	vshufpd	$1, %xmm3, %xmm3, %xmm6         # xmm6 = xmm3[1,0]
	vshufpd	$1, %xmm2, %xmm2, %xmm4         # xmm4 = xmm2[1,0]
	vaddsd	%xmm6, %xmm3, %xmm3
	vxorpd	%xmm6, %xmm6, %xmm6
	vaddsd	%xmm4, %xmm2, %xmm2
	vaddsd	%xmm6, %xmm3, %xmm3
	vaddsd	%xmm2, %xmm3, %xmm2
	vxorpd	%xmm3, %xmm3, %xmm3
	vfmadd231pd	128(%r8), %ymm0, %ymm3  # ymm3 = (ymm0 * mem) + ymm3
	vfmadd231pd	288(%r8), %ymm1, %ymm3  # ymm3 = (ymm1 * mem) + ymm3
	vextractf128	$1, %ymm3, %xmm0
	vaddpd	%xmm0, %xmm3, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm0, %xmm2, %xmm0
	vzeroupper
	retq
.Lfunc_end10:
	.size	vdw_core_b1_eo_pad20, .Lfunc_end10-vdw_core_b1_eo_pad20
                                        # -- End function
	.globl	vdw_batch_b2_inplace_pad20      # -- Begin function vdw_batch_b2_inplace_pad20
	.p2align	4
	.type	vdw_batch_b2_inplace_pad20,@function
vdw_batch_b2_inplace_pad20:             # @vdw_batch_b2_inplace_pad20
# %bb.0:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-256, %rsp
	subq	$512, %rsp                      # imm = 0x200
	movq	%rsp, %rbx
	cmpq	$0, 48(%rbp)
	movq	%r9, 248(%rbx)                  # 8-byte Spill
	movq	%r8, 240(%rbx)                  # 8-byte Spill
	jle	.LBB11_1
# %bb.2:                                # %.lr.ph.preheader
	movq	24(%rbp), %r8
	vbroadcastsd	%xmm0, %zmm1
	vxorpd	%xmm2, %xmm2, %xmm2
	xorl	%r12d, %r12d
	vxorps	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB11_3:                               # %.lr.ph
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB11_4 Depth 2
                                        #     Child Loop BB11_6 Depth 2
	movq	240(%rbx), %rax                 # 8-byte Reload
	vbroadcastsd	(%rcx,%r12,8), %zmm4
	imulq	$3200, (%rdx,%r12,8), %r11      # imm = 0xC80
	movq	32(%rbp), %r9
	movq	%rsp, %r10
	addq	$-640, %r10                     # imm = 0xFD80
	andq	$-64, %r10
	vbroadcastsd	(%rax,%r12,8), %zmm5
	movq	248(%rbx), %rax                 # 8-byte Reload
	vbroadcastsd	(%rax,%r12,8), %zmm6
	movq	16(%rbp), %rax
	vbroadcastsd	(%rax,%r12,8), %zmm7
	movq	40(%rbp), %rax
	addq	%r12, %rax
	subq	%rax, %r9
	movq	%r10, %rsp
	leaq	(%rax,%rax,4), %rax
	shlq	$6, %rax
	vmovups	256(%r8,%rax), %zmm8
	leaq	(%r8,%rax), %r13
	vmovups	%zmm8, 256(%r10)
	vmovups	(%r8,%rax), %zmm8
	vmovups	64(%r8,%rax), %zmm9
	vmovups	128(%r8,%rax), %zmm10
	vmovups	192(%r8,%rax), %zmm11
	leaq	(%r9,%r9,4), %rax
	shlq	$6, %rax
	leaq	(%r8,%rax), %r15
	vmovups	%zmm11, 192(%r10)
	vmovups	%zmm10, 128(%r10)
	vmovups	%zmm9, 64(%r10)
	vmovups	%zmm8, (%r10)
	vmovups	(%r8,%rax), %zmm8
	vmovupd	64(%r8,%rax), %zmm9
	vmovupd	128(%r8,%rax), %zmm10
	vmovupd	192(%r8,%rax), %zmm11
	vmovups	%zmm8, 320(%r10)
	vmovupd	%zmm9, 384(%r10)
	vmovupd	%zmm10, 448(%r10)
	vmovupd	%zmm11, 512(%r10)
	vmovupd	256(%r8,%rax), %zmm8
	movq	%rsp, %rax
	addq	$-160, %rax
	andq	$-256, %rax
	vmovupd	%zmm8, 576(%r10)
	movq	%rax, %rsp
	leaq	3264(%r11), %r14
	movq	$-1, %r9
	vxorpd	%xmm14, %xmm14, %xmm14
	vmovaps	%ymm3, 128(%rax)
	vmovapd	%zmm14, 64(%rax)
	vmovapd	%zmm14, (%rax)
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm17, %xmm17, %xmm17
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm16, %xmm16, %xmm16
	vxorpd	%xmm9, %xmm9, %xmm9
	.p2align	4
.LBB11_4:                               #   Parent Loop BB11_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%r14), %zmm5, %zmm12
	vmulpd	(%rsi,%r14), %zmm7, %zmm13
	vmulpd	-64(%rdi,%r14), %zmm5, %zmm22
	vbroadcastsd	8(%r10,%r9,8), %zmm18
	vbroadcastsd	168(%r10,%r9,8), %zmm19
	vbroadcastsd	328(%r10,%r9,8), %zmm20
	vbroadcastsd	488(%r10,%r9,8), %zmm21
	incq	%r9
	vfmadd231pd	-3200(%rdi,%r14), %zmm4, %zmm12 # zmm12 = (zmm4 * mem) + zmm12
	vfmadd231pd	-3200(%rsi,%r14), %zmm6, %zmm13 # zmm13 = (zmm6 * mem) + zmm13
	vfmadd231pd	-3264(%rdi,%r14), %zmm4, %zmm22 # zmm22 = (zmm4 * mem) + zmm22
	vaddpd	%zmm13, %zmm12, %zmm12
	vmulpd	-64(%rsi,%r14), %zmm7, %zmm13
	vfmadd231pd	-3264(%rsi,%r14), %zmm6, %zmm13 # zmm13 = (zmm6 * mem) + zmm13
	vfmadd231pd	%zmm12, %zmm18, %zmm17  # zmm17 = (zmm18 * zmm12) + zmm17
	vfmadd231pd	%zmm12, %zmm19, %zmm8   # zmm8 = (zmm19 * zmm12) + zmm8
	vfmadd231pd	%zmm12, %zmm20, %zmm16  # zmm16 = (zmm20 * zmm12) + zmm16
	vfmadd231pd	%zmm12, %zmm21, %zmm9   # zmm9 = (zmm21 * zmm12) + zmm9
	addq	$160, %r14
	vaddpd	%zmm13, %zmm22, %zmm12
	vfmadd231pd	%zmm18, %zmm12, %zmm14  # zmm14 = (zmm12 * zmm18) + zmm14
	vfmadd231pd	%zmm19, %zmm12, %zmm10  # zmm10 = (zmm12 * zmm19) + zmm10
	vfmadd231pd	%zmm20, %zmm12, %zmm15  # zmm15 = (zmm12 * zmm20) + zmm15
	vfmadd231pd	%zmm12, %zmm21, %zmm11  # zmm11 = (zmm21 * zmm12) + zmm11
	cmpq	$19, %r9
	jb	.LBB11_4
# %bb.5:                                #   in Loop: Header=BB11_3 Depth=1
	vmovapd	(%r10), %zmm19
	vmovapd	64(%r10), %zmm18
	vmulpd	%zmm14, %zmm1, %zmm13
	vmulpd	%zmm15, %zmm1, %zmm12
	vbroadcastsd	%xmm6, %ymm20
	vbroadcastsd	%xmm7, %ymm21
	subq	$-128, %r11
	movq	$-1, %r9
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm6, %xmm6, %xmm6
	vfmadd213pd	(%rax), %zmm14, %zmm19  # zmm19 = (zmm14 * zmm19) + mem
	vfmadd213pd	64(%rax), %zmm17, %zmm18 # zmm18 = (zmm17 * zmm18) + mem
	vmulpd	%zmm16, %zmm1, %zmm14
	vfmadd231pd	160(%r10), %zmm10, %zmm19 # zmm19 = (zmm10 * mem) + zmm19
	vfmadd231pd	224(%r10), %zmm8, %zmm18 # zmm18 = (zmm8 * mem) + zmm18
	vfmadd231pd	320(%r10), %zmm15, %zmm19 # zmm19 = (zmm15 * mem) + zmm19
	vfmadd231pd	384(%r10), %zmm16, %zmm18 # zmm18 = (zmm16 * mem) + zmm18
	vmulpd	%zmm17, %zmm1, %zmm15
	vbroadcastsd	%xmm4, %ymm16
	vbroadcastsd	%xmm5, %ymm17
	vxorpd	%xmm4, %xmm4, %xmm4
	vxorpd	%xmm5, %xmm5, %xmm5
	vfmadd231pd	480(%r10), %zmm11, %zmm19 # zmm19 = (zmm11 * mem) + zmm19
	vfmadd231pd	544(%r10), %zmm9, %zmm18 # zmm18 = (zmm9 * mem) + zmm18
	.p2align	4
.LBB11_6:                               #   Parent Loop BB11_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3200(%rdi,%r11), %ymm17, %ymm22
	vmulpd	3200(%rsi,%r11), %ymm21, %ymm23
	vfmadd231pd	(%rdi,%r11), %ymm16, %ymm22 # ymm22 = (ymm16 * mem) + ymm22
	vfmadd231pd	(%rsi,%r11), %ymm20, %ymm23 # ymm23 = (ymm20 * mem) + ymm23
	addq	$160, %r11
	vaddpd	%ymm23, %ymm22, %ymm22
	vfmadd231pd	8(%r10,%r9,8){1to4}, %ymm22, %ymm4 # ymm4 = (ymm22 * mem) + ymm4
	vfmadd231pd	168(%r10,%r9,8){1to4}, %ymm22, %ymm7 # ymm7 = (ymm22 * mem) + ymm7
	vfmadd231pd	328(%r10,%r9,8){1to4}, %ymm22, %ymm6 # ymm6 = (ymm22 * mem) + ymm6
	vfmadd231pd	488(%r10,%r9,8){1to4}, %ymm22, %ymm5 # ymm5 = (ymm22 * mem) + ymm5
	incq	%r9
	cmpq	$19, %r9
	jb	.LBB11_6
# %bb.7:                                #   in Loop: Header=BB11_3 Depth=1
	vmovapd	128(%r10), %ymm21
	vextractf64x4	$1, %zmm19, %ymm16
	vmulpd	%ymm4, %ymm1, %ymm22
	vmulpd	%ymm5, %ymm1, %ymm20
	vmulpd	%zmm10, %zmm1, %zmm10
	vmulpd	%zmm11, %zmm1, %zmm11
	vmulpd	%zmm8, %zmm1, %zmm8
	vmulpd	%zmm9, %zmm1, %zmm9
	incq	%r12
	vfmadd213pd	128(%rax), %ymm4, %ymm21 # ymm21 = (ymm4 * ymm21) + mem
	vaddpd	%zmm16, %zmm19, %zmm16
	vmulpd	%ymm6, %ymm1, %ymm19
	vfmadd231pd	288(%r10), %ymm7, %ymm21 # ymm21 = (ymm7 * mem) + ymm21
	vextractf32x4	$1, %ymm16, %xmm17
	vaddpd	%xmm17, %xmm16, %xmm16
	vfmadd231pd	448(%r10), %ymm6, %ymm21 # ymm21 = (ymm6 * mem) + ymm21
	vshufpd	$1, %xmm16, %xmm16, %xmm17      # xmm17 = xmm16[1,0]
	vaddsd	%xmm17, %xmm16, %xmm16
	vextractf64x4	$1, %zmm18, %ymm17
	vfmadd231pd	608(%r10), %ymm5, %ymm21 # ymm21 = (ymm5 * mem) + ymm21
	vaddpd	%zmm17, %zmm18, %zmm17
	vmovupd	%zmm13, (%r13)
	vmovupd	%zmm15, 64(%r13)
	vmovupd	%ymm22, 128(%r13)
	vmovupd	%zmm10, 160(%r13)
	vmovupd	%zmm8, 224(%r13)
	vaddsd	%xmm2, %xmm16, %xmm16
	vextractf32x4	$1, %ymm17, %xmm18
	vaddpd	%xmm18, %xmm17, %xmm17
	vshufpd	$1, %xmm17, %xmm17, %xmm18      # xmm18 = xmm17[1,0]
	vaddsd	%xmm18, %xmm17, %xmm17
	vmulpd	%ymm7, %ymm1, %ymm18
	vextractf32x4	$1, %ymm21, %xmm4
	vaddsd	%xmm17, %xmm16, %xmm16
	vmovupd	%ymm18, 288(%r13)
	vmovupd	%zmm12, (%r15)
	vmovupd	%zmm14, 64(%r15)
	vmovupd	%ymm19, 128(%r15)
	vmovupd	%zmm11, 160(%r15)
	vmovupd	%zmm9, 224(%r15)
	vmovupd	%ymm20, 288(%r15)
	vaddpd	%xmm4, %xmm21, %xmm4
	vshufpd	$1, %xmm4, %xmm4, %xmm5         # xmm5 = xmm4[1,0]
	vaddsd	%xmm5, %xmm4, %xmm4
	vaddsd	%xmm4, %xmm16, %xmm4
	vaddsd	%xmm4, %xmm0, %xmm0
	cmpq	48(%rbp), %r12
	jl	.LBB11_3
	jmp	.LBB11_8
.LBB11_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB11_8:                               # %._crit_edge
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end11:
	.size	vdw_batch_b2_inplace_pad20, .Lfunc_end11-vdw_batch_b2_inplace_pad20
                                        # -- End function
	.globl	vdw_batch_b2_eo_pad20           # -- Begin function vdw_batch_b2_eo_pad20
	.p2align	4
	.type	vdw_batch_b2_eo_pad20,@function
vdw_batch_b2_eo_pad20:                  # @vdw_batch_b2_eo_pad20
# %bb.0:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-256, %rsp
	subq	$1024, %rsp                     # imm = 0x400
	movq	%rsp, %rbx
	cmpq	$0, 48(%rbp)
	jle	.LBB12_1
# %bb.2:                                # %.lr.ph
	movq	24(%rbp), %r14
	leaq	448(%rbx), %r12
	vxorpd	%xmm1, %xmm1, %xmm1
	xorl	%r13d, %r13d
	vxorps	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm0, %xmm0, %xmm0
	.p2align	4
.LBB12_3:                               # =>This Loop Header: Depth=1
                                        #     Child Loop BB12_4 Depth 2
                                        #     Child Loop BB12_6 Depth 2
	movq	16(%rbp), %rax
	movq	32(%rbp), %r11
	vbroadcastsd	(%rcx,%r13,8), %zmm3
	vbroadcastsd	(%r8,%r13,8), %zmm4
	vbroadcastsd	(%r9,%r13,8), %zmm5
	imulq	$3200, (%rdx,%r13,8), %r10      # imm = 0xC80
	movq	%rsp, %r15
	addq	$-160, %r15
	andq	$-256, %r15
	vbroadcastsd	(%rax,%r13,8), %zmm6
	movq	40(%rbp), %rax
	addq	%r13, %rax
	subq	%rax, %r11
	leaq	(%rax,%rax,4), %rax
	shlq	$6, %rax
	vmovups	256(%r14,%rax), %zmm7
	vmovaps	%zmm7, 384(%rbx)
	vmovups	(%r14,%rax), %zmm7
	vmovups	64(%r14,%rax), %zmm8
	vmovups	128(%r14,%rax), %zmm9
	vmovups	192(%r14,%rax), %zmm10
	leaq	(%r11,%r11,4), %rax
	shlq	$6, %rax
	vmovaps	%zmm10, 320(%rbx)
	vmovaps	%zmm9, 256(%rbx)
	vmovaps	%zmm8, 192(%rbx)
	vmovaps	%zmm7, 128(%rbx)
	vmovups	256(%r14,%rax), %zmm7
	vmovups	%zmm7, 256(%r12)
	vmovupd	(%r14,%rax), %zmm7
	vmovupd	64(%r14,%rax), %zmm8
	vmovupd	128(%r14,%rax), %zmm9
	vmovupd	192(%r14,%rax), %zmm10
	vmovupd	%zmm10, 192(%r12)
	vmovupd	%zmm9, 128(%r12)
	vmovupd	%zmm8, 64(%r12)
	vmovupd	%zmm7, (%r12)
	movq	%r15, %rsp
	leaq	3264(%r10), %r11
	movq	$-1, %rax
	vxorpd	%xmm7, %xmm7, %xmm7
	vmovaps	%ymm2, 128(%r15)
	vmovapd	%zmm7, 64(%r15)
	vmovapd	%zmm7, (%r15)
	vxorpd	%xmm14, %xmm14, %xmm14
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	vxorpd	%xmm9, %xmm9, %xmm9
	vxorpd	%xmm8, %xmm8, %xmm8
	.p2align	4
.LBB12_4:                               #   Parent Loop BB12_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%r11), %zmm4, %zmm15
	vmulpd	(%rsi,%r11), %zmm6, %zmm16
	vmulpd	-64(%rdi,%r11), %zmm4, %zmm21
	vbroadcastsd	136(%rbx,%rax,8), %zmm17
	vbroadcastsd	296(%rbx,%rax,8), %zmm18
	vbroadcastsd	456(%rbx,%rax,8), %zmm19
	vbroadcastsd	616(%rbx,%rax,8), %zmm20
	incq	%rax
	vfmadd231pd	-3200(%rdi,%r11), %zmm3, %zmm15 # zmm15 = (zmm3 * mem) + zmm15
	vfmadd231pd	-3200(%rsi,%r11), %zmm5, %zmm16 # zmm16 = (zmm5 * mem) + zmm16
	vfmadd231pd	-3264(%rdi,%r11), %zmm3, %zmm21 # zmm21 = (zmm3 * mem) + zmm21
	vaddpd	%zmm16, %zmm15, %zmm15
	vmulpd	-64(%rsi,%r11), %zmm6, %zmm16
	vfmadd231pd	-3264(%rsi,%r11), %zmm5, %zmm16 # zmm16 = (zmm5 * mem) + zmm16
	vfmadd231pd	%zmm15, %zmm17, %zmm11  # zmm11 = (zmm17 * zmm15) + zmm11
	vfmadd231pd	%zmm15, %zmm18, %zmm10  # zmm10 = (zmm18 * zmm15) + zmm10
	vfmadd231pd	%zmm15, %zmm19, %zmm9   # zmm9 = (zmm19 * zmm15) + zmm9
	vfmadd231pd	%zmm15, %zmm20, %zmm8   # zmm8 = (zmm20 * zmm15) + zmm8
	addq	$160, %r11
	vaddpd	%zmm16, %zmm21, %zmm15
	vfmadd231pd	%zmm17, %zmm15, %zmm7   # zmm7 = (zmm15 * zmm17) + zmm7
	vfmadd231pd	%zmm18, %zmm15, %zmm14  # zmm14 = (zmm15 * zmm18) + zmm14
	vfmadd231pd	%zmm19, %zmm15, %zmm13  # zmm13 = (zmm15 * zmm19) + zmm13
	vfmadd231pd	%zmm15, %zmm20, %zmm12  # zmm12 = (zmm20 * zmm15) + zmm12
	cmpq	$19, %rax
	jb	.LBB12_4
# %bb.5:                                #   in Loop: Header=BB12_3 Depth=1
	vmovapd	128(%rbx), %zmm16
	vmovapd	192(%rbx), %zmm15
	subq	$-128, %r10
	movq	$-1, %rax
	vfmadd213pd	(%r15), %zmm7, %zmm16   # zmm16 = (zmm7 * zmm16) + mem
	vfmadd213pd	64(%r15), %zmm11, %zmm15 # zmm15 = (zmm11 * zmm15) + mem
	vbroadcastsd	%xmm3, %ymm7
	vxorpd	%xmm3, %xmm3, %xmm3
	vfmadd231pd	352(%rbx), %zmm10, %zmm15 # zmm15 = (zmm10 * mem) + zmm15
	vfmadd231pd	288(%rbx), %zmm14, %zmm16 # zmm16 = (zmm14 * mem) + zmm16
	vbroadcastsd	%xmm6, %ymm10
	vxorpd	%xmm6, %xmm6, %xmm6
	vfmadd231pd	512(%rbx), %zmm9, %zmm15 # zmm15 = (zmm9 * mem) + zmm15
	vfmadd231pd	448(%rbx), %zmm13, %zmm16 # zmm16 = (zmm13 * mem) + zmm16
	vbroadcastsd	%xmm5, %ymm9
	vxorpd	%xmm5, %xmm5, %xmm5
	vfmadd231pd	672(%rbx), %zmm8, %zmm15 # zmm15 = (zmm8 * mem) + zmm15
	vfmadd231pd	608(%rbx), %zmm12, %zmm16 # zmm16 = (zmm12 * mem) + zmm16
	vbroadcastsd	%xmm4, %ymm8
	vxorpd	%xmm4, %xmm4, %xmm4
	.p2align	4
.LBB12_6:                               #   Parent Loop BB12_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3200(%rdi,%r10), %ymm8, %ymm11
	vmulpd	3200(%rsi,%r10), %ymm10, %ymm12
	vfmadd231pd	(%rdi,%r10), %ymm7, %ymm11 # ymm11 = (ymm7 * mem) + ymm11
	vfmadd231pd	(%rsi,%r10), %ymm9, %ymm12 # ymm12 = (ymm9 * mem) + ymm12
	addq	$160, %r10
	vaddpd	%ymm12, %ymm11, %ymm11
	vfmadd231pd	136(%rbx,%rax,8){1to4}, %ymm11, %ymm3 # ymm3 = (ymm11 * mem) + ymm3
	vfmadd231pd	296(%rbx,%rax,8){1to4}, %ymm11, %ymm6 # ymm6 = (ymm11 * mem) + ymm6
	vfmadd231pd	456(%rbx,%rax,8){1to4}, %ymm11, %ymm5 # ymm5 = (ymm11 * mem) + ymm5
	vfmadd231pd	616(%rbx,%rax,8){1to4}, %ymm11, %ymm4 # ymm4 = (ymm11 * mem) + ymm4
	incq	%rax
	cmpq	$19, %rax
	jb	.LBB12_6
# %bb.7:                                #   in Loop: Header=BB12_3 Depth=1
	vextractf64x4	$1, %zmm16, %ymm7
	incq	%r13
	vaddpd	%zmm7, %zmm16, %zmm7
	vextractf128	$1, %ymm7, %xmm8
	vaddpd	%xmm7, %xmm8, %xmm7
	vshufpd	$1, %xmm7, %xmm7, %xmm8         # xmm8 = xmm7[1,0]
	vaddsd	%xmm7, %xmm8, %xmm7
	vextractf64x4	$1, %zmm15, %ymm8
	vaddpd	%zmm8, %zmm15, %zmm8
	vaddsd	%xmm1, %xmm7, %xmm7
	vextractf128	$1, %ymm8, %xmm9
	vaddpd	%xmm9, %xmm8, %xmm8
	vshufpd	$1, %xmm8, %xmm8, %xmm9         # xmm9 = xmm8[1,0]
	vaddsd	%xmm9, %xmm8, %xmm8
	vaddsd	%xmm7, %xmm8, %xmm7
	vmovapd	256(%rbx), %ymm8
	vfmadd213pd	128(%r15), %ymm3, %ymm8 # ymm8 = (ymm3 * ymm8) + mem
	vfmadd231pd	416(%rbx), %ymm6, %ymm8 # ymm8 = (ymm6 * mem) + ymm8
	vfmadd231pd	576(%rbx), %ymm5, %ymm8 # ymm8 = (ymm5 * mem) + ymm8
	vfmadd231pd	736(%rbx), %ymm4, %ymm8 # ymm8 = (ymm4 * mem) + ymm8
	vextractf128	$1, %ymm8, %xmm3
	vaddpd	%xmm3, %xmm8, %xmm3
	vshufpd	$1, %xmm3, %xmm3, %xmm4         # xmm4 = xmm3[1,0]
	vaddsd	%xmm4, %xmm3, %xmm3
	vaddsd	%xmm3, %xmm7, %xmm3
	vaddsd	%xmm3, %xmm0, %xmm0
	cmpq	48(%rbp), %r13
	jl	.LBB12_3
	jmp	.LBB12_8
.LBB12_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB12_8:                               # %._crit_edge
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end12:
	.size	vdw_batch_b2_eo_pad20, .Lfunc_end12-vdw_batch_b2_eo_pad20
                                        # -- End function
	.globl	vdw_single_b1_inplace_pad20     # -- Begin function vdw_single_b1_inplace_pad20
	.p2align	4
	.type	vdw_single_b1_inplace_pad20,@function
vdw_single_b1_inplace_pad20:            # @vdw_single_b1_inplace_pad20
# %bb.0:
	leaq	(%r9,%r9,4), %rax
	vbroadcastsd	%xmm0, %zmm9
	vbroadcastsd	%xmm1, %zmm10
	vbroadcastsd	%xmm2, %zmm11
	vbroadcastsd	%xmm3, %zmm12
	movl	$8, %r9d
	vxorpd	%xmm7, %xmm7, %xmm7
	vxorpd	%xmm8, %xmm8, %xmm8
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm5, %xmm5, %xmm5
	shlq	$6, %rax
	addq	%r8, %rax
	movq	$-1, %r8
	.p2align	4
.LBB13_1:                               # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %zmm10, %zmm13
	vmulpd	(%rcx,%r9,8), %zmm12, %zmm14
	vmulpd	-64(%rsi,%r9,8), %zmm10, %zmm17
	vmulpd	-64(%rcx,%r9,8), %zmm12, %zmm16
	vbroadcastsd	8(%rax,%r8,8), %zmm18
	vbroadcastsd	168(%rax,%r8,8), %zmm15
	incq	%r8
	vfmadd231pd	(%rdi,%r9,8), %zmm9, %zmm13 # zmm13 = (zmm9 * mem) + zmm13
	vfmadd231pd	(%rdx,%r9,8), %zmm11, %zmm14 # zmm14 = (zmm11 * mem) + zmm14
	vfmadd231pd	-64(%rdi,%r9,8), %zmm9, %zmm17 # zmm17 = (zmm9 * mem) + zmm17
	vfmadd231pd	-64(%rdx,%r9,8), %zmm11, %zmm16 # zmm16 = (zmm11 * mem) + zmm16
	addq	$20, %r9
	vaddpd	%zmm14, %zmm13, %zmm13
	vfmadd231pd	%zmm13, %zmm18, %zmm6   # zmm6 = (zmm18 * zmm13) + zmm6
	vfmadd231pd	%zmm13, %zmm15, %zmm5   # zmm5 = (zmm15 * zmm13) + zmm5
	vaddpd	%zmm16, %zmm17, %zmm13
	vfmadd231pd	%zmm18, %zmm13, %zmm7   # zmm7 = (zmm13 * zmm18) + zmm7
	vfmadd231pd	%zmm13, %zmm15, %zmm8   # zmm8 = (zmm15 * zmm13) + zmm8
	cmpq	$19, %r8
	jb	.LBB13_1
# %bb.2:
	vmovupd	(%rax), %zmm12
	vmovupd	64(%rax), %zmm10
	vmovupd	160(%rax), %zmm11
	vmovupd	224(%rax), %zmm9
	vbroadcastsd	%xmm0, %ymm13
	vbroadcastsd	%xmm1, %ymm14
	vbroadcastsd	%xmm2, %ymm2
	vbroadcastsd	%xmm3, %ymm3
	movq	$-1, %r8
	movl	$16, %r9d
	vxorpd	%xmm0, %xmm0, %xmm0
	vxorpd	%xmm1, %xmm1, %xmm1
	.p2align	4
.LBB13_3:                               # =>This Inner Loop Header: Depth=1
	vmulpd	(%rsi,%r9,8), %ymm14, %ymm15
	vmulpd	(%rcx,%r9,8), %ymm3, %ymm16
	vfmadd231pd	(%rdi,%r9,8), %ymm13, %ymm15 # ymm15 = (ymm13 * mem) + ymm15
	vfmadd231pd	(%rdx,%r9,8), %ymm2, %ymm16 # ymm16 = (ymm2 * mem) + ymm16
	addq	$20, %r9
	vaddpd	%ymm16, %ymm15, %ymm15
	vfmadd231pd	8(%rax,%r8,8){1to4}, %ymm15, %ymm0 # ymm0 = (ymm15 * mem) + ymm0
	vfmadd231pd	168(%rax,%r8,8){1to4}, %ymm15, %ymm1 # ymm1 = (ymm15 * mem) + ymm1
	incq	%r8
	cmpq	$19, %r8
	jb	.LBB13_3
# %bb.4:
	vxorpd	%xmm15, %xmm15, %xmm15
	vfmadd213pd	%zmm15, %zmm7, %zmm12   # zmm12 = (zmm7 * zmm12) + zmm15
	vfmadd213pd	%zmm15, %zmm6, %zmm10   # zmm10 = (zmm6 * zmm10) + zmm15
	vbroadcastsd	%xmm4, %zmm2
	vmulpd	%zmm7, %zmm2, %zmm14
	vmulpd	%zmm5, %zmm2, %zmm3
	vmulpd	%zmm8, %zmm2, %zmm13
	vmulpd	%zmm6, %zmm2, %zmm4
	vfmadd213pd	%zmm12, %zmm8, %zmm11   # zmm11 = (zmm8 * zmm11) + zmm12
	vfmadd213pd	%zmm10, %zmm5, %zmm9    # zmm9 = (zmm5 * zmm9) + zmm10
	vextractf64x4	$1, %zmm11, %ymm7
	vextractf64x4	$1, %zmm9, %ymm5
	vaddpd	%zmm7, %zmm11, %zmm7
	vaddpd	%zmm5, %zmm9, %zmm5
	vextractf128	$1, %ymm7, %xmm8
	vextractf128	$1, %ymm5, %xmm6
	vaddpd	%xmm7, %xmm8, %xmm7
	vaddpd	%xmm6, %xmm5, %xmm5
	vshufpd	$1, %xmm7, %xmm7, %xmm8         # xmm8 = xmm7[1,0]
	vshufpd	$1, %xmm5, %xmm5, %xmm6         # xmm6 = xmm5[1,0]
	vaddsd	%xmm7, %xmm8, %xmm7
	vxorpd	%xmm8, %xmm8, %xmm8
	vaddsd	%xmm6, %xmm5, %xmm5
	vmulpd	%ymm0, %ymm2, %ymm6
	vmulpd	%ymm1, %ymm2, %ymm2
	vaddsd	%xmm7, %xmm8, %xmm7
	vaddsd	%xmm5, %xmm7, %xmm5
	vxorpd	%xmm7, %xmm7, %xmm7
	vfmadd231pd	128(%rax), %ymm0, %ymm7 # ymm7 = (ymm0 * mem) + ymm7
	vfmadd231pd	288(%rax), %ymm1, %ymm7 # ymm7 = (ymm1 * mem) + ymm7
	vmovupd	%zmm14, (%rax)
	vmovupd	%zmm4, 64(%rax)
	vmovupd	%ymm6, 128(%rax)
	vmovupd	%zmm13, 160(%rax)
	vmovupd	%zmm3, 224(%rax)
	vmovupd	%ymm2, 288(%rax)
	vextractf128	$1, %ymm7, %xmm0
	vaddpd	%xmm0, %xmm7, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddsd	%xmm1, %xmm0, %xmm0
	vaddsd	%xmm0, %xmm5, %xmm0
	vzeroupper
	retq
.Lfunc_end13:
	.size	vdw_single_b1_inplace_pad20, .Lfunc_end13-vdw_single_b1_inplace_pad20
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
