	.file	"LLVMDialectModule"
	.text
	.globl	vdw_kernel_b2_full              # -- Begin function vdw_kernel_b2_full
	.p2align	4
	.type	vdw_kernel_b2_full,@function
vdw_kernel_b2_full:                     # @vdw_kernel_b2_full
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
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB0_1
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
.LBB0_3:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB0_3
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
.Lfunc_end0:
	.size	vdw_kernel_b2_full, .Lfunc_end0-vdw_kernel_b2_full
                                        # -- End function
	.globl	vdw_kernel_b2_eo                # -- Begin function vdw_kernel_b2_eo
	.p2align	4
	.type	vdw_kernel_b2_eo,@function
vdw_kernel_b2_eo:                       # @vdw_kernel_b2_eo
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
.LBB1_1:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB1_1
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
.LBB1_3:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB1_3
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
.Lfunc_end1:
	.size	vdw_kernel_b2_eo, .Lfunc_end1-vdw_kernel_b2_eo
                                        # -- End function
	.globl	vdw_kernel_b1_full              # -- Begin function vdw_kernel_b1_full
	.p2align	4
	.type	vdw_kernel_b1_full,@function
vdw_kernel_b1_full:                     # @vdw_kernel_b1_full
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
.LBB2_1:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB2_1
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
.LBB2_3:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB2_3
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
.Lfunc_end2:
	.size	vdw_kernel_b1_full, .Lfunc_end2-vdw_kernel_b1_full
                                        # -- End function
	.globl	vdw_kernel_b1_eo                # -- Begin function vdw_kernel_b1_eo
	.p2align	4
	.type	vdw_kernel_b1_eo,@function
vdw_kernel_b1_eo:                       # @vdw_kernel_b1_eo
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
.LBB3_1:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB3_1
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
.LBB3_3:                                # =>This Inner Loop Header: Depth=1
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
	jb	.LBB3_3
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
.Lfunc_end3:
	.size	vdw_kernel_b1_eo, .Lfunc_end3-vdw_kernel_b1_eo
                                        # -- End function
	.globl	vdw_batch_b2_full               # -- Begin function vdw_batch_b2_full
	.p2align	4
	.type	vdw_batch_b2_full,@function
vdw_batch_b2_full:                      # @vdw_batch_b2_full
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movq	80(%rsp), %rax
	testq	%rax, %rax
	jle	.LBB4_1
# %bb.2:                                # %.lr.ph.preheader
	movq	64(%rsp), %r11
	movq	72(%rsp), %r10
	vbroadcastsd	%xmm0, %zmm1
	vxorpd	%xmm2, %xmm2, %xmm2
	xorl	%r15d, %r15d
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm4, %xmm4, %xmm4
	vxorpd	%xmm0, %xmm0, %xmm0
	leaq	480(%r11), %r14
	.p2align	4
.LBB4_3:                                # %.lr.ph
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB4_4 Depth 2
                                        #     Child Loop BB4_6 Depth 2
	movq	56(%rsp), %r13
	vbroadcastsd	(%rcx,%r15,8), %zmm7
	vbroadcastsd	(%r8,%r15,8), %zmm8
	vbroadcastsd	(%r9,%r15,8), %zmm9
	movq	%r15, %rbx
	shlq	$4, %rbx
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm16, %xmm16, %xmm16
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm14, %xmm14, %xmm14
	vxorpd	%xmm5, %xmm5, %xmm5
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	leaq	(%rbx,%rbx,4), %r12
	movq	$-1, %rbx
	vbroadcastsd	(%r13,%r15,8), %zmm10
	imulq	$3200, (%rdx,%r15,8), %r13      # imm = 0xC80
	leaq	3264(%r13), %rbp
	.p2align	4
.LBB4_4:                                #   Parent Loop BB4_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%rbp), %zmm8, %zmm17
	vmulpd	(%rsi,%rbp), %zmm10, %zmm18
	vmulpd	-64(%rdi,%rbp), %zmm8, %zmm23
	vbroadcastsd	-472(%r14,%rbx,8), %zmm19
	vbroadcastsd	-312(%r14,%rbx,8), %zmm20
	vbroadcastsd	-152(%r14,%rbx,8), %zmm21
	vbroadcastsd	8(%r14,%rbx,8), %zmm22
	incq	%rbx
	vfmadd231pd	-3200(%rdi,%rbp), %zmm7, %zmm17 # zmm17 = (zmm7 * mem) + zmm17
	vfmadd231pd	-3200(%rsi,%rbp), %zmm9, %zmm18 # zmm18 = (zmm9 * mem) + zmm18
	vfmadd231pd	-3264(%rdi,%rbp), %zmm7, %zmm23 # zmm23 = (zmm7 * mem) + zmm23
	vaddpd	%zmm18, %zmm17, %zmm17
	vmulpd	-64(%rsi,%rbp), %zmm10, %zmm18
	vfmadd231pd	-3264(%rsi,%rbp), %zmm9, %zmm18 # zmm18 = (zmm9 * mem) + zmm18
	vfmadd231pd	%zmm17, %zmm19, %zmm5   # zmm5 = (zmm19 * zmm17) + zmm5
	vfmadd231pd	%zmm17, %zmm20, %zmm13  # zmm13 = (zmm20 * zmm17) + zmm13
	vfmadd231pd	%zmm17, %zmm21, %zmm12  # zmm12 = (zmm21 * zmm17) + zmm12
	vfmadd231pd	%zmm17, %zmm22, %zmm11  # zmm11 = (zmm22 * zmm17) + zmm11
	addq	$160, %rbp
	vaddpd	%zmm18, %zmm23, %zmm17
	vfmadd231pd	%zmm19, %zmm17, %zmm6   # zmm6 = (zmm17 * zmm19) + zmm6
	vfmadd231pd	%zmm20, %zmm17, %zmm16  # zmm16 = (zmm17 * zmm20) + zmm16
	vfmadd231pd	%zmm21, %zmm17, %zmm15  # zmm15 = (zmm17 * zmm21) + zmm15
	vfmadd231pd	%zmm17, %zmm22, %zmm14  # zmm14 = (zmm22 * zmm17) + zmm14
	cmpq	$19, %rbx
	jb	.LBB4_4
# %bb.5:                                #   in Loop: Header=BB4_3 Depth=1
	vmulpd	%zmm6, %zmm1, %zmm17
	vmulpd	%zmm16, %zmm1, %zmm18
	vmulpd	%zmm15, %zmm1, %zmm19
	vmulpd	%zmm14, %zmm1, %zmm20
	subq	$-128, %r13
	movq	$-1, %rbx
	vmovupd	%zmm17, (%r10,%r12,8)
	vmovupd	%zmm18, 160(%r10,%r12,8)
	vmovupd	%zmm19, 320(%r10,%r12,8)
	vmovupd	%zmm20, 480(%r10,%r12,8)
	vmulpd	%zmm11, %zmm1, %zmm17
	vfmadd132pd	(%r11,%r12,8), %zmm3, %zmm6 # zmm6 = (zmm6 * mem) + zmm3
	vfmadd231pd	160(%r11,%r12,8), %zmm16, %zmm6 # zmm6 = (zmm16 * mem) + zmm6
	vmulpd	%zmm12, %zmm1, %zmm16
	vfmadd231pd	320(%r11,%r12,8), %zmm15, %zmm6 # zmm6 = (zmm15 * mem) + zmm6
	vmulpd	%zmm13, %zmm1, %zmm15
	vfmadd231pd	480(%r11,%r12,8), %zmm14, %zmm6 # zmm6 = (zmm14 * mem) + zmm6
	vmulpd	%zmm5, %zmm1, %zmm14
	vmovupd	%zmm14, 64(%r10,%r12,8)
	vmovupd	%zmm15, 224(%r10,%r12,8)
	vmovupd	%zmm16, 384(%r10,%r12,8)
	vmovupd	%zmm17, 544(%r10,%r12,8)
	vbroadcastsd	%xmm10, %ymm14
	vxorpd	%xmm10, %xmm10, %xmm10
	vfmadd132pd	64(%r11,%r12,8), %zmm3, %zmm5 # zmm5 = (zmm5 * mem) + zmm3
	vfmadd231pd	224(%r11,%r12,8), %zmm13, %zmm5 # zmm5 = (zmm13 * mem) + zmm5
	vbroadcastsd	%xmm9, %ymm13
	vxorpd	%xmm9, %xmm9, %xmm9
	vfmadd231pd	384(%r11,%r12,8), %zmm12, %zmm5 # zmm5 = (zmm12 * mem) + zmm5
	vbroadcastsd	%xmm8, %ymm12
	vxorpd	%xmm8, %xmm8, %xmm8
	vfmadd231pd	544(%r11,%r12,8), %zmm11, %zmm5 # zmm5 = (zmm11 * mem) + zmm5
	vbroadcastsd	%xmm7, %ymm11
	vxorpd	%xmm7, %xmm7, %xmm7
	.p2align	4
.LBB4_6:                                #   Parent Loop BB4_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3200(%rdi,%r13), %ymm12, %ymm15
	vmulpd	3200(%rsi,%r13), %ymm14, %ymm16
	vfmadd231pd	(%rdi,%r13), %ymm11, %ymm15 # ymm15 = (ymm11 * mem) + ymm15
	vfmadd231pd	(%rsi,%r13), %ymm13, %ymm16 # ymm16 = (ymm13 * mem) + ymm16
	addq	$160, %r13
	vaddpd	%ymm16, %ymm15, %ymm15
	vfmadd231pd	-472(%r14,%rbx,8){1to4}, %ymm15, %ymm7 # ymm7 = (ymm15 * mem) + ymm7
	vfmadd231pd	-312(%r14,%rbx,8){1to4}, %ymm15, %ymm10 # ymm10 = (ymm15 * mem) + ymm10
	vfmadd231pd	-152(%r14,%rbx,8){1to4}, %ymm15, %ymm9 # ymm9 = (ymm15 * mem) + ymm9
	vfmadd231pd	8(%r14,%rbx,8){1to4}, %ymm15, %ymm8 # ymm8 = (ymm15 * mem) + ymm8
	incq	%rbx
	cmpq	$19, %rbx
	jb	.LBB4_6
# %bb.7:                                #   in Loop: Header=BB4_3 Depth=1
	vextractf64x4	$1, %zmm6, %ymm11
	vmulpd	%ymm1, %ymm9, %ymm12
	vmulpd	%ymm1, %ymm8, %ymm13
	incq	%r15
	addq	$640, %r14                      # imm = 0x280
	vaddpd	%zmm11, %zmm6, %zmm6
	vextractf128	$1, %ymm6, %xmm11
	vaddpd	%xmm6, %xmm11, %xmm6
	vshufpd	$1, %xmm6, %xmm6, %xmm11        # xmm11 = xmm6[1,0]
	vaddsd	%xmm6, %xmm11, %xmm6
	vextractf64x4	$1, %zmm5, %ymm11
	vaddpd	%zmm11, %zmm5, %zmm5
	vaddsd	%xmm2, %xmm6, %xmm6
	vextractf128	$1, %ymm5, %xmm11
	vaddpd	%xmm5, %xmm11, %xmm5
	vshufpd	$1, %xmm5, %xmm5, %xmm11        # xmm11 = xmm5[1,0]
	vaddsd	%xmm5, %xmm11, %xmm5
	vmulpd	%ymm1, %ymm10, %ymm11
	vaddsd	%xmm5, %xmm6, %xmm5
	vmulpd	%ymm7, %ymm1, %ymm6
	vmovupd	%ymm6, 128(%r10,%r12,8)
	vmovupd	%ymm11, 288(%r10,%r12,8)
	vmovupd	%ymm12, 448(%r10,%r12,8)
	vmovupd	%ymm13, 608(%r10,%r12,8)
	vfmadd132pd	128(%r11,%r12,8), %ymm4, %ymm7 # ymm7 = (ymm7 * mem) + ymm4
	vfmadd231pd	288(%r11,%r12,8), %ymm10, %ymm7 # ymm7 = (ymm10 * mem) + ymm7
	vfmadd231pd	448(%r11,%r12,8), %ymm9, %ymm7 # ymm7 = (ymm9 * mem) + ymm7
	vfmadd231pd	608(%r11,%r12,8), %ymm8, %ymm7 # ymm7 = (ymm8 * mem) + ymm7
	vextractf128	$1, %ymm7, %xmm6
	vaddpd	%xmm6, %xmm7, %xmm6
	vshufpd	$1, %xmm6, %xmm6, %xmm7         # xmm7 = xmm6[1,0]
	vaddsd	%xmm7, %xmm6, %xmm6
	vaddsd	%xmm6, %xmm5, %xmm5
	vaddsd	%xmm5, %xmm0, %xmm0
	cmpq	%rax, %r15
	jl	.LBB4_3
	jmp	.LBB4_8
.LBB4_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB4_8:                                # %._crit_edge
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end4:
	.size	vdw_batch_b2_full, .Lfunc_end4-vdw_batch_b2_full
                                        # -- End function
	.globl	vdw_batch_b2_eo                 # -- Begin function vdw_batch_b2_eo
	.p2align	4
	.type	vdw_batch_b2_eo,@function
vdw_batch_b2_eo:                        # @vdw_batch_b2_eo
# %bb.0:
	pushq	%rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movq	72(%rsp), %rax
	testq	%rax, %rax
	jle	.LBB5_1
# %bb.2:                                # %.lr.ph.preheader
	movq	64(%rsp), %r10
	movq	56(%rsp), %r11
	vxorpd	%xmm1, %xmm1, %xmm1
	xorl	%r14d, %r14d
	vxorpd	%xmm2, %xmm2, %xmm2
	vxorpd	%xmm3, %xmm3, %xmm3
	vxorpd	%xmm0, %xmm0, %xmm0
	leaq	480(%r10), %rbx
	.p2align	4
.LBB5_3:                                # %.lr.ph
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB5_4 Depth 2
                                        #     Child Loop BB5_6 Depth 2
	vbroadcastsd	(%rcx,%r14,8), %zmm6
	vbroadcastsd	(%r8,%r14,8), %zmm7
	vbroadcastsd	(%r9,%r14,8), %zmm8
	vbroadcastsd	(%r11,%r14,8), %zmm9
	imulq	$3200, (%rdx,%r14,8), %r12      # imm = 0xC80
	movq	%r14, %r15
	shlq	$7, %r15
	movq	$-1, %rbp
	vxorpd	%xmm5, %xmm5, %xmm5
	vxorpd	%xmm15, %xmm15, %xmm15
	vxorpd	%xmm14, %xmm14, %xmm14
	vxorpd	%xmm13, %xmm13, %xmm13
	vxorpd	%xmm4, %xmm4, %xmm4
	vxorpd	%xmm12, %xmm12, %xmm12
	vxorpd	%xmm11, %xmm11, %xmm11
	vxorpd	%xmm10, %xmm10, %xmm10
	leaq	(%r15,%r15,4), %r15
	leaq	3264(%r12), %r13
	.p2align	4
.LBB5_4:                                #   Parent Loop BB5_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	(%rdi,%r13), %zmm7, %zmm16
	vmulpd	(%rsi,%r13), %zmm9, %zmm17
	vmulpd	-64(%rdi,%r13), %zmm7, %zmm22
	vbroadcastsd	-472(%rbx,%rbp,8), %zmm18
	vbroadcastsd	-312(%rbx,%rbp,8), %zmm19
	vbroadcastsd	-152(%rbx,%rbp,8), %zmm20
	vbroadcastsd	8(%rbx,%rbp,8), %zmm21
	incq	%rbp
	vfmadd231pd	-3200(%rdi,%r13), %zmm6, %zmm16 # zmm16 = (zmm6 * mem) + zmm16
	vfmadd231pd	-3200(%rsi,%r13), %zmm8, %zmm17 # zmm17 = (zmm8 * mem) + zmm17
	vfmadd231pd	-3264(%rdi,%r13), %zmm6, %zmm22 # zmm22 = (zmm6 * mem) + zmm22
	vaddpd	%zmm17, %zmm16, %zmm16
	vmulpd	-64(%rsi,%r13), %zmm9, %zmm17
	vfmadd231pd	-3264(%rsi,%r13), %zmm8, %zmm17 # zmm17 = (zmm8 * mem) + zmm17
	vfmadd231pd	%zmm16, %zmm18, %zmm4   # zmm4 = (zmm18 * zmm16) + zmm4
	vfmadd231pd	%zmm16, %zmm19, %zmm12  # zmm12 = (zmm19 * zmm16) + zmm12
	vfmadd231pd	%zmm16, %zmm20, %zmm11  # zmm11 = (zmm20 * zmm16) + zmm11
	vfmadd231pd	%zmm16, %zmm21, %zmm10  # zmm10 = (zmm21 * zmm16) + zmm10
	addq	$160, %r13
	vaddpd	%zmm17, %zmm22, %zmm16
	vfmadd231pd	%zmm18, %zmm16, %zmm5   # zmm5 = (zmm16 * zmm18) + zmm5
	vfmadd231pd	%zmm19, %zmm16, %zmm15  # zmm15 = (zmm16 * zmm19) + zmm15
	vfmadd231pd	%zmm20, %zmm16, %zmm14  # zmm14 = (zmm16 * zmm20) + zmm14
	vfmadd231pd	%zmm16, %zmm21, %zmm13  # zmm13 = (zmm21 * zmm16) + zmm13
	cmpq	$19, %rbp
	jb	.LBB5_4
# %bb.5:                                #   in Loop: Header=BB5_3 Depth=1
	vfmadd132pd	(%r10,%r15), %zmm2, %zmm5 # zmm5 = (zmm5 * mem) + zmm2
	vfmadd132pd	64(%r10,%r15), %zmm2, %zmm4 # zmm4 = (zmm4 * mem) + zmm2
	subq	$-128, %r12
	movq	$-1, %r13
	vfmadd231pd	224(%r10,%r15), %zmm12, %zmm4 # zmm4 = (zmm12 * mem) + zmm4
	vfmadd231pd	160(%r10,%r15), %zmm15, %zmm5 # zmm5 = (zmm15 * mem) + zmm5
	vbroadcastsd	%xmm8, %ymm12
	vxorpd	%xmm8, %xmm8, %xmm8
	vfmadd231pd	384(%r10,%r15), %zmm11, %zmm4 # zmm4 = (zmm11 * mem) + zmm4
	vfmadd231pd	320(%r10,%r15), %zmm14, %zmm5 # zmm5 = (zmm14 * mem) + zmm5
	vbroadcastsd	%xmm7, %ymm11
	vxorpd	%xmm7, %xmm7, %xmm7
	vfmadd231pd	480(%r10,%r15), %zmm13, %zmm5 # zmm5 = (zmm13 * mem) + zmm5
	vfmadd231pd	544(%r10,%r15), %zmm10, %zmm4 # zmm4 = (zmm10 * mem) + zmm4
	vbroadcastsd	%xmm6, %ymm10
	vbroadcastsd	%xmm9, %ymm13
	vxorpd	%xmm6, %xmm6, %xmm6
	vxorpd	%xmm9, %xmm9, %xmm9
	.p2align	4
.LBB5_6:                                #   Parent Loop BB5_3 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulpd	3200(%rdi,%r12), %ymm11, %ymm14
	vmulpd	3200(%rsi,%r12), %ymm13, %ymm15
	vfmadd231pd	(%rdi,%r12), %ymm10, %ymm14 # ymm14 = (ymm10 * mem) + ymm14
	vfmadd231pd	(%rsi,%r12), %ymm12, %ymm15 # ymm15 = (ymm12 * mem) + ymm15
	addq	$160, %r12
	vaddpd	%ymm15, %ymm14, %ymm14
	vfmadd231pd	-472(%rbx,%r13,8){1to4}, %ymm14, %ymm6 # ymm6 = (ymm14 * mem) + ymm6
	vfmadd231pd	-312(%rbx,%r13,8){1to4}, %ymm14, %ymm9 # ymm9 = (ymm14 * mem) + ymm9
	vfmadd231pd	-152(%rbx,%r13,8){1to4}, %ymm14, %ymm8 # ymm8 = (ymm14 * mem) + ymm8
	vfmadd231pd	8(%rbx,%r13,8){1to4}, %ymm14, %ymm7 # ymm7 = (ymm14 * mem) + ymm7
	incq	%r13
	cmpq	$19, %r13
	jb	.LBB5_6
# %bb.7:                                #   in Loop: Header=BB5_3 Depth=1
	vextractf64x4	$1, %zmm5, %ymm10
	vfmadd132pd	128(%r10,%r15), %ymm3, %ymm6 # ymm6 = (ymm6 * mem) + ymm3
	incq	%r14
	addq	$640, %rbx                      # imm = 0x280
	vaddpd	%zmm10, %zmm5, %zmm5
	vfmadd231pd	288(%r10,%r15), %ymm9, %ymm6 # ymm6 = (ymm9 * mem) + ymm6
	vextractf128	$1, %ymm5, %xmm10
	vaddpd	%xmm5, %xmm10, %xmm5
	vfmadd231pd	448(%r10,%r15), %ymm8, %ymm6 # ymm6 = (ymm8 * mem) + ymm6
	vshufpd	$1, %xmm5, %xmm5, %xmm10        # xmm10 = xmm5[1,0]
	vaddsd	%xmm5, %xmm10, %xmm5
	vextractf64x4	$1, %zmm4, %ymm10
	vfmadd231pd	608(%r10,%r15), %ymm7, %ymm6 # ymm6 = (ymm7 * mem) + ymm6
	vaddpd	%zmm10, %zmm4, %zmm4
	vaddsd	%xmm1, %xmm5, %xmm5
	vextractf128	$1, %ymm4, %xmm10
	vaddpd	%xmm4, %xmm10, %xmm4
	vshufpd	$1, %xmm4, %xmm4, %xmm10        # xmm10 = xmm4[1,0]
	vaddsd	%xmm4, %xmm10, %xmm4
	vaddsd	%xmm4, %xmm5, %xmm4
	vextractf128	$1, %ymm6, %xmm5
	vaddpd	%xmm5, %xmm6, %xmm5
	vshufpd	$1, %xmm5, %xmm5, %xmm6         # xmm6 = xmm5[1,0]
	vaddsd	%xmm6, %xmm5, %xmm5
	vaddsd	%xmm5, %xmm4, %xmm4
	vaddsd	%xmm4, %xmm0, %xmm0
	cmpq	%rax, %r14
	jl	.LBB5_3
	jmp	.LBB5_8
.LBB5_1:
	vxorpd	%xmm0, %xmm0, %xmm0
.LBB5_8:                                # %._crit_edge
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
	retq
.Lfunc_end5:
	.size	vdw_batch_b2_eo, .Lfunc_end5-vdw_batch_b2_eo
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
